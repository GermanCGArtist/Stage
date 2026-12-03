use glam::Vec3;
use hashbrown::HashMap;

use crate::arena::{ChunkGpuArena, GpuMeshSlice};
use crate::types::TerrainVertex;

pub const FEATURES: wgpu::Features = wgpu::Features::EXPERIMENTAL_RAY_QUERY
    .union(wgpu::Features::EXPERIMENTAL_RAY_TRACING_ACCELERATION_STRUCTURE);

pub fn supported(features: wgpu::Features) -> bool {
    features.contains(FEATURES)
}

pub fn preferred_adapter(
    adapters: &[wgpu::Adapter],
    surface: Option<&wgpu::Surface<'_>>,
) -> Option<wgpu::Adapter> {
    adapters
        .iter()
        .filter(|adapter| surface.is_none_or(|surface| adapter.is_surface_supported(surface)))
        .filter(|adapter| adapter.get_info().device_type != wgpu::DeviceType::Cpu)
        .max_by_key(|adapter| {
            let info = adapter.get_info();
            (
                supported(adapter.features()),
                info.device_type == wgpu::DeviceType::DiscreteGpu,
                info.backend == wgpu::Backend::Dx12,
            )
        })
        .cloned()
}

const RADIUS_CHUNKS: u32 = 12;
const MAX_INSTANCES: u32 = (RADIUS_CHUNKS * 2 + 1).pow(2);
const BUILD_BATCH: usize = 24;
const IDENTITY: [f32; 12] = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.];

type ChunkKey = (i32, i32);

struct RayMesh {
    blas: wgpu::Blas,
    vertices: wgpu::Buffer,
}

pub(crate) struct RayScene {
    meshes: HashMap<ChunkKey, RayMesh>,
    tlas: wgpu::TlasPackage,
}

impl RayScene {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let tlas = wgpu::TlasPackage::new(device.create_tlas(&wgpu::CreateTlasDescriptor {
            label: Some("stage_ray_scene"),
            max_instances: MAX_INSTANCES,
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        }));
        Self {
            meshes: HashMap::new(),
            tlas,
        }
    }

    pub(crate) fn binding(&self) -> wgpu::BindingResource<'_> {
        self.tlas.as_binding()
    }

    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        arena: &ChunkGpuArena,
        camera: Vec3,
        render_distance: u32,
        interactive: bool,
    ) -> (bool, bool) {
        let center = (
            (camera.x / 16.0).floor() as i32,
            (camera.z / 16.0).floor() as i32,
        );
        let distance = |(x, z): ChunkKey| x.abs_diff(center.0).max(z.abs_diff(center.1));
        let radius = RADIUS_CHUNKS.min(render_distance);
        let old_count = self.meshes.len();
        self.meshes.retain(|&key, cached| {
            distance(key) <= radius
                && arena
                    .chunk_at(key)
                    .and_then(|chunk| chunk.opaque.as_ref())
                    .is_some_and(|mesh| mesh.vertex_buffer == cached.vertices)
        });
        let removed = self.meshes.len() != old_count;

        let mut pending = Vec::new();
        for chunk in arena.chunks() {
            let key = (chunk.cx, chunk.cz);
            if distance(key) <= radius
                && !self.meshes.contains_key(&key)
                && let Some(mesh) = &chunk.opaque
            {
                pending.push((key, mesh, geometry_size(mesh)));
            }
        }
        pending.sort_unstable_by_key(|(key, _, _)| (distance(*key), *key));
        let more = interactive && pending.len() > BUILD_BATCH;
        if more {
            pending.truncate(BUILD_BATCH);
        }
        if !removed && pending.is_empty() {
            return (!self.meshes.is_empty(), false);
        }

        for &(key, mesh, ref size) in &pending {
            let blas = device.create_blas(
                &wgpu::CreateBlasDescriptor {
                    label: Some("stage_ray_chunk"),
                    flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                    update_mode: wgpu::AccelerationStructureUpdateMode::Build,
                },
                wgpu::BlasGeometrySizeDescriptors::Triangles {
                    descriptors: vec![size.clone()],
                },
            );
            self.meshes.insert(
                key,
                RayMesh {
                    blas,
                    vertices: mesh.vertex_buffer.clone(),
                },
            );
        }

        let instances = self
            .meshes
            .values()
            .map(|mesh| Some(wgpu::TlasInstance::new(&mesh.blas, IDENTITY, 0, 0xff)))
            .chain(std::iter::repeat(None));
        for (slot, instance) in self.tlas[0..MAX_INSTANCES as usize]
            .iter_mut()
            .zip(instances)
        {
            *slot = instance;
        }

        for batch in pending.chunks(BUILD_BATCH) {
            let builds: Vec<_> = batch
                .iter()
                .map(|(key, mesh, size)| wgpu::BlasBuildEntry {
                    blas: &self.meshes[key].blas,
                    geometry: wgpu::BlasGeometries::TriangleGeometries(vec![
                        wgpu::BlasTriangleGeometry {
                            size,
                            vertex_buffer: &mesh.vertex_buffer,
                            first_vertex: 0,
                            vertex_stride: size_of::<TerrainVertex>() as u64,
                            index_buffer: Some(&mesh.index_buffer),
                            first_index: Some(0),
                            transform_buffer: None,
                            transform_buffer_offset: None,
                        },
                    ]),
                })
                .collect();
            encoder.build_acceleration_structures(&builds, []);
        }
        if !self.meshes.is_empty() {
            encoder.build_acceleration_structures([], [&self.tlas]);
        }
        (!self.meshes.is_empty(), more)
    }
}

fn geometry_size(mesh: &GpuMeshSlice) -> wgpu::BlasTriangleGeometrySizeDescriptor {
    wgpu::BlasTriangleGeometrySizeDescriptor {
        vertex_format: wgpu::VertexFormat::Float32x3,
        vertex_count: mesh.vertex_count,
        index_format: Some(wgpu::IndexFormat::Uint32),
        index_count: Some(mesh.index_count),
        flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
    }
}
