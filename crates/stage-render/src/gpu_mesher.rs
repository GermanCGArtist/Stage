//! GPU Compute Chunk Mesher (`wgpu` WGSL compute shader).
//!
//! Generates `TerrainVertex`-compatible (32-byte) meshes for 16×16×16 chunk sections
//! with 1-voxel neighbor padding directly on the GPU, including face culling,
//! water/waterlogged boundary culling, smooth 4-corner AO with diagonal flipping,
//! and neighbor sky/block light sampling.

use bytemuck::{Pod, Zeroable};

use crate::types::{MeshBufferData, TerrainVertex};

/// Size of a padded section edge (`16 + 2 * 1`).
pub const PADDED_SECTION_DIM: usize = 18;
/// Total voxel entries in a padded section buffer (`18³ = 5,832`).
pub const PADDED_SECTION_LEN: usize = PADDED_SECTION_DIM * PADDED_SECTION_DIM * PADDED_SECTION_DIM;
/// Default maximum quads emitted per render layer per section.
pub const DEFAULT_MAX_QUADS_PER_LAYER: u32 = 24_576;

/// `GpuBlockVisual::flags` bitfield.
pub const VIS_FLAG_FULL_CUBE: u32 = 1 << 0;
pub const VIS_FLAG_OCCLUDES: u32 = 1 << 1;
pub const VIS_FLAG_WATER: u32 = 1 << 2;
pub const VIS_FLAG_WATERLOGGED: u32 = 1 << 3;
pub const VIS_FLAG_CUTOUT: u32 = 1 << 4;
pub const VIS_FLAG_TRANSLUCENT: u32 = 1 << 5;
pub const VIS_FLAG_EMISSIVE: u32 = 1 << 6;
pub const VIS_FLAG_FOLIAGE: u32 = 1 << 7;
pub const VIS_FLAG_GLASS: u32 = 1 << 8;

/// Render layer index stored in `GpuBlockVisual::layer`.
pub const LAYER_OPAQUE: u32 = 0;
pub const LAYER_CUTOUT: u32 = 1;
pub const LAYER_TRANSLUCENT: u32 = 2;

/// 64-byte per-block-state visual lookup table entry uploaded to the GPU.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuBlockVisual {
    /// Bitfield of `VIS_FLAG_*`.
    pub flags: u32,
    /// `0 = Opaque`, `1 = Cutout`, `2 = Translucent`.
    pub layer: u32,
    /// Atlas tile indices for `(+X, -X, +Y, -Y, +Z, -Z)`.
    pub face_tiles: [u32; 6],
    /// Packed `R | (G << 8) | (B << 16) | (A << 24)` tint per face.
    pub face_tints: [u32; 6],
    /// Low 8 bits: emissive glow intensity (`0..=255`).
    /// Bits `8..12`: emitted block light level (`0..=15`).
    pub light_emission_and_source: u32,
    pub _pad: u32,
}

impl GpuBlockVisual {
    /// Creates an empty/air visual entry.
    pub const fn air() -> Self {
        Self {
            flags: 0,
            layer: LAYER_OPAQUE,
            face_tiles: [0; 6],
            face_tints: [0xFFFF_FFFF; 6],
            light_emission_and_source: 0,
            _pad: 0,
        }
    }

    /// Creates a solid opaque full-cube visual using a single tile and tint on all faces.
    pub const fn solid_cube(tile: u32, tint_rgba: u32) -> Self {
        Self {
            flags: VIS_FLAG_FULL_CUBE | VIS_FLAG_OCCLUDES,
            layer: LAYER_OPAQUE,
            face_tiles: [tile; 6],
            face_tints: [tint_rgba; 6],
            light_emission_and_source: 0,
            _pad: 0,
        }
    }

    /// Creates a full-cube water visual on the translucent layer.
    pub const fn water(tile: u32, tint_rgba: u32) -> Self {
        Self {
            flags: VIS_FLAG_FULL_CUBE | VIS_FLAG_WATER | VIS_FLAG_TRANSLUCENT,
            layer: LAYER_TRANSLUCENT,
            face_tiles: [tile; 6],
            face_tints: [tint_rgba; 6],
            light_emission_and_source: 0,
            _pad: 0,
        }
    }

    /// Creates a waterlogged marker visual (culls shared water faces; custom geometry stays on CPU).
    pub const fn waterlogged_non_cube(tile: u32, tint_rgba: u32) -> Self {
        Self {
            flags: VIS_FLAG_WATERLOGGED | VIS_FLAG_CUTOUT,
            layer: LAYER_CUTOUT,
            face_tiles: [tile; 6],
            face_tints: [tint_rgba; 6],
            light_emission_and_source: 0,
            _pad: 0,
        }
    }

    /// Packs emissive intensity (`0..=255`) and block light level (`0..=15`).
    pub const fn pack_emission(emissive_byte: u8, block_light_level: u8) -> u32 {
        let bl = if block_light_level > 15 {
            15
        } else {
            block_light_level
        };
        (emissive_byte as u32) | ((bl as u32) << 8)
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
struct SectionUniforms {
    chunk_origin_x: i32,
    chunk_origin_y: i32,
    chunk_origin_z: i32,
    section_y: i32,
    max_quads_per_layer: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

/// Returns the flat index into an `18×18×18` padded section array.
#[inline]
pub const fn padded_index(x: usize, y: usize, z: usize) -> usize {
    (y * PADDED_SECTION_DIM + z) * PADDED_SECTION_DIM + x
}

/// Input payload for one 16×16×16 chunk section with 1-voxel neighbor border.
#[derive(Debug, Clone)]
pub struct GpuSectionInput {
    pub chunk_origin_xyz: [i32; 3],
    pub section_y: i32,
    /// `18 * 18 * 18 = 5,832` block state IDs indexing into the uploaded `GpuBlockVisual` LUT.
    pub padded_blocks: Vec<u32>,
    /// `18 * 18 * 18 = 5,832` packed `(sky_light << 4) | block_light` values.
    pub padded_light: Vec<u32>,
}

impl GpuSectionInput {
    /// Packs a 16×16×16 section and optional border sampler closures into an `18×18×18` input.
    ///
    /// `block_at(lx, ly, lz)` and `light_at(lx, ly, lz)` are called with coordinates in `-1..=16`.
    pub fn from_blocks_and_light(
        chunk_origin_xyz: [i32; 3],
        section_y: i32,
        mut block_at: impl FnMut(i32, i32, i32) -> u32,
        mut light_at: impl FnMut(i32, i32, i32) -> u32,
    ) -> Self {
        let mut padded_blocks = vec![0u32; PADDED_SECTION_LEN];
        let mut padded_light = vec![0xF0u32; PADDED_SECTION_LEN]; // default sky=15, block=0
        for y in 0..PADDED_SECTION_DIM {
            for z in 0..PADDED_SECTION_DIM {
                for x in 0..PADDED_SECTION_DIM {
                    let idx = padded_index(x, y, z);
                    let lx = x as i32 - 1;
                    let ly = y as i32 - 1;
                    let lz = z as i32 - 1;
                    padded_blocks[idx] = block_at(lx, ly, lz);
                    padded_light[idx] = light_at(lx, ly, lz);
                }
            }
        }
        Self {
            chunk_origin_xyz,
            section_y,
            padded_blocks,
            padded_light,
        }
    }
}

/// CPU-readback meshed layers emitted by `GpuChunkMesher::mesh_sections_batch`.
#[derive(Debug, Clone, Default)]
pub struct GpuMeshedLayers {
    pub opaque: MeshBufferData,
    pub cutout: MeshBufferData,
    pub translucent: MeshBufferData,
    /// True if any layer exceeded `max_quads_per_layer` and was truncated.
    pub truncated: bool,
}

/// Compute-shader chunk mesher backed by a reusable `wgpu::ComputePipeline`.
///
/// Uses exactly 4 storage buffers (plus 1 uniform buffer) so it runs within the
/// default `max_storage_buffers_per_shader_stage = 4` limit on all wgpu backends.
pub struct GpuChunkMesher {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    visual_buf: wgpu::Buffer,
    visual_count: usize,
    max_quads_per_layer: u32,
    // Reusable scratch/output GPU buffers
    padded_input_buf: wgpu::Buffer,
    uniform_buf: wgpu::Buffer,
    counters_buf: wgpu::Buffer,
    out_data_buf: wgpu::Buffer,
    // Readback staging buffers
    counters_read_buf: wgpu::Buffer,
    verts_read_buf: wgpu::Buffer,
    inds_read_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl GpuChunkMesher {
    /// Creates a new `GpuChunkMesher` and uploads the initial block visual LUT.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        visuals: &[GpuBlockVisual],
        max_quads_per_layer: u32,
    ) -> Self {
        let max_quads = max_quads_per_layer.max(64);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("stage_gpu_mesher_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("gpu_mesher.wgsl").into()),
        });

        let storage_entry = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu_mesher_bgl"),
            entries: &[
                storage_entry(0, true), // visuals
                storage_entry(1, true), // padded_input (blocks + light)
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_entry(3, false), // counters
                storage_entry(4, false), // out_data (verts + inds for 3 layers)
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpu_mesher_pipeline_layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gpu_mesher_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let initial_visuals = if visuals.is_empty() {
            vec![GpuBlockVisual::air()]
        } else {
            visuals.to_vec()
        };
        let visual_buf = Self::create_visual_buffer(device, queue, &initial_visuals);

        let padded_bytes = (PADDED_SECTION_LEN * std::mem::size_of::<u32>()) as u64;
        let padded_input_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_mesher_padded_input"),
            size: padded_bytes * 2,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_mesher_uniforms"),
            size: std::mem::size_of::<SectionUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let counters_size = (3 * std::mem::size_of::<u32>()) as u64;
        let counters_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_mesher_counters"),
            size: counters_size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let verts_size = (max_quads as u64) * 4 * (std::mem::size_of::<TerrainVertex>() as u64);
        let inds_size = (max_quads as u64) * 6 * (std::mem::size_of::<u32>() as u64);
        let out_data_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_mesher_out_data"),
            size: (verts_size + inds_size) * 3,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::INDEX,
            mapped_at_creation: false,
        });

        let counters_read_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_mesher_counters_read"),
            size: counters_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let verts_read_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_mesher_verts_read"),
            size: verts_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let inds_read_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_mesher_inds_read"),
            size: inds_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let bind_group = Self::create_bind_group(
            device,
            &bind_group_layout,
            &visual_buf,
            &padded_input_buf,
            &uniform_buf,
            &counters_buf,
            &out_data_buf,
        );

        Self {
            pipeline,
            bind_group_layout,
            visual_buf,
            visual_count: initial_visuals.len(),
            max_quads_per_layer: max_quads,
            padded_input_buf,
            uniform_buf,
            counters_buf,
            out_data_buf,
            counters_read_buf,
            verts_read_buf,
            inds_read_buf,
            bind_group,
        }
    }

    fn create_visual_buffer(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        visuals: &[GpuBlockVisual],
    ) -> wgpu::Buffer {
        let bytes = bytemuck::cast_slice(visuals);
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_mesher_visual_lut"),
            size: bytes.len().max(64) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buf, 0, bytes);
        buf
    }

    fn create_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        visual_buf: &wgpu::Buffer,
        padded_input_buf: &wgpu::Buffer,
        uniform_buf: &wgpu::Buffer,
        counters_buf: &wgpu::Buffer,
        out_data_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu_mesher_bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: visual_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: padded_input_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: counters_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: out_data_buf.as_entire_binding(),
                },
            ],
        })
    }

    /// Replaces the uploaded block visual LUT (e.g. after resource pack reload).
    pub fn update_visual_lut(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        visuals: &[GpuBlockVisual],
    ) {
        let fallback = GpuBlockVisual::air();
        let data = if visuals.is_empty() {
            std::slice::from_ref(&fallback)
        } else {
            visuals
        };
        if data.len() <= self.visual_count {
            queue.write_buffer(&self.visual_buf, 0, bytemuck::cast_slice(data));
            return;
        }
        self.visual_buf = Self::create_visual_buffer(device, queue, data);
        self.visual_count = data.len();
        self.bind_group = Self::create_bind_group(
            device,
            &self.bind_group_layout,
            &self.visual_buf,
            &self.padded_input_buf,
            &self.uniform_buf,
            &self.counters_buf,
            &self.out_data_buf,
        );
    }

    /// Meshes a batch of 16×16×16 sections on the GPU and returns CPU-side `MeshBufferData` layers.
    pub fn mesh_sections_batch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sections: &[GpuSectionInput],
    ) -> Vec<GpuMeshedLayers> {
        let mut results = Vec::with_capacity(sections.len());
        for sec in sections {
            results.push(self.mesh_single_section(device, queue, sec));
        }
        results
    }

    fn mesh_single_section(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sec: &GpuSectionInput,
    ) -> GpuMeshedLayers {
        assert_eq!(sec.padded_blocks.len(), PADDED_SECTION_LEN);
        assert_eq!(sec.padded_light.len(), PADDED_SECTION_LEN);

        let uniforms = SectionUniforms {
            chunk_origin_x: sec.chunk_origin_xyz[0],
            chunk_origin_y: sec.chunk_origin_xyz[1],
            chunk_origin_z: sec.chunk_origin_xyz[2],
            section_y: sec.section_y,
            max_quads_per_layer: self.max_quads_per_layer,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };

        let padded_bytes = (PADDED_SECTION_LEN * std::mem::size_of::<u32>()) as u64;
        queue.write_buffer(
            &self.padded_input_buf,
            0,
            bytemuck::cast_slice(&sec.padded_blocks),
        );
        queue.write_buffer(
            &self.padded_input_buf,
            padded_bytes,
            bytemuck::cast_slice(&sec.padded_light),
        );
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        queue.write_buffer(&self.counters_buf, 0, bytemuck::cast_slice(&[0u32; 3]));

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gpu_mesher_dispatch"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gpu_mesher_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            // 4x4x4 workgroup -> 4x4x4 = 64 workgroups cover 16x16x16 voxels.
            pass.dispatch_workgroups(4, 4, 4);
        }
        encoder.copy_buffer_to_buffer(
            &self.counters_buf,
            0,
            &self.counters_read_buf,
            0,
            (3 * std::mem::size_of::<u32>()) as u64,
        );
        queue.submit([encoder.finish()]);

        let counts = Self::read_buffer_sync::<u32>(device, &self.counters_read_buf, 3);
        let mut out = GpuMeshedLayers::default();
        let vert_stride_bytes =
            (self.max_quads_per_layer as u64) * 4 * (std::mem::size_of::<TerrainVertex>() as u64);
        let ind_stride_bytes =
            (self.max_quads_per_layer as u64) * 6 * (std::mem::size_of::<u32>() as u64);
        let ind_region_base_bytes = 3 * vert_stride_bytes;

        let layers = [
            (0u64, counts[0], &mut out.opaque),
            (1u64, counts[1], &mut out.cutout),
            (2u64, counts[2], &mut out.translucent),
        ];

        for (layer_idx, raw_quads, dst) in layers {
            if raw_quads > self.max_quads_per_layer {
                out.truncated = true;
            }
            let quads = raw_quads.min(self.max_quads_per_layer) as usize;
            if quads == 0 {
                continue;
            }
            let vcount = quads * 4;
            let icount = quads * 6;
            let vbytes = (vcount * std::mem::size_of::<TerrainVertex>()) as u64;
            let ibytes = (icount * std::mem::size_of::<u32>()) as u64;
            let v_offset = layer_idx * vert_stride_bytes;
            let i_offset = ind_region_base_bytes + layer_idx * ind_stride_bytes;

            let mut copy_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gpu_mesher_readback"),
            });
            copy_enc.copy_buffer_to_buffer(
                &self.out_data_buf,
                v_offset,
                &self.verts_read_buf,
                0,
                vbytes,
            );
            copy_enc.copy_buffer_to_buffer(
                &self.out_data_buf,
                i_offset,
                &self.inds_read_buf,
                0,
                ibytes,
            );
            queue.submit([copy_enc.finish()]);

            dst.vertices =
                Self::read_buffer_sync::<TerrainVertex>(device, &self.verts_read_buf, vcount);
            dst.indices = Self::read_buffer_sync::<u32>(device, &self.inds_read_buf, icount);
        }

        out
    }

    fn read_buffer_sync<T: Pod>(
        device: &wgpu::Device,
        buffer: &wgpu::Buffer,
        count: usize,
    ) -> Vec<T> {
        let byte_len = (count * std::mem::size_of::<T>()) as u64;
        let slice = buffer.slice(..byte_len);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .expect("gpu mesher readback channel closed")
            .expect("gpu mesher buffer map failed");
        let data = bytemuck::cast_slice::<u8, T>(&slice.get_mapped_range()).to_vec();
        buffer.unmap();
        data
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::HeadlessGpuContext;

    #[test]
    fn gpu_block_visual_and_vertex_layouts_match() {
        assert_eq!(std::mem::size_of::<GpuBlockVisual>(), 64);
        assert_eq!(std::mem::size_of::<TerrainVertex>(), 32);
        assert_eq!(std::mem::size_of::<SectionUniforms>(), 32);
    }

    #[test]
    fn gpu_mesher_meshes_solid_and_water_section_with_culling_and_ao() {
        let Ok(ctx) = HeadlessGpuContext::new() else {
            eprintln!("Skipping GPU mesher test: no wgpu adapter available");
            return;
        };

        // 0 = air, 1 = stone, 2 = water, 3 = waterlogged kelp
        let visuals = vec![
            GpuBlockVisual::air(),
            GpuBlockVisual::solid_cube(1, 0xFFFF_FFFF),
            GpuBlockVisual::water(5, 0xB2FF_FFFF),
            GpuBlockVisual::waterlogged_non_cube(9, 0xFFFF_FFFF),
        ];

        let mut mesher = GpuChunkMesher::new(
            &ctx.device,
            &ctx.queue,
            &visuals,
            DEFAULT_MAX_QUADS_PER_LAYER,
        );

        // 1) Solid 16x16x16 stone cube -> ONLY exterior faces emitted (6 * 256 = 1,536 quads).
        let solid = GpuSectionInput::from_blocks_and_light(
            [0, 64, 0],
            4,
            |lx, ly, lz| {
                if (0..16).contains(&lx) && (0..16).contains(&ly) && (0..16).contains(&lz) {
                    1
                } else {
                    0
                }
            },
            |_, _, _| 0xF0, // sky=15, block=0
        );

        let solid_out = mesher.mesh_sections_batch(&ctx.device, &ctx.queue, &[solid]);
        let solid_mesh = &solid_out[0];
        assert!(!solid_mesh.truncated);
        assert_eq!(
            solid_mesh.opaque.indices.len() / 6,
            6 * 256,
            "Solid 16x16x16 stone cube must emit exactly 1,536 exterior quads"
        );
        assert_eq!(solid_mesh.opaque.vertices.len(), 6 * 256 * 4);
        assert!(solid_mesh.cutout.is_empty());
        assert!(solid_mesh.translucent.is_empty());

        // 2) Adjacent water + waterlogged kelp culls shared water wall.
        // Water at (4,4,4), waterlogged kelp at (5,4,4):
        // Water should emit 5 faces (not 6) because +X faces waterlogged kelp.
        let water_sec = GpuSectionInput::from_blocks_and_light(
            [0, 64, 0],
            4,
            |lx, ly, lz| match (lx, ly, lz) {
                (4, 4, 4) => 2, // water
                (5, 4, 4) => 3, // waterlogged kelp
                _ => 0,
            },
            |_, _, _| 0xF0,
        );
        let water_out = mesher.mesh_sections_batch(&ctx.device, &ctx.queue, &[water_sec]);
        assert_eq!(
            water_out[0].translucent.indices.len() / 6,
            5,
            "Water adjacent to waterlogged kelp must cull the shared wall"
        );

        // 3) Smooth AO test: floor at y=0, wall at x=1, y=1.
        // Top (+Y) face of block (2,0,2) has open corners (AO=255),
        // while its edge near wall (1,1,2) must have lower AO (< 255).
        let ao_sec = GpuSectionInput::from_blocks_and_light(
            [0, 0, 0],
            0,
            |lx, ly, lz| {
                let floor = ly == 0 && (0..16).contains(&lx) && (0..16).contains(&lz);
                u32::from(floor || (lx == 1 && ly == 1 && lz == 2))
            },
            |_, _, _| 0xF0,
        );
        let ao_out = mesher.mesh_sections_batch(&ctx.device, &ctx.queue, &[ao_sec]);
        let min_ao = ao_out[0]
            .opaque
            .vertices
            .iter()
            .filter(|v| (v.normal_ao_light & 7) == crate::types::NORMAL_POS_Y)
            .map(|v| (v.normal_ao_light >> 8) & 0xFF)
            .min()
            .expect("expected +Y faces");
        let max_ao = ao_out[0]
            .opaque
            .vertices
            .iter()
            .filter(|v| (v.normal_ao_light & 7) == crate::types::NORMAL_POS_Y)
            .map(|v| (v.normal_ao_light >> 8) & 0xFF)
            .max()
            .expect("expected +Y faces");
        assert_eq!(
            max_ao, 255,
            "Open face corner should be unoccluded (AO=255)"
        );
        assert!(
            min_ao < 255,
            "Corner next to occluding wall must have lower AO (got {min_ao})"
        );
    }
}
