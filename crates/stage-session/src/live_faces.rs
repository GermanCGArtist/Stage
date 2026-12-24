use crossbeam_channel::{Sender, bounded};
use stage_world::{
    manager::FaceJob,
    mesher::{FACE_WORDS, PADDED_WORDS},
};
use wgpu::{BufferUsages as Usage, Device, Queue};

const MAX_SECTIONS: usize = 128;

pub(super) fn spawn(device: &Device, queue: &Queue) -> Option<Sender<FaceJob>> {
    if std::env::var_os("STAGE_CPU_MESHING").is_some()
        || device.limits().max_storage_buffers_per_shader_stage < 2
        || device.limits().max_compute_invocations_per_workgroup < 64
    {
        return None;
    }
    let (tx, rx) = bounded::<FaceJob>(16);
    let device = device.clone();
    let queue = queue.clone();
    std::thread::Builder::new()
        .name("stage-face-mesher".into())
        .spawn(move || {
            let gpu = FaceMesher::new(&device);
            let mut input = Vec::with_capacity(MAX_SECTIONS * PADDED_WORDS);
            let mut pending = None;
            while let Some(first) = pending.take().or_else(|| rx.recv().ok()) {
                if first.packed.len() > MAX_SECTIONS * PADDED_WORDS {
                    continue;
                }
                input.clear();
                input.extend_from_slice(&first.packed);
                let mut jobs = vec![first];
                while let Ok(job) = rx.try_recv() {
                    if input.len() + job.packed.len() > MAX_SECTIONS * PADDED_WORDS {
                        pending = Some(job);
                        break;
                    }
                    input.extend_from_slice(&job.packed);
                    jobs.push(job);
                }
                let Some(faces) = gpu.run(&device, &queue, &input) else {
                    tracing::warn!("GPU face readback failed; falling back to CPU meshing");
                    break;
                };
                let mut offset = 0;
                for job in jobs {
                    let end = offset + job.packed.len() / PADDED_WORDS * FACE_WORDS;
                    job.complete(faces[offset..end].to_vec());
                    offset = end;
                }
            }
        })
        .ok()?;
    Some(tx)
}

struct FaceMesher {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    input: wgpu::Buffer,
    output: wgpu::Buffer,
    readback: wgpu::Buffer,
}

impl FaceMesher {
    fn new(device: &Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("live face mesher"),
            source: wgpu::ShaderSource::Wgsl(include_str!("live_faces.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("live face mesher"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let buffer = |words: usize, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("live mesh batch"),
                size: (MAX_SECTIONS * words * 4) as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let input = buffer(PADDED_WORDS, Usage::STORAGE | Usage::COPY_DST);
        let output = buffer(FACE_WORDS, Usage::STORAGE | Usage::COPY_SRC);
        let readback = buffer(FACE_WORDS, Usage::MAP_READ | Usage::COPY_DST);
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("live face mesher"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        Self {
            pipeline,
            group,
            input,
            output,
            readback,
        }
    }

    fn run(&self, device: &Device, queue: &Queue, input: &[u32]) -> Option<Vec<u32>> {
        let sections = input.len() / PADDED_WORDS;
        let size = (sections * FACE_WORDS * 4) as u64;
        queue.write_buffer(&self.input, 0, bytemuck::cast_slice(input));
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.group, &[]);
            pass.dispatch_workgroups((sections * 1536 / 64) as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.output, 0, &self.readback, 0, size);
        let index = queue.submit([encoder.finish()]);
        let slice = self.readback.slice(..size);
        let (tx, rx) = bounded(1);
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        device.poll(wgpu::Maintain::WaitForSubmissionIndex(index));
        rx.recv().ok()?.ok()?;
        let rows = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
        self.readback.unmap();
        Some(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use stage_assets::{
        BLOCK_FLAG_FULL_CUBE, BLOCK_FLAG_OCCLUDES, BLOCK_FLAG_WATER, BlockRegistryVisuals,
        BlockVisual, RenderLayer,
    };
    use stage_replay::{ChunkSection, DecodedChunk};
    use stage_world::{
        WorldStore,
        mesher::{mesh_chunk_full, mesh_with_faces, pack_sections},
    };

    #[test]
    fn gpu_faces_match_cpu_with_water_ao_neighbors_and_negative_heights() {
        let Ok(ctx) = stage_render::HeadlessGpuContext::new() else {
            eprintln!("No GPU adapter; skipping GPU parity test");
            return;
        };
        eprintln!("GPU parity on {:?}", ctx.adapter_info);
        let solid = BlockVisual {
            render_layer: RenderLayer::Opaque,
            flags: BLOCK_FLAG_FULL_CUBE | BLOCK_FLAG_OCCLUDES,
            ..BlockVisual::AIR
        };
        let water = BlockVisual {
            render_layer: RenderLayer::Translucent,
            flags: BLOCK_FLAG_FULL_CUBE | BLOCK_FLAG_WATER,
            ..BlockVisual::AIR
        };
        let registry =
            BlockRegistryVisuals::from_raw(vec![BlockVisual::AIR, solid, water], vec![], vec![]);
        let mut store = WorldStore::new(true, 128);
        for cx in -1..=1 {
            let mut sections = vec![ChunkSection::empty(-1), ChunkSection::empty(0)];
            for (s, section) in sections.iter_mut().enumerate() {
                for x in 0..16 {
                    for z in 0..16 {
                        for y in 0..16 {
                            let n = (x * 37 + y * 13 + z * 11 + s * 47 + x * z) % 17;
                            if n < 8 {
                                section.set_block(x, y, z, if n < 6 { 1 } else { 2 });
                            }
                        }
                    }
                }
            }
            store.insert_chunk(DecodedChunk {
                cx,
                cz: 0,
                min_y: -16,
                sections,
            });
        }
        let hood = store.neighborhood(0, 0).unwrap();
        let data = pack_sections(&hood, &registry);
        assert_eq!(data.len(), 2 * PADDED_WORDS);
        let gpu = FaceMesher::new(&ctx.device);
        let rows = gpu.run(&ctx.device, &ctx.queue, &data).unwrap();
        let cpu = mesh_chunk_full(&hood, &registry);
        let hybrid = mesh_with_faces(&hood, &registry, Some(&rows));
        assert!(cpu.total_vertices() > 0);
        for (a, b) in [
            (&cpu.opaque, &hybrid.opaque),
            (&cpu.translucent, &hybrid.translucent),
        ] {
            assert_eq!(a.vertices.len(), b.vertices.len());
            assert!(
                bytemuck::cast_slice::<_, u8>(&a.vertices)
                    == bytemuck::cast_slice::<_, u8>(&b.vertices)
            );
            assert!(a.indices == b.indices);
        }
    }
}
