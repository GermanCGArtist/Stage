//! Compact terrain faces for the path tracing backends.
//!
//! The mesher's quads take 152 bytes: four 32-byte vertices and six indices.
//! A ray hit needs far less, so backends keep one [`PtFace`] per quad and use
//! the full positions only while they build the acceleration structure.

use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use half::f16;
use half::slice::HalfFloatSliceExt;

use crate::types::{MeshBufferData, TerrainVertex};

/// One parallelogram, mirrored by `PtFace` in `native/pt/pt_types.h`.
///
/// Corners are `origin`, `+edge_a`, `+edge_a+edge_b` and `+edge_b`. Triangles
/// `2i` and `2i + 1` of the acceleration structure belong to face `i`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct PtFace {
    pub origin: [f32; 3],
    /// Half floats. Exact for block-model steps of 1/16 on edges up to 64 blocks.
    pub edge_a: [u16; 3],
    pub edge_b: [u16; 3],
    pub uv: [u16; 2],
    pub uv_a: [u16; 2],
    pub uv_b: [u16; 2],
    pub tint_emissive: u32,
    /// Bits `0..16` tile, `16..20` normal, `20..24` block light, `24..28`
    /// material flags, `28..32` recorded light source.
    pub material: u32,
    /// Emissive block's `SceneLight` discriminant (bits `4..8` of `TerrainVertex::normal_ao_light`).
    pub emitter: u32,
}

const _: () = assert!(std::mem::size_of::<PtFace>() == 48);

/// Faces to keep plus the triangles to build the acceleration structure from.
#[derive(Debug, Default)]
pub struct PtFaceMesh {
    pub faces: Vec<PtFace>,
    /// Four corners per face, exactly as the shader decodes them.
    pub positions: Vec<[f32; 3]>,
    /// Six indices per face.
    pub indices: Vec<u32>,
}

/// Borrowed [`PtFaceMesh`] passed to native code.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PtFaceMeshView {
    faces: *const PtFace,
    positions: *const [f32; 3],
    indices: *const u32,
    face_count: u32,
    pad: u32,
}

impl PtFaceMesh {
    /// Replaces the contents with `mesh`. Reusing one value for many chunks
    /// saves allocating these buffers again for each of them.
    pub fn fill(&mut self, mesh: &MeshBufferData) -> Result<()> {
        let quads = mesh.indices.len() / 6;
        self.faces.clear();
        self.positions.clear();
        self.indices.clear();
        self.faces.reserve(quads);
        self.positions.reserve(quads * 4);
        self.indices.reserve(quads * 6);
        let mut rest = mesh.indices.as_slice();
        while rest.len() >= 3 {
            // Both diagonals reduce to [a, b, c, a, c, d], starting at another corner.
            if let [a, b, c, a2, c2, d, ..] = *rest
                && a == a2
                && c == c2
            {
                let quad = [a, b, c, d].map(|i| &mesh.vertices[i as usize]);
                let edges = Edges::new(quad[0], quad[1], quad[0], quad[3]);
                if edges.match_quad(quad) {
                    self.push(quad[0], &edges, false)?;
                    rest = &rest[6..];
                    continue;
                }
            }
            // Not a parallelogram: spend one face per triangle.
            let [a, b, c] = [rest[0], rest[1], rest[2]].map(|i| &mesh.vertices[i as usize]);
            self.push(a, &Edges::new(a, b, b, c), true)?;
            rest = &rest[3..];
        }
        Ok(())
    }

    fn push(&mut self, first: &TerrainVertex, edges: &Edges, triangle: bool) -> Result<()> {
        let tile = first.uv_tile[2] as u32;
        ensure!(tile <= 0xffff, "atlas tile {tile} exceeds 16 bits");
        let nal = first.normal_ao_light;
        let base = self.positions.len() as u32;
        self.positions
            .extend_from_slice(&edges.corners::<3>(first.pos, POS_A, POS_B));
        // A lone triangle keeps the two-per-face numbering with an empty partner.
        let second = if triangle { [0, 0, 0] } else { [0, 2, 3] };
        let [d, e, f] = second.map(|i| base + i);
        self.indices
            .extend_from_slice(&[base, base + 1, base + 2, d, e, f]);
        let part = |at: usize| edges.bits[at].to_bits();
        self.faces.push(PtFace {
            origin: first.pos,
            edge_a: std::array::from_fn(|i| part(POS_A + i)),
            edge_b: std::array::from_fn(|i| part(POS_B + i)),
            uv: std::array::from_fn(|i| part(UV + i)),
            uv_a: std::array::from_fn(|i| part(UV_A + i)),
            uv_b: std::array::from_fn(|i| part(UV_B + i)),
            tint_emissive: first.tint_emissive,
            material: tile | (nal & 0xf) << 16 | ((nal >> 16) & 0xf) << 20 | (nal & 0xff00_0000),
            emitter: (nal >> 4) & 0xf,
        });
        Ok(())
    }

    pub fn view(&self) -> PtFaceMeshView {
        PtFaceMeshView {
            faces: self.faces.as_ptr(),
            positions: self.positions.as_ptr(),
            indices: self.indices.as_ptr(),
            face_count: self.faces.len() as u32,
            pad: 0,
        }
    }
}

// Where each part of a face starts in `Edges`.
const POS_A: usize = 0;
const POS_B: usize = 3;
const UV: usize = 6;
const UV_A: usize = 8;
const UV_B: usize = 10;

/// All half floats of a face, converted in one go, and what they decode to.
struct Edges {
    bits: [f16; 12],
    decoded: [f32; 12],
}

impl Edges {
    /// Edge A runs from `a` to `b` and edge B from `b_start` to `b_end`.
    fn new(
        a: &TerrainVertex,
        b: &TerrainVertex,
        b_start: &TerrainVertex,
        b_end: &TerrainVertex,
    ) -> Self {
        let pos = |from: &TerrainVertex, to: &TerrainVertex, i: usize| to.pos[i] - from.pos[i];
        let uv =
            |from: &TerrainVertex, to: &TerrainVertex, i: usize| to.uv_tile[i] - from.uv_tile[i];
        let exact = [
            pos(a, b, 0),
            pos(a, b, 1),
            pos(a, b, 2),
            pos(b_start, b_end, 0),
            pos(b_start, b_end, 1),
            pos(b_start, b_end, 2),
            a.uv_tile[0],
            a.uv_tile[1],
            uv(a, b, 0),
            uv(a, b, 1),
            uv(b_start, b_end, 0),
            uv(b_start, b_end, 1),
        ];
        let mut bits = [f16::ZERO; 12];
        let mut decoded = [0.0; 12];
        bits.convert_from_f32_slice(&exact);
        bits.convert_to_f32_slice(&mut decoded);
        Self { bits, decoded }
    }

    /// The four corners as the shader decodes them.
    fn corners<const N: usize>(&self, origin: [f32; N], a: usize, b: usize) -> [[f32; N]; 4] {
        let at = |use_a: f32, use_b: f32| {
            std::array::from_fn(|i| {
                origin[i] + (self.decoded[a + i] * use_a + self.decoded[b + i] * use_b)
            })
        };
        [at(0.0, 0.0), at(1.0, 0.0), at(1.0, 1.0), at(0.0, 1.0)]
    }

    /// Whether the quad is a parallelogram, up to the rounding of the stored
    /// edges and the precision that is left far away from the world origin.
    fn match_quad(&self, quad: [&TerrainVertex; 4]) -> bool {
        const MIN_TOLERANCE: f32 = 1.0 / 1024.0;
        let near = |x: f32, want: f32, a: usize, b: usize| {
            let edges = self.decoded[a].abs() + self.decoded[b].abs();
            let tolerance = (edges / 2048.0).max(want.abs() * f32::EPSILON * 4.0);
            (x - want).abs() <= tolerance.max(MIN_TOLERANCE)
        };
        let pos = self.corners::<3>(quad[0].pos, POS_A, POS_B);
        let uv = self.corners::<2>([self.decoded[UV], self.decoded[UV + 1]], UV_A, UV_B);
        quad.iter().enumerate().all(|(c, v)| {
            (0..3).all(|i| near(pos[c][i], v.pos[i], POS_A + i, POS_B + i))
                && (0..2).all(|i| near(uv[c][i], v.uv_tile[i], UV_A + i, UV_B + i))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mesh(corners: [[f32; 3]; 4], indices: &[u32]) -> MeshBufferData {
        let uv = [[0.0, 0.0], [0.0, 3.0], [16.0, 3.0], [16.0, 0.0]];
        MeshBufferData {
            vertices: (0..4)
                .map(|i| TerrainVertex {
                    pos: corners[i],
                    normal_ao_light: 0xA9C7_F004,
                    uv_tile: [uv[i][0], uv[i][1], 1234.0],
                    tint_emissive: 0x8012_3456,
                })
                .collect(),
            indices: indices.to_vec(),
        }
    }

    const WALL: [[f32; 3]; 4] = [
        [-31.0, 67.88, 5.0],
        [-31.0, 64.0, 5.0],
        [-15.0, 64.0, 5.0],
        [-15.0, 67.88, 5.0],
    ];

    fn compact(mesh: &MeshBufferData) -> PtFaceMesh {
        let mut out = PtFaceMesh::default();
        out.fill(mesh).unwrap();
        out
    }

    /// Corner positions in triangle order, as a ray hit sees them.
    fn triangles(m: &PtFaceMesh) -> Vec<[f32; 3]> {
        m.indices.iter().map(|&i| m.positions[i as usize]).collect()
    }

    #[test]
    fn both_diagonals_keep_triangle_order() {
        for indices in [[0, 1, 2, 0, 2, 3], [1, 2, 3, 1, 3, 0]] {
            let mesh = mesh(WALL, &indices);
            let faces = compact(&mesh);
            assert_eq!(faces.faces.len(), 1);
            for (got, i) in triangles(&faces).into_iter().zip(indices) {
                for (g, w) in got.into_iter().zip(WALL[i as usize]) {
                    assert!((g - w).abs() < 1e-3, "{g} != {w}");
                }
            }
            let f = faces.faces[0];
            assert_eq!(f.material, 0xA974_0000 | 1234);
            assert_eq!(f.emitter, 0);
            assert_eq!(f.tint_emissive, 0x8012_3456);
            let half = |v: [u16; 2]| v.map(|b| f16::from_bits(b).to_f32());
            let uv = |i: usize| {
                let v = mesh.vertices[indices[i] as usize].uv_tile;
                [v[0], v[1]]
            };
            let sub = |a: [f32; 2], b: [f32; 2]| [a[0] - b[0], a[1] - b[1]];
            assert_eq!(half(f.uv), uv(0));
            assert_eq!(half(f.uv_a), sub(uv(1), uv(0)));
            assert_eq!(half(f.uv_b), sub(uv(5), uv(0)));
        }
    }

    #[test]
    fn preserves_emitter_light_source() {
        let mut m = mesh(WALL, &[0, 1, 2, 0, 2, 3]);
        for v in &mut m.vertices {
            v.normal_ao_light = 0x59C7_F054;
        }
        let faces = compact(&m);
        assert_eq!(faces.faces[0].emitter, 5);
        assert_eq!(faces.faces[0].material >> 28, 5);
    }

    #[test]
    fn whole_blocks_stay_exact_at_the_world_border() {
        let far = WALL.map(|[x, y, z]| [x + 29_999_984.0, y.floor(), z - 29_999_984.0]);
        let faces = compact(&mesh(far, &[0, 1, 2, 0, 2, 3]));
        assert_eq!(faces.positions, far);
    }

    #[test]
    fn tall_water_sides_stay_one_face() {
        let tall = WALL.map(|[x, y, z]| [x, if y > 64.0 { 79.88 } else { y }, z]);
        for indices in [[0, 1, 2, 0, 2, 3], [1, 2, 3, 1, 3, 0]] {
            let faces = compact(&mesh(tall, &indices));
            assert_eq!(faces.faces.len(), 1);
        }
    }

    #[test]
    fn uneven_quads_become_single_triangles() {
        let mut bent = WALL;
        bent[2][1] += 1.5;
        let faces = compact(&mesh(bent, &[0, 1, 2, 0, 2, 3]));
        assert_eq!(faces.faces.len(), 2);
        let t = triangles(&faces);
        for (got, i) in [(t[1], 1), (t[2], 2), (t[7], 2), (t[8], 3)] {
            for (g, w) in got.into_iter().zip(bent[i]) {
                assert!((g - w).abs() < 1e-2);
            }
        }
        assert!(t[3] == t[4] && t[4] == t[5], "the partner must be empty");
    }
}
