use hashbrown::HashMap;
use stage_assets::{BlockRegistryVisuals, FaceDir};
use stage_types::SceneLight;

use crate::store::ChunkNeighborhood;

/// Attributes recorded block light to a dominant nearby emitter. Replays record
/// the combined light level, so provenance is inferred from its rising gradient.
/// Uses a flat section-local cache array for fast O(1) lookups in the primary
/// chunk column (`x, z in 0..16`, `y in 0..384`), falling back to a HashMap
/// only for out-of-bounds neighbor coordinates.
pub(crate) struct LightSources<'a> {
    hood: &'a ChunkNeighborhood,
    registry: &'a BlockRegistryVisuals,
    /// Encoded entry: 0 = unvisited, 1 = None, 2 + variant_index = Some(light).
    /// Covers local `[x: 0..16, y: -64..320, z: 0..16]` directly without hashing.
    local_cache: Box<[u8]>,
    min_y: i32,
    height: i32,
    overflow_cache: HashMap<[i32; 3], Option<SceneLight>>,
}

const LOCAL_MIN_Y: i32 = -64;
const LOCAL_HEIGHT: i32 = 384; // -64..320

impl<'a> LightSources<'a> {
    pub(crate) fn new(hood: &'a ChunkNeighborhood, registry: &'a BlockRegistryVisuals) -> Self {
        Self {
            hood,
            registry,
            local_cache: vec![0u8; (16 * 16 * LOCAL_HEIGHT) as usize].into_boxed_slice(),
            min_y: LOCAL_MIN_Y,
            height: LOCAL_HEIGHT,
            overflow_cache: HashMap::new(),
        }
    }

    #[inline]
    fn local_index(&self, x: i32, y: i32, z: i32) -> Option<usize> {
        if (0..16).contains(&x) && (0..16).contains(&z) {
            let ly = y - self.min_y;
            if (0..self.height).contains(&ly) {
                return Some(((ly as usize) << 8) | ((z as usize) << 4) | (x as usize));
            }
        }
        None
    }

    #[inline]
    fn encode_light(light: Option<SceneLight>) -> u8 {
        match light {
            None => 1,
            Some(SceneLight::Other) => 2,
            Some(SceneLight::Torch) => 3,
            Some(SceneLight::SoulTorch) => 4,
            Some(SceneLight::Lantern) => 5,
            Some(SceneLight::SoulLantern) => 6,
            Some(SceneLight::SeaLantern) => 7,
            Some(SceneLight::Glowstone) => 8,
            Some(SceneLight::RedstoneLamp) => 9,
            Some(SceneLight::Froglight) => 10,
            Some(SceneLight::Shroomlight) => 11,
            Some(SceneLight::EndRod) => 12,
            Some(SceneLight::Fire) => 13,
        }
    }

    #[inline]
    fn decode_light(code: u8) -> Option<SceneLight> {
        match code {
            2 => Some(SceneLight::Other),
            3 => Some(SceneLight::Torch),
            4 => Some(SceneLight::SoulTorch),
            5 => Some(SceneLight::Lantern),
            6 => Some(SceneLight::SoulLantern),
            7 => Some(SceneLight::SeaLantern),
            8 => Some(SceneLight::Glowstone),
            9 => Some(SceneLight::RedstoneLamp),
            10 => Some(SceneLight::Froglight),
            11 => Some(SceneLight::Shroomlight),
            12 => Some(SceneLight::EndRod),
            13 => Some(SceneLight::Fire),
            _ => None,
        }
    }

    #[inline]
    fn cache_get(&self, pos @ [x, y, z]: [i32; 3]) -> Option<Option<SceneLight>> {
        if let Some(idx) = self.local_index(x, y, z) {
            let code = self.local_cache[idx];
            if code != 0 {
                return Some(Self::decode_light(code));
            }
            return None;
        }
        self.overflow_cache.get(&pos).copied()
    }

    #[inline]
    fn cache_insert(&mut self, pos @ [x, y, z]: [i32; 3], val: Option<SceneLight>) {
        if let Some(idx) = self.local_index(x, y, z) {
            self.local_cache[idx] = Self::encode_light(val);
        } else {
            self.overflow_cache.insert(pos, val);
        }
    }

    pub(crate) fn at(&mut self, pos: [i32; 3], level: u8) -> SceneLight {
        if level == 0 {
            return SceneLight::Other;
        }
        self.trace(pos, level).unwrap_or(SceneLight::Other)
    }

    fn trace(&mut self, pos @ [x, y, z]: [i32; 3], level: u8) -> Option<SceneLight> {
        if let Some(result) = self.cache_get(pos) {
            return result;
        }
        let state = self.hood.get_block(x, y, z);
        if self.registry.get(state).emissive > 0 {
            return Some(self.registry.light_source(state));
        }
        let mut result = None;
        let mut best = level;
        for dir in FaceDir::ALL {
            let [dx, dy, dz] = dir.offset();
            let next @ [nx, ny, nz] = [x + dx, y + dy, z + dz];
            if !(-16..32).contains(&nx) || !(-16..32).contains(&nz) {
                continue;
            }
            let next_state = self.hood.get_block(nx, ny, nz);
            let emission = self.registry.get(next_state).emissive >> 4;
            let (recorded, _) = self.hood.get_light(nx, ny, nz);
            let intensity = emission.max(recorded);
            if intensity <= best {
                continue;
            }
            let source = if emission > 0 {
                Some(self.registry.light_source(next_state))
            } else {
                self.trace(next, recorded)
            };
            if source.is_some() {
                result = source;
                best = intensity;
            }
        }
        self.cache_insert(pos, result);
        result
    }
}
