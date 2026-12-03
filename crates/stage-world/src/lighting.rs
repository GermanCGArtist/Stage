use hashbrown::HashMap;
use stage_assets::{BlockRegistryVisuals, FaceDir};
use stage_types::SceneLight;

use crate::store::ChunkNeighborhood;

/// Attributes recorded block light to a dominant nearby emitter. Replays record
/// the combined light level, so provenance is inferred from its rising gradient.
pub(crate) struct LightSources<'a> {
    hood: &'a ChunkNeighborhood,
    registry: &'a BlockRegistryVisuals,
    cache: HashMap<[i32; 3], Option<SceneLight>>,
}

impl<'a> LightSources<'a> {
    pub(crate) fn new(hood: &'a ChunkNeighborhood, registry: &'a BlockRegistryVisuals) -> Self {
        Self {
            hood,
            registry,
            cache: HashMap::new(),
        }
    }

    pub(crate) fn at(&mut self, pos: [i32; 3], level: u8) -> SceneLight {
        if level == 0 {
            return SceneLight::Other;
        }
        self.trace(pos, level).unwrap_or(SceneLight::Other)
    }

    fn trace(&mut self, pos @ [x, y, z]: [i32; 3], level: u8) -> Option<SceneLight> {
        if let Some(result) = self.cache.get(&pos) {
            return *result;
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
        self.cache.insert(pos, result);
        result
    }
}
