//! Small textured models, such as an item or the wood of an item frame.

/// Lies in a cube from 0 to 1, like Minecraft's own models.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TexturedShape {
    pub faces: Vec<ShapeFace>,
    /// A picture with thin edges instead of a block.
    pub flat: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ShapeFace {
    /// Counter-clockwise when seen from outside.
    pub corners: [[f32; 3]; 4],
    pub uvs: [[f32; 2]; 4],
    /// Key of a 64x64 picture that was uploaded together with the player skins.
    pub texture: std::sync::Arc<str>,
}
