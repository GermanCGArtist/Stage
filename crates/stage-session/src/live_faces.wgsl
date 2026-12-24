// Each invocation meshes a row of 16 possible unit quads. The CPU
// merges compatible neighbors and adds atlas, baked light and model data.
@group(0) @binding(0) var<storage, read> blocks: array<u32>;
@group(0) @binding(1) var<storage, read_write> rows: array<u32>;

fn occ(p: i32) -> u32 {
    return (blocks[p] >> 1u) & 1u;
}

fn ao(a: u32, b: u32, c: u32) -> u32 {
    return select(3u - a - b - c, 0u, (a & b) != 0u);
}

fn corners(p: i32, u: i32, v: i32) -> u32 {
    let l = occ(p-u);
    let r = occ(p+u);
    let t = occ(p-v);
    let b = occ(p+v);
    return ao(l,t,occ(p-u-v)) | (ao(l,b,occ(p-u+v)) << 2u)
         | (ao(r,b,occ(p+u+v)) << 4u) | (ao(r,t,occ(p+u-v)) << 6u);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = i32(id.x);
    let dir = (row / 256) % 6;
    let d = (row / 16) % 16;
    let v = row % 16;
    // Padded strides x=1, y=324, z=18. Match slice_to_local and face_uv_axes.
    var p = (row / 1536) * 5832 + 343;
    var n: i32;
    var du: i32;
    var dv: i32;
    switch dir {
        case 0: { p += 324*d + 18*v; n=324; du=1; dv=18; }
        case 1: { p += 324*d + 18*(15-v); n=-324; du=1; dv=-18; }
        case 2: { p += d + 324*(15-v) + 270; n=1; du=-18; dv=-324; }
        case 3: { p += d + 324*(15-v); n=-1; du=18; dv=-324; }
        case 4: { p += 18*d + 324*(15-v); n=18; du=1; dv=-324; }
        default: { p += 18*d + 324*(15-v) + 15; n=-18; du=-1; dv=-324; }
    }
    var mask = 0u;
    var shade = vec4<u32>(0u);
    for (var u = 0u; u < 16u; u++) {
        let i = p + i32(u)*du;
        let a = blocks[i];
        if ((a & 1u) == 0u) { continue; }
        let b = blocks[i+n];
        if ((b & 2u) != 0u || ((a & 4u) != 0u && (b & 8u) != 0u)
            || ((a & 16u) != 0u && a == b)) { continue; }
        mask |= 1u << u;
        var light = 255u;
        if ((a & 36u) == 0u) { light = corners(i+n,du,dv); }
        shade[u/4u] |= light << ((u%4u)*8u);
    }
    rows[row*5] = mask;
    for (var j=0; j<4; j++) { rows[row*5+1+j] = shade[j]; }
}
