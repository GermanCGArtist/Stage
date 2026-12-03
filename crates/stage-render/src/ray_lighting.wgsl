@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var depth: texture_depth_2d;
@group(0) @binding(2) var scene: acceleration_structure;
@group(0) @binding(3) var visibility: texture_storage_2d<rgba16float, write>;

fn world_position(pixel: vec2<i32>, size: vec2<i32>, z: f32) -> vec3<f32> {
    let uv = (vec2<f32>(pixel) + 0.5) / vec2<f32>(size);
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let world = frame.inv_view_proj * vec4<f32>(ndc, z, 1.0);
    return world.xyz / world.w;
}

fn surface_tangent(pixel: vec2<i32>, step: vec2<i32>, size: vec2<i32>, pos: vec3<f32>) -> vec3<f32> {
    let p0 = clamp(pixel - step, vec2<i32>(0), size - 1);
    let p1 = clamp(pixel + step, vec2<i32>(0), size - 1);
    let t0 = pos - world_position(p0, size, textureLoad(depth, p0, 0));
    let t1 = world_position(p1, size, textureLoad(depth, p1, 0)) - pos;
    let use_left = any(p0 != pixel) && (all(p1 == pixel) || dot(t0, t0) < dot(t1, t1));
    return select(t1, t0, use_left);
}

@compute @workgroup_size(8, 8)
fn trace_lighting(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(visibility)) { return; }
    let size = vec2<i32>(textureDimensions(depth));
    let pixel = min(vec2<i32>(id.xy) * 2 + 1, size - 1);
    let z = textureLoad(depth, pixel, 0);
    if z <= 0.0 {
        textureStore(visibility, vec2<i32>(id.xy), vec4<f32>(1.0, 1.0, 0.0, 0.0));
        return;
    }
    let pos = world_position(pixel, size, z);
    let delta = abs(pos.xz - frame.camera_pos_time.xz);
    let weight = 1.0 - smoothstep(88.0, 136.0, max(delta.x, delta.y));
    let tx = surface_tangent(pixel, vec2<i32>(1, 0), size, pos);
    let ty = surface_tangent(pixel, vec2<i32>(0, 1), size, pos);
    let surface = cross(ty, tx);
    if weight <= 0.0 || dot(surface, surface) < 1e-12 {
        textureStore(visibility, vec2<i32>(id.xy), vec4<f32>(1.0, 1.0, z, 1.0));
        return;
    }

    let normal = normalize(surface);
    let origin = pos + normal * 0.04;
    let sun = normalize(frame.sun_dir_tod.xyz);
    let direct = frame.lens_style.z <= 0.5 && sun.y > -0.08 && dot(normal, sun) > 0.04;
    let tangent = normalize(cross(normal, select(vec3<f32>(0, 1, 0), vec3<f32>(1, 0, 0), abs(normal.y) > 0.8)));
    let dir = normalize(normal + tangent * 0.9 + cross(normal, tangent) * 0.7);
    let reach = select(2.6, 128.0, direct);
    var query: ray_query;
    // Opaque triangles need no candidate confirmation. Stop at the first
    // hit because this pass only needs the visibility of the chosen ray.
    rayQueryInitialize(&query, scene, RayDesc(0x05u, 0xffu, 0.025, reach, origin, select(dir, sun, direct)));
    rayQueryProceed(&query);
    let blocked = rayQueryGetCommittedIntersection(&query).kind != 0u;
    let shadow = select(1.0, 1.0 - weight, blocked && direct);
    let contact = select(1.0, 1.0 - 0.32 * weight, blocked && !direct);
    textureStore(visibility, vec2<i32>(id.xy), vec4<f32>(shadow, contact, z, 1.0));
}
