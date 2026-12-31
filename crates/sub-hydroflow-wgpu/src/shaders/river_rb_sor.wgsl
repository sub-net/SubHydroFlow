// Portable baseline WGSL: Red-Black SOR relaxation pass for depth-weighted Laplace river psi.

struct SorParams {
    dims: vec4<u32>,    // x=width, y=height, z=color (0 or 1), w=reserved
    consts: vec4<f32>,  // x=omega, y=reserved, z=reserved, w=reserved
}

@group(0) @binding(0) var<uniform> params: SorParams;
@group(0) @binding(1) var<storage, read> mask: array<u32>;        // 0=wet, 1=island, 2=left bank, 3=right bank
@group(0) @binding(2) var<storage, read> weights: array<vec4<f32>>; // (up, down, left, right)
@group(0) @binding(3) var<storage, read_write> psi: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.x;
    let h = params.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    if (((gid.x + gid.y) & 1u) != params.dims.z) {
        return;
    }
    let idx = gid.y * w + gid.x;
    if (mask[idx] >= 2u) {
        return;
    }
    let ws = weights[idx];
    var avg = 0.0;
    if (gid.y > 0u) {
        avg += ws.x * psi[idx - w];
    }
    if (gid.y + 1u < h) {
        avg += ws.y * psi[idx + w];
    }
    if (gid.x > 0u) {
        avg += ws.z * psi[idx - 1u];
    }
    if (gid.x + 1u < w) {
        avg += ws.w * psi[idx + 1u];
    }
    let cur = psi[idx];
    psi[idx] = clamp(cur + params.consts.x * (avg - cur), 0.0, 1.0);
}
