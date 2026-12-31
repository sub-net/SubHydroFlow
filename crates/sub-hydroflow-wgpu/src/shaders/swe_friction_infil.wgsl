// Portable baseline WGSL: rainfall, infiltration, and semi-implicit Manning friction.

struct SweParams {
    dims: vec4<u32>,
    consts: vec4<f32>,
    extra: vec4<f32>,   // x=h_dry, y=manning_n, z=rain_ms, w=infil_ms
}

@group(0) @binding(0) var<uniform> params: SweParams;
@group(0) @binding(1) var<storage, read_write> state: array<vec4<f32>>;

@group(0) @binding(2) var<storage, read> bed: array<u32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.x;
    let h = params.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    if (bed[idx]==params.dims.w || (bed[idx]&0x7f800000u)==0x7f800000u) {return;}
    let dt = params.consts.z;
    let g = params.consts.w;
    let h_dry = params.extra.x;
    let n = params.extra.y;
    let rain_d = params.extra.z * dt;
    let infil_cap = params.extra.w * dt;

    var st = state[idx];
    let avail = max(st.x, 0.0) + rain_d;
    let infil_d = min(infil_cap, avail);
    let h_next = max(avail - infil_d, 0.0);
    var qx = st.y;
    var qy = st.z;
    if (h_next <= h_dry) {
        qx = 0.0;
        qy = 0.0;
    } else if (n > 0.0) {
        let qmag = sqrt(qx * qx + qy * qy);
        if (qmag > 0.0) {
            let denom = 1.0 + g * n * n * qmag * dt / pow(h_next, 2.3333333);
            qx /= denom;
            qy /= denom;
        }
    }
    state[idx] = vec4<f32>(h_next, qx, qy, st.w + infil_d);
}
