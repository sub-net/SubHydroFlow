// Portable baseline WGSL: hydrostatic reconstruction + HLL interface flux update.

struct SweParams {
    dims: vec4<u32>,
    consts: vec4<f32>,
    extra: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: SweParams;
@group(0) @binding(1) var<storage, read> bed_z: array<f32>;
@group(0) @binding(2) var<storage, read> state_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> pred_x: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> state_out: array<vec4<f32>>;

fn hll_flux(hl: f32, ul: f32, zl: f32, hr: f32, ur: f32, zr: f32, g: f32, h_dry: f32) -> vec4<f32> {
    let zs = max(zl, zr);
    let hls = max(hl + zl - zs, 0.0);
    let hrs = max(hr + zr - zs, 0.0);
    let pl = 0.5 * g * (hls * hls - hl * hl);
    let pr = 0.5 * g * (hrs * hrs - hr * hr);
    if (hls <= h_dry && hrs <= h_dry) {
        return vec4<f32>(0.0, 0.0, pl, pr);
    }
    let cl = sqrt(g * hls);
    let cr = sqrt(g * hrs);
    let sl = min(ul - cl, ur - cr);
    let sr = max(ul + cl, ur + cr);
    let fl0 = hls * ul;
    let fl1 = hls * ul * ul + 0.5 * g * hls * hls;
    let fr0 = hrs * ur;
    let fr1 = hrs * ur * ur + 0.5 * g * hrs * hrs;
    if (sl >= 0.0) {
        return vec4<f32>(fl0, fl1, pl, pr);
    }
    if (sr <= 0.0) {
        return vec4<f32>(fr0, fr1, pl, pr);
    }
    let inv = 1.0 / (sr - sl);
    let fh = (sr * fl0 - sl * fr0 + sl * sr * (hrs - hls)) * inv;
    let fq = (sr * fl1 - sl * fr1 + sl * sr * (hrs * ur - hls * ul)) * inv;
    return vec4<f32>(fh, fq, pl, pr);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.x;
    let h = params.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let dx = params.consts.x;
    let dy = params.consts.y;
    let dt = params.consts.z;
    let g = params.consts.w;
    let h_dry = params.extra.x;
    let closed = params.dims.z == 1u;

    let st = state_in[idx];
    let zc = bed_z[idx];
    let px = pred_x[idx];
    var dh = 0.0;
    var dqx = 0.0;
    var dqy = 0.0;

    if (gid.x + 1u < w) {
        let p_r = pred_x[idx + 1u];
        let f = hll_flux(px.y, px.w, zc, p_r.x, p_r.z, bed_z[idx + 1u], g, h_dry);
        dh -= (dt / dx) * f.x;
        dqx -= (dt / dx) * (f.y - f.z);
    } else if (closed) {
        let f = hll_flux(px.y, px.w, zc, px.y, -px.w, zc, g, h_dry);
        dh -= (dt / dx) * f.x;
        dqx -= (dt / dx) * (f.y - f.z);
    }
    if (gid.x > 0u) {
        let p_l = pred_x[idx - 1u];
        let f = hll_flux(p_l.y, p_l.w, bed_z[idx - 1u], px.x, px.z, zc, g, h_dry);
        dh += (dt / dx) * f.x;
        dqx += (dt / dx) * (f.y - f.w);
    } else if (closed) {
        let f = hll_flux(px.x, -px.z, zc, px.x, px.z, zc, g, h_dry);
        dh += (dt / dx) * f.x;
        dqx += (dt / dx) * (f.y - f.w);
    }

    // Symmetric Y-face HLL update using state_in velocities directly for low binding count.
    var vc = 0.0;
    if (st.x > h_dry) {
        vc = clamp(st.z / st.x, -25.0, 25.0);
    }
    if (gid.y + 1u < h) {
        let ss = state_in[idx + w];
        var vs = 0.0;
        if (ss.x > h_dry) { vs = clamp(ss.z / ss.x, -25.0, 25.0); }
        let f = hll_flux(st.x, vc, zc, ss.x, vs, bed_z[idx + w], g, h_dry);
        dh -= (dt / dy) * f.x;
        dqy -= (dt / dy) * (f.y - f.z);
    }
    if (gid.y > 0u) {
        let sn = state_in[idx - w];
        var vn = 0.0;
        if (sn.x > h_dry) { vn = clamp(sn.z / sn.x, -25.0, 25.0); }
        let f = hll_flux(sn.x, vn, bed_z[idx - w], st.x, vc, zc, g, h_dry);
        dh += (dt / dy) * f.x;
        dqy += (dt / dy) * (f.y - f.w);
    }

    let h_next = max(st.x + dh, 0.0);
    var qx_next = st.y + dqx;
    var qy_next = st.z + dqy;
    if (h_next <= h_dry) {
        qx_next = 0.0;
        qy_next = 0.0;
    }
    state_out[idx] = vec4<f32>(h_next, qx_next, qy_next, st.w);
}
