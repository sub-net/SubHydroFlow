// Portable baseline WGSL: MUSCL minmod reconstruction + well-balanced Hancock predictor.
// Validated under naga::valid::Capabilities::empty() (f32 only, <= 5 storage buffers).

struct SweParams {
    dims: vec4<u32>,    // x=width, y=height, z=boundary_mode, w=nodata_bits
    consts: vec4<f32>,  // x=dx, y=dy, z=dt, w=gravity
    extra: vec4<f32>,   // x=h_dry, y=manning_n, z=rain_ms, w=infil_ms
}

@group(0) @binding(0) var<uniform> params: SweParams;
@group(0) @binding(1) var<storage, read> bed_z: array<f32>;
@group(0) @binding(2) var<storage, read> state_in: array<vec4<f32>>;  // (h, qx, qy, cum_infil)
// Faces in W,E,N,S order, each (depth, normal velocity, tangent velocity, bed).
@group(0) @binding(3) var<storage, read_write> faces: array<vec4<f32>>;

fn valid(i:u32)->bool {
    let b=bitcast<u32>(bed_z[i]);
    return b!=params.dims.w && (b&0x7f800000u)!=0x7f800000u;
}

fn minmod(a: f32, b: f32) -> f32 {
    if (a * b <= 0.0) {
        return 0.0;
    }
    if (abs(a) < abs(b)) {
        return a;
    }
    return b;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.x;
    let h = params.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    if (!valid(idx)) {return;}
    let dx = params.consts.x;
    let dy = params.consts.y;
    let half_dt = 0.5 * params.consts.z;
    let g = params.consts.w;
    let h_dry = params.extra.x;

    let st = state_in[idx];
    let hi = max(st.x, 0.0);
    let zi = bed_z[idx];
    let etai = hi + zi;
    var ui = 0.0;
    var vi = 0.0;
    if (hi > h_dry) {
        ui = clamp(st.y / hi, -25.0, 25.0);
        vi = clamp(st.z / hi, -25.0, 25.0);
    }

    var d_eta_x = 0.0;
    var d_zx = 0.0;
    var d_vx = 0.0;
    var d_ux = 0.0;
    if (hi > h_dry && gid.x > 0u && gid.x + 1u < w) {
        let sl = state_in[idx - 1u];
        let sr = state_in[idx + 1u];
        if (valid(idx-1u) && valid(idx+1u) && sl.x > h_dry && sr.x > h_dry) {
            let zl = bed_z[idx - 1u];
            let zr = bed_z[idx + 1u];
            let ul = clamp(sl.y / sl.x, -25.0, 25.0);
            let ur = clamp(sr.y / sr.x, -25.0, 25.0);
            d_eta_x = minmod(etai - (sl.x + zl), (sr.x + zr) - etai);
            d_zx = minmod(zi - zl, zr - zi);
            d_vx = minmod(vi-clamp(sl.z/sl.x,-25.0,25.0),clamp(sr.z/sr.x,-25.0,25.0)-vi);
            d_ux = minmod(ui - ul, ur - ui);
        }
    }

    var d_eta_y = 0.0;
    var d_zy = 0.0;
    var d_uy = 0.0;
    var d_vy = 0.0;
    if (hi > h_dry && gid.y > 0u && gid.y + 1u < h) {
        let sn = state_in[idx - w];
        let ss = state_in[idx + w];
        if (valid(idx-w) && valid(idx+w) && sn.x > h_dry && ss.x > h_dry) {
            let zn = bed_z[idx - w];
            let zs = bed_z[idx + w];
            let vn = clamp(sn.z / sn.x, -25.0, 25.0);
            let vs = clamp(ss.z / ss.x, -25.0, 25.0);
            d_eta_y = minmod(etai - (sn.x + zn), (ss.x + zs) - etai);
            d_zy = minmod(zi - zn, zs - zi);
            d_uy = minmod(ui-clamp(sn.y/sn.x,-25.0,25.0),clamp(ss.y/ss.x,-25.0,25.0)-ui);
            d_vy = minmod(vi - vn, vs - vi);
        }
    }

    if (d_eta_x == 0.0 && ui == 0.0 && vi == 0.0) {
        d_zx = clamp(d_zx, -hi * 1.99, hi * 1.99);
    } else if (hi - 0.5 * abs(d_eta_x - d_zx) < 0.0) {
        d_zx = d_eta_x;
    }
    if (d_eta_y == 0.0 && ui == 0.0 && vi == 0.0) {
        d_zy = clamp(d_zy, -hi * 1.99, hi * 1.99);
    } else if (hi - 0.5 * abs(d_eta_y - d_zy) < 0.0) {
        d_zy = d_eta_y;
    }

    let hw0 = max(etai - 0.5 * d_eta_x - (zi - 0.5 * d_zx), 0.0);
    let he0 = max(etai + 0.5 * d_eta_x - (zi + 0.5 * d_zx), 0.0);
    let hn0 = max(etai - 0.5 * d_eta_y - (zi - 0.5 * d_zy), 0.0);
    let hs0 = max(etai + 0.5 * d_eta_y - (zi + 0.5 * d_zy), 0.0);

    var dh_half = -half_dt * ((he0 * (ui + 0.5 * d_ux) - hw0 * (ui - 0.5 * d_ux)) / dx
        + (hs0 * (vi + 0.5 * d_vy) - hn0 * (vi - 0.5 * d_vy)) / dy);
    var du_half = -half_dt * (ui * d_ux / dx + vi*d_uy/dy + g * d_eta_x / dx);
    var dv_half = -half_dt * (ui*d_vx/dx + vi * d_vy / dy + g * d_eta_y / dy);

    if (hi <= h_dry || hw0 + dh_half < 0.0 || he0 + dh_half < 0.0
        || hn0 + dh_half < 0.0 || hs0 + dh_half < 0.0) {
        dh_half = 0.0;
        du_half = 0.0;
        dv_half = 0.0;
    }

    faces[4u*idx+0u] = vec4<f32>(hw0+dh_half, clamp(ui - 0.5*d_ux+du_half,-25.0,25.0), clamp(vi - 0.5*d_vx+dv_half,-25.0,25.0), zi - 0.5*d_zx);
    faces[4u*idx+1u] = vec4<f32>(he0+dh_half, clamp(ui + 0.5*d_ux+du_half,-25.0,25.0), clamp(vi + 0.5*d_vx+dv_half,-25.0,25.0), zi + 0.5*d_zx);
    faces[4u*idx+2u] = vec4<f32>(hn0+dh_half, clamp(vi - 0.5*d_vy+dv_half,-25.0,25.0), clamp(ui - 0.5*d_uy+du_half,-25.0,25.0), zi - 0.5*d_zy);
    faces[4u*idx+3u] = vec4<f32>(hs0+dh_half, clamp(vi + 0.5*d_vy+dv_half,-25.0,25.0), clamp(ui + 0.5*d_uy+du_half,-25.0,25.0), zi + 0.5*d_zy);
}
