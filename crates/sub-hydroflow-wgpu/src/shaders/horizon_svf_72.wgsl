// Portable baseline WGSL: 72-azimuth horizon search and isotropic sky-view factor (SVF).

struct HorizonParams {
    dims: vec4<u32>,    // x=width, y=height, z=num_azimuths, w=num_steps
    scales: vec4<f32>,  // x=cell_x, y=cell_y, z=max_horizon_m, w=reserved
}

@group(0) @binding(0) var<uniform> params: HorizonParams;
@group(0) @binding(1) var<storage, read> dem_z: array<f32>;
@group(0) @binding(2) var<storage, read_write> svf_out: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.x;
    let h = params.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let z0 = dem_z[idx];
    let n_az = max(params.dims.z, 1u);
    let n_steps = max(params.dims.w, 1u);
    let dx = params.scales.x;
    let dy = params.scales.y;
    let max_r = params.scales.z;
    let tau = 6.283185307;

    var svf_sum = 0.0;
    for (var k: u32 = 0u; k < n_az; k = k + 1u) {
        let az = (f32(k) / f32(n_az)) * tau;
        let dir_c = sin(az);
        let dir_r = -cos(az);
        var max_tan = 0.0;
        for (var s: u32 = 1u; s <= n_steps; s = s + 1u) {
            let frac = f32(s) / f32(n_steps);
            let dist = max_r * frac * frac;
            if (dist < min(dx, dy)) {
                continue;
            }
            let nr_f = f32(gid.y) + (dist * dir_r) / dy;
            let nc_f = f32(gid.x) + (dist * dir_c) / dx;
            if (nr_f < 0.0 || nc_f < 0.0 || nr_f >= f32(h) || nc_f >= f32(w)) {
                break;
            }
            let nr = u32(nr_f);
            let nc = u32(nc_f);
            let dz = dem_z[nr * w + nc] - z0;
            let t = dz / max(dist, 0.001);
            if (t > max_tan) {
                max_tan = t;
            }
        }
        svf_sum += 1.0 / (1.0 + max_tan * max_tan);
    }
    svf_out[idx] = clamp(svf_sum / f32(n_az), 0.0, 1.0);
}
