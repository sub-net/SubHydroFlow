// Each ray ends in a zero offset. CPU builds offsets once in f64.
@group(0) @binding(0) var<uniform> dims: vec4<u32>;
@group(0) @binding(1) var<storage, read> dem: array<u32>;
@group(0) @binding(2) var<storage, read_write> svf: array<u32>;
@group(0) @binding(3) var<storage, read> steps: array<vec4<i32>>;

fn valid(bits:u32) -> bool {
    return bits != dims.w && (bits & 0x7f800000u) != 0x7f800000u;
}

@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id.xy >= dims.xy)) { return; }
    let i = id.y*dims.x+id.x;
    if (!valid(dem[i])) { svf[i]=0x7fc00000u; return; }
    let center=bitcast<f32>(dem[i]);
    var sum=0.0;
    var k=0u;
    for (var ray=0u; ray<dims.z; ray++) {
        var slope=0.0;
        loop {
            let step=steps[k];
            k++;
            if (all(step.xy==vec2<i32>(0))) {break;}
            let p=vec2<u32>(vec2<i32>(id.xy)+step.xy);
            if (any(p>=dims.xy)) { continue; }
            let bits=dem[p.y*dims.x+p.x];
            if (valid(bits)) {
                slope=max(slope,(bitcast<f32>(bits)-center)*bitcast<f32>(step.z));
            }
        }
        sum+=1.0/(1.0+slope*slope);
    }
    svf[i]=bitcast<u32>(sum/f32(dims.z));
}
