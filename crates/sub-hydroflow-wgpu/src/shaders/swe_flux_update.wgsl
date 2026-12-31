// Portable baseline WGSL: hydrostatic reconstruction + HLL interface flux update.

struct SweParams {
    dims: vec4<u32>,
    consts: vec4<f32>,
    extra: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: SweParams;
@group(0) @binding(1) var<storage, read> bed_z: array<f32>;
@group(0) @binding(2) var<storage, read> state_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> faces: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> limit: array<f32>;
@group(0) @binding(5) var<storage, read_write> state_out: array<vec4<f32>>;

struct Flux { f:vec3<f32>, correction:vec2<f32> }

fn valid(i:u32)->bool {
    let b=bitcast<u32>(bed_z[i]);
    return b!=params.dims.w && (b&0x7f800000u)!=0x7f800000u;
}

fn hll(a:vec4<f32>, b:vec4<f32>)->Flux {
    let g=params.consts.w;
    let dry=params.extra.x;
    let h=max(vec2<f32>(a.x+a.w,b.x+b.w)-max(a.w,b.w),vec2<f32>(0.0));
    let p=0.5*g*h*h;
    if (all(h<=vec2<f32>(dry))) {return Flux(vec3<f32>(0.0),p);}
    let c=sqrt(g*h);
    var sl=min(a.y-c.x,b.y-c.y);
    var sr=max(a.y+c.x,b.y+c.y);
    if (h.x<=dry) {sl=b.y-2.0*c.y; sr=b.y+c.y;}
    else if (h.y<=dry) {sl=a.y-c.x; sr=a.y+2.0*c.x;}
    let l=h.x*vec3<f32>(1.0,a.yz);
    let r=h.y*vec3<f32>(1.0,b.yz);
    let fl=l*a.y+vec3<f32>(0.0,0.5*g*h.x*h.x,0.0);
    let fr=r*b.y+vec3<f32>(0.0,0.5*g*h.y*h.y,0.0);
    if (sl>=0.0) {return Flux(fl,p);}
    if (sr<=0.0) {return Flux(fr,p);}
    return Flux((sr*fl-sl*fr+sl*sr*(r-l))/(sr-sl),p);
}

// Evaluate each shared face in canonical west-to-east or north-to-south order.
// Return outward flux and the pressure correction for this cell.
fn neighbor(i:u32, d:u32)->u32 {
    let w=params.dims.x;
    var j=i;
    if (d==0u && i%w>0u) {j=i-1u;}
    if (d==1u && i%w+1u<w) {j=i+1u;}
    if (d==2u && i>=w) {j=i-w;}
    if (d==3u && i+w<w*params.dims.y) {j=i+w;}
    return select(i,j,valid(j));
}
fn outward(i:u32,d:u32,j:u32)->vec4<f32> {
    let positive=(d&1u)!=0u;
    let sign=select(-1.0,1.0,positive);
    var a=faces[4u*i+d];
    var b=faces[4u*j+(d^1u)];
    if (i==j) {
        if (a.x<=params.extra.x) {return vec4<f32>(0.0);}
        if (params.dims.z==1u) { b=a; b.y=-a.y; }
        else { a.y=sign*max(sign*a.y,0.0); b=a; }
    }
    if (a.y==0.0 && b.y==0.0 && a.z==b.z && a.x+a.w==b.x+b.w) {
        return vec4<f32>(0.0);
    }
    let flux=hll(select(b,a,positive),select(a,b,positive));
    let scale=sign*params.consts.z/select(params.consts.x,params.consts.y,d>=2u);
    return scale*vec4<f32>(flux.f,select(flux.correction.y,flux.correction.x,positive));
}

@compute @workgroup_size(8,8)
fn limiter(@builtin(global_invocation_id) id:vec3<u32>) {
    if (any(id.xy>=params.dims.xy)) {return;}
    let i=id.y*params.dims.x+id.x;
    if (!valid(i)) {return;}
    var total=0.0;
    for (var d=0u;d<4u;d++) { total+=max(outward(i,d,neighbor(i,d)).x,0.0); }
    limit[i]=1.0;
    if (total>state_in[i].x) {limit[i]=state_in[i].x/total;}
}

@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3<u32>) {
    if (any(id.xy>=params.dims.xy)) {return;}
    let i=id.y*params.dims.x+id.x;
    let st=state_in[i];
    if (!valid(i)) {state_out[i]=st;return;}
    var next=st.xyz;
    for (var d=0u;d<4u;d++) {
        let j=neighbor(i,d);
        let f=outward(i,d,j);
        let q=f.xyz*select(limit[select(i,j,f.x<0.0)],1.0,f.x==0.0);
        let delta=vec3<f32>(q.x,q.y-f.w,q.z);
        next-=select(delta,delta.xzy,d>=2u);
    }
    let a=faces[4u*i]; let b=faces[4u*i+1u];
    let c=faces[4u*i+2u]; let e=faces[4u*i+3u];
    // Combine the bed slope and pressure gradient as a free-surface jump.
    let coeff=0.5*params.consts.w*params.consts.z;
    next.y-=coeff*(b.x+a.x)*((b.x+b.w)-(a.x+a.w))/params.consts.x;
    next.z-=coeff*(e.x+c.x)*((e.x+e.w)-(c.x+c.w))/params.consts.y;
    state_out[i]=vec4<f32>(max(next.x,0.0),next.yz,st.w);
}
