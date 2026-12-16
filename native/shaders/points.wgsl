// Point Cloud Fractals. One thread keeps a Markov chain and projects all
// its children. A run of 32 threads shares one local coordinate frame (IFS prefix).
struct Affine { x: vec4f, y: vec4f, z: vec4f }
struct Params {
    width: u32, height: u32, start: u32, rows: u32,
    chains: u32, count: u32, groups_x: u32, hops: u32,
    batch_lo: u32, batch_hi: u32, advance: u32, leaves: u32,
    grid: u32, write_grid: u32, adapt: u32, perspective: u32,
    light_index: u32, rays: u32, kuwahara: u32, filmic: u32,
    focal: f32, cell_scale: f32, exposure: f32, bloom: f32,
    ambient: f32, falloff: f32, detail: f32, key: f32,
    bounce: f32, light_x: f32, light_y: f32, light_z: f32,
    background: vec4f,
    wide_scale:f32, sharpness:f32, _pad0:f32, _pad1:f32,
    stops: array<vec4f,6>,
    seeds: array<vec4f,32>,
    maps: array<Affine,32>,
    children: array<Affine,32>,
}
struct Point { x:f32, y:f32, z:f32 }
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage,read_write> cloud: array<Point>;
@group(0) @binding(2) var<storage,read> frames: array<Affine>;
@group(0) @binding(3) var<storage,read> schedule: array<u32>;
@group(0) @binding(4) var<storage,read_write> depth: array<atomic<u32>>;
@group(0) @binding(5) var<storage,read_write> pages: array<atomic<u32>>;
@group(0) @binding(6) var<storage,read_write> bits: array<atomic<u32>>;
@group(0) @binding(7) var<storage,read_write> scores: array<f32>;
@group(0) @binding(13) var<storage,read_write> coarse: array<atomic<u32>>;

fn apply_map(m:Affine,point:vec3f)->vec3f {
    let p=vec4f(point,1.);
    return vec3f(dot(m.x,p),dot(m.y,p),dot(m.z,p));
}

fn pcg(v:u32)->u32{
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn image_xy(p:vec3f)->vec2f {
    let scale=u.focal/select(1.,p.z,u.perspective!=0u);
    return vec2f(f32(u.width), f32(u.height))*0.5 + vec2f(p.x,-p.y)*scale;
}

fn inside(xy:vec2f)->bool {
    return all(xy>=vec2f(0.)) && all(xy<vec2f(f32(u.width),f32(u.height)));
}

// An inverted positive f32 is ordered nearest first under atomicMax.
// A cleared depth value of zero always represents empty space.
fn depth_at(index:u32)->f32 {
    let d=atomicLoad(&depth[index]);
    return select(bitcast<f32>(~d),0.,d==0u);
}

// The 128/256 grids are bit-packed. At higher resolutions, the sparse
// page table maps occupied 8^3 bricks to a pool of 16 words per brick.
// Page 0 is a counter. Entries 0/1 are absent/discovered respectively.
fn grid_pos(p:vec3f)->vec3f {
    return (p-vec3f(0.,0.,1.))*u.cell_scale+vec3f(f32(u.grid)*0.5);
}
fn valid_cell(c:vec3f)->bool {
    return all(c>=vec3f(0.)) && all(c<vec3f(f32(u.grid)));
}
fn page_index(c:vec3u)->u32 {
    let b=c>>vec3u(3u);
    let n=u.grid>>3u;
    return 1u+b.x+n*(b.y+n*b.z);
}
fn linear_index(c:vec3u)->u32 {
    return c.x+u.grid*(c.y+u.grid*c.z);
}
fn brick_bit(c:vec3u,page:u32)->u32 {
    return (page-2u)*512u+(c.x&7u)+8u*(c.y&7u)+64u*(c.z&7u);
}
fn mark_bit(i:u32){
    atomicOr(&bits[i>>5u],1u<<(i&31u));
}
fn wide_pos(p:vec3f)->vec3f{
    return (p-vec3f(0.,0.,1.))*u.wide_scale+vec3f(64.);
}
fn discover(p:vec3f){
    if u.wide_scale>0. {
        let v=wide_pos(p);
        if all(v>=vec3f(0.)) && all(v<vec3f(128.)) {
            let low=vec3u(v);
            let i=low.x+128u*(low.y+128u*low.z);
            atomicOr(&coarse[i>>5u],1u<<(i&31u));
        }
    }
    let cell=grid_pos(p);
    if valid_cell(cell){
        let c=vec3u(cell);
        if u.grid<=256u {mark_bit(linear_index(c));}
        else {
            let a=page_index(c);
            if atomicLoad(&pages[a])==0u {atomicStore(&pages[a],1u);}
        }
    }
}

fn pixel_index(xy:vec2f)->u32 {return u32(xy.y)*u.width+u32(xy.x);}
fn project(p:vec3f){
    if u.write_grid!=0u {discover(p);}
    if p.z<0.004 {return;}
    let xy=image_xy(p);
    if inside(xy){
        atomicMax(&depth[pixel_index(xy)],~bitcast<u32>(p.z));
    }
}

fn group_frame(group:u32)->u32{
    var a=schedule[group];
    // Keep a rotating quarter of the original stratified allocation.
    // Rank four tentative prefixes by the number of gaps in their pilot.
    if u.adapt!=0u && ((group+u.batch_lo)&3u)!=0u {
        let runs=(u.chains+31u)/32u;
        var rng=pcg(group^pcg(u.batch_lo));
        for(var j=0u;j<3u;j++){
            let b=schedule[rng%runs];
            if scores[b]>scores[a] {a=b;}
            rng=pcg(rng);
        }
    }
    return a;
}

fn load_point(i:u32)->vec3f {
    let q=cloud[i];
    return vec3f(q.x,q.y,q.z);
}

@compute @workgroup_size(128)
fn sample_points(@builtin(workgroup_id) wg:vec3u,@builtin(local_invocation_index) lane:u32){
    let group=wg.y*u.groups_x+wg.x;
    let i=group*128u+lane;
    if i>=u.chains || u.leaves==0u {return;}
    var pos=vec3f(0.);
    if u.hops!=0u {
        // A second hash stream prevents wrapping the sequence when the
        // total number of chains exceeds 2^32, including on DX12.
        let base=u.batch_lo*u.chains+i;
        var h=pcg(base);
        if u.batch_hi!=0u || base<i || u.batch_lo>0xffffffffu/u.chains {
            h=pcg(h^pcg(u.batch_lo)^pcg(u.batch_hi+9827u));
        }
        if u.advance!=0u {pos=load_point(i);}
        else {pos=u.seeds[h%u.count].xyz;}
        for(var k=0u;k<u.hops;k++){
            h=pcg(h);
            pos=apply_map(u.maps[h%u.count],pos);
        }
        cloud[i]=Point(pos.x,pos.y,pos.z);
    } else {pos=load_point(i);}
    if u.leaves==1u {
        for(var j=0u;j<u.count;j++){project(apply_map(u.children[j],pos));}
    } else {
        let m=frames[group_frame(i/32u)];
        for(var j=0u;j<u.count;j++){
            project(apply_map(m,apply_map(u.maps[j],pos)));
        }
    }
}

// Test 64 freshly sampled points per branch against the accumulated
// z-buffer. This pass runs entirely on the GPU and never removes a branch.
var<workgroup> votes:atomic<u32>;
@compute @workgroup_size(64)
fn measure_gaps(@builtin(workgroup_id) wg:vec3u,@builtin(local_invocation_index) lane:u32){
    let idx=pcg(wg.x*64u+lane+pcg(u.batch_lo))%u.chains;
    let p=apply_map(frames[wg.x],load_point(idx));
    let xy=image_xy(p);
    if p.z>=0.004 && inside(xy){
        let old=depth_at(pixel_index(xy));
        let useful=select(1u,6u,p.z<=old*1.002);
        atomicAdd(&votes,select(useful,80u,old==0.));
    }
    workgroupBarrier();
    if lane==0u {scores[wg.x]=f32(atomicLoad(&votes));}
}

@compute @workgroup_size(128)
fn reserve_bricks(@builtin(global_invocation_id) gid:vec3u){
    let index=gid.x+1u;
    if index>=arrayLength(&pages) {return;}
    if atomicLoad(&pages[index])==1u {
        let offset=atomicAdd(&pages[0],1u);
        atomicStore(&pages[index],offset+2u);
    }
}

@compute @workgroup_size(128)
fn fill_bricks(@builtin(workgroup_id) wg:vec3u,@builtin(local_invocation_index) lane:u32){
    let group=wg.y*u.groups_x+wg.x;
    let i=group*128u+lane;
    if i>=u.chains || u.leaves==0u {return;}
    var m:Affine;
    if u.leaves>1u {m=frames[group_frame(i/32u)];}
    let pos=load_point(i);
    for(var j=0u;j<u.count;j++){
        var eye=vec3f(0.);
        if u.leaves==1u {eye=apply_map(u.children[j],pos);}
        else {eye=apply_map(m,apply_map(u.maps[j],pos));}
        let cell=grid_pos(eye);
        if valid_cell(cell){
            let c=vec3u(cell);
            let page=atomicLoad(&pages[page_index(c)]);
            if page>=2u && page-2u<arrayLength(&bits)/16u {
                mark_bit(brick_bit(c,page));
            }
        }
    }
}
