// Deferred lighting. Reconstruct one camera-relative point per pixel. All
// lookups use full-frame coordinates even when exporting in horizontal bands.
// Five scalars have 20-byte stride. A new nearer surface invalidates
// the irradiance history for just that pixel.
struct History {r:f32,g:f32,b:f32,samples:f32,z:f32}
@group(0) @binding(8) var<storage,read_write> history:array<History>;
@group(0) @binding(9) var shaded:texture_storage_2d<rgba16float,write>;

fn voxel(c:vec3i)->f32 {
    if any(c<vec3i(0)) || any(c>=vec3i(i32(u.grid))) {return 0.;}
    let v=vec3u(c);
    var i=linear_index(v);
    if u.grid>256u {
        let page=atomicLoad(&pages[page_index(v)]);
        if page<2u {return 0.;}
        // Dense scenes exhausting the sparse pool keep coarse occupancy.
        if page-2u>=arrayLength(&bits)/16u {return 1.;}
        i=brick_bit(v,page);
    }
    return f32((atomicLoad(&bits[i>>5u])>>(i&31u))&1u);
}

fn srgb_to_linear(c:vec3f)->vec3f {
    return select(pow((c+0.055)/1.055,vec3f(2.4)),c/12.92,c<=vec3f(0.04045));
}

fn palette(light:f32)->vec3f {
    var prev=u.stops[0];
    for(var i=1u;i<6u;i++){
        let next=u.stops[i];
        if light<=next.w {
            let t=clamp((light-prev.w)/max(0.0001,next.w-prev.w),0.,1.);
            return srgb_to_linear(mix(prev.rgb,next.rgb,t));
        }
        prev=next;
    }
    return srgb_to_linear(prev.rgb);
}

fn detail(pixel:vec2i,z:f32,pitch:f32)->f32{
    let offsets=array<vec2i,8>(vec2i(1,0),vec2i(0,1),vec2i(-1,0),vec2i(0,-1),
        vec2i(-1,-1),vec2i(1,1),vec2i(-1,1),vec2i(1,-1));
    var total=0.;
    var cnt=0.;
    for(var ring=0;ring<2;ring++){
        let radius=select(2,6,ring==1);
        for(var j=0;j<8;j++){
            let at=pixel+offsets[j]*radius;
            if all(at>=vec2i(0)) && all(at<vec2i(i32(u.width),i32(u.height))){
                let other=depth_at(u32(at.x)+u32(at.y)*u.width);
                if other!=0. {
                    let delta=(z-other)/(pitch*f32(radius)*select(1.,1.414214,j>=4));
                    total+=smoothstep(.03,1.2,delta)*(1.-smoothstep(4.,14.,delta));
                    cnt+=1.;
                }
            }
        }
    }
    return total/max(1.,cnt);
}

fn low_voxel(c:vec3i)->f32 {
    if any(c<vec3i(0)) || any(c>=vec3i(128)) {return 0.;}
    let i=u32(c.x+128*(c.y+128*c.z));
    return f32((atomicLoad(&coarse[i>>5u])>>(i&31u))&1u);
}
// Quadratic B-spline weights on voxel centers. The outgoing tap and
// its derivative both reach zero before the integer stencil changes.
// The symmetric term broadens the filter without shifting its centroid.
fn filter_weights(f:vec3f)->array<vec3f,3>{
    let g=1.-f;
    let extra=2.*f*f*g*g;
    let left=.5*g*g+extra;
    let right=.5*f*f+extra;
    return array<vec3f,3>(left,1.-left-right,right);
}
fn neighborhood(p:vec3f,low:bool)->vec4f {
    let base=vec3i(floor(p));
    let f=fract(p);
    let offset=f-.5;
    let w=filter_weights(f);
    var n=vec3f(0.);
    var mass=0.;
    for(var k=-1;k<=1;k++){
        for(var j=-1;j<=1;j++){
            let yz=w[k+1].z*w[j+1].y;
            for(var i=-1;i<=1;i++){
                let d=vec3i(i,j,k);
                var occupancy=0.;
                if low {occupancy=low_voxel(base+d);}
                else {occupancy=voxel(base+d);}
                let v=occupancy*yz*w[i+1].x;
                mass+=v;
                // Use the displacement from the continuous sample position.
                // Subtracting an integer cell center would jump at each face.
                n-=v*(vec3f(d)-offset);
            }
        }
    }
    let normal=n+vec3f(0.,0.,-.06);
    return vec4f(normal*inverseSqrt(max(1e-10,dot(normal,normal))),clamp(mass,0.,1.));
}

// Walk the grid from cell face to cell face. The entered face supplies
// the diffuse normal at the secondary hit. Limit each path segment to
// a local neighborhood so interactive cost is independent of grid size.
fn trace(start:vec3f,dir:vec3f,steps:u32)->vec4f {
    if !valid_cell(start) {return vec4f(0.);}
    let stride=select(vec3i(-1),vec3i(1),dir>=vec3f(0.));
    let dt=1./max(abs(dir),vec3f(1e-8));
    var c=vec3i(floor(start));
    var t=dt*select(fract(start),1.-fract(start),stride>vec3i(0));
    for(var i=0u;i<steps;i++){
        let d=min(t.x,min(t.y,t.z));
        let axes=select(vec3i(0),stride,t<=vec3f(d));
        c+=axes;
        if any(c<vec3i(0)) || any(c>=vec3i(i32(u.grid))) {break;}
        if voxel(c)>0. {return vec4f(normalize(-vec3f(axes)),max(d,1e-6));}
        t+=abs(vec3f(axes))*dt;
    }
    return vec4f(0.);
}
fn rand2(seed:u32)->vec2f {
    let h=pcg(seed);
    return vec2f(f32(h&65535u),f32(h>>16u))/65536.;
}
fn diffuse(n:vec3f,q:vec2f)->vec3f {
    let phi=q.x*6.2831853;
    let a=select(vec3f(0.,0.,1.),vec3f(1.,0.,0.),abs(n.z)>.98);
    let b=normalize(cross(a,n));
    let t=cross(n,b);
    return sqrt(q.y)*(cos(phi)*b+sin(phi)*t)+sqrt(1.-q.y)*n;
}

// Direct light from a finite sun and cosine-weighted Monte Carlo
// integration over the hemisphere. For Lambertian surfaces the cosine
// and 1/pi cancel the sampling PDF. Use a local, single diffuse bounce.
fn transport(p:vec3f,n:vec3f,sun:vec3f,seed:u32)->vec3f{
    let dir=diffuse(n,rand2(seed));
    let start=p+n*.9;
    let sun_dir=normalize(sun+diffuse(sun,rand2(seed^0xf19b53u))*.22);
    let direct=max(0.,dot(n,sun_dir));
    var visibility=1.;
    if direct>0. && trace(start,sun_dir,22u).w>0. {visibility=0.;}
    var incoming=vec3f(1.);
    if u.bounce>0. {
        let hit=trace(start,dir,24u);
        if hit.w>0. {
            let contact=start+dir*hit.w;
            let q=vec3i(floor(contact-hit.xyz*0.1));
            let x=vec3i(1,0,0);
            let y=vec3i(0,1,0);
            let z=vec3i(0,0,1);
            let adjacent=voxel(q+x)+voxel(q-x)+voxel(q+y)+voxel(q-y)+voxel(q+z)+voxel(q-z);
            let reflectance=palette(pow(clamp(1.-adjacent*u.ambient/6.,0.,1.),u.falloff));
            var cosine=max(dot(hit.xyz,sun_dir),0.);
            if cosine>0. && trace(contact+hit.xyz*.15,sun_dir,16u).w>0. {cosine=0.;}
            incoming=reflectance*(.14+u.key*1.8*cosine);
        }
    }
    return vec3f(u.key*1.8*visibility*direct)+u.bounce*incoming;
}

@compute @workgroup_size(8,8)
fn shade(@builtin(global_invocation_id) gid:vec3u){
    if gid.x>=u.width || gid.y>=u.rows {return;}
    let xy=gid.xy+vec2u(0u,u.start);
    let idx=xy.x+xy.y*u.width;
    let local=gid.x+gid.y*u.width;
    let z=depth_at(idx);
    if z==0. {
        textureStore(shaded,vec2i(gid.xy),vec4f(srgb_to_linear(u.background.xyz),1.));
        return;
    }
    let pitch=select(1.,z,u.perspective!=0u)/u.focal;
    let eye=vec3f((vec2f(xy)+.5-vec2f(f32(u.width),f32(u.height))*.5)*vec2f(pitch,-pitch),z);
    let p=grid_pos(eye);
    let edge=min(p,vec3f(f32(u.grid))-p);
    let local_weight=smoothstep(1.,7.,min(edge.x,min(edge.y,edge.z)));
    var env=vec4f(0.,0.,-1.,0.);
    if local_weight>0. {env=neighborhood(p,false);}
    if u.wide_scale>0. {
        // Blend the cascades in the overlap. Fine voxels alone would
        // make a sparse cloud uniformly bright.
        let wide=neighborhood(wide_pos(eye),true);
        let fine=select(.45,.32,u.grid>=512u);
        let zoom=u.cell_scale*(128./f32(u.grid))/u.wide_scale;
        let weight=mix(fine,.96,smoothstep(1.,6.,zoom));
        env=mix(wide,env,weight*local_weight);
    }
    let normal=normalize(env.xyz+vec3f(0.,0.,-.0001));
    let local_ao=detail(vec2i(xy),z,pitch);
    // Leave headroom for depth relief when a close-up fills its voxels.
    // Otherwise an occupied volume saturates the entire image at shadow.
    let reserve=.12*min(u.detail,1.)*smoothstep(.65,1.,env.w);
    let occlusion=clamp(env.w*u.ambient*(1.-reserve)+u.detail*local_ao*.58,0.,1.);
    let tone=pow(1.-occlusion,u.falloff);
    let sun=vec3f(u.light_x,u.light_y,u.light_z);
    var energy=vec3f(u.key*1.8*max(dot(normal,sun),0.)+u.bounce);
    if u.rays!=0u && local_weight>0. && (u.key>0. || u.bounce>0.) {
        var avg=vec3f(0.);
        var samples=0.;
        if u.light_index!=0u {
            let old=history[local];
            if old.z==z {avg=vec3f(old.r,old.g,old.b);samples=old.samples;}
        }
        var sum=vec3f(0.);
        let seed=pcg(idx);
        // Integrate the origin across a voxel instead of starting every
        // shadow ray at the same discontinuous cell face. The R3 sequence
        // is shifted per full-image pixel and continues across light passes.
        let shift=vec3u(pcg(seed^0x73d71833u),pcg(seed^0xb81af573u),pcg(seed^0x4b839521u));
        let step=vec3u(0xd1b54a33u,0xabc98389u,0x8cb92ba7u);
        for(var r=0u;r<u.rays;r++){
            let index=u.light_index+r;
            let sample_bits=shift+step*index;
            let jitter=vec3f(sample_bits>>vec3u(8u))*(1./16777216.)-.5;
            sum+=transport(p+jitter,normal,sun,seed+index);
        }
        let count=f32(u.rays);
        samples=min(65536.,samples+count);
        let traced=mix(avg,sum/count,count/samples);
        history[local]=History(traced.x,traced.y,traced.z,samples,z);
        // Fade out the short voxel rays where the local volume ends.
        energy=mix(energy,traced,local_weight);
    }
    let fill=max(.10,1.-.62*u.key-.52*u.bounce);
    let color=palette(tone)*(energy+fill);
    textureStore(shaded,vec2i(gid.xy),vec4f(color,1.));
}
