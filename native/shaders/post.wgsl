// Use a 28-row halo on each side of an export band. No post filter may
// read beyond it. The texture shown by egui is already encoded for sRGB.
@group(0) @binding(10) var source:texture_2d<f32>;
@group(0) @binding(11) var display_out:texture_storage_2d<rgba8unorm,write>;
@group(0) @binding(12) var hdr_out:texture_storage_2d<rgba16float,write>;

fn color_at(p:vec2i)->vec3f {
    let hi=vec2i(i32(u.width)-1,i32(u.rows)-1);
    return textureLoad(source,clamp(p,vec2i(0),hi),0).rgb;
}

// Flow-aligned Kuwahara. A local structure tensor gives the edge
// direction. Bound the taps per sector as the brush gets larger.
fn smooth_region(p:vec2i)->vec3f {
    var tensor=vec3f(0.);
    for(var y=-1;y<=1;y++){
        for(var x=-1;x<=1;x++){
            let q=p+vec2i(x,y);
            let dx=color_at(q+vec2i(1,0))-color_at(q-vec2i(1,0));
            let dy=color_at(q+vec2i(0,1))-color_at(q-vec2i(0,1));
            tensor+=vec3f(dot(dx,dx),dot(dy,dy),dot(dx,dy));
        }
    }
    let diff=vec2f(tensor.x-tensor.y,2.*tensor.z);
    let ratio=length(diff)/max(tensor.x+tensor.y,1e-5);
    var phi=0.;
    if ratio>1e-4 {phi=0.5*atan2(diff.y,diff.x);}
    let normal=vec2f(cos(phi),sin(phi));
    let tangent=vec2f(-normal.y,normal.x);
    let stretch=1.+.55*ratio;
    let radius=0.5*f32(u.kuwahara);
    let steps=min(i32(ceil(radius)),5);
    var result=vec4f(0.);
    var least=1e20;
    var fallback=color_at(p);
    for(var i=0;i<4;i++){
        let step=vec2f(select(-1.,1.,(i&1)!=0),select(-1.,1.,(i&2)!=0))*radius/f32(steps);
        var m=vec3f(0.);
        var s=vec3f(0.);
        for(var y=0;y<=steps;y++){
            for(var x=0;x<=steps;x++){
                let d=normal*(step.x*f32(x)/stretch)+tangent*(step.y*f32(y)*stretch);
                let c=color_at(p+vec2i(round(d)));
                m+=c;s+=c*c;
            }
        }
        let count=f32((steps+1)*(steps+1));
        m/=count;
        let v=dot(abs(s/count-m*m),vec3f(1.));
        if v<least {least=v;fallback=m;}
        let w=1./(1.+pow(1000.*v,0.5*u.sharpness));
        result+=vec4f(m*w,w);
    }
    if result.w<1e-6 {return fallback;}
    return result.rgb/result.w;
}

fn composite(p:vec2i)->vec3f {
    var color=color_at(p);
    if u.kuwahara!=0u {color=smooth_region(p);}
    if u.bloom>0. {
        // Small rotated rings, evaluated from the original HDR texture.
        let disk=array<vec2i,12>(vec2i(1,0),vec2i(-1,0),vec2i(0,1),vec2i(0,-1),
            vec2i(2,-3),vec2i(-2,3),vec2i(3,2),vec2i(-3,-2),
            vec2i(7,-4),vec2i(-7,4),vec2i(4,7),vec2i(-4,-7));
        var glow=vec3f(0.);
        for(var i=0;i<12;i++){
            let c=color_at(p+disk[i]);
            glow+=max(c-vec3f(.19),vec3f(0.))*select(.5,1.,i<8);
        }
        color+=u.bloom*(glow*.1);
    }
    return color*u.exposure;
}

fn curve(c:vec3f)->vec3f{
    if u.filmic==0u {return clamp(c,vec3f(0.),vec3f(1.));}
    // Linear through midtones, then a continuous shoulder.
    let d=max(c-.55,vec3f(0.));
    return min(c,vec3f(.55))+.45*d/(d+.45);
}

@compute @workgroup_size(8,8)
fn display(@builtin(global_invocation_id) gid:vec3u){
    if gid.x>=u.width || gid.y>=u.rows {return;}
    let p=vec2i(gid.xy);
    let c=curve(composite(p));
    let srgb=select(1.055*pow(c,vec3f(1./2.4))-.055,c*12.92,c<=vec3f(.0031308));
    textureStore(display_out,p,vec4f(srgb,1.));
}

@compute @workgroup_size(8,8)
fn export_image(@builtin(global_invocation_id) gid:vec3u){
    if gid.x>=u.width || gid.y>=u.rows {return;}
    let p=vec2i(gid.xy);
    var c=composite(p);
    if u.filmic!=2u {c=curve(c);}
    textureStore(hdr_out,p,vec4f(c,1.));
}
