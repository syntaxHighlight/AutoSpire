#include <metal_stdlib>
using namespace metal;
// Shape constants are specialized by the Python launcher.
constant uint K = @K@, V = @V@, H = @H@, T = @T@, C = @C@, N = @N@;
inline uint xidx(uint b, uint t, uint h, uint d, uint width) {
    return ((b*T+t)*H+h)*width+d;
}
inline uint sidx(uint bh, uint c, uint k, uint v) {
    return ((bh*(N+1)+c)*K+k)*V+v;
}
inline uint aidx(uint bh, uint c, uint k, uint d) {
    return ((bh*N+c)*K+k)*(K+V)+d;
}
kernel void prepare(const device float* key, const device float* value,
 const device float* decay, const device float* erase, const device float* write,
 const device bool* pad, device float* affine, uint3 id [[thread_position_in_grid]]) {
    uint d=id.x, c=id.y, bh=id.z, b=bh/H, h=bh%H;
    float s[@K@];
    for(uint i=0;i<K;i++) s[i]=(d<K && d==i)?1.0f:0.0f;
    for(uint t=c*C;t<min(T,(c+1)*C);t++) {
        if(pad[b*T+t]) continue;
        float r=d<K?0.0f:write[xidx(b,t,h,d-K,V)]*value[xidx(b,t,h,d-K,V)];
        for(uint i=0;i<K;i++) {
            uint p=xidx(b,t,h,i,K);
            s[i]*=precise::exp(decay[p]); r-=erase[p]*key[p]*s[i];
        }
        for(uint i=0;i<K;i++) s[i]+=key[xidx(b,t,h,i,K)]*r;
    }
    for(uint i=0;i<K;i++) affine[aidx(bh,c,i,d)]=s[i];
}
kernel void scan(const device float* affine, const device float* initial,
 device float* boundaries, device float* final, uint2 id [[thread_position_in_grid]]) {
    uint v=id.x,bh=id.y; float s[@K@], next[@K@];
    for(uint i=0;i<K;i++) {s[i]=initial[(bh*K+i)*V+v];boundaries[sidx(bh,0,i,v)]=s[i];}
    for(uint c=0;c<N;c++) {
        for(uint i=0;i<K;i++) {
            float a=affine[aidx(bh,c,i,K+v)];
            for(uint j=0;j<K;j++) a+=affine[aidx(bh,c,i,j)]*s[j];
            next[i]=a;
        }
        for(uint i=0;i<K;i++) {s[i]=next[i];boundaries[sidx(bh,c+1,i,v)]=s[i];}
    }
    for(uint i=0;i<K;i++) final[(bh*K+i)*V+v]=s[i];
}
kernel void output(const device float* query, const device float* key,
 const device float* value, const device float* decay, const device float* erase,
 const device float* write, const device bool* pad, const device float* boundaries,
 device float* result, constant float& scale, uint3 id [[thread_position_in_grid]]) {
    uint v=id.x,c=id.y,bh=id.z,b=bh/H,h=bh%H; float s[@K@];
    for(uint i=0;i<K;i++) s[i]=boundaries[sidx(bh,c,i,v)];
    for(uint t=c*C;t<min(T,(c+1)*C);t++) {
        uint pv=xidx(b,t,h,v,V);
        if(pad[b*T+t]) {result[pv]=0;continue;}
        float r=write[pv]*value[pv], y=0;
        for(uint i=0;i<K;i++) {uint p=xidx(b,t,h,i,K);s[i]*=precise::exp(decay[p]);r-=erase[p]*key[p]*s[i];}
        for(uint i=0;i<K;i++) {uint p=xidx(b,t,h,i,K);s[i]+=key[p]*r;y+=query[p]*s[i];}
        result[pv]=scale*y;
    }
}
kernel void local_adjoint(const device float* query, const device float* key,
 const device float* decay, const device float* erase, const device bool* pad,
 const device float* dy, device float* local, constant float& scale,
 uint3 id [[thread_position_in_grid]]) {
    uint v=id.x,c=id.y,bh=id.z,b=bh/H,h=bh%H;float g[@K@];
    for(uint i=0;i<K;i++) g[i]=0;
    for(int t=int(min(T,(c+1)*C))-1;t>=int(c*C);t--) {
        if(pad[b*T+t]) continue;
        float r=0, y=dy[xidx(b,t,h,v,V)]*scale;
        for(uint i=0;i<K;i++) {uint p=xidx(b,t,h,i,K);g[i]+=query[p]*y;r+=key[p]*g[i];}
        for(uint i=0;i<K;i++) {uint p=xidx(b,t,h,i,K);g[i]=precise::exp(decay[p])*(g[i]-erase[p]*key[p]*r);}
    }
    for(uint i=0;i<K;i++) local[((bh*N+c)*K+i)*V+v]=g[i];
}
kernel void reverse_scan(const device float* affine, const device float* local,
 const device float* dfinal, device float* adjoints, device float* dinitial,
 uint2 id [[thread_position_in_grid]]) {
    uint v=id.x,bh=id.y;float g[@K@],next[@K@];
    for(uint i=0;i<K;i++) {g[i]=dfinal[(bh*K+i)*V+v];adjoints[sidx(bh,N,i,v)]=g[i];}
    for(int c=int(N)-1;c>=0;c--) {
        for(uint i=0;i<K;i++) {
            float a=local[((bh*N+c)*K+i)*V+v];
            for(uint j=0;j<K;j++) a+=affine[aidx(bh,c,j,i)]*g[j];
            next[i]=a;
        }
        for(uint i=0;i<K;i++) {g[i]=next[i];adjoints[sidx(bh,c,i,v)]=g[i];}
    }
    for(uint i=0;i<K;i++) dinitial[(bh*K+i)*V+v]=g[i];
}
kernel void backward(const device float* query,const device float* key,
 const device float* value,const device float* decay,const device float* erase,
 const device float* write,const device bool* pad,const device float* boundaries,
 const device float* adjoints,const device float* dy,
 device atomic_float* dq,device atomic_float* dk,device float* dv,
 device atomic_float* dd,device atomic_float* de,device float* dw,
 constant float& scale,uint3 id [[thread_position_in_grid]]) {
    uint v=id.x,c=id.y,bh=id.z,b=bh/H,h=bh%H;float s[@K@],g[@K@];
    for(uint i=0;i<K;i++) g[i]=adjoints[sidx(bh,c+1,i,v)];
    for(int t=int(min(T,(c+1)*C))-1;t>=int(c*C);t--) {
        uint pv=xidx(b,t,h,v,V);
        if(pad[b*T+t]) {dv[pv]=0;dw[pv]=0;continue;}
        // Recompute only this block's prefix; no token matrix-state tape.
        for(uint i=0;i<K;i++) s[i]=boundaries[sidx(bh,c,i,v)];
        for(uint u=c*C;u<uint(t);u++) {
            if(pad[b*T+u]) continue;
            uint uv=xidx(b,u,h,v,V);float r=write[uv]*value[uv];
            for(uint i=0;i<K;i++) {uint p=xidx(b,u,h,i,K);s[i]*=precise::exp(decay[p]);r-=erase[p]*key[p]*s[i];}
            for(uint i=0;i<K;i++) s[i]+=key[xidx(b,u,h,i,K)]*r;
        }
        float r=write[pv]*value[pv], dr=0,y=dy[pv]*scale;
        for(uint i=0;i<K;i++) {uint p=xidx(b,t,h,i,K);s[i]*=precise::exp(decay[p]);r-=erase[p]*key[p]*s[i];}
        for(uint i=0;i<K;i++) {
            uint p=xidx(b,t,h,i,K);
            atomic_fetch_add_explicit(dq+p,y*(s[i]+key[p]*r),memory_order_relaxed);
            g[i]+=query[p]*y;dr+=key[p]*g[i];
        }
        dv[pv]=dr*write[pv];dw[pv]=dr*value[pv];
        for(uint i=0;i<K;i++) {
            uint p=xidx(b,t,h,i,K);
            atomic_fetch_add_explicit(dk+p,g[i]*r-dr*erase[p]*s[i],memory_order_relaxed);
            atomic_fetch_add_explicit(de+p,-dr*key[p]*s[i],memory_order_relaxed);
            g[i]-=dr*erase[p]*key[p];
            atomic_fetch_add_explicit(dd+p,g[i]*s[i],memory_order_relaxed);
            g[i]*=precise::exp(decay[p]);
        }
    }
}
