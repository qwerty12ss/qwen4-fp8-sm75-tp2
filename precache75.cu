// FP8 prefill. Each layer retains hot rows, followed by a reversible
// 256-row window into the next layer. No host roundtrip on a miss.
// All calls are stream ordered. Each TP rank owns its own packed weights.
#include <cuda_runtime.h>
#include <stdint.h>
using word=uint4;
enum {A=65536,B=32768,N=64,PARTS=96,THREADS=256};
struct Params {
 const word *ha,*hb;
 word *da,*db,*backup;
 const int *order,*inv;
 int *work,*counts;
 int cap;
};
static Params state[40];
__global__ void populate(Params p){
 int r=blockIdx.y,e=p.order[r],j=blockIdx.x;
 const word *src=j<64?p.ha+e*A:p.hb+e*B;
 word *dst=j<64?p.da+r*A:p.db+r*B;
 int start=(j<64?j:j-64)*1024+threadIdx.x;
 #pragma unroll
 for(int i=0;i<1024;i+=THREADS)dst[start+i]=src[start+i];
}
__global__ void routes(Params p,const int* ids,int n,int tick){
 __shared__ int used[256],count;
 int i=threadIdx.x; used[i]=0;
 if(!i)count=0;
 __syncthreads();
 for(int u=i;u<n;u+=256){
    unsigned e=(unsigned)ids[u];
    if(e<256 && p.inv[e]>=p.cap)atomicExch(used+e,1);
 }
 __syncthreads();
 if(used[i]) p.work[1+atomicAdd(&count,1)]=i;
 __syncthreads();
 if(!i)p.counts[tick]=p.work[0]=count;
}
template<bool restore>
__global__ void copy_misses(Params p){
 int count=p.work[0];
 int j=blockIdx.x%PARTS;
 for(int req=blockIdx.x/PARTS;req<count;req+=4){
    int e=p.work[1+req],r=p.inv[e];
    const word *src=j<64?p.ha+e*A:p.hb+e*B;
    word *dst=j<64?p.da+r*A:p.db+r*B;
    word *save=j<64?p.backup+req*A:p.backup+N*A+req*B;
    int start=(j<64?j:j-64)*1024+threadIdx.x;
    #pragma unroll
    for(int i=0;i<1024;i+=THREADS){
        if constexpr(restore)dst[start+i]=save[start+i];
        else {word tmp=dst[start+i];word cold=src[start+i];save[start+i]=tmp;dst[start+i]=cold;}
    }
 }
}
__global__ void align_ids(Params p,int* ids,int n){
 for(int i=threadIdx.x;i<n;i+=256){
    unsigned e=(unsigned)ids[i];
    if(e<256)ids[i]=p.inv[e];
 }
}
extern "C" int pre_register(int l,int cap,const word* ha,const word* hb,word* da,word* db,word* backup,const int* order,const int* inv,int* work,int* counts,cudaStream_t stream) {
 if(l<0||l>=40||cap<256-N||cap>256)return -1;
 cudaPointerAttributes a,b;
 auto rc=cudaPointerGetAttributes(&a,ha); if(rc!=cudaSuccess)return rc;
 rc=cudaPointerGetAttributes(&b,hb);if(rc!=cudaSuccess)return rc;
 if(a.type!=cudaMemoryTypeHost||b.type!=cudaMemoryTypeHost||!a.devicePointer||!b.devicePointer)return -2;
 state[l]={static_cast<const word*>(a.devicePointer),static_cast<const word*>(b.devicePointer),da,db,backup,order,inv,work,counts,cap};
 populate<<<dim3(PARTS,cap),THREADS,0,stream>>>(state[l]);
 return (int)cudaGetLastError();
}
extern "C" int pre_enter(int l,const int* ids,int n,int tick,cudaStream_t stream) {
 Params p=state[l];
 if(p.cap<256){
    routes<<<1,256,0,stream>>>(p,ids,n,tick);
    copy_misses<false><<<PARTS*4,THREADS,0,stream>>>(p);
 }
 return (int)cudaGetLastError();
}
extern "C" int pre_index(int l,int* ids,int n,cudaStream_t stream){
 align_ids<<<1,256,0,stream>>>(state[l],ids,n);
 return (int)cudaGetLastError();
}
extern "C" int pre_leave(int l,cudaStream_t stream){
 if(state[l].cap<256)copy_misses<true><<<PARTS*4,THREADS,0,stream>>>(state[l]);
 return (int)cudaGetLastError();
}
// One diagnostic pass. Compare all hot rows plus every row copied into
// a transient slot against the original pinned FP8 data.
__global__ void inspect(Params p,int *errors){
 int r=blockIdx.y, j=blockIdx.x;
 int e=r<p.cap?p.order[r]:-1;
 if(e<0){
    int u=r-p.cap;
    if(u>=p.work[0])return;
    e=p.work[1+u];r=p.inv[e];
 }
 const word *src=j<64?p.ha+e*A:p.hb+e*B;
 word *dst=j<64?p.da+r*A:p.db+r*B;
 int start=(j<64?j:j-64)*1024+threadIdx.x;
 #pragma unroll
 for(int i=0;i<1024;i+=THREADS){
    word x=src[start+i],y=dst[start+i];
    if((x.x^y.x)|(x.y^y.y)|(x.z^y.z)|(x.w^y.w))atomicExch(errors,1);
 }
}
extern "C" int pre_check(int l,int *errors,cudaStream_t stream){
 inspect<<<dim3(PARTS,256),THREADS,0,stream>>>(state[l],errors);
 return (int)cudaGetLastError();
}
