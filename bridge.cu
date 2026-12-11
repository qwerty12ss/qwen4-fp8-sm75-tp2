// Local, single-sequence weicj adapter for the original Seppia kernels (see seppia/LICENSE).
#include "kernels/moe/cache.h"
#include <cstdio>
#include <exception>
#include <cstdint>
namespace c=seppia::kernels::moe::cache;
static c::Table tables[40];
#define HANDLE catch(const std::exception &ex) {std::fprintf(stderr,"K7 cache: %s\n",ex.what());return -1;} catch(...){return -2;}
__global__ void clear_table(c::Table t) {
 int i=threadIdx.x;
 if(i<t.experts) t.expert_slot[i]=-1;
 if(i<t.slots){t.slot_expert[i]=-1;t.slot_stamp[i]=0;}
 if(i<4)t.ctl[i]=i==3?t.slots:0;
 if(!i)*t.stats=c::Stats{};
}
extern "C" int make_table(int l,void* base,int slots,cudaStream_t stream) try {
 if(l<0||l>=40||slots<64||slots>256||c::bytes(256,slots)>8192)return -3;
 tables[l]=c::bind(base,256,slots);
 clear_table<<<1,256,0,stream>>>(tables[l]);
 return (int)cudaGetLastError();
} HANDLE
extern "C" int register_plane(int l,void* src,void* dst,size_t stride) {
 if(l<0||l>=40||!src||!dst||!stride||((uintptr_t(src)|uintptr_t(dst)|stride)&15))return -4;
 auto& t=tables[l];if(t.plane_count>=4)return -5;
 cudaPointerAttributes a,b;
 auto err=cudaPointerGetAttributes(&a,src);if(err!=cudaSuccess)return err;
 err=cudaPointerGetAttributes(&b,dst);if(err!=cudaSuccess)return err;
 if(a.type!=cudaMemoryTypeHost||!a.devicePointer||b.type!=cudaMemoryTypeDevice)return -6;
 t.planes[t.plane_count++]={static_cast<const std::byte*>(a.devicePointer),static_cast<std::byte*>(dst),stride};
 return 0;
}
extern "C" int reset_tables(cudaStream_t s){
 for(const auto& t:tables)clear_table<<<1,256,0,s>>>(t);
 return (int)cudaGetLastError();
}
extern "C" int apply_cache(int l,const int32_t* ids,int32_t* mapped,cudaStream_t stream) try {
 if(l<0||l>=40||tables[l].plane_count!=4)return -7;
 c::remap(tables[l],ids,64,mapped,stream);
 c::fill(tables[l],68,stream);
 return 0;
} HANDLE
extern "C" int read_counters(c::Stats* out,cudaStream_t s){
 for(int i=0;i<40;i++){
  auto rc=cudaMemcpyAsync(out+i,tables[i].stats,sizeof(c::Stats),cudaMemcpyDeviceToHost,s);
  if(rc!=cudaSuccess)return rc;
 }
 return cudaStreamSynchronize(s);
}
// Out of band check of every live slot, both packed projections and both scales.
__global__ void verify(c::Table t,int *errors) {
 int slot=blockIdx.x;
 const int e=t.slot_expert[slot];
 if(e<0)return;
 if(e>=256||t.expert_slot[e]!=slot){if(!threadIdx.x)atomicAdd(errors,1);return;}
 for(int j=0;j<t.plane_count;++j){
  const auto& p=t.planes[j]; auto src=(const uint4*)(p.src+e*p.stride_bytes);
  auto dst=(const uint4*)(p.dst+slot*p.stride_bytes);
  for(int i=threadIdx.x;i<(int)(p.stride_bytes/16);i+=blockDim.x){
   uint4 a=src[i],b=dst[i];
   if(a.x!=b.x||a.y!=b.y||a.z!=b.z||a.w!=b.w)atomicAdd(errors+1+j,1);
  }
 }
}
extern "C" int verify_tables(int *errors,cudaStream_t s){
 for(auto t:tables)verify<<<t.slots,256,0,s>>>(t,errors);
 return cudaGetLastError();
}
// Restore dense layers in prefill order from their pinned, Humming-packed copies.
extern "C" int restore_bank(void* dst,const void* src,size_t bytes,cudaStream_t s){
 return cudaMemcpyAsync(dst,src,bytes,cudaMemcpyDefault,s);
}
// Keep the exact logical ordering of Humming's aligned tiles. Only remap
// their expert offsets after vLLM has generated the token permutation.
__global__ void map_tiles(const int* lut,int *ids,int n,int off){
 for(int i=threadIdx.x;i<n;i+=blockDim.x){
  const int e=ids[i];
  if((unsigned)e<256u) {
   const int slot=lut[e];
   ids[i]=(slot<0)?-1:slot+off;
  }
 }
}
extern "C" int map_aligned(int l,int* ids,int n,int off,cudaStream_t stream){
 if(l<0||l>=40||off<0||off+tables[l].slots>256||n<1||!ids)return -9;
 map_tiles<<<1,128,0,stream>>>(tables[l].expert_slot,ids,n,off);
 return cudaGetLastError();
}
// In-place transfer between dense prefill layout and compact decode layout.
// Each block owns disjoint vector lanes of one chain. A cycle preserves its
// first old value in a register. No scratch bank and no host weight reads.
__global__ void move_paths(uint4* x,const int* plan,int width){
 const int start=plan[blockIdx.y],end=plan[blockIdx.y+1];
 const int col=blockIdx.x*blockDim.x+threadIdx.x;
 if(col>=width)return;
 int dst=plan[start],first=dst;
 uint4 saved=x[(size_t)dst*width+col];
 for(int j=start+1;j<end;j++){
  int src=plan[j];
  uint4 v=src==first?saved:x[(size_t)src*width+col];
  x[(size_t)dst*width+col]=v;
  dst=src;
 }
}
extern "C" int compact(void* x,int* plan,int n,int row_bytes,cudaStream_t s){
 if(n==0)return 0;
 if(n>65535||row_bytes%16||!x||!plan)return -11;
 int width=row_bytes/16;
 move_paths<<<dim3((width+255)/256,n),256,0,s>>>((uint4*)x,plan,width);
 return cudaGetLastError();
}
__global__ void install_seed(c::Table t,const int* order){
 int i=threadIdx.x;
 if(i<t.slots){
  int e=order[i];t.expert_slot[e]=i;t.slot_expert[i]=e;t.slot_stamp[i]=0;
 }
}
extern "C" int set_seed(int layer,const int* order,cudaStream_t s){
 install_seed<<<1,256,0,s>>>(tables[layer],order);
 return cudaGetLastError();
}
