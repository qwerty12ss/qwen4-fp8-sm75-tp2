// Fill holes left by in-place reordering, from host rows or the projection scratch.
#include <cuda_runtime.h>
using V=uint4;
__global__ void fill(V *dst,const V *src,int width,const int2* map){
  int c=blockIdx.x*1024+threadIdx.x;
  int2 m=map[blockIdx.y];
  #pragma unroll
  for(int i=0;i<1024;i+=256)dst[m.x*width+c+i]=src[m.y*width+c+i];
}
extern "C" int transfer(void* dst,const void* src,int width,const int2* map,int n,cudaStream_t stream){
 if(n<1||n>256||width%16384)return -1;
 cudaPointerAttributes a;
 auto e=cudaPointerGetAttributes(&a,src);if(e!=cudaSuccess)return e;
 if(!a.devicePointer)return -2;
 fill<<<dim3(width/16384,n),256,0,stream>>>(static_cast<V*>(dst),static_cast<const V*>(a.devicePointer),width/16,map);
 return (int)cudaGetLastError();
}
