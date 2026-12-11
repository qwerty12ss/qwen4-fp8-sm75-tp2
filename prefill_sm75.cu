// Single-sequence paged prefill indexer, FP16 inputs, FP32 scores.
// One 64-compressed-key by 16-query tile. Pages are multiples of 64.
// The two paths share output logic but differ in operand reuse.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <stdint.h>
namespace m=nvcuda::wmma;
template<int ORDER>
__device__ __forceinline__ float sum_relu(float4 f) {
 float a=fmaxf(0.f,f.x), b=fmaxf(0.f,f.y), c=fmaxf(0.f,f.z), d=fmaxf(0.f,f.w);
 if(ORDER==0)return (a+b)+(c+d);
 if(ORDER==1)return (a+c)+(b+d);
 return ((a+b)+c)+d;
}
template<int SHARED,int ORDER>
__global__ void prefill(const half* __restrict__ q,const half* __restrict__ k,
    const int* __restrict__ table,const int* __restrict__ vis,
    float* __restrict__ out,int rows,int stride,int kb,int page){
 int x=blockIdx.x*64;
 int y=blockIdx.y*16;
 int w=threadIdx.x/32,lane=threadIdx.x&31;
 if(x>=vis[min(y+15,rows-1)])return;
 constexpr int LD=136;
 constexpr int SLOT=32*40;
 __shared__ __align__(32) half shm[(SHARED==2)?2*64*LD:4*2*SLOT];
 int physical=table[x/page];
 const half* a=k+(int64_t)physical*kb+(x%page)*128;
 const half* b=q+y*512;
 if constexpr(SHARED>=1) {
   #pragma unroll
   for(int i=threadIdx.x;i<64*16;i+=128){
      int r=i/16,c=(i%16)*8;
      *reinterpret_cast<uint4*>(shm+r*LD+c)=*reinterpret_cast<const uint4*>(a+128*r+c);
      if constexpr(SHARED>=2){
          uint4 row=make_uint4(0,0,0,0);
          if(y+r/4<rows)row=*reinterpret_cast<const uint4*>(b+r*128+c);
          *reinterpret_cast<uint4*>(shm+64*LD+r*LD+c)=row;
      }
   }
   __syncthreads();
 }
 int kr=(w%2)*32,qr=(w/2)*32;
 constexpr int la=SHARED?LD:128,lb=SHARED>=2?LD:128;
 const half* aa=SHARED?shm:a;
 const half* bb=SHARED>=2?shm+64*LD:b;
 m::fragment<m::accumulator,16,16,16,float> acc[2][2];
 #pragma unroll
 for(int i=0;i<2;i++){
   #pragma unroll
   for(int j=0;j<2;j++)m::fill_fragment(acc[i][j],0.f);
 }
 #pragma unroll
 for(int t=0;t<128;t+=16) {
   m::fragment<m::matrix_a,16,16,16,half,m::row_major> key[2];
   m::fragment<m::matrix_b,16,16,16,half,m::col_major> query[2];
   #pragma unroll
   for(int i=0;i<2;i++){
      m::load_matrix_sync(key[i],aa+(kr+i*16)*la+t,la);
      m::load_matrix_sync(query[i],bb+(qr+i*16)*lb+t,lb);
   }
   #pragma unroll
   for(int i=0;i<2;i++){
      #pragma unroll
      for(int j=0;j<2;j++)m::mma_sync(acc[i][j],key[i],query[j],acc[i][j]);
   }
 }
 if constexpr(SHARED>=1)__syncthreads();
 float* dst=reinterpret_cast<float*>(shm)+w*SLOT;
 #pragma unroll
 for(int i=0;i<2;i++){
   #pragma unroll
   for(int j=0;j<2;j++)m::store_matrix_sync(dst+i*16*40+j*16,acc[i][j],40,m::mem_row_major);
 }
 __syncwarp();
 int col=x+kr+lane;
 #pragma unroll
 for(int j=0;j<8;j++){
   int r=y+qr/4+j;
   float z=sum_relu<ORDER>(*reinterpret_cast<float4*>(dst+lane*40+j*4));
   if(r<rows && col<vis[r])out[r*stride+col]=z;
 }
}
extern "C" int run_prefill(const half* q,const half* k,const int* t,const int* v,float* out,int rows,int width,int kb,int pg,int mode,int order,cudaStream_t s){
 if(pg%64 || kb%8 || width%64 || rows%16 || !rows)return -1;
 dim3 grid(width/64,rows/16);
 #define START(A,B) prefill<A,B><<<grid,128,0,s>>>(q,k,t,v,out,rows,width,kb,pg)
 #define RUN(A) if(order==0){START(A,0);}else if(order==1){START(A,1);}else{START(A,2);}
 if(mode==2){RUN(2)}else if(mode==1){RUN(1)}else{RUN(0)}
 return (int)cudaGetLastError();
}
