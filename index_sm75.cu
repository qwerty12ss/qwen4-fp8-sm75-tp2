// Turing FP16 paged index scoring. Each warp reads 16 compressed rows from
// one physical page. Full dot products and activation reduction in float.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <stdint.h>
namespace m=nvcuda::wmma;
template<int ORDER>
__device__ float relu4(float4 f) {
 float a=fmaxf(0.f,f.x), b=fmaxf(0.f,f.y), c=fmaxf(0.f,f.z), d=fmaxf(0.f,f.w);
 if(ORDER==0)return (a+b)+(c+d);
 if(ORDER==1)return (a+c)+(b+d);
 return ((a+b)+c)+d;
}
template<int WARPS,int ORDER>
__global__ void pagewm(const half* q,const half* k,const int* table,const int* vis,float* out,int stride,int qr,int qh,int kb,int page){
 int w=threadIdx.x/32, lane=threadIdx.x&31;
 int first=(blockIdx.x*WARPS+w)*16;
 if(first>=vis[7])return;
 // 16 is a divisor of the page size. A final partial tile reads only its allocated page.
 int pp=table[first/page];
 const half* a=k+(int64_t)pp*kb+(first%page)*128;
 __shared__ __align__(32) float y[WARPS][16][40];
 m::fragment<m::accumulator,16,16,16,float> acc[2];
 m::fill_fragment(acc[0],0.f);m::fill_fragment(acc[1],0.f);
 #pragma unroll
 for(int i=0;i<128;i+=16){
    m::fragment<m::matrix_a,16,16,16,half,m::row_major> x;
    m::load_matrix_sync(x,a+i,128);
    #pragma unroll
    for(int j=0;j<2;++j){
        m::fragment<m::matrix_b,16,16,16,half,m::col_major> b;
        m::load_matrix_sync(b,q+j*4*qr+i,qh);
        m::mma_sync(acc[j],x,b,acc[j]);
    }
 }
 #pragma unroll
 for(int j=0;j<2;++j)m::store_matrix_sync(&y[w][0][j*16],acc[j],40,m::mem_row_major);
 __syncwarp();
 int r=lane&15;
 #pragma unroll
 for(int u=0;u<4;u++){
    int col=u*2+(lane>>4);
    float t=relu4<ORDER>(*reinterpret_cast<float4*>(&y[w][r][col*4]));
    if(first+r<vis[col])out[col*stride+first+r]=t;
 }
}
extern "C" int run_page(const half* q,const half* k,const int* t,const int* v,float* out,int width,int qr,int qh,int kb,int pg,int w,int order,cudaStream_t s){
 if(pg%16 || qr!=qh*4 || qr%8 || qh%8 || kb%8 || width%16)return -1;
 #define LAUNCH(W,O) pagewm<W,O><<<(width+16*W-1)/(16*W),W*32,0,s>>>(q,k,t,v,out,width,qr,qh,kb,pg)
 #define PICK(W) if(order==0){LAUNCH(W,0);}else if(order==1){LAUNCH(W,1);}else{LAUNCH(W,2);}
 if(w==2){PICK(2)}else if(w==4){PICK(4)}else if(w==8){PICK(8)}else{PICK(1)}
 return (int)cudaGetLastError();
}
