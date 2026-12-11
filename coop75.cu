// Four-warp split-D GQA inspired by sfumato-ai/seppia c1b65fb (#107).
// Native SM75 m16n8k8, vLLM packed positions, physical page table and log2 LSE.
// Each warp owns 64 of the 256 features for a group of eight query heads.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>

namespace sm75 {
using u32 = unsigned;
constexpr int stride = 264;
struct alignas(128) Tile {
    half q[8][stride];
    half k[16][stride], v[16][stride];
    float dot[4][16][9], maximum[8], sum[8], previous[8];
    half prob[8][16];
    int64_t address[16];
};
static_assert(sizeof(Tile) < 32768);

__device__ __forceinline__ void product(float *d, u32 a, u32 b, u32 c) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a),"r"(b),"r"(c));
}
__device__ __forceinline__ u32 pair_at(const half *p) {
    return *reinterpret_cast<const u32*>(p);
}
__device__ __forceinline__ void unpack(const uint8_t *src, half *dst) {
    // Match weicj's byte -> half*2^-8 mapping, including subnormals.
    uint4 bytes = make_uint4(0,0,0,0);
    if (src) bytes = __ldg(reinterpret_cast<const uint4*>(src));
    const u32 words[] = {bytes.x,bytes.y,bytes.z,bytes.w};
    #pragma unroll
    for (int i=0;i<4;i++) {
        u32 x = words[i];
        #pragma unroll
        for (int j=0;j<2;j++) {
            u32 parts = __byte_perm(x,0,j ? 0x4342 : 0x4140);
            u32 fp16 = ((parts & 0x007f007fu)<<7) | ((parts & 0x00800080u)<<8);
            reinterpret_cast<u32*>(dst)[2*i+j] = fp16;
        }
    }
}
struct Args {
    const half *q;
    const uint8_t *k, *v;
    const int *selected, *pages;
    float *out, *lse;
    int qrow,qhead,index_stride,width,page_size,page_count,table_len;
    int block_stride,token_stride;
    float scale, vscale;
};

__global__ void __launch_bounds__(128, 2) coop(Args a) {
    __shared__ Tile tile;
    int tx=threadIdx.x, warp=tx>>5, lane=tx&31;
    int row=blockIdx.x, split=blockIdx.y;
    int group=lane>>2, sub=lane&3;
    int dest=(split*gridDim.x+row)*8;
    const int *selected=a.selected+row*a.index_stride;
    int count=max(0,min(a.width,selected[a.width]));
    int span=((count+gridDim.y-1)/gridDim.y+15)&~15;
    int lo=span*split, hi=min(count,lo+span);
    if(lo>=hi){
        if(tx<8)a.lse[dest+tx]=-INFINITY;
        for(int j=tx;j<8*256;j+=128)a.out[dest*256+j]=0;
        return;
    }
    for(int h=warp;h<8;h+=4) {
        const half *q=a.q+row*a.qrow+h*a.qhead;
        reinterpret_cast<uint4*>(tile.q[h])[lane]=reinterpret_cast<const uint4*>(q)[lane];
    }
    if(tx<8) {
        tile.maximum[tx]=-INFINITY;
        tile.sum[tx]=0;
    }
    float acc[4][4]={};
    for(int begin=lo;begin<hi;begin+=16) {
        if(tx<16) {
            int logical=begin+tx<hi?selected[begin+tx]:-1;
            int64_t physical=-1;
            if(logical>=0 && logical/a.page_size<a.table_len) {
                int page=a.pages[logical/a.page_size];
                if(page>=0 && page<a.page_count)
                    physical=int64_t(page)*a.block_stride+(logical%a.page_size)*a.token_stride;
            }
            tile.address[tx]=physical;
        }
        __syncthreads();
        #pragma unroll
        for(int j=tx;j<256;j+=128) {
            int token=j/16, off=(j%16)*16;
            int64_t location=tile.address[token];
            unpack(location<0?nullptr:a.k+location+off, &tile.k[token][off]);
            unpack(location<0?nullptr:a.v+location+off, &tile.v[token][off]);
        }
        __syncthreads();
        float dot[4]={};
        #pragma unroll
        for(int slice=0;slice<8;slice++) {
            int dim=warp*64+slice*8+2*sub;
            product(dot,pair_at(&tile.k[group][dim]),pair_at(&tile.k[group+8][dim]),
                    pair_at(&tile.q[group][dim]));
        }
        #pragma unroll
        for(int i=0;i<4;i++)
            tile.dot[warp][group+(i/2)*8][2*sub+i%2]=dot[i];
        __syncthreads();
        int key=tx%16, h=tx/16;
        bool valid=tile.address[key]>=0;
        float score=((tile.dot[0][key][h]+tile.dot[1][key][h])+
                     (tile.dot[2][key][h]+tile.dot[3][key][h]))*a.scale;
        float maximum=valid?score:-INFINITY;
        #pragma unroll
        for(int delta=8;delta;delta/=2)
            maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffff,maximum,delta,16));
        float old=tile.maximum[h];
        maximum=fmaxf(old,maximum);
        float ref=maximum==-INFINITY?0.f:maximum;
        float previous=exp2f(old-ref);
        float p=valid?exp2f(score-ref):0.f;
        tile.prob[h][key]=__float2half_rn(p);
        #pragma unroll
        for(int delta=8;delta;delta/=2)p+=__shfl_xor_sync(0xffffffff,p,delta,16);
        if(key==0) {
            tile.previous[h]=previous;
            tile.maximum[h]=maximum;
            tile.sum[h]=fmaf(tile.sum[h],previous,p);
        }
        __syncthreads();
        #pragma unroll
        for(int i=0;i<4;i++) {
            int dim=warp*64+i*16;
            #pragma unroll
            for(int j=0;j<4;j++)acc[i][j]*=tile.previous[2*sub+(j&1)];
            #pragma unroll
            for(int t=0;t<16;t+=8) {
                // V is transposed in shared memory by two 8x8 ldmatrix loads.
                u32 va,vb;
                u32 ptr=__cvta_generic_to_shared(&tile.v[t+(lane&7)][dim+((lane>>3)&1)*8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                             : "=r"(va),"=r"(vb):"r"(ptr));
                product(acc[i],va,vb,pair_at(&tile.prob[group][t+2*sub]));
            }
        }
        __syncthreads();
    }
    if(tx<8)a.lse[dest+tx]=tile.sum[tx]>0?tile.maximum[tx]+log2f(tile.sum[tx]):-INFINITY;
    // Each warp writes its own [heads,64] slab.
    float *slab=reinterpret_cast<float*>(tile.k)+warp*8*64;
    #pragma unroll
    for(int i=0;i<4;i++) {
        #pragma unroll
        for(int j=0;j<4;j++) {
            int head=2*sub+(j%2);
            slab[head*64+i*16+group+(j/2)*8]=acc[i][j];
        }
    }
    __syncwarp();
    for(int j=lane;j<8*64;j+=32) {
        int head=j/64;
        a.out[(dest+head)*256+warp*64+j%64]=tile.sum[head]>0?
            slab[j]*(a.vscale/tile.sum[head]):0.f;
    }
}
}

using namespace sm75;
extern "C" int cooperative(Args *a,int splits,cudaStream_t stream) {
    coop<<<dim3(8,splits),128,0,stream>>>(*a);
    return cudaPeekAtLastError();
}
