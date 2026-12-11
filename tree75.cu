// Best-first seven-edge DFlash2 lattice, following Seppia #107.
// Topological order permits direct parent loads from the eight GDN state slots.
#include <cuda_runtime.h>
#include <stdint.h>
#include <cmath>

namespace sm75tree {
struct Node {
    int path[8];
    int parent, depth, token, candidate, children, ordinal;
    int unused[2];
};
static_assert(sizeof(Node)==16*sizeof(int));

__global__ void build(Node *tree,const int *ids,const float *score,int *draft) {
    __shared__ float frontier[128];
    __shared__ int depth[8], col[8], num[8];
    __shared__ float mass[8];
    __shared__ int choice[4];
    int i=threadIdx.x, lane=i%32;
    frontier[i]=-1;
    if(i<8) {
        num[i]=0;
        tree[i].children=0;
    }
    if(i==0) {
        depth[0]=0; col[0]=0; mass[0]=1;
        tree[0].parent=-1;
        tree[0].depth=tree[0].ordinal=tree[0].candidate=0;
        tree[0].path[0]=0;
    }
    __syncthreads();
    #pragma unroll 1
    for(int node=1;node<8;node++) {
        int u=node-1;
        if(i<16){
            float x=score[(depth[u]*16+col[u])*16+i];
            float high=x;
            for(int step=8;step;step/=2)
                high=fmaxf(high,__shfl_xor_sync(0xffff,high,step,16));
            float w=__expf((x-high)/1.25f);
            float sum=w;
            for(int step=8;step;step/=2)sum+=__shfl_xor_sync(0xffff,sum,step,16);
            frontier[u*16+i]=mass[u]*0.95f*w/fmaxf(sum,1e-30f);
        }
        __syncthreads();
        float value=num[i/16]<4?frontier[i]:-1.f;
        int index=i;
        for(int step=16;step;step/=2) {
            float alt=__shfl_xor_sync(0xffffffff,value,step);
            int other=__shfl_xor_sync(0xffffffff,index,step);
            if(alt>value || (alt==value && other<index)) {value=alt;index=other;}
        }
        if(lane==0)choice[i/32]=value<0?-1:index;
        __syncthreads();
        if(!i) {
            int best=-1;
            for(int w=0;w<4;w++) {
                int c=choice[w];
                if(c>=0 && (best<0 || frontier[c]>frontier[best]))best=c;
            }
            int p=best/16, d=depth[p]+1, k=best%16;
            mass[node]=frontier[best];
            frontier[best]=-1;
            depth[node]=d; col[node]=k;
            Node& n=tree[node];
            n.depth=d; n.parent=p; n.candidate=k;
            n.ordinal=num[p]++;
            tree[p].children=num[p];
            n.token=ids[(d-1)*16+k];
            draft[node-1]=n.token;
            for(int l=0;l<d;l++)n.path[l]=tree[p].path[l];
            n.path[d]=node;
        }
        __syncthreads();
    }
}

// The verifier examines every child of the current parent. Only target argmax
// tokens can leave the kernel. The last one becomes the next root.
__global__ void verify(const Node *tree,const int *target,const int *tokens,
                       int *path,int *out,int *count,int *stats) {
    if(threadIdx.x)return;
    int node=0,n=0,side=0,max_width=0,max_depth=0;
    for(int j=0;j<8;j++){
        path[j]=j;out[j]=-1;
        if(j && tree[j].token!=tokens[j])stats[0]++;
        max_width=max(max_width,tree[j].children);
        max_depth=max(max_depth,tree[j].depth);
    }
    for(int i=0;i<8;i++) {
        path[n]=node;
        out[n++]=target[node];
        int child=-1;
        for(int j=node+1;j<8;j++)
            if(tree[j].parent==node && tokens[j]==target[node])child=j;
        if(child<0)break;
        node=child;
        side+=tree[node].ordinal!=0;
    }
    count[0]=n;
    stats[1]++;
    stats[2]+=n-1;
    stats[3]+=side;
    stats[4]+=side>0;
    stats[5]+=max_width>1;
    stats[6]+=max_depth;
    stats[7+max_width]++;
    stats[12+n-1]++;
}

struct State {
    int64_t src,dst,offsets,cols,stride,bytes,mode;
};
template<typename T>
__device__ void transfer(const State& a, int col,int i,int j) {
    auto index=reinterpret_cast<const int64_t*>(a.offsets);
    int64_t to=index[i], from=a.mode==2?j*a.cols:index[j];
    if(to<0 || from<0 || (j==i && a.mode!=2))return;
    int64_t c=col*a.stride;
    reinterpret_cast<T*>(a.dst)[to+c]=reinterpret_cast<const T*>(a.src)[from+c];
}
// The path is strictly increasing. A thread can compact its own column in
// ascending depth without ever clobbering a future read.
__global__ void compact(const State *states,const int *path,const int *count) {
    const State& a=states[blockIdx.y];
    int col=blockIdx.x*blockDim.x+threadIdx.x;
    if(col>=a.cols)return;
    int n=count[0];
    for(int i=a.mode==1?n-1:0;i<n;i++) {
        int j=path[i];
        if(a.bytes==4)transfer<uint32_t>(a,col,i,j);
        if(a.bytes==2)transfer<uint16_t>(a,col,i,j);
        if(a.bytes==1)transfer<uint8_t>(a,col,i,j);
        if(a.bytes==8)transfer<uint64_t>(a,col,i,j);
    }
}
}
using namespace sm75tree;
extern "C" int propose_tree(Node *tree,const int *ids,const float *scores,int *draft,cudaStream_t stream){
    build<<<1,128,0,stream>>>(tree,ids,scores,draft);
    return cudaPeekAtLastError();
}
extern "C" int walk_tree(const Node *tree,const int *target,const int *tokens,int *path,int *out,
                         int *count,int *stats,cudaStream_t stream){
    verify<<<1,32,0,stream>>>(tree,target,tokens,path,out,count,stats);
    return cudaPeekAtLastError();
}
extern "C" int commit_tree(const State *states,int rows,int cols,const int *path,
                            const int *count,cudaStream_t stream){
    compact<<<dim3((cols+255)/256,rows),256,0,stream>>>(states,path,count);
    return cudaPeekAtLastError();
}
