"""Fold paged lookup, index matmul, rectification and head reduction into one launch."""
from pathlib import Path
import ctypes as c
import torch,os,json
rt=Path((Path(__file__).resolve().parent/'runtime').read_text().strip())
so=c.CDLL(str(rt/'libprefill.so'))
so.run_prefill.argtypes=[c.c_void_p]*5+[c.c_int]*6+[c.c_void_p]
so.run_prefill.restype=c.c_int
calls=0
tests=[]
order=None
mode=int(os.getenv("HYBRID_FUSED","0"))
barred=False
if int(os.getenv("HYBRID_FUSED","0"))>=3 or os.getenv("HYBRID_LAYOUTS")=="1":
    alt=c.CDLL(str(rt/'liblayouts.so'))
    alt.run_prefill.argtypes=so.run_prefill.argtypes
    alt.run_prefill.restype=so.run_prefill.restype
def apply(q,k,t,v,z,how,layout=None):
    opt=mode if layout is None else layout
    lib=alt if opt>=3 else so
    code=lib.run_prefill(q.data_ptr(),k.data_ptr(),t.data_ptr(),v.data_ptr(),z.data_ptr(),
            z.shape[0],z.shape[1],k.stride(0),k.shape[1],opt,how,torch.cuda.current_stream().cuda_stream)
    assert code==0,code
def valid(q,k,t,v,width):
    return (not barred and q.shape[1:]==(4,128) and q.is_contiguous() and q.shape[0]%32==0 and
        t.shape[0]==1 and q.dtype==k.dtype==torch.float16 and t.dtype==v.dtype==torch.int32 and
        k.stride(1)==128 and k.stride(-1)==1 and k.shape[1]%64==width%64==0 and v.stride(0)==t.stride(-1)==1 and
        all(x.data_ptr()%32==0 for x in (q,k)))
def test(q,k,t,v,ws,start,width,iteration):
    global order,barred
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as ref
    r=16
    visible=v.tolist()
    # Match original cuBLAS rows and columns for the tile. A cropped
    # matmul can change the selected reduction algorithm.
    logical=min(len(q)//2,ws.numel()//width)
    full=ws[:logical*width].view(logical,width)
    ref._prefill_logits_cublas(q,k,t,[0,len(q)],visible,full,start,start+logical)
    logits=full[:r]
    a=logits.clone()
    for i in range(r):a[i,visible[i+start]:].zero_()
    w=torch.empty(ref._TOPK_WORKSPACE_BYTES,device=q.device,dtype=torch.uint8)
    def pick(x):
        out=t.new_empty((r,512))
        ref._topk(x,v[start:start+r],2048,4,out,w)
        return out.cpu().tolist()
    base=pick(a)
    stats=[]
    for opt in ([order] if order is not None else [2,0,1]):
        logits.zero_()
        apply(q[start:start+r],k,t,v[start:start+r],logits,opt)
        alt=pick(logits)
        diff=int((a!=logits).sum())
        delta=float((a-logits).abs().max())
        lost=sum(512-len(set(x)&set(y)) for x,y in zip(base,alt))
        reordered=sum(sum(m!=n for m,n in zip(x,y)) for x,y in zip(base,alt))
        stats.append([opt,diff,delta,lost,reordered])
    best=min(stats,key=lambda x:(x[3],x[1],x[2],x[4]))
    if order is None:order=best[0]
    # The strictly checked mode keeps the stock path if even one score differs.
    if best[1] and os.getenv('HYBRID_STRICT','1')=='1':barred=True
    if not best[2]<0.001 or best[3]>1:barred=True
    tests.append(dict(chunk=iteration,cols=width,query=start,stats=stats,best=best,disabled=barred))
    if os.getenv("HYBRID_LAYOUTS")=="1":
        # Deliberately not used in throughput-only samples. Restore the workspace
        # by running the real pass afterwards. Test rows are all on this TP rank.
        n=min(len(q)//2,ws.numel()//width)//16*16
        wide=ws[:n*width].view(n,width)
        cos=[]
        for opt in (2,1,0,3,4,5,6,7,8,2):
            logits.zero_()
            apply(q[start:start+r],k,t,v[start:start+r],logits,order,opt)
            if not torch.equal(logits,a):
                cos.append([opt,None,float((logits-a).abs().max())])
                continue
            def invoke():
                apply(q[start:start+n],k,t,v[start:start+n],wide,order,opt)
            invoke()
            ticks=[torch.cuda.Event(enable_timing=True) for _ in range(9)]
            for cu in ticks:
                cu.record()
                invoke()
            torch.cuda.synchronize()
            samples=sorted(ticks[i].elapsed_time(ticks[i+1])*1000 for i in range(8))
            cos.append([opt,round(sum(samples[2:6])/4,2),0])
        tests[-1].update(bench=cos,bench_rows=n)
        print("Layouts",n,cos,flush=True)
    print("Checked 16 QSA rows",iteration,width,stats,barred,flush=True)
def prepare(q,k,t,v,ws,start,width):
    global calls
    import k7_routes
    if k7_routes.tag is None:return False
    step=k7_routes.other.get(f'{k7_routes.CHUNK}/{k7_routes.CHUNK}/0',0)+1
    if not calls:print('Fused QSA candidate',mode,q.shape,q.stride(),k.shape,k.stride(),t.dtype,v.dtype,flush=True)
    if not valid(q,k,t,v,width):return False
    if not calls or (step in (k7_routes.COUNT//2,k7_routes.COUNT) and tests[-1]['chunk']!=step):
        test(q,k,t,v,ws,start,width,step)
    calls+=1
    return not barred
def report():
    return dict(mode=mode,order=order,calls=calls,checks=tests,disabled=barred)
