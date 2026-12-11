"""Cooperative FP8 partial attention for the fixed single-request TP2 graph."""
import ctypes as ct
import os
from pathlib import Path
import torch

class Args(ct.Structure):
    _fields_ = [(name,ct.c_void_p) for name in "q k v ids pages out lse".split()]
    _fields_ += [(name,ct.c_int) for name in
                  "qrow qhead stride width page_size page_count page_width block token".split()]
    _fields_ += [("score",ct.c_float), ("value",ct.c_float)]

lib = ct.CDLL(str(Path((Path(__file__).parent/"runtime").read_text().strip())/"libcoop75.so"))
lib.cooperative.argtypes = (ct.POINTER(Args),ct.c_int,ct.c_void_p)
lib.cooperative.restype = ct.c_int
samples = {}

def dispatch(q,k,v,ids,pages,out,lse,scale,value,record=True):
    assert q.dtype==torch.float16 and q.shape==(8,8,256)
    assert k.stride()==v.stride() and k.shape[2:]==(1,256) and k.dtype==v.dtype==torch.uint8
    assert not q.data_ptr()%16 and not q.stride(0)%8 and not q.stride(1)%8
    assert ids.shape==(8,2052) and pages.shape[0]==1 and pages.stride(1)==1
    assert out.is_contiguous() and lse.is_contiguous()
    args=Args(q.data_ptr(),k.data_ptr(),v.data_ptr(),ids.data_ptr(),pages.data_ptr(),
              out.data_ptr(),lse.data_ptr(),q.stride(0),q.stride(1),ids.stride(0),
              ids.shape[1]-1,k.shape[1],k.shape[0],pages.shape[1],k.stride(0),k.stride(1),
              scale*1.4426950408889634,value)
    code=lib.cooperative(ct.byref(args),out.shape[0],torch.cuda.current_stream().cuda_stream)
    if code:
        raise RuntimeError(f"Cooperative kernel failed with CUDA status {code}")
    if record and torch.cuda.is_current_stream_capturing():
        samples[k.data_ptr()] = (q.clone(),k,v,ids.clone(),pages,scale,value)
        print("Captured cooperative SM75 GQA",len(samples),out.shape[0],flush=True)

def validate():
    from vllm.models.qwen4_exp.nvidia.ops.qsa_sm75_paged import _fp8_lut, _load_extension
    assert len(samples)==10,len(samples)
    import statistics
    ext=_load_extension()
    q=next(iter(samples.values()))[0]
    device=q.device
    lut=_fp8_lut(device,False)
    req=torch.zeros(8,dtype=torch.int32,device=device)
    gate=torch.ones_like(q)
    out=torch.empty_like(q)
    partial=torch.empty(16,8,8,256,dtype=torch.float32,device=device)
    lse=torch.empty(16,8,8,dtype=torch.float32,device=device)
    def launch(data,coop):
        q,k,v,ids,pages,scale,value=data
        if coop:
            dispatch(q,k,v,ids,pages,partial,lse,scale,value,False)
        else:
            ext.qsa_attn_wmma_launch(q,k,v,ids,pages,req,partial,lse,out,gate,scale,value,16,False,lut)
    def merge():
        return torch.sum(partial * torch.softmax(lse*0.6931471805599453,0).unsqueeze(-1),0)
    result=[]
    for data in samples.values():
        q,k,v,ids,pages,scale,value=data
        launch(data,True)
        trial=merge()
        launch(data,False)
        last=merge()
        refs=[]
        for row in range(8):
            n=int(ids[row,-1])
            assert 0<n<ids.shape[1]
            logical=ids[row,:n].long()
            logical=logical[logical>=0]
            physical=pages[0,logical//k.shape[1]].long()
            off=logical%k.shape[1]
            def unpack(cache):
                return lut[cache[physical,off,0].long()].float()
            scores=q[row].float() @ unpack(k).T * scale
            refs.append(torch.softmax(scores,-1) @ unpack(v) * value)
        ref=torch.stack(refs)
        def rel(x):
            return float((x-ref).norm()/ref.norm().clamp_min(1e-12))
        high=0
        for row in range(8):
            raw=ids[row,:int(ids[row,-1])].long()
            raw=raw[raw>=0]
            offsets=pages[0,raw//k.shape[1]].long()*k.stride(0)+(raw%k.shape[1])*k.stride(1)
            high=max(high,int(offsets.max()))
        item=dict(max_offset=high,block_stride=k.stride(0),coop=rel(trial),night=rel(last),max_abs=float((trial-ref).abs().max()),
                  finite=bool(trial.isfinite().all()))
        result.append(item)
    # Capture equivalent sets of ten split kernels; the identical gate/merge is excluded.
    timing={}
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.cuda.synchronize()
        for use in (False,True):
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for data in samples.values():
                    launch(data,use)
            for _ in range(4):
                graph.replay()
            times=[]
            for _ in range(9):
                a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                a.record()
                for _ in range(30):
                    graph.replay()
                b.record()
                b.synchronize()
                times.append(a.elapsed_time(b)/30)
            timing["coop" if use else "night"]=statistics.median(times)
    return dict(layers=result,ms_per_ten=timing)
