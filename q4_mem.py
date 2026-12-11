"""Read-only rank-local accounting. No CUDA allocations or flushes in the forward path."""
from collections import Counter
import ctypes as ct
import json, os, re, time, traceback, hashlib
from pathlib import Path
import torch

def inventory(runner):
    cudart=ct.CDLL('libcudart.so.13')
    attrs=cudart.cudaPointerGetAttributes
    attrs.argtypes=[ct.c_void_p,ct.c_void_p]
    attrs.restype=ct.c_int
    seen=set()
    totals=Counter()
    rows=[]
    def add(kind,name,t):
        if not isinstance(t, torch.Tensor) or not t.numel() or t.is_meta:
            return
        storage=t.untyped_storage()
        address=storage.data_ptr()
        if address in seen: return
        seen.add(address)
        if t.is_cuda:
            buf=ct.create_string_buffer(256)
            rc=attrs(buf,ct.c_void_p(address))
            typ='unknown' if rc else {0:'other',1:'host',2:'device',3:'managed'}.get(ct.c_int.from_buffer(buf).value,'other')
        else:
            typ='cpu'
        group='other'
        if kind=='draft':
            group='codebooks' if 'codebook' in name else 'draft'
        elif kind=='kv': group='kv'
        elif 'visual.' in name: group='vision'
        elif 'ngram_embedding' in name: group='ngram'
        elif 'ple.' in name: group='ple_other'
        elif '.routed_experts.' in name:
            group='expert_weights' if name.endswith(('.w13_weight','.w2_weight')) else 'expert_scales'
        elif 'embed_tokens' in name: group='embedding'
        elif 'lm_head' in name: group='lm_head'
        elif 'shared_expert' in name: group='shared_mlp'
        elif '.linear_attn.' in name: group='gdn'
        elif '.self_attn.' in name or '.qsa.' in name: group='qsa'
        elif 'hc_' in name or 'hyper' in name or '_hc.' in name: group='hc'
        elif '.mlp.gate.' in name: group='gate'
        size=storage.nbytes()
        totals[typ+'.'+group]+=size
        rows.append([kind,name,typ,group,size,list(t.shape),str(t.dtype)])
    for kind,model in (('target',runner.model),('draft',runner.speculator.model)):
        for n,t in model.named_parameters(): add(kind,n,t)
        for n,t in model.named_buffers(): add(kind,n,t)
        for n,m in model.named_modules():
            for key,t in vars(m).items():
                if isinstance(t,torch.Tensor): add(kind,n+'.'+key,t)
    for name,t in getattr(runner,'kv_caches_by_layer',{}).items():
        add('kv',name,t)
    return dict(totals=dict(totals),rows=rows)

def capture(runner,phase,detail=False):
    rank=torch.distributed.get_rank()
    out=Path(os.environ['ART_RUN'])
    try:
        stats=torch.cuda.memory_stats()
        free,total=torch.cuda.mem_get_info()
        d=dict(rank=rank,phase=phase,ts=time.time(),free=free,total=total,
               used=total-free,allocated=torch.cuda.memory_allocated(),
               reserved=torch.cuda.memory_reserved(),max_alloc=torch.cuda.max_memory_allocated(),
               max_reserved=torch.cuda.max_memory_reserved(),
               retries=stats.get('num_alloc_retries',0),oom=stats.get('num_ooms',0))
        if phase=='weights' and out.name=='B128':
            arm_exchange(runner)
        if phase=='end' and getattr(runner,'_q4_seen_ar',False):
            a,b,samples=runner._q4_timer
            b.synchronize()
            d['last_exchange_ms']=a.elapsed_time(b)
            d['exchange_ms']=samples
        if detail:
            dst=out/f'inventory-{phase}-{rank}.json'
            inv=inventory(runner)
            dst.write_text(json.dumps(inv))
            d['totals']=inv['totals']
            if phase=='weights':
                # Compare the entire retained prefix against the full-window control.
                d['rope']={}
                for tag,net in [('target',runner.model),('draft',runner.speculator.model)]:
                    for name,t in net.named_buffers():
                        if name.endswith('rotary_emb.cos_sin_cache') and t.ndim==2 and t.shape[0]>=65536:
                            h=hashlib.sha256()
                            rows={}
                            for pos in range(0,len(t),8192):
                                chunk=t[pos:pos+8192].detach().cpu().contiguous()
                                h.update(chunk.view(torch.uint8).numpy())
                                rows[min(len(t),pos+8192)]=h.hexdigest()
                            d['rope'][tag]=dict(name=name,shape=list(t.shape),prefix=rows)
                            break
                selector=runner.speculator.model.model.candidate_selector
                d['selector']={'offset':selector.feature_offset,'width':selector.local_rank_width,
                               'shard':selector.shard_codebooks}
                for key in ('predecessor_codebook','successor_codebook'):
                    host=getattr(selector,key).detach().cpu()
                    d['selector'][key]=[hashlib.sha256(t.contiguous().view(torch.uint8).numpy()).hexdigest()
                                        for t in host.split(128,dim=1)]
            if phase=='graphs':
                pools=Counter()
                for seg in torch.cuda.memory_snapshot():
                    if seg['device']==torch.cuda.current_device():
                        key=str(seg.get('segment_pool_id','unknown'))
                        pools[key+'.reserved']+=seg['total_size']
                        pools[key+'.active']+=seg['active_size']
                d['pools']=dict(pools)
        with (out/f'mem{rank}.jsonl').open('a') as f:
            print(json.dumps(d),file=f)
    except Exception:
        (out/f'mem{rank}.error').write_text(traceback.format_exc())
        traceback.print_exc()

# Diagnostics only. CUDA external events are replayed as graph nodes. No
# wait in the decode loop, and no timing hooks in the deployment patch.
def arm_exchange(runner):
    from vllm.distributed import get_tp_group
    comm=get_tp_group().device_communicator.pynccl_comm
    if not comm or comm.disabled: return
    start=torch.cuda.Event(enable_timing=True,external=True)
    stop=torch.cuda.Event(enable_timing=True,external=True)
    start.record()
    stop.record()
    runner._q4_timer=(start,stop,[])
    original=comm.all_reduce
    def timed(x,*args,**kwargs):
        if x.dtype!=torch.float32 or tuple(x.shape)!=(1,7,16,16):
            return original(x,*args,**kwargs)
        runner._q4_seen_ar=True
        start.record()
        y=original(x,*args,**kwargs)
        stop.record()
        return y
    comm.all_reduce=timed

def poll_exchange(runner):
    if not getattr(runner,'_q4_seen_ar',False):return
    a,b,samples=runner._q4_timer
    if len(samples)>=2048:return
    try:
        if b.query() and a.query():
            t=a.elapsed_time(b)
            if t>0 and t<10: samples.append(t)
    except RuntimeError:
        pass
