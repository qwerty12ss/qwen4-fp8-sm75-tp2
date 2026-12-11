"""Borrow the idle target projection only while the runner discards all intermediate logits."""
import torch
from pathlib import Path
class Borrow:
 def __init__(self,pool,model):
    self.pool=pool
    key,p=next((key,p) for key,p in model.named_parameters() if key.endswith("lm_head.weight"))
    assert p.is_cuda and p.is_contiguous() and p.dtype==torch.float16 and p.nbytes==508559360
    self.head=p.detach()
    self.pin=torch.empty_like(p,device='cpu',pin_memory=True)
    self.pin.copy_(self.head)
    self.index=int(pool.cfg.get('HYBRID_BANK','0'))
    assert self.index not in pool.on_device
    self.views=[]
    self.begin=0
    for name in ('w13_weight','w2_weight'):
        t=pool.banks[self.index][name]
        x=self.head.view(torch.uint8).view(-1)[self.begin:self.begin+t.nbytes].view(t.dtype).reshape(t.shape)
        assert x.data_ptr()==self.head.data_ptr()+self.begin and t.stride()==x.stride()
        self.views.append(x)
        self.begin+=t.nbytes
    assert self.begin==384*2**20
    self.slice=self.head.view(-1)[:self.begin//2]
    self.back=self.pin.view(-1)[:self.begin//2]
    self.active=False
    self.calls=0
    self.skips=0
    self.chunk=int(pool.cfg['BATCH_TOKENS'])
    self.blocks=int(pool.cfg['Q4_INPUT_K'])*1024//self.chunk
    print('FP8 borrow',key,self.index,self.begin,flush=True)
 def enter(self):
    assert not self.active and not self.calls
    from cache_pool import stream,check
    for dst,key in zip(self.views,('w13_weight','w2_weight')):
        src=self.pool.banks[self.index][key]
        check(self.pool.lib.restore_bank(dst.data_ptr(),src.data_ptr(),dst.nbytes,stream()))
    self.pool.prefill[self.index]=self.views
    self.extra=dict(index=0,gate=0)
    self.stream=torch.cuda.current_stream().cuda_stream
    self.slice=self.head.view(-1);self.back=self.pin.view(-1)
    self.active=True
 def end_chunk(self):
    assert self.active
    self.calls+=1
    if self.calls==self.blocks:
        self.slice.copy_(self.back,non_blocking=True)
        self.pool.prefill.pop(self.index)
        self.active=False
 def discard(self,batch):
    assert self.active and self.calls==self.skips+1
    assert batch.num_reqs==1 and batch.num_draft_tokens==0
    assert batch.prefill_len_np[0]==self.chunk*self.blocks
    assert batch.num_computed_prefill_tokens_np[0]==self.chunk*self.skips
    self.skips+=1
 def report(self):
    assert not self.active and self.calls==self.blocks and self.skips==self.blocks-1
    exact=torch.equal(self.head.view(torch.int16).cpu(),self.pin.view(torch.int16))
    assert exact
    return dict(scratch=self.extra,bank=self.index,bytes=self.begin,restored=exact,prefill=self.calls,discarded_logits=self.skips)
