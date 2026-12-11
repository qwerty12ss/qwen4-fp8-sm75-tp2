"""Compact hot rows for prefill. The decode layout and graph remain independent."""
from pathlib import Path
import json,torch,ctypes as c
import numpy as np
from cache_pool import stream,check
here=Path(__file__).resolve().parent
def placement(capacity,full):
    import os
    k=int(os.environ['Q4_INPUT_K'])
    profile=json.loads((here/'profiles'/f'{k}.json').read_text())['prefill']
    assert full==profile['full'] and sum(profile['cap'])==capacity+256
    return profile['cap'], np.asarray(profile['order'],dtype=np.int32)
class Prepool:
 def __init__(self,pool,borrow,chunks):
    assert borrow and pool.stage is None and pool.helper is None and borrow.index!=39
    self.p=pool
    self.chunks=chunks
    self.calls=[0]*40
    self.full=borrow.index
    self.cap,order=placement(pool.slots,self.full)
    self.order=torch.tensor(order,dtype=torch.int32,device='cuda')
    self.inv=torch.tensor(np.argsort(order,axis=1),dtype=torch.int32,device='cuda')
    self.gemm={};idx=0
    for l,n in enumerate(self.cap):
        if l==self.full:continue
        self.gemm[l]=tuple(a[idx:idx+256] for a in pool.pool)
        assert all(a.shape[0]==256 for a in self.gemm[l])
        idx+=n
    assert idx==pool.slots
    self.work=torch.empty(68,dtype=torch.int32,device='cuda')
    self.counts=torch.zeros((40,chunks),dtype=torch.int32,device='cuda')
    self.errors=torch.zeros(40,dtype=torch.int32,device='cuda')
    self.backup=borrow.head.view(-1).view(torch.uint8)[borrow.begin:]
    assert self.backup.numel()>=96*2**20
    # Use the tail of the same projection for at most 64 evicted rows.
    borrow.slice=borrow.head.view(-1);borrow.back=borrow.pin.view(-1)
    self.adaptive=pool.cfg.get("HYBRID_EVOLVE")=="1"
    filename='libmove.so' if self.adaptive else 'libprecache.so'
    self.lib=c.CDLL(str(Path((here/'runtime').read_text().strip())/filename))
    P,I=c.c_void_p,c.c_int
    for f,args in dict(pre_register=[I,I]+[P]*10,pre_enter=[I,P,I,I,P],pre_index=[I,P,I,P],pre_leave=[I,P],pre_check=[I,P,P]).items():
        fn=getattr(self.lib,f);fn.argtypes=args;fn.restype=I
    if self.adaptive:
        from evolve import initials
        self.scores=torch.tensor(initials(),device='cuda',dtype=torch.int32)
        self.pairs=torch.empty((40,9),device='cuda',dtype=torch.int32)
        self.moves=torch.zeros_like(self.counts)
        self.lib.pre_policy.argtypes=[I]+[P]*5
        self.lib.pre_move_enter.argtypes=[I,P,I,I,P]
        self.lib.pre_move_leave.argtypes=[I,P]
        self.lib.pre_enter=self.lib.pre_move_enter
        self.lib.pre_leave=self.lib.pre_move_leave
    self.verify=pool.cfg.get('HYBRID_CHECK_CACHE')=='1'
    self.live=False
    (pool.root/f'prelayout{pool.rank}.json').write_text(json.dumps(dict(cap=self.cap,order=order.tolist(),full=self.full)))
 def enter(self):
    p=self.p
    for l,(x,y) in self.gemm.items():
        a,b=[p.banks[l][key] for key in ('w13_weight','w2_weight')]
        assert a.nbytes==256*2**20 and b.nbytes==128*2**20
        ptrs=[a,b,x,y,self.backup,self.order[l],self.inv[l],self.work,self.counts[l]]
        check(self.lib.pre_register(l,self.cap[l],*[t.data_ptr() for t in ptrs],stream()))
        for name in ('w13_weight_scale','w2_weight_scale'):
            t=p.banks[l][name]
            tmp=p.plane_tmp[:t.nbytes].view(t.dtype).view(t.shape)
            torch.index_select(t,0,self.order[l],out=tmp)
            t.copy_(tmp)
        if self.adaptive:
            quant=[p.banks[l][name] for name in ('w13_weight_scale','w2_weight_scale')]
            assert [t.nbytes//256 for t in quant]==[16384,8192]
            check(self.lib.pre_policy(l,*[v.data_ptr() for v in [self.scores[l],self.pairs[l],self.moves[l],*quant]]))
    self.live=True
    print('Prefill FP8 hot rows',sum(self.cap),min(self.cap),self.verify,flush=True)
 def before(self,l,ids):
    tick=self.calls[l]
    assert tick<self.chunks and ids.is_contiguous() and ids.dtype==torch.int32
    check(self.lib.pre_enter(l,ids.data_ptr(),ids.numel(),tick,stream()))
    if self.verify and tick==min(4,self.chunks-1):
        check(self.lib.pre_check(l,self.errors[l].data_ptr(),stream()))
    self.calls[l]+=1
    return (40+l,*self.gemm[l])
 def align(self,l,first,second):
    done=set()
    for kw in (first,second):
        ids=kw['expert_ids']
        if ids.data_ptr() in done:continue
        assert ids.is_contiguous() and ids.dtype==torch.int32
        check(self.lib.pre_index(l,ids.data_ptr(),ids.numel(),stream()))
        done.add(ids.data_ptr())
 def after(self,l):
    check(self.lib.pre_leave(l,stream()))
 def end(self):
    assert all(v==self.chunks for l,v in enumerate(self.calls) if l!=self.full)
    self.live=False
    if self.adaptive:
        # Verify the live order and its inverse, plus all permuted scale bytes.
        p=self.p
        order=self.order.cpu().long()
        assert torch.equal(self.inv.cpu().long(),torch.argsort(order,dim=1))
        for l in self.gemm:
            for name in ('w13_weight_scale','w2_weight_scale'):
                target=p.banks[l][name]
                src=p.scales[l,name]
                true=torch.index_select(src,0,order[l])
                assert torch.equal(true.view(torch.uint8),target.cpu().view(torch.uint8))
        np.save(p.root/f'pre_moves{p.rank}.npy', self.moves.cpu().numpy())
    # Restore canonical packed ordering and all scales before normal decode seeding.
    self.p.restore(weights=self.p.transfer is None)
 def report(self):
    errors=self.errors.tolist()
    assert not any(errors)
    counts=self.counts.cpu().numpy()
    np.save(self.p.root/f'pre_misses{self.p.rank}.npy',counts)
    return dict(adaptive=self.adaptive,moves=int(self.moves.sum()) if self.adaptive else 0,slots=sum(self.cap),misses=int(counts.sum()),blocks=self.chunks,copy_gib=float(counts.sum()*1.5/1024),byte_checked=self.verify,errors=sum(errors))
