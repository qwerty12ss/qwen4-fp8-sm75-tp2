"""Move reused FP8 rows directly from prefill layout to the new K7 layout."""
from pathlib import Path
import ctypes as c,json,torch
from cache_pool import stream,check
here=Path(__file__).resolve().parent
class Transfer:
 def __init__(self,p):
    self.borrow=int(p.cfg.get('HYBRID_BANK','0'))
    assert p.cfg['HYBRID_BORROW']=='1' and p.cfg.get('HYBRID_EVOLVE','0')=='0'
    assert self.borrow not in p.on_device
    source=[{} for _ in range(40)]
    if p.cfg.get('HYBRID_PREPOOL')=='1':
        from prepool import placement
        cap,order=placement(p.slots,self.borrow)
        offset=0
        for l in range(40):
            if l==self.borrow:continue
            source[l]={int(e):offset+i for i,e in enumerate(order[l,:cap[l]])}
            offset+=cap[l]
        assert offset==p.slots
    else:
        for i,l in enumerate(p.on_device):source[l]={e:i*256+e for e in range(256)}
    self.rows={}
    self.translate={}
    self.count=0
    p.layout['handoff']=True
    for l,n in enumerate(p.layout['cap']):
        ids=p.layout['seed'][l]
        p.layout['seed'][l]=ids
        fill=[[i,e] for i,e in enumerate(ids) if e not in source[l]]
        if fill:
            self.rows[l]=torch.tensor(fill,dtype=torch.int32,device='cuda')
            if l!=self.borrow:self.count+=len(fill)
    self.src=source
    self.lib=c.CDLL(str(Path((here/'runtime').read_text().strip())/'libtransfer.so'))
    self.lib.transfer.argtypes=[c.c_void_p,c.c_void_p,c.c_int,c.c_void_p,c.c_int,c.c_void_p]
    self.lib.transfer.restype=c.c_int
    p.layout['host_loads']=self.count
    p.layout['projection_seeds']=len(self.rows[self.borrow])
    print('Prefill to K7, extra rows per rank',self.count,flush=True)
 def fill(self,p):
    for l,rows in self.rows.items():
        for j,key in enumerate(['w13_weight','w2_weight']):
            src=p.prefill[l][j] if l==self.borrow else p.banks[l][key]
            dst=p.decode[l][j]
            assert src.stride(0)==dst.stride(0)
            check(self.lib.transfer(dst.data_ptr(),src.data_ptr(),src.stride(0)*src.element_size(),rows.data_ptr(),len(rows),stream()))
