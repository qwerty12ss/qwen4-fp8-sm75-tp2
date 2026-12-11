"""Two views of the original per-rank FP8 allocation. One request at a time, no chunked decode interleaving."""
import ctypes as c
import json
from pathlib import Path
import torch

def stream():return torch.cuda.current_stream().cuda_stream
def check(rc):
 if rc: raise RuntimeError(f'Seppia SM75 bridge returned {rc}')
class Pool:
 def __init__(self,banks,root,rank,model):
  self.root=root
  self.banks=banks
  self.rank=rank
  here=Path(__file__).resolve().parents[1]
  self.lib=lib=c.CDLL(str(Path((here/'runtime').read_text().strip())/'libstage.so'))
  ptr=c.c_void_p; i=c.c_int
  for name,args in dict(compact=[ptr,ptr,i,i,ptr],set_seed=[i,ptr,ptr],map_aligned=[i,ptr,i,i,ptr],restore_bank=[ptr,ptr,c.c_size_t,ptr],make_table=[i,ptr,i,ptr],register_plane=[i,ptr,ptr,c.c_size_t],reset_tables=[ptr],apply_cache=[i,ptr,ptr,ptr],read_counters=[ptr,ptr],verify_tables=[ptr,ptr]).items():
   fn=getattr(lib,name);fn.argtypes=args;fn.restype=i
  self.meta=torch.empty((40,8192),dtype=torch.uint8,device='cuda')
  self.mapped=torch.empty((40,8,8),dtype=torch.int32,device='cuda')
  self.counts=torch.empty((40,2),dtype=torch.int64,device='cpu',pin_memory=True)
  self.errors=torch.empty(5,dtype=torch.int32,device='cuda')
  self.decode={};self.gemm={};self.offset={};self.prefill={};self.scales={}; self.on_device=[]
  k=int(json.loads((root/'env.json').read_text())['Q4_INPUT_K'])
  profile=json.loads((here/'profiles'/f'{k}.json').read_text())
  self.on_device=profile['decode']['resident']
  assert len(self.on_device)=={256:38,512:34}[k]
  self.cfg=json.loads((root/'env.json').read_text())
  self.embedding_uva=self.cfg.get('HYBRID_EMBED')=='1'
  if self.embedding_uva and self.cfg.get('HYBRID_EXTRA','1')=='1':
   self.on_device.append(max(set(range(40))-set(self.on_device)))
   self.on_device.sort()
  import warm
  more=int(self.cfg.get("HYBRID_ROWS",0))
  if more:
   assert 0<more<256 and self.cfg.get("HYBRID_PREPOOL")=="1" and self.cfg.get("HYBRID_HANDOFF")=="1"
  self.layout=profile['decode']
  assert self.layout['more']==more and len(self.layout['seed'])==40
  self.slots=sum(self.layout["cap"])
  assert self.slots+256<=10240
  self.transfer=None
  if self.cfg.get("HYBRID_HANDOFF")=="1":
   from transfer import Transfer
   self.transfer=Transfer(self)
  self.npath,plan=warm.paths(self.layout,self.transfer.src if self.transfer else None)
  self.plan=torch.tensor(plan,dtype=torch.int32,device='cuda')
  self.order={l:torch.tensor(self.layout['seed'][l],device='cuda',dtype=torch.int32) for l in range(40) if self.layout["seed"][l]}
  self.plane_tmp=torch.empty(4*1024**2,device='cuda',dtype=torch.uint8)
  self.stamp=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
  self.hot=None
  self.ready=False
  (root/f'layout{rank}.json').write_text(json.dumps(self.layout))
  rows=self.slots
  self.stage_cap=int(self.cfg.get('HYBRID_STAGE','0'))
  def alloc(p):
   return torch.empty((rows+self.stage_cap,*p.shape[1:]),dtype=p.dtype,device='cuda')
  import gc
  gc.collect()
  torch.cuda.synchronize()
  torch.cuda.empty_cache()
  def mem():
   snap=torch.cuda.memory_stats()
   return {k:int(snap[k]) for k in ('allocated_bytes.all.current','reserved_bytes.all.current','inactive_split_bytes.all.current','active_bytes.all.current')}
  before=mem()
  print('K7 memory',rank,before,'embedding_uva',self.embedding_uva,flush=True)
  self.pool=tuple(alloc(banks[0][key]) for key in ('w13_weight','w2_weight'))
  for k,l in enumerate(self.on_device):self.prefill[l]=tuple(p[k*256:(k+1)*256] for p in self.pool)
  start=0
  for l in range(40):
   bank=banks[l]
   n=self.layout['cap'][l]
   check(lib.make_table(l,self.meta[l].data_ptr(),n,stream()))
   self.decode[l]=tuple(p[start:start+n] for p in self.pool)
   # Humming checks the physical number of rows against its compiled 256.
   # Bind a real 256-row contiguous view within the allocation. Only the
   # owned interval can be indexed by the remap. The final view ends at
   # the allocation boundary, so its live IDs are shifted up by 256 minus the final layer capacity.
   base=min(start,rows-256)
   self.offset[l]=off=start-base
   self.gemm[l]=tuple(p[base:base+256] for p in self.pool)
   assert 0<=off<=256-n and all(v[off].data_ptr()==d.data_ptr() for v,d in zip(self.gemm[l],self.decode[l]))
   start+=n
   for j,key in enumerate(('w13_weight','w2_weight','w13_weight_scale','w2_weight_scale')):
    orig=bank[key]
    assert orig.shape[0]==256 and orig.is_contiguous() and orig.is_cuda
    if j<2:
     src,dst=orig,self.decode[l][j]
    else:
     # These two device tensors serve Humming unchanged during prefill. Reuse
     # their n assigned rows for cached scales, keeping a full pinned backup.
     src=torch.empty_like(orig,device='cpu',pin_memory=True)
     src.copy_(orig,non_blocking=True)
     self.scales[l,key]=src
     dst=orig[off:off+n]
    assert dst.stride()==src.stride() and dst.dtype==src.dtype
    check(lib.register_plane(l,src.data_ptr(),dst.data_ptr(),src.stride(0)*src.element_size()))
  assert start==rows
  torch.cuda.current_stream().synchronize()
  self.stage=None
  if self.stage_cap:
   from stage import Stage
   self.stage=Stage(self,self.stage_cap)
  self.helper=None
  if self.cfg.get('HYBRID_DECODE')=='1':
   from decode import Decode
   self.helper=Decode(self)
  self.restore()
  (root/f'memory{rank}.json').write_text(json.dumps(dict(before=before,embedding_uva=self.embedding_uva,after=mem(),pool_bytes=sum(p.nbytes for p in self.pool))))
  print('K7 Seppia cache',rank,'allocated',rows,'slots',sum(p.nbytes for p in self.pool),'bytes, prefill',self.on_device,flush=True)
 def restore(self,weights=True):
  # The cold-start restore is charged to TTFT and prefill.
  if self.helper:self.helper.timer[0].record()
  for l,view in (self.prefill.items() if weights else []):
   for dst,key in zip(view,('w13_weight','w2_weight')):
    check(self.lib.restore_bank(dst.data_ptr(),self.banks[l][key].data_ptr(),dst.nbytes,stream()))
  if self.helper:self.helper.timer[1].record()
  for (l,key),src in self.scales.items():self.banks[l][key].copy_(src,non_blocking=True)
  check(self.lib.reset_tables(stream()))
 def seed(self):
  assert not self.ready
  if self.helper:self.helper.arm()
  self.stamp[0].record()
  for w in self.pool:
   check(self.lib.compact(w.data_ptr(),self.plan.data_ptr(),self.npath,w.stride(0)*w.element_size(),stream()))
  if self.transfer:self.transfer.fill(self)
  for l,order in self.order.items():
   n=len(order);off=self.offset[l]
   for key in ('w13_weight_scale','w2_weight_scale'):
    orig=self.banks[l][key]
    out=self.plane_tmp[:orig.nbytes].view(orig.dtype).view(orig.shape)[:n]
    torch.index_select(orig,0,order,out=out)
    orig[off:off+n].copy_(out)
   check(self.lib.set_seed(l,order.data_ptr(),stream()))
  self.stamp[1].record()
  self.ready=True
  print('Primed expert cache',self.rank,sum(map(len,self.layout['seed'])),flush=True)
 def select(self,l,impl,w1,w2,ids,logical,active,decoding):
  bank=self.banks[l]
  assert bank['w2_weight'].data_ptr()==w2.data_ptr()
  assert impl.quant_config.w1_scale.data_ptr()==bank['w13_weight_scale'].data_ptr()
  assert impl.quant_config.w2_scale.data_ptr()==bank['w2_weight_scale'].data_ptr()
  if ids.shape[0]!=8:
   if active and decoding:raise RuntimeError('Only uninterrupted K7 graph decoding is supported')
   if self.hot is not None and self.hot.live and l!=self.hot.full:return self.hot.before(l,ids)
   return (None,*self.prefill.get(l,(w1,w2)))
  out=self.mapped[l]
  # The traced tensor stays unmodified. Clamp the private input on padded
  # graph warmup only for safety. Invalid real routes fail the trace audit.
  safe=logical.clamp(0,255)
  if l==0 and self.helper:safe=self.helper.start(self.current_input,safe)
  check(self.lib.apply_cache(l,safe.data_ptr(),out.data_ptr(),stream()))
  return (l,*self.gemm[l])
 def align(self,l,first,second):
  if l>=40:return self.hot.align(l-40,first,second)
  done=set()
  for kwargs in (first,second):
   ids=kwargs['expert_ids']
   if ids.data_ptr() in done:continue
   assert ids.is_contiguous() and ids.dtype==torch.int32
   check(self.lib.map_aligned(l,ids.data_ptr(),ids.numel(),self.offset[l],stream()))
   done.add(ids.data_ptr())
 def report(self,tag):
  check(self.lib.read_counters(self.counts.data_ptr(),stream()))
  self.errors.zero_()
  check(self.lib.verify_tables(self.errors.data_ptr(),stream()))
  errors=self.errors.cpu().tolist()
  assert errors==[0]*5,errors
  assert self.ready
  if self.helper:self.helper.finish()
  if self.stage is not None:
   (self.root/f'stage{self.rank}.json').write_text(json.dumps(self.stage.finish()))
  return dict(seed_ms=self.stamp[0].elapsed_time(self.stamp[1]),counters=self.counts.tolist(),slot_and_plane_errors=errors,slots=self.slots)
