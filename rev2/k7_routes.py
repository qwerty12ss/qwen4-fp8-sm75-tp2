"""Trace all routed top-8 ids of the target's 8-position verification, including rejected drafts."""
import os,json,re
from pathlib import Path
import torch
import check_projection
ROOT=Path(os.environ['ART_RUN'])
CFG=json.loads((ROOT/'env.json').read_text())
MODE=CFG['Q4_CACHE_ARM']
CHUNK=int(CFG['BATCH_TOKENS'])
COUNT=int(CFG['Q4_INPUT_K'])*1024//CHUNK
AUDIT=True
pre_counts=None;borrow=None;pool=None;MAP={};BANKS={};seen=set()
tag=None; size=0; total=0; pages=0; graph=0; other={}; layer_stats={}
def setup(model):
 global rank,current,ring,pool
 rank=torch.distributed.get_rank()
 for name,p in model.named_parameters():
  m=re.search(r'\.layers\.(\d+)\.mlp\.experts\.routed_experts\.(w13_weight|w2_weight|w13_weight_scale|w2_weight_scale)$',name)
  if m:
   l=int(m[1]); BANKS.setdefault(l,{})[m[2]]=p
   if m[2]=='w13_weight':MAP[p.data_ptr()]=l
 assert len(MAP)==len(BANKS)==40
 current=torch.full((40,8,8),-1,dtype=torch.int32,device='cuda')
 ring=torch.empty((256,40,8,8),dtype=torch.int32,device='cuda')
 if CFG.get('HYBRID_EMBED')=='1':
  from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
  from placement import capture
  [(name,p)]=[(name,p) for name,p in model.named_parameters() if name.endswith('language_model.model.embed_tokens.weight')]
  assert p.nbytes==508559360 and p.is_cuda and p.dtype==torch.float16
  pin=torch.empty_like(p,device='cpu',pin_memory=True)
  pin.copy_(p)
  model._q4_embedding_pin=pin
  p.data=get_accelerator_view_from_cpu_tensor(pin)
  p._vllm_is_uva_offloaded=True
  capture(model)
  torch.cuda.empty_cache()
  print('UVA input embedding',rank,name,p.nbytes,flush=True)
 if CFG.get('HYBRID_PRECOUNTS')=='1':
  global pre_counts
  from pre_counts import Histogram
  pre_counts=Histogram(COUNT,CHUNK)
 if MODE=='dynamic':
  from cache_pool import Pool
  for _,mod in model.named_modules():
   p=getattr(mod,'w13_weight',None)
   if isinstance(p,torch.Tensor) and p.data_ptr() in MAP:
    b=BANKS[MAP[p.data_ptr()]]
    for k in ('w13_weight_scale','w2_weight_scale'):
     if k not in b:b[k]=getattr(mod,k)
  from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
  initial=ROOT/f'rank{rank}.json'
  backing=json.loads(initial.read_text())['banks']
  for l,bank in BANKS.items():
   for key in ('w13_weight','w2_weight'):
    if backing[str(l)][key]['backing']=='device':
     p=bank[key]
     pin=torch.empty_like(p,device='cpu',pin_memory=True)
     pin.copy_(p)
     if key=='w13_weight':del MAP[p.data_ptr()]
     bank['_pin_'+key]=pin
     p.data=get_accelerator_view_from_cpu_tensor(pin)
     p._vllm_is_uva_offloaded=True
     if key=='w13_weight':MAP[p.data_ptr()]=l
  initial.rename(ROOT/f'load_rank{rank}.json')
  from placement import capture
  pool=Pool(BANKS,ROOT,rank,model)
  if CFG.get('HYBRID_BORROW')=='1':
   global borrow
   from borrow import Borrow
   borrow=Borrow(pool,model)
   if CFG.get("HYBRID_PREPOOL")=="1":
    from prepool import Prepool
    pool.hot=Prepool(pool,borrow,COUNT)
  capture(model)
 print('K7 trace ready',rank,MODE,len(BANKS),flush=True)
def record(impl,w1,w2,ids):
 if not MAP or check_projection.checking:return None
 layer=MAP.get(w1.data_ptr())
 if layer is None:
  raise RuntimeError(f'Unexpected expert bank shape {w1.shape}, {ids.shape}')
 if layer not in seen:
  seen.add(layer)
  if AUDIT:check_projection.watch(impl,layer)
  def info(x):
   if x is None:return None
   return [list(x.shape),str(x.dtype),x.is_contiguous(),list(x.stride())]
  layer_stats[layer]={k:info(getattr(impl.quant_config,k,None)) for k in ['w1_scale','w2_scale','w1_zp','w2_zp','g1_alphas','g2_alphas','w1_bias','w2_bias']}
  if len(seen)==40:(ROOT/f'quant{rank}.json').write_text(json.dumps(layer_stats))
 if pre_counts is not None and tag and ids.shape[0]==CHUNK:pre_counts.record(layer,ids)
 if ids.shape[0]==8:
  assert ids.shape[1]==8
  current[layer].copy_(ids)
 if pool is not None:return pool.select(layer,impl,w1,w2,ids,current[layer],tag is not None,total>0)
 return None
def flush():
 global size,pages
 if not size:return
 x=ring[:size].cpu().numpy()
 assert x.min()>=0 and x.max()<=255,(tag,x.min(),x.max())
 with (ROOT/f'{tag}.tp{rank}.u8').open('ab') as fp:fp.write(x.astype('uint8').tobytes())
 pages+=1;size=0
first_snapshot=None
def remember_cold_window():
 global first_snapshot
 fn,d,specs,out,ctx=check_projection.saved[0]
 inputs={k:(v.clone() if isinstance(v,torch.Tensor) else v) for k,v in d.items()}
 first_snapshot=(fn,inputs,specs,out.clone(),ctx,current[0].clone())
def verify_cold_window():
 from vllm.forward_context import override_forward_context
 fn,d,specs,old,ctx,routes=first_snapshot
 assert torch.equal(d['topk_ids'].int(),routes)
 assert 0 not in pool.prefill
 new=torch.empty_like(old)
 tmp={k:torch.empty(shape,device='cuda',dtype=dtype) for k,(shape,dtype) in specs.items()}
 check_projection.checking=True
 try:
  with override_forward_context(ctx):
   fn(**d,**tmp,w1=BANKS[0]['w13_weight'],w2=BANKS[0]['w2_weight'],output=new)
 finally:check_projection.checking=False
 err=old.float()-new.float()
 check=dict(max_abs=float(err.abs().max()),relative=float(err.norm()/new.float().norm()),finite=bool(err.isfinite().all()),different=int((old!=new).sum()),numel=old.numel())
 assert check['finite'] and check['relative']<0.003,check
 return check
def finish():
 global tag, size,total,pages,graph,other
 if tag is None:return
 if CFG.get('HYBRID_CLOCK')=='1':
  import block_clock
  block_clock.finish(ROOT,rank)
 flush()
 if pre_counts is not None:pre_counts.export(ROOT,rank)
 data=dict(tag=tag,rank=rank,arm=MODE,windows=total,graph=graph,pages=pages,shapes=other)
 if CFG.get('HYBRID_TREE')=='1':
  import wide
  data['wide']=wide.report()
 if 'HYBRID_FUSED' in CFG:
  import prefill75
  data['fused75']=prefill75.report()
 if pool is not None:
  data['cache']=pool.report(tag)
  if borrow is not None:data['head']=borrow.report()
  if pool.hot is not None:data['hot']=pool.hot.report()
 if CFG.get("HYBRID_SUFFIX","0") != "0":
  import history_k7
  data["suffix"]=history_k7.report()
 if AUDIT:
  try:
   data['last_window_reference']=check_projection.replay(pool,current,BANKS)
  except Exception as exc:
   import traceback
   (ROOT/f'{tag}.audit{rank}.error').write_text(traceback.format_exc())
   print('Reference failure',str(exc)[:150],flush=True)
 if first_snapshot is not None:data['cold_cpu_check']=verify_cold_window()
 if CFG.get("HYBRID_LATTICE")=="1":
  import lattice
  lattice.report(ROOT,rank)
 if CFG.get('HYBRID_SAMPLE_INDEX')=='1':
  import index_k7
  index_k7.assess(ROOT,rank)
 if CFG.get('HYBRID_COOP')=='1':
  import coop75
  try:
   data['coop']=coop75.validate()
  except Exception:
   import traceback
   (ROOT/f'coop{rank}.error').write_text(traceback.format_exc())
 # Between isolated requests reset the single-request instrumentation.
 # begin() restores FP8 planes, reseeds all cache tables and clears tree stats.
 assert pool.ready and not pool.hot.live and not pool.hot.adaptive
 assert not borrow.active
 pool.ready=False
 borrow.calls=borrow.skips=0
 pool.hot.calls=[0]*40
 pool.hot.counts.zero_()
 pool.hot.errors.zero_()
 pre_counts.data.zero_()
 pre_counts.index=[0]*40
 prefill75.calls=0
 prefill75.tests=[]
 assert not prefill75.barred
 torch.cuda.synchronize()
 dst=ROOT/f'{tag}.tp{rank}.json'
 dst.with_suffix('.tmp').write_text(json.dumps(data));dst.with_suffix('.tmp').replace(dst)
 print('K7 trace written',{k:v for k,v in data.items() if k!='cache'},flush=True)
 tag=None;size=total=pages=graph=0;other={}
def begin(scheduler):
 global tag
 if not MAP:return
 if scheduler.finished_req_ids:finish()
 if scheduler.scheduled_new_reqs or (tag is None and scheduler.total_num_scheduled_tokens):
  finish()
  if pool is not None:pool.restore(weights=pool.hot is None)
  if borrow is not None:borrow.enter()
  if pool is not None and pool.hot is not None:pool.hot.enter()
  tag=(ROOT/'current').read_text().strip()
  if CFG.get('HYBRID_TREE')=='1':
   import wide
   wide.reset()
  assert re.fullmatch('[a-z0-9_]+',tag)
  assert not (ROOT/f'{tag}.tp{rank}.json').exists()
 if CFG.get('HYBRID_CLOCK')=='1' and tag and scheduler.total_num_scheduled_tokens==CHUNK:
  import block_clock
  block_clock.tick('begin')
def end(padded,full,real):
 global size,total,graph
 if tag is None:return
 label=f'{padded}/{real}/{int(full)}'
 other[label]=other.get(label,0)+1
 if CFG.get('HYBRID_CLOCK')=='1' and padded==CHUNK:
  import block_clock
  block_clock.tick('end')
 if borrow is not None and padded==CHUNK and not pool.transfer:borrow.end_chunk()
 if CFG.get('HYBRID_PROFILE')=='1':
  from profile_window import update
  if padded==8:update(ROOT,rank,'decode',64,128,total)
  if padded==CHUNK:update(ROOT,rank,'prefill',100,106,other[label])
 if pool is not None and not pool.ready and other.get(f'{CHUNK}/{CHUNK}/0',0)==COUNT:
  if pool.hot is not None:pool.hot.end()
  pool.seed()
 if borrow is not None and padded==CHUNK and pool.transfer:borrow.end_chunk()
 if padded==8:
  assert pool is None or pool.ready
  if pool and pool.helper and not total:remember_cold_window()
  ring[size].copy_(current);size+=1;total+=1;graph+=int(full)
  if size==len(ring):flush()
