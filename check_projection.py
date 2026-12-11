"""Compare the last actual K7 MoE call against original logical weights after response.
Only scalar error counts leave the GPU process. The benchmark includes two small
input/output snapshots per sampled layer, but excludes this extra reference call.
"""
import torch
from vllm.forward_context import get_forward_context,override_forward_context
saved={}
checking=False

def watch(impl,layer):
 if getattr(impl,'_slot_audited',False):return
 original=impl.apply
 def audit(*args,**kw):
  if args or checking or 'topk_ids' not in kw or tuple(kw['topk_ids'].shape)!=(8,8):
   return original(*args,**kw)
  if kw['expert_tokens_meta'] is not None and kw['expert_tokens_meta'].psum_recv_per_rank is not None:
   return original(*args,**kw)
  # Allocate once at graph capture. replay() reads only the last graph's snapshots.
  d={k:kw[k] for k in ('activation','global_num_experts','expert_map','apply_router_weight_on_input')}
  d['expert_tokens_meta']=None
  for k in ('hidden_states','topk_weights','topk_ids','a1q_scale','a2_scale'):
   t=kw[k]; d[k]=None if t is None else t.clone()
  specs={k:(tuple(kw[k].shape),kw[k].dtype) for k in ('workspace13','workspace2')}
  result=original(*args,**kw)
  saved[layer]=(original,d,specs,kw['output'].clone(),get_forward_context())
  return result
 impl.apply=audit
 impl._slot_audited=True

def replay(pool,current,banks):
 global checking
 checking=True
 try:
  if pool is not None:pool.restore()
  layers=[]
  for l,(fn,d,specs,expected,context) in sorted(saved.items()):
   if l==1 and hasattr(fn,"__self__"):
    import record_hum
    record_hum.log(fn.__self__)
   source=banks[l]
   w1,w2=source['w13_weight'],source['w2_weight']
   if pool is not None:w1,w2=pool.prefill.get(l,(w1,w2))
   out=torch.empty_like(expected)
   tmp={k:torch.empty(shape,device='cuda',dtype=dtype) for k,(shape,dtype) in specs.items()}
   with override_forward_context(context):
    fn(**d,**tmp,w1=w1,w2=w2,output=out)
   diff=out.float()-expected.float()
   layers.append(dict(layer=l,n=out.numel(),different=int((out!=expected).sum().item()),max_abs=float(diff.abs().max().item()),finite=bool(diff.isfinite().all().item()),same_ids=torch.equal(d['topk_ids'].int(),current[l])))
   del tmp,out,diff
  return layers
 finally:checking=False
