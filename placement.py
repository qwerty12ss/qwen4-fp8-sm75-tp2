"""Audit actual post-Humming backing with CUDA Runtime pointer attributes on both TP ranks."""
import os,ctypes as ct,json,re,traceback
from pathlib import Path
def capture(model):
 import torch
 rank=torch.distributed.get_rank()
 out=Path(os.environ['ART_RUN'])/f'rank{rank}.json'
 try:
  lib=ct.CDLL('libcudart.so.13')
  attrib=lib.cudaPointerGetAttributes
  attrib.argtypes=[ct.c_void_p,ct.c_void_p];attrib.restype=ct.c_int
  def where(t):
   if t.device.type=='cpu':return 'host'
   if not t.numel():return 'empty'
   buf=ct.create_string_buffer(256);rc=attrib(buf,ct.c_void_p(t.data_ptr()))
   if rc:raise RuntimeError(f'cudaPointerGetAttributes {rc}')
   return {0:'unregistered',1:'host',2:'device',3:'managed'}[ct.c_int.from_buffer(buf).value]
  def info(t):
   return dict(backing=where(t),shape=list(t.shape),bytes=t.numel()*t.element_size(),dtype=str(t.dtype),uva=bool(getattr(t,'_vllm_is_uva_offloaded',False)))
  banks={}; visual={};ple={};others=[]
  for n,p in model.named_parameters():
   m=re.search(r'layers\.(\d+)\..*\.(w13_weight|w2_weight)$',n)
   if m:
    banks.setdefault(int(m[1]),{})[m[2]]=dict(name=n,**info(p))
   elif 'visual.' in n:
    typ=where(p);visual[typ]=visual.get(typ,0)+p.numel()*p.element_size()
   elif 'ngram_embedding' in n and p.numel()>1e6:ple[n]=info(p)
   elif p.numel()>30000000:others.append(dict(name=n,**info(p)))
  state=dict(rank=rank,device=torch.cuda.current_device(),banks=banks,vision_bytes=visual,ple=ple,large=others)
  out.write_text(json.dumps(state,indent=1))
  print('ACTUAL EXPERT WEIGHTS',rank,len(banks),'layers',sum(all(a['backing']=='device' for a in v.values()) for v in banks.values()),'complete device banks',visual,flush=True)
 except Exception:
  out.with_suffix('.error').write_text(traceback.format_exc())
  traceback.print_exc()
