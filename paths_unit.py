"""Compare every target path against original single-chain operators on SM75."""
import torch,triton,triton.language as tl,os,ast,types,sys
from pathlib import Path
from typing import Literal
import numpy as np
os.environ['HYBRID_TREE']='1'
os.environ['VLLM_QWEN4_SM75_TUNING']='1'
import wide
wide.init()
torch.manual_seed(9307)
# Use the exact kernels and wrappers without loading a second vLLM worker.
current_platform=types.SimpleNamespace(is_arch_support_pdl=lambda:False,get_device_capability=lambda:(7,5))
logger=types.SimpleNamespace(info_once=lambda *a:None)
NULL_BLOCK_ID=0
PAD_SLOT_ID=-1
def load_kernels(path):
    f=Path('.build/site/vllm')/path
    a=ast.parse(f.read_text())
    a.body=[n for n in a.body if isinstance(n,ast.FunctionDef)]
    exec(compile(a,str(f),'exec'),globals())
load_kernels('models/qwen4_exp/common/ops/ple.py')
load_kernels('third_party/flash_linear_attention/ops/fused_sigmoid_gating.py')
load_kernels('model_executor/layers/mamba/ops/causal_conv1d.py')
def vals(*shape):
    return torch.randn(shape,dtype=torch.float16,device='cuda')
def indices(x):
    return torch.tensor(x,dtype=torch.int32,device='cuda')
A_log,dt_bias=vals(8).float(),vals(8).float()
a,b=vals(2,8,8)
q,k=vals(2,8,4,128)
v=vals(8,8,128)
states=vals(9,8,128,128).float()
buf=vals(2,10,256).transpose(1,2)
ple_buf=vals(2,16,256).transpose(1,2)
weights=vals(256,4)
x=vals(8,256)
tokens=indices([7,23,41,2,3,42,1,56])
ids=torch.arange(1,113,dtype=torch.int32,device='cuda').reshape(1,7,16)
draft=torch.empty(7,dtype=torch.int32,device='cuda')
def run(z):
    hidden,h=fused_sigmoid_gating_delta_rule_update(A_log,a[z],b[z],dt_bias,q[z][None],k[z][None],v[z][None],
        initial_state=states.clone(),cu_seqlens=indices([0,8]),ssm_state_indices=indices([list(range(1,9))]),
        num_accepted_tokens=accepted,use_qk_l2norm_in_kernel=True)
    cv=buf.clone()
    conv=causal_conv1d_update(x[z],cv,weights,activation='silu',conv_state_indices=indices([1]),
        num_accepted_tokens=accepted,query_start_loc=indices([0,8]),max_query_len=8)
    ng=ple_ngram_ids(tokens[z],indices([0,8]),indices([[994,2]]),indices([82,107,71]).long(),
                     indices([101,107,113,127]).long(),indices([0,101,208,321]).long(),999,2)
    ple=x[z]
    short=ple_buf.clone()
    ple_conv(x[z],ple,short,weights,indices([1]),None,mode='spec',dilation=3,query_start_loc=indices([0,8]),
             num_accepted_tokens=accepted,spec_query_len=8)
    return hidden[0],h[1:],conv,ng,ple,cv[1].T[2:],short[1].T[8:]
tree=wide.tree
tests=0
for i in range(12):
    wide.tree=tree
    accepted=indices([i%8+1])
    wide.propose(ids,torch.randn(7,16,16,device='cuda')*(1+i%6),draft)
    wide.tree=tree
    branch=run(list(range(8)))
    wide.tree=None
    for node in range(8):
        path=tree[node,:int(tree[node,9])+1].tolist()
        plain=run(path+[0]*(8-len(path)))
        for name,src,dst in zip(['output','state','GDNconv','ngrams','PLEconv','GDNbuf','PLEbuf'],branch,plain):
            delta=(src[path]-dst[:len(path)]).abs().max().item()
            assert not delta,(i,name,path,delta)
        tests+=1
wide.tree=tree
print('PASS',tests,'paths x 7 checks')
