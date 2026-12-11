"""Validate QSA path expansion, pooling and RoPE against per-leaf chains."""
import torch,triton,triton.language as tl,os,ast
from pathlib import Path
os.environ['HYBRID_TREE']='1'
import wide
wide.init()
HAS_TRITON=True
torch.manual_seed(903)
for path in ['qsa','qsa_indexer']:
    f=Path('.build/site/vllm/models/qwen4_exp/nvidia/ops')/(path+'.py')
    m=ast.parse(f.read_text())
    m.body=[n for n in m.body if isinstance(n,ast.FunctionDef) and n.name in ('_expand_qsa_indices_kernel','expand_qsa_block_indices','qsa_compress_groups_with_ratio','_compress_qsa_groups_kernel')]
    exec(compile(m,str(f),'exec'),globals())
def idx(x):
    return torch.tensor(x,dtype=torch.int32,device='cuda')
tree=wide.tree
slots=torch.arange(8,device='cuda')
ids=torch.arange(1,113,dtype=torch.int32,device='cuda').reshape(1,7,16)
draft=torch.empty(7,dtype=torch.int32,device='cuda')
raw=torch.randn(8,1,128,device='cuda',dtype=torch.float16)
state=torch.randn(2,12,1,128,device='cuda',dtype=torch.float16)
pos=torch.randint(1,500,(8,1,3),device='cuda')
rp=torch.randint(1,500,(2,12,1,3),device='cuda')
n=0
aligned=0
for i in range(32):
    wide.tree=tree
    wide.propose(ids,torch.randn(7,16,16,device='cuda')*(1+i//4),draft)
    base=40+i%4
    logical=slots+base
    mapping=torch.where((logical+1)%4==0,logical//4,-1)
    def pool(z):
        return qsa_compress_groups_with_ratio(raw[z],pos[z],state,idx([[1]]),idx([0]*8),idx([0,8]),logical,mapping,4,rp)
    values,rope=pool(list(range(8)))
    out=torch.empty((8,68),device='cuda',dtype=torch.int32)
    query=base+tree[:,9]
    expand_qsa_block_indices(idx([list(range(16))]*8),query,(query+1)//4,4,64,out)
    wide.tree=None
    for j in range(8):
        depth=int(tree[j,9])
        path=tree[j,:depth+1].tolist()
        actual=out[j,:int(out[j,-1])].tolist()
        assert actual==list(range(base))+[base+s for s in path],(actual,path)
        if (base+depth+1)%4==0:
            ref,r=pool(path+[0]*(7-depth))
            assert torch.equal(values[j],ref[depth]) and torch.equal(rope[j],r[depth])
            aligned+=1
        n+=1
wide.tree=tree
print('PASS',n,'expansions',aligned,'aligned compressed keys')
