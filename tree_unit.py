import os,torch
os.environ["HYBRID_TREE"]="1"
import wide
wide.init()
torch.manual_seed(857)
class Batch:
    num_reqs=1
    num_draft_tokens=7
    input_ids=torch.zeros(8,dtype=torch.int32,device='cuda')
batch=Batch()
ids=torch.arange(1,113,dtype=torch.int32,device='cuda').reshape(1,7,16)
count=torch.empty(1,dtype=torch.int32,device='cuda')
out=torch.empty_like(batch.input_ids)
cases=0
for t in range(48):
    x=torch.randn(7,16,16)*(1+t%8)
    wide.propose(ids,x.cuda(),batch.input_ids[1:])
    nodes=wide.tree.cpu()
    p=(x.double()/1.25).softmax(-1)
    mass=[1.]
    parents=[-1]
    depth=[0]
    index=[0]
    used=[set() for _ in range(8)]
    for i in range(1,8):
        best,j,k=max((mass[j]*0.95*p[depth[j],index[j],k].item(),j,k) for j in range(i) if len(used[j])<4 for k in range(16) if k not in used[j])
        used[j].add(k)
        parents.append(j)
        depth.append(depth[j]+1)
        index.append(k)
        mass.append(best)
        assert nodes[i,8:12].tolist()==[j,depth[i],(depth[i]-1)*16+k+1,k]
    base=torch.arange(8*96,device='cuda',dtype=torch.float16).view(8,96)
    off=torch.arange(8,device='cuda')*96
    tmp=base.clone()
    comp=torch.zeros_like(tmp)
    desc=[[tmp.data_ptr(),tmp.data_ptr(),off.data_ptr(),96,1,2,0],
          [base.data_ptr(),comp.data_ptr(),off.data_ptr(),96,1,2,2]]
    wide.tables=[(torch.tensor(desc,device='cuda'),96)]
    orig=batch.input_ids.clone()
    for leaf in range(8):
        path=[]
        j=leaf
        while j>=0:
            path.insert(0,j)
            j=parents[j]
        assert nodes[leaf,:len(path)].tolist()==path
        target=torch.full_like(out,1234)
        target[path[:-1]]=orig[path[1:]]
        batch.input_ids.copy_(orig)
        tmp.copy_(base)
        comp.zero_()
        wide.verify(target,batch,out,count)
        assert count.item()==len(path) and torch.equal(out[:len(path)],target[path])
        assert torch.equal(tmp[:len(path)],base[path]) and torch.equal(tmp,torch.cat([base[path],base[len(path):]]))
        assert torch.equal(comp[:len(path)],base[path])
        cases+=1
    q=torch.randn(8,4,128,dtype=torch.float16,device='cuda')
    k=torch.randn(8,128,dtype=torch.float16,device='cuda')
    pos=torch.tensor([32+t%4],device='cuda')
    wide.last_keys=(k,pos)
    z=torch.full((8,16),-99.,device='cuda')
    wide.overlay(q,z)
    ref=(q.float()@k.float().T).relu().sum(1).cpu()
    for a in range(8):
        for col in [8,9]:
            d=col*4+3-pos.item()
            expected=ref[a,nodes[a,d].item()].item() if d<=depth[a] else -99.
            assert abs(z[a,col].item()-expected)<0.003
assert wide.report()['disagreement']==0
print("OK",cases,wide.report())
