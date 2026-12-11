"""Count every routing decision per prefill block without retaining token order."""
import torch
import numpy as np
class Histogram:
    def __init__(self,chunks,batch):
        self.data=torch.zeros((chunks,40,256),device='cuda',dtype=torch.int32)
        self.ones=torch.ones(batch*8,dtype=torch.int32,device='cuda')
        self.index=[0]*40
    def record(self,l,ids):
        assert ids.numel()==self.ones.numel()
        self.data[self.index[l],l].scatter_add_(0,ids.reshape(-1).long(),self.ones)
        self.index[l]+=1
    def export(self,root,rank):
        a=self.data.cpu().numpy()
        assert self.index==[len(a)]*40 and (a.sum(axis=2)==self.ones.numel()).all()
        np.savez_compressed(root/f'counts{rank}.npz',counts=a.astype(np.uint16))
