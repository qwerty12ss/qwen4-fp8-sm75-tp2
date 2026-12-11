import ctypes as c
import torch
from pathlib import Path
class Cuda:
    n_regs=None
    n_spills=None
    def __init__(self):
        rt=Path((Path(__file__).resolve().parent/'runtime').read_text().strip())
        self.so=c.CDLL(str(rt/'libpaged.so'))
        self.so.run_page.argtypes=[c.c_void_p]*5+[c.c_int]*7+[c.c_void_p]
        self.so.run_page.restype=c.c_int
    def __call__(self,q,k,t,v,z,opt):
        _,w,order=opt.split('_')
        assert q.shape==(8,4,128) and q.dtype==k.dtype==torch.float16 and v.dtype==t.dtype==torch.int32
        assert k.stride(1)==128 and q.stride(-1)==k.stride(-1)==t.stride(-1)==v.stride(-1)==1
        assert k.shape[1]%16==0 and z.stride(0)==z.shape[1] and all(i.data_ptr()%32==0 for i in (q,k))
        r=self.so.run_page(q.data_ptr(),k.data_ptr(),t.data_ptr(),v.data_ptr(),z.data_ptr(),z.stride(0),q.stride(0),q.stride(1),k.stride(0),k.shape[1],int(w),int(order),torch.cuda.current_stream().cuda_stream)
        assert r==0,r
        return self
apply=Cuda()
