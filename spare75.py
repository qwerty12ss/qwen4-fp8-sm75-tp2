"""Reuse unoccupied projection tail for short-lived, sequential prefill operations."""
import torch
import os
def storage():
    import k7_routes as rt
    if rt.borrow is None or not rt.borrow.active:return
    b=rt.borrow
    # Exact scratch is only borrowed outside graph capture and on the stream
    # that owns the prefill. The same space stages expert misses during MoE.
    assert not torch.cuda.is_current_stream_capturing()
    if torch.cuda.current_stream().cuda_stream!=b.stream:
        return
    return b.head.view(-1).view(torch.uint8)[b.begin:]
def index(bytes_,topk):
    s=storage()
    if s is None:return
    assert bytes_+topk<=s.numel() and bytes_%256==0
    import k7_routes
    k7_routes.borrow.extra['index']+=1
    return s[:bytes_].view(torch.float32),s[bytes_:bytes_+topk]
def gate(x,w):
    s=storage()
    if s is None:return
    assert x.ndim==w.ndim==2 and x.dtype==torch.float16 and w.dtype==torch.float16
    n=x.shape[0]*w.shape[0]*2
    assert n<=s.numel()
    out=s[:n].view(x.dtype).view(x.shape[0],w.shape[0])
    torch.mm(x,w.t(),out=out)
    import k7_routes
    k7_routes.borrow.extra['gate']+=1
    return out
