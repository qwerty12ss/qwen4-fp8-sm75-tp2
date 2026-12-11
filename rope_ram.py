"""Read-only tables. Keep device aliases and the complete positional range."""
import torch
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

def move_tables(runner,policy):
    assert policy in ("target","draft","both")
    runner._q4_rope_pins=[]
    for tag,model in [("target",runner.model),("draft",runner.speculator.model)]:
        if policy not in (tag,"both"):continue
        tables=[t for name,t in model.named_buffers() if name.endswith("rotary_emb.cos_sin_cache") and t.ndim==2 and t.shape[0]>=65536]
        assert len(tables)==1
        table=tables[0]
        assert table.dtype==torch.float16 and table.is_cuda and table.is_contiguous() and table.shape[1]==dict(target=64,draft=128)[tag]
        host=torch.empty_like(table,device="cpu",pin_memory=True)
        host.copy_(table.detach())
        runner._q4_rope_pins.append(host)
        table.data=get_accelerator_view_from_cpu_tensor(host)
        table._vllm_is_uva_offloaded=True
        if tag=="draft":
            # The pointer cached in the context path must follow the same Tensor.
            assert runner.speculator.model.model._rope_cos_sin_cache.data_ptr()==table.data_ptr()
        print("K7 UVA rope",tag,tuple(table.shape),host.nbytes,flush=True)
    torch.cuda.empty_cache()
