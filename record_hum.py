"""Capture configuration of the real K7 replay. Never publish hidden states."""
from pathlib import Path
import json,torch,os
def log(impl):
    rank=torch.distributed.get_rank()
    dest=Path(os.environ['ART_RUN'])/f'humming{rank}.json'
    if dest.exists():return
    cfg={'compute':impl.compute_config}
    for sub in ['w13','w2']:
        obj=impl.humming_configs[sub]
        cfg[sub]={'layer':obj.to_str(),'tune':getattr(impl,sub+'_tuning_config'),'compute':json.loads(impl.compute_config_str if sub=='w13' else impl.w2_compute_config_str)}
    dest.write_text(json.dumps(cfg,indent=1))
