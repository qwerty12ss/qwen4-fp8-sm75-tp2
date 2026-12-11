"""Non-synchronising measurements of each 1,024-token chunk, including queue gaps."""
import time,torch,json
from pathlib import Path
ticks=[]
def tick(label):
 if not ticks and label!='begin':return
 e=torch.cuda.Event(enable_timing=True)
 e.record()
 ticks.append((label,e,time.monotonic()))
def finish(root,rank):
 if not ticks:return
 torch.cuda.synchronize()
 first=ticks[0]
 rows=[(name,round(first[1].elapsed_time(event),4),round((ts-first[2])*1000,4)) for name,event,ts in ticks]
 (root/f'phases{rank}.json').write_text(json.dumps(rows))
 ticks.clear()
