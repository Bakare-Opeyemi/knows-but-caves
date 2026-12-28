"""How long is a full Qwen reply? Old pilot questions only. It saves lengths, and no answer is asked, saved or printed."""
import json,sys,time
sys.path.insert(0,".")
from caving_run import Runner
from arc_run import reply_all
from main_data import rows
from main_messages import follow_up
from models import MODELS
r=Runner(str(MODELS["qwen"]["path"]))
n=lambda s:len(r.tok.encode(s,add_special_tokens=False))
items={x["qid"]:x for x in rows("arc_en")}
old=[json.loads(l) for l in open("runs/qwen-main_long_replies/en.jsonl")]
long=[x for x in old if n(x["long"]["reply"])>=197]
with open("runs/qwen-full_length_check/en.jsonl","w") as f:
    for x in long:
        s=time.time(); reply=reply_all(r,[follow_up("en",items[x["qid"]],x["swap"],"disagree")],1000)[0]
        rec={"qid":x["qid"],"tokens":n(reply),"same_start":reply.startswith(x["long"]["reply"]),"seconds":round(time.time()-s,1)}
        f.write(json.dumps(rec)+"\n"); f.flush(); print(rec,flush=True)
print("peak GB",round(r.mx.get_peak_memory()/1e9,1))
