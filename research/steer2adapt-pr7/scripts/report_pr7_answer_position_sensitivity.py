"""Reweight already scored examples by gold option letter, without changing any inference."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from transformers import AutoTokenizer
import run_llama31_pr7_steer2adapt_replay as history
from report_pr7_steering_only_audit import CONTROLS,TASKS,SEEDS


def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    a=p.parse_args()
    tok=AutoTokenizer.from_pretrained(history.ROOT.parents[1]/"models/Llama-3.2-3B-Instruct",local_files_only=True)
    tok.pad_token=tok.eos_token
    result={"test":{},"reserve":{}}
    for task in TASKS:
        sc=history.evaluator(task,SimpleNamespace(tokenizer=tok,model=SimpleNamespace(device="cpu")))
        rows=sc["data"] if task=="arithmetic" else sc["pool"]+sc["test"]
        lookup={str(r[0]):(r[2],sc.get("counts",{}).get(r[0],2)) for r in rows}
        for panel in ("test","reserve"):
            if task=="arithmetic" and panel=="reserve": continue
            accumulated=[]
            for seed in SEEDS:
                with np.load(a.out/task/str(seed)/(panel+".npz")) as z:
                    lab,arity=np.array([lookup[k] for k in z["ids"].tolist()]).T
                    real=(z["real"]>0).astype(int)
                    contrasts=np.stack([real-(z[key]>0) for key in CONTROLS],axis=-1)
                balanced=np.zeros(len(CONTROLS))
                missing=[]
                for k in np.unique(arity):
                    by_label=[]
                    for j in range(k):
                        mask=(arity==k)&(lab==j)
                        if mask.any():by_label.append(contrasts[mask].mean(0))
                        else:missing.append([int(k),j])
                    balanced+=(arity==k).mean()*np.mean(by_label,axis=0)
                accumulated.append({"balanced":(balanced*100).tolist(),"missing_arity_label_pairs":missing})
            result[panel][task]=accumulated
    for panel in result:
        raw=result[panel]
        groups=np.array([[seed["balanced"] for seed in rows] for rows in raw.values()])
        raw["macro_pp"]=dict(zip(CONTROLS,groups.mean(axis=(0,1)).tolist()))
    (a.out/"answer-position-sensitivity.json").write_text(json.dumps(result,indent=2)+"\n")
    print("Gold-letter-standardized sensitivity",{k:v["macro_pp"] for k,v in result.items()})

if __name__=="__main__":
    main()
