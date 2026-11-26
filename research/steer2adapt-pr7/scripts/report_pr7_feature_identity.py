"""Report controls for feature identity and signed vector composition."""
import argparse
import json
from pathlib import Path
import numpy as np
from report_pr7_steering_only_audit import TASKS,SEEDS,aggregate,task_data,read

ARMS=("generic","real","equal")
CONTROLS=("generic","equal")


def load(ref,run,task,seed,panel):
    folder=run/"identity"/task/str(seed)
    split=read(ref/"legacy_bo"/task/str(seed)/"split.json")
    reference=split["test"] if panel=="test" else read(ref/"confirmation"/task/"reserve_ids.json")
    with np.load(folder/(panel+".npz")) as z:
        ids=z["ids"].tolist()
        assert ids==[str(i) for i in reference]
        m=read(folder/"metrics.json")[panel]
        h=np.stack([z[k]>0 for k in ARMS],axis=-1)
        assert np.array_equal(h.sum(0),[m[k] for k in ARMS])
        with np.load(run/task/str(seed)/(panel+".npz")) as primary:
            assert ids==primary["ids"].tolist()
            drift=int((h[:,1]!=(primary["real"]>0)).sum())
    return ids,h,True,[0,drift]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("ref",type=Path)
    p.add_argument("run",type=Path)
    a=p.parse_args()
    rng=np.random.default_rng(806713)
    summary={}
    lines=["# 真实任务特征与通用特征的对照","",
           "三个组使用相同的原题与选项顺序，逐层注入向量的范数一致。通用组把任务特征换成预先固定的通用阅读操作，并保留原系数。等权组保留任务特征，把各方向改成相同的正权重，再恢复相同的层内总强度。",""]
    for panel,ts in (("test",TASKS),("reserve",tuple(t for t in TASKS if t!="arithmetic"))):
        info={};samples={}
        for t in ts:
            info[t],samples[t]=task_data(a.ref,a.run,t,panel,rng,ARMS,CONTROLS,load)
        avg=aggregate(info,samples,ts,ARMS,CONTROLS)
        summary[panel]=dict(tasks=info,aggregate=avg)
        lines+=["## "+("九项标准测试" if panel=="test" else "八项额外留题"),"",
                "| 任务 | 真实特征与贝叶斯权重 | 通用方向与原系数 | 真实特征与正等权 |","|---|---:|---:|---:|"]
        for t in (*ts,"宏平均"):
            v=avg["mean"] if t=="宏平均" else info[t]["mean"]
            lines.append(f"| {t} | {v['real']:.2f} | {v['generic']:.2f} | {v['equal']:.2f} |")
        for k,label in (("generic","通用方向"),("equal","正等权")):
            e=avg["versus"][k]
            lines+=["",f"真实策略相对{label}的宏平均差为 {e['delta']:+.2f} 个百分点，配对 95% 区间为 [{e['ci'][0]:+.2f}, {e['ci'][1]:+.2f}]。"]
        lines.append("")
    (a.run/"identity"/"aggregate.json").write_text(json.dumps(summary,indent=2)+"\n")
    (a.run/"identity"/"README.md").write_text("\n".join(lines)+"\n")
    for k,v in summary.items(): print(k,v["aggregate"]["versus"],flush=True)

if __name__=="__main__":
    main()
