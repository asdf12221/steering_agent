"""Paired uncertainty estimates for the frozen PR7 hidden-state ablation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

TASKS=("code","social","arithmetic","logic","game","refuse","syco","hallu","bias")
SEEDS=tuple(range(42,47))
ARMS=("off","real","matched_random","optimized_random","reverse")
CONTROLS=("off","matched_random","optimized_random","reverse")
DRAWS=5000


def read(p):
    return json.loads(p.read_text())


def check_one_run(ref,run,t,s,panel):
    folder=run/t/str(s)
    state=read(folder/"frozen_controls.json")
    orig=ref/"legacy_bo"/t/str(s)
    split=read(orig/"split.json")
    indices=split["test"] if panel=="test" else read(ref/"confirmation"/t/"reserve_ids.json")
    assert state["frozen_real_policy"]==read(orig/"frozen_policy.json")
    assert state["fit"]==split["fit"] and len(set(state["fit"]))==12
    assert not set(indices).intersection(state["fit"]) and len(set(indices))==len(indices)
    if state["names"]:
        history=read(folder/"bo_history.json")
        assert len(history["candidate_indices"])==len(set(history["candidate_indices"]))==400
        assert state["random_search"]["objective"]==max(history["objectives"])
    with np.load(folder/(panel+".npz")) as z:
        ids=z["ids"].tolist()
        assert ids==[str(i) for i in indices]
        hit=np.stack([z[a]>0 for a in ARMS],axis=-1)
        metrics=read(folder/"metrics.json")[panel]
        assert metrics["n"]==len(hit) and np.array_equal(hit.sum(0),[metrics[a] for a in ARMS])
        if panel=="test":
            with np.load(orig/"margins.npz") as old:
                drift=[int(np.sum(hit[:,j]!=(old[k]>0))) for j,k in ((0,"baseline"),(1,"agent"))]
        else:
            drift=[0,0]
    return ids,hit,state["fit_balanced_now"],drift


def task_data(ref,run,task,panel,rng,arms=ARMS,controls=CONTROLS,loader=check_one_run):
    rows=[loader(ref,run,task,s,panel) for s in SEEDS]
    keys=sorted({k for ids,_,_,_ in rows for k in ids})
    idx={k:i for i,k in enumerate(keys)}
    diff=np.zeros((len(keys),len(SEEDS),len(controls)),np.float64)
    used=np.zeros((len(keys),len(SEEDS)),np.float64)
    per_seed=[]
    flips=[]
    for si,(ids,hits,_,_) in enumerate(rows):
        ix=[idx[k] for k in ids]
        per_seed.append((100*hits.mean(0)).tolist())
        off=hits[:,arms.index(controls[0])]
        on=hits[:,arms.index("real")]
        flips.append([int((on&~off).sum()),int((off&~on).sum())])
        for ci,control in enumerate(controls):
            diff[ix,si,ci]=on.astype(float)-hits[:,arms.index(control)].astype(float)
        used[ix,si]=1
    flat=diff.reshape(len(keys),-1)
    sampled=np.empty((DRAWS,len(controls)),np.float64)
    for b in range(0,DRAWS,100):
        draws=rng.integers(len(keys),size=(100,len(keys)))
        multiplicity=np.zeros((100,len(keys)),np.float64)
        np.add.at(multiplicity,(np.arange(100)[:,None],draws),1)
        numerator=(multiplicity@flat).reshape(100,len(SEEDS),len(controls))
        denominator=multiplicity@used
        assert (denominator>0).all()
        sampled[b:b+100]=100*(numerator/denominator[:,:,None]).mean(1)
    means=np.mean(per_seed,axis=0)
    task_ci=np.quantile(sampled,[.025,.975],axis=0).T.tolist()
    info=dict(mean=dict(zip(arms,means.tolist())),per_seed=per_seed,n=len(rows[0][0]),gains_losses=flips,
              ci_by_control=dict(zip(controls,task_ci)),fit_balanced_seeds=sum(bool(r[2]) for r in rows),
              replay_prediction_differences=[r[3] for r in rows])
    return info,sampled


def aggregate(stats,samples,tasks,arms=ARMS,controls=CONTROLS):
    data=np.mean([stats[t]["per_seed"] for t in tasks],axis=0)
    draws=np.mean([samples[t] for t in tasks],axis=0)
    result={}
    for j,c in enumerate(controls):
        delta=data[:,arms.index("real")]-data[:,arms.index(c)]
        ci=np.quantile(draws[:,j],[.025,.975]).tolist()
        task_delta=[stats[t]["mean"]["real"]-stats[t]["mean"][c] for t in tasks]
        result[c]=dict(delta=float(np.mean(delta)),ci=ci,per_seed=delta.tolist(),
                       positive_seeds=int((delta>1e-9).sum()),positive_tasks=int(sum(d>1e-9 for d in task_delta)))
    return dict(mean=dict(zip(arms,data.mean(axis=0).tolist())),versus=result,
                all_three_lower_positive=all(result[k]["ci"][0]>0 for k in controls[:3]))


def simultaneous_task_intervals(stats,samples,tasks):
    selected=CONTROLS[:3]
    draws=np.stack([samples[t][:,:len(selected)] for t in tasks],axis=1)
    point=np.array([[stats[t]["mean"]["real"]-stats[t]["mean"][c] for c in selected] for t in tasks])
    sd=draws.std(axis=0,ddof=1)
    standardized=np.divide(draws-point,sd,out=np.zeros_like(draws),where=sd>1e-12)
    critical=float(np.quantile(np.abs(standardized).max(axis=(1,2)),.95))
    result={}
    for i,t in enumerate(tasks):
        result[t]={c:[float(point[i,j]-critical*sd[i,j]),float(point[i,j]+critical*sd[i,j])]
                   for j,c in enumerate(selected)}
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("ref",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    rng=np.random.default_rng(20261126)
    summary={}
    lines=["# 只改变内部 steering 向量的配对评测","",
           "Qwen3.5-9B 提案，Llama-3.2-3B-Instruct 作答。每个任务按原五个种子、每个种子 12 道构造题评测。目标模型在各组看到完全相同的提示和选项顺序，使用相同分数读出、精度和批次。真实向量加在 8、10、…、26 号块输入。随机方向通过逐层打乱隐藏维度并翻转随机坐标符号生成，同一层的所有特征接受相同变换。独立搜索的随机组也使用 400 次贝叶斯评估。",""]
    for panel,tasks,title in (("test",TASKS,"九项标准留出测试"),("reserve",tuple(t for t in TASKS if t!="arithmetic"),"八项额外留题")):
        stats={}; samples={}
        for t in tasks:
            stats[t],samples[t]=task_data(args.ref,args.out,t,panel,rng)
        agg=aggregate(stats,samples,tasks)
        minus=aggregate(stats,samples,[t for t in tasks if t!="bias"])
        sim=simultaneous_task_intervals(stats,samples,tasks)
        summary[panel]=dict(tasks=stats,aggregate=agg,without_bias=minus,simultaneous_task_ci=sim)
        lines+=["## "+title,"","| 任务 | 每种子题数 | 关闭 | 真实向量 | 随机同权重 | 随机重新搜索 | 反向注入 | 真实减关闭（百分点） |",
                "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for t in (*tasks,"宏平均"):
            v=agg["mean"] if t=="宏平均" else stats[t]["mean"]
            n="" if t=="宏平均" else str(stats[t]["n"])
            lines.append(f"| {t} | {n} | "+" | ".join(f"{v[k]:.2f}" for k in ARMS)+f" | {v['real']-v['off']:+.2f} |")
        lines+=["","| 真实向量对照组 | 宏平均差（百分点） | 题目配对 95% 区间 | 上涨任务 | 上涨种子 |",
                "|---|---:|---|---:|---:|"]
        labels=("关闭","随机同权重","随机重新搜索","反向注入")
        for k,label in zip(CONTROLS,labels):
            v=agg["versus"][k]
            lo,hi=v["ci"]
            lines.append(f"| {label} | {v['delta']:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {v['positive_tasks']}/{len(tasks)} | {v['positive_seeds']}/5 |")
        c=minus["versus"]["off"]
        lines+=["",f"去掉 bias 后，真实向量相对关闭的均值变化为 {c['delta']:+.2f} 个百分点，配对区间 [{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}]。",""]
    lines+=["不同种子大量共享测试题。上表在各任务内按题目 ID 重采样 5,000 次，同一题的各个种子成组抽取，最后给任务等权。预先指定的三个主要对照是关闭、同权重随机、独立优化随机。已有的标准测试结果曾被查看，此次复查没有根据对照结果重新挑选真实特征、系数或任务。"]
    (args.out/"aggregate.json").write_text(json.dumps(summary,indent=2)+"\n")
    (args.out/"README.md").write_text("\n".join(lines)+"\n")
    for panel,obj in summary.items():
        print(panel,json.dumps(obj["aggregate"],ensure_ascii=False),flush=True)
        print("without bias",panel,obj["without_bias"]["versus"]["off"],flush=True)

if __name__=="__main__":
    main()
