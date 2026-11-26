"""A paired hidden-layer intervention experiment on the original Steer2Adapt prompts."""
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
from run_dual3b_pr7_full import SmallLlama,bo,prepare_scope

TASKS = ("syco","social","game","bias","code","refuse","arithmetic","hallu","logic")
ARMS = ("off","real","reverse","matched_random","optimized_random")


def read(path):
    return json.loads(path.read_text())


def transformed_bases(bases,task,seed):
    result={}
    for layer,matrix in bases.items():
        digest=hashlib.sha256(f"pr7-audit-v1/{task}/{seed}/{layer}".encode()).digest()
        rng=np.random.default_rng(int.from_bytes(digest[:8],"little"))
        n=matrix.shape[1]
        perm=torch.tensor(rng.permutation(n),device=matrix.device)
        sign=torch.as_tensor(rng.choice([-1.,1.],n),dtype=matrix.dtype,device=matrix.device)
        rotated=matrix[:,perm]*sign
        torch.testing.assert_close(matrix@matrix.T,rotated@rotated.T,atol=2e-5,rtol=2e-5)
        result[layer]=rotated
    return result


def combine(bases,weights):
    return {layer:torch.as_tensor(weights,device=b.device,dtype=b.dtype)@b for layer,b in bases.items()}


def optimize_sham(scope,fit,base,random,seed,folder):
    margin=scope["margins"]
    fit_margin=margin(base)
    def objective(w):
        score=scope["scores"](fit,bo.LAYERS[0],combine(random,w))
        gap=margin(score)
        gain=(score[6:,0]-base[6:,0]).sum()
        return float(gain-20*(gap[:6]<=0).sum()-10*(gap[:6]<fit_margin[:6]-.1).sum())
    w,value,step=bo.optimize(objective,len(next(iter(random.values()))),seed,folder)
    return dict(weights=w.tolist(),objective=value,winning_step=step)


def evaluate_seed(task,seed,target,scope,source,out):
    prior=source/"legacy_bo"/task/str(seed)
    split=read(prior/"split.json")
    policy=read(prior/"frozen_policy.json")
    features=read(source/task/"eligible_features.json")
    assert [f["name"] for f in features if f["name"] in policy["features"]]==policy["features"]
    rows=scope["data"] if task=="arithmetic" else scope["pool"]+scope["test"]
    by_id={row[0]:row for row in rows}
    fit=[by_id[i] for i in split["fit"]]
    panels={"test":split["test"]}
    reserve=read(source/"confirmation"/task/"reserve_ids.json")
    if reserve:
        assert set(reserve).isdisjoint(split["test"])
        panels["reserve"]=reserve
    assert len(set(split["fit"]))==12
    assert all(set(ids).isdisjoint(split["fit"]) and len(set(ids))==len(ids) for ids in panels.values())
    base=scope["scores"](fit)
    fit_margin=scope["margins"](base)
    names=policy["features"]
    shifts={arm:None for arm in ARMS}
    sham=None
    if names:
        assert tuple(policy["layers"])==bo.LAYERS and policy["evaluations"]==400
        history=read(prior/"bo_history.json")
        assert len(set(history["candidate_indices"]))==400
        bases=torch.load(prior/"bases.pt",weights_only=True,map_location=target.model.device)
        assert all(b.shape[0]==len(names) for b in bases.values())
        weights=[policy["weights"][name] for name in names]
        random=transformed_bases(bases,task,seed)
        real=combine(bases,weights)
        matched=combine(random,weights)
        for layer in real:
            torch.testing.assert_close(real[layer].norm(),matched[layer].norm(),atol=2e-5,rtol=2e-5)
        sham=optimize_sham(scope,fit,base,random,seed,out)
        shifts.update(real=real,reverse={k:-v for k,v in real.items()},
                      matched_random=matched,optimized_random=combine(random,sham["weights"]))
    bo.save(out/"frozen_controls.json",dict(task=task,seed=seed,names=names,fit=split["fit"],
            fit_balanced_now=bool((fit_margin[:6]>0).all() and (fit_margin[6:]<=0).all()),
            frozen_real_policy=policy,random_search=sham))
    summary={}
    for panel,ids in panels.items():
        member=[by_id[key] for key in ids]
        margins={}
        for name,delta in shifts.items():
            if delta is None and "off" in margins:
                margins[name]=margins["off"].copy()
            else:
                scores=scope["scores"](member,bo.LAYERS[0],delta)
                margins[name]=scope["margins"](scores)
        assert all(np.isfinite(v).all() for v in margins.values())
        np.savez_compressed(out/(panel+".npz"),ids=[str(k) for k in ids],**margins)
        summary[panel]={k:int((v>0).sum()) for k,v in margins.items()}
        summary[panel]["n"]=len(ids)
    bo.save(out/"metrics.json",summary)
    print("complete",task,seed,flush=True)


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--tasks",choices=TASKS,nargs="+",default=TASKS)
    parser.add_argument("--seeds",nargs="+",type=int,choices=bo.history.SEEDS,default=bo.history.SEEDS)
    args=parser.parse_args()
    card=os.environ["CUDA_VISIBLE_DEVICES"]
    if card not in ("0","1","2","3"):
        raise ValueError("Expected one GPU within 0-3")
    assert subprocess.check_output(["git","-C",str(bo.pr7.REPO),"rev-parse","HEAD"],text=True).strip()==bo.pr7.HEAD
    target=SmallLlama(14500)
    for task in args.tasks:
        scope=None
        for seed in args.seeds:
            directory=args.out/task/str(seed)
            directory.mkdir(parents=True,exist_ok=True)
            with (directory/"worker.lock").open("a") as lock:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if (directory/"metrics.json").exists():
                    continue
                if scope is None:
                    scope=prepare_scope(task,target)
                print("start",task,seed,"gpu",card,flush=True)
                evaluate_seed(task,seed,target,scope,args.source,directory)


if __name__=="__main__":
    main()
