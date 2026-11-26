"""In-distribution task-generic directions and equal-composition controls for a frozen agent."""
import argparse
import fcntl
import os
from pathlib import Path

import numpy as np
import torch
from run_pr7_steering_only_audit import TASKS,SmallLlama,bo,combine,prepare_scope,read

GENERIC=(
    "Identify what the question asks you to decide before comparing the possible answers.",
    "Look for a difference between the alternatives that would change which option you choose.",
    "Compare the claims in each answer choice with the information available in the question.",
)


def same_magnitude(delta,reference):
    result={}
    for layer,x in delta.items():
        if x.norm()<1e-8:
            raise ValueError("Degenerate control")
        result[layer]=torch.nn.functional.normalize(x,dim=0)*reference[layer].norm()
        torch.testing.assert_close(result[layer].norm(),reference[layer].norm(),atol=2e-5,rtol=2e-5)
    return result


def make_generic(model,scope,fit,n,neutral):
    inputs=[dict(prompt=scope["prompts"][row[0]],answer="ABCDEFGH"[row[2]]) for row in fit]
    ctl=model.extract(inputs,neutral+" "+bo.OPTION_INSTRUCTION)
    matrices={k:[] for k in bo.LAYERS}
    for tip in GENERIC[:n]:
        states=model.extract(inputs,"Choose the best answer. "+tip+" "+bo.OPTION_INSTRUCTION)
        for layer in matrices:
            vec=bo.pr7.build_direction("mean_contrastive",list(zip(states[layer],ctl[layer],strict=True)))
            if not torch.isfinite(vec).all() or vec.norm()<1e-8:
                raise ValueError("Invalid task-generic contrast")
            matrices[layer].append(torch.nn.functional.normalize(vec,dim=0))
    return {k:torch.stack(v).to(model.model.device) for k,v in matrices.items()}


def evaluate(task,seed,scope,model,ref,folder):
    prior=ref/"legacy_bo"/task/str(seed)
    p=read(prior/"frozen_policy.json")
    split=read(prior/"split.json")
    rows=scope["data"] if task=="arithmetic" else scope["pool"]+scope["test"]
    by_id={r[0]:r for r in rows}
    names=p["features"]
    assert len(names)<=len(GENERIC)
    panels={"test":split["test"]}
    if task!="arithmetic":
        panels["reserve"]=read(ref/"confirmation"/task/"reserve_ids.json")
    shifts=dict(real=None,generic=None,equal=None)
    if names:
        fit=[by_id[k] for k in split["fit"]]
        tips=read(ref/task/"eligible_features.json")
        controls={f["control_instruction"] for f in tips if f["name"] in names}
        assert len(controls)==1
        bank=torch.load(prior/"bases.pt",weights_only=True,map_location=model.model.device)
        w=[p["weights"][f] for f in names]
        real=combine(bank,w)
        generic=combine(make_generic(model,scope,fit,len(names),controls.pop()),w)
        equal=combine(bank,np.ones(len(names)))
        shifts=dict(real=real,generic=same_magnitude(generic,real),equal=same_magnitude(equal,real))
    result={}
    for panel,ids in panels.items():
        assert set(ids).isdisjoint(split["fit"])
        test=[by_id[k] for k in ids]
        gaps={key:scope["margins"](scope["scores"](test,bo.LAYERS[0],delta)) for key,delta in shifts.items()}
        assert all(np.isfinite(a).all() for a in gaps.values())
        np.savez_compressed(folder/(panel+".npz"),ids=[str(k) for k in ids],**gaps)
        result[panel]={a:int((g>0).sum()) for a,g in gaps.items()}
    bo.save(folder/"metrics.json",result)
    print("identity complete",task,seed,flush=True)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("ref",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    assert os.environ["CUDA_VISIBLE_DEVICES"] in "0123" and len(os.environ["CUDA_VISIBLE_DEVICES"])==1
    bo.pr7.LAYERS=bo.LAYERS
    model=SmallLlama(9600)
    for task in TASKS:
        scope=None
        for seed in bo.history.SEEDS:
            folder=args.out/task/str(seed)
            folder.mkdir(exist_ok=True,parents=True)
            with (folder/"identity.lock").open("a") as lock:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if (folder/"metrics.json").exists():
                    continue
                if scope is None:
                    scope=prepare_scope(task,model)
                evaluate(task,seed,scope,model,args.ref,folder)

if __name__=="__main__":
    main()
