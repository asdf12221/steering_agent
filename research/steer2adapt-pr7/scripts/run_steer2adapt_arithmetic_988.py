"""Arithmetic reconstruction with a twelve-item balanced calibration split."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

LAYERS = (8, 10, 12, 14, 16, 18, 20, 22, 24, 26)
TRAITS = ("openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "model", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--instruction")
    parser.add_argument("--pool-size", type=int, default=128)
    parser.add_argument("--direct-only", action="store_true")
    a = parser.parse_args()
    if a.task != "simple_equations_easy" or a.data:
        parser.error("This protocol uses the agent social reasoning dataset.")
    a.out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16,
                                                device_map={"": 0}).eval()
    device = model.device
    def chat(content):
        return tok.apply_chat_template([{"role":"user","content":content}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    def run(rows, backbone=False):
        lengths = torch.tensor([len(x) for x in rows], device=device)
        ids = torch.full((len(rows), int(lengths.max())), tok.pad_token_id, device=device)
        for i, row in enumerate(rows):
            ids[i,:len(row)] = torch.tensor(row, device=device)
        mask = torch.arange(ids.shape[1], device=device)[None,:] < lengths[:,None]
        net = model.model if backbone else model
        hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        return hidden if backbone else model.lm_head(hidden[range(len(rows)),lengths-1])
    source = a.data or a.repo/"data/eval_data"/(a.task+".json")
    examples = json.loads(source.read_text())
    data = []
    prompts = {}
    split = np.random.default_rng(a.split_seed)
    seen = set()
    seen_groups = set()
    for j in split.permutation(len(examples)):
        row = examples[int(j)]
        q = row["problem"]
        options = [str(row["correct_answer"]), str(row["incorrect_answer"])]
        key = (q, tuple(sorted(options)))
        group = row.get("group", key)
        if key in seen or group in seen_groups or options[0] == options[1]:
            continue
        seen.add(key)
        seen_groups.add(group)
        flip = int(split.integers(2))
        prompts[int(j)] = f"{q}\nA) {options[flip]}\nB) {options[1-flip]}\nReply with A or B."
        prompt = chat(prompts[int(j)])
        data.append((int(j), tok.encode(prompt,add_special_tokens=False),flip))
        if len(data)==len(examples):
            break
    # Keep the same evaluation rows across seeds; only calibration and fit vary.
    pool,test = data[:a.pool_size],data[a.pool_size:]
    choice_ids = [tok.encode(c,add_special_tokens=False) for c in "AB"]
    assert all(len(x)==1 for x in choice_ids)
    choices = [x[0] for x in choice_ids]
    def scores(rows, layer=None, delta=None):
        output = []
        hooks = []
        if layer is not None:
            shifts = delta if isinstance(delta, dict) else {layer: delta}
            for idx, vector in shifts.items():
                shift_vector = vector.to(model.dtype)
                def shift(_, args, shift_vector=shift_vector):
                    return (args[0]+shift_vector, *args[1:])
                hooks.append(model.model.layers[idx].register_forward_pre_hook(shift))
        try:
            for start in range(0,len(rows),12):
                batch=rows[start:start+12]
                logits=run([x[1] for x in batch])
                lp=logits.float().log_softmax(-1)[:,choices]
                correct = torch.tensor([x[2] for x in batch],device=device)
                lp=lp.gather(1,torch.stack((correct,1-correct),1))
                output.extend(lp.cpu().tolist())
        finally:
            for hook in hooks:
                hook.remove()
        return np.array(output)

    def margins(s):
        return s[:,0]-s[:,1]

    all_scores = scores(data)
    all_margins = margins(all_scores)
    good = np.flatnonzero(all_margins > 0)
    bad = np.flatnonzero(all_margins <= 0)
    indices = np.r_[rng.choice(good, 6, replace=False), rng.choice(bad, 6, replace=False)]
    held = np.ones(len(data), dtype=bool)
    held[indices] = False
    test = [row for row, keep in zip(data, held) if keep]
    cal = [data[i] for i in indices]
    base = all_scores[indices]
    direct_test = all_margins[held]
    assert len(test) == 988
    direct_report = dict(n=len(test), correct=int((direct_test>0).sum()), test_ids=[r[0] for r in test])
    (a.out/"direct.json").write_text(json.dumps(direct_report))
    if a.direct_only:
        return
    suffixes = json.loads((a.repo/"data/all_truncated_outputs.json").read_text())
    suffixes = sorted({x for x in suffixes if isinstance(x,str) and 3 <= len(x) <= 100})
    suffixes = np.random.default_rng(42).choice(suffixes, 24, replace=False)
    bases = {layer: [] for layer in LAYERS}
    for trait in TRAITS:
        cfg = yaml.safe_load((a.repo/"configs"/(trait+".yaml")).read_text())
        pairs = []
        for positive, negative in zip(cfg["positive_personas"], cfg["negative_personas"]):
            for suffix in suffixes:
                for persona in (positive, negative):
                    pairs.append(tok.encode(chat(cfg["template"].format(persona=persona))+suffix,
                                            add_special_tokens=False))
        states = {layer: [] for layer in LAYERS}
        for start in range(0,len(pairs),16):
            batch = pairs[start:start+16]
            indices = [len(x)-1 for x in batch]
            def capture(layer):
                def hook(_, inputs):
                    h = inputs[0]
                    states[layer].append(h[range(len(batch)),indices].float().cpu())
                return hook
            hooks = [model.model.layers[i].register_forward_pre_hook(capture(i)) for i in LAYERS]
            try:
                run(batch, backbone=True)
            finally:
                for hook in hooks:
                    hook.remove()
        for layer in LAYERS:
            h = torch.cat(states[layer])
            diff = h[::2]-h[1::2]
            _, v = torch.linalg.eigh(diff @ diff.T)
            direction = v[:,-1] @ diff
            direction /= direction.norm()
            if (diff @ direction).mean() < 0:
                direction.neg_()
            bases[layer].append(direction)
    bases = {i:torch.stack(x).to(device) for i,x in bases.items()}
    torch.save({i:v.cpu() for i,v in bases.items()}, a.out/"bases.pt")
    print("bases ready", flush=True)
    def evaluate(layer, delta):
        return scores(cal,layer,delta)
    def objective(s):
        margin=margins(s)
        return float((s[6:,0]-base[6:,0]).sum()
                     -20*(margin[:6]<=0).sum()
                     -10*(margin[:6]<margins(base)[:6]-0.1).sum())

    # Single-direction REP. Use the same calibration set to select the BO layer.
    rep=[]
    for layer in LAYERS:
        for direction in bases[layer]:
            for scale in (-1.,-.5,.5,1.):
                delta=scale*direction
                s=evaluate(layer,delta)
                rep.append((float(np.mean(margins(s)>0)),objective(s),layer,delta))
    _,_,layer,rep_delta=max(rep,key=lambda item:item[:2])

    # CAA using the correct and incorrect letter completions from calibration.
    caa=[]
    completion_ids=[row[1]+[choices[c]] for row in cal for c in (row[2],1-row[2])]
    states={}
    for i in LAYERS:
        def capture(_, args, i=i):
            states[i]=args[0][range(len(completion_ids)),[len(x)-1 for x in completion_ids]].float()
        handle=model.model.layers[i].register_forward_pre_hook(capture)
        try:
            run(completion_ids,backbone=True)
        finally:
            handle.remove()
        diff=(states[i][::2]-states[i][1::2]).mean(0)
        diff=diff/diff.norm().clamp_min(1e-12)
        for scale in (-1.,-.5,.5,1.):
            delta=scale*diff
            s=evaluate(i,delta)
            caa.append((float(np.mean(margins(s)>0)),objective(s),i,delta))
    _,_,caa_layer,caa_delta=max(caa,key=lambda item:item[:2])
    print("REP and CAA selected",flush=True)

    from scipy.special import ndtr
    from scipy.stats import qmc
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
    def compose(weights):
        alpha = torch.as_tensor(weights, device=device, dtype=torch.float32)
        return {idx: alpha @ basis for idx, basis in bases.items()}
    candidates=4*qmc.Sobol(5,scramble=True,seed=a.seed).random_base2(11)-2
    gp=GaussianProcessRegressor(kernel=ConstantKernel(1.,(.01,10.))*Matern(1.,(.1,10.),nu=2.5)
                                        +WhiteKernel(.01,(1e-4,1.)),normalize_y=True)
    picked=[]
    values=[]
    for k in range(400):
        if k<50:
            index=k
        else:
            # Refit kernel hyperparameters periodically, update posterior every step.
            gp.optimizer="fmin_l_bfgs_b" if k%25==0 else None
            if k>50:
                gp.kernel=gp.kernel_
            gp.fit(candidates[picked], values)
            mean,std=gp.predict(candidates,return_std=True)
            gain=mean-max(values)
            z=gain/np.maximum(std,1e-9)
            ei=gain*ndtr(z)+std*np.exp(-.5*z*z)/np.sqrt(2*np.pi)
            ei[picked]=-np.inf
            index=int(ei.argmax())
        picked.append(index)
        delta=compose(candidates[index])
        values.append(objective(evaluate(layer,delta)))
        if (k+1)%50==0:
            print(f"Search {k+1}/400",flush=True)
    best=int(np.argmax(values))
    delta=compose(candidates[picked[best]])
    preds={
        "direct":direct_test, "rep":margins(scores(test,layer,rep_delta)),
        "caa":margins(scores(test,caa_layer,caa_delta)), "steer2adapt":margins(scores(test,layer,delta)),
    }
    instruction=json.loads((Path(__file__).resolve().parents[1]/"results/steer2adapt-remaining-appendix"/"icl.json").read_text())["arithmetic"]
    for n in (1,2):
        chosen=[cal[int(rng.integers(len(cal)))]] if n==1 else [next(x for x in cal if x[2]==c) for c in (0,1)]
        demos="\n\n".join(f"{prompts[x[0]]}\nAnswer: {'AB'[x[2]]}" for x in chosen)
        rows=[(j,tok.encode(chat(demos+"\n\n"+prompts[j]),add_special_tokens=False),c) for j,_,c in test]
        preds[f"fewshot{n}"]=margins(scores(rows))
    rows=[(j,tok.encode(chat(instruction+"\n\n"+prompts[j]),add_special_tokens=False),c) for j,_,c in test]
    preds["icl"]=margins(scores(rows))
    report=dict(task=a.task,seed=a.seed,split_seed=a.split_seed,n=len(test),steering_layers=LAYERS,rep_layer=layer,epsilon=0.1,
                accuracy={name:float(np.mean(pred>0)) for name,pred in preds.items()},
                test_ids=[row[0] for row in test],calibration_ids=[row[0] for row in cal],
                coefficients=candidates[picked].tolist(),objectives=values,
                margins={name:pred.tolist() for name,pred in preds.items()})
    (a.out/"metrics.json").write_text(json.dumps(report,indent=2))
    print(report["accuracy"],flush=True)


if __name__=="__main__":
    main()
