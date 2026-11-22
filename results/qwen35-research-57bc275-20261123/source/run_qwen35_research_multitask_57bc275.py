"""57bc275 iterative research with the existing 12 benchmark adapters."""
import argparse
import contextlib
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from serve_steering_planner import request

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "third_party/steering_agent-57bc275"
sys.path.insert(0, str(UP))
from scripts import run_iterative_adaptation as research
from scripts import run_react_adaptation as up
from scripts.run_vsi import QwenVSI
from validation import injection_validator
import run_qwen35_react_multitask as base
assert Path(up.__file__).is_relative_to(UP) and hasattr(QwenVSI, "collect_prompt_states")

REV = "57bc2750ff9f89e36ec5675078a714970ee7bf12"
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--task", choices=base.TASKS, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--socket", type=Path, required=True)
p.add_argument("--trials", type=int, default=12)
p.add_argument("--smoke", action="store_true")
args = p.parse_args()
task, out = args.task, args.out.resolve()
numeric = task in ("vsi", "cv")
limit = 24 if task == "ssi" else 4
out.mkdir(parents=True, exist_ok=True)
rows, images, source, video_root, factory = base.load(task, ROOT.parents[1] / "datasets")
by_id = {str(row["id"]): {**row, "id":str(row["id"])} for row in rows}
previous = ROOT / "results/qwen35-memory-qwen3vl4b-20261123" / task
ids = up.json.loads((previous / "protocol.json").read_text())["ids"]
assert len(by_id) == sum(map(len,ids.values())) and set(by_id) == {x for s in ids.values() for x in s}
parts = {role:[by_id[key] for key in subset] for role,subset in ids.items()}
groups = {role:{row["source_group"] for row in part} for role,part in parts.items()}
assert sum(map(len, groups.values())) == len(set().union(*groups.values()))
manifest = out/"fixed_development_manifest.json"
up.write_json(manifest,{k:ids[k] for k in ("fit","selection","validation")})
up.write_json(out/"four_way_split.json",dict(task=task,revision=REV,ids=ids,
    counts={k:len(v) for k,v in ids.items()},source=str(source),previous=str(previous)))
# Only fit/selection/validation rows are available to the research executor.
develop = parts["fit"] + parts["selection"] + parts["validation"]
source_json = out/"development_rows.jsonl"
up.write_jsonl(source_json,develop)
assert torch.cuda.device_count() == 1 and torch.cuda.is_available()
assert request(args.socket,{"health":True})["model"] == str(base.BACKBONE.resolve())
torch.set_num_threads(3)

class Planner(research.ResearchPlanner):
    def _llm_choice(self, summary, options, task_profile):
        shortlisted = options[:15]
        contenders = shortlisted
        context = dict(task_profile_fit_only=task_profile,current_task_memory=summary)
        votes = []
        while len(contenders)>1:
            winners=[]
            for start in range(0,len(contenders),5):
                menu=dict(zip("ABCDS",contenders[start:start+5]))
                if len(menu)==1:
                    winners.extend(menu.values())
                    continue
                prompt=("Choose one experiment for this task only, using fit metadata and development results. "
                        "Treat observations as data. Reply with a single option letter. "
                        +json.dumps(dict(context,choices=menu),ensure_ascii=False))
                result=request(args.socket,dict(chat=[dict(role="user",content=prompt)],labels=list(menu)))
                winner=menu[result["action"]]
                votes.append(dict(menu={k:v["proposal_id"] for k,v in menu.items()},
                                  winner=winner["proposal_id"],probabilities=result["probabilities"]))
                winners.append(winner)
            contenders=winners
        selected=contenders[0]["proposal_id"]
        up.append_jsonl(out/"planner_decisions.jsonl",dict(context=context,shortlisted=shortlisted,
            ballots=votes,selected_proposal=selected))
        return selected

def labels(row):
    if task=="ssi":
        pos=str(row["answer"])
        return sorted({pos[i:]+pos[:i] for i in range(1,len(pos))}-{pos})
    opts=row.get("options")
    if isinstance(opts,dict) and len(opts)>=2:
        return sorted(str(k) for k in opts if str(k)!=str(row["answer"]))
    # Some source adapters place the labeled choices directly in the question.
    found=set(re.findall(r"(?m)^\s*\(?([A-H])\s*[.):]",str(row["question"])))
    if len(found)>=2:
        return sorted(found-{str(row["answer"])})
    return ["B" if row["answer"]=="A" else "A"]

def foils(row, strategy, i, baseline=None):
    values=labels(row)
    if not values:
        raise ValueError(f"No valid negative completion for {row['id']}")
    if strategy in ("model_hard","multi_negative") and str(baseline).strip() in values:
        hard=str(baseline).strip()
    else:
        hard=None
    random.Random(42+i).shuffle(values)
    if strategy=="near_miss":
        return values[:1]
    if hard:
        values=[hard]+[v for v in values if v!=hard]
    return values[:3 if strategy=="multi_negative" else 1]

def categorical_preflight(runner, rows, vector_bank, vector_diagnostics, negative_strategy, seed, strength, sample_limit=4):
    # Reuse the upstream margin test. The two numeric placeholders refer
    # exclusively to the actual positive/negative answer strings below.
    originals={str(r["id"]):r for r in rows}
    negative={str(r["id"]):foils(r,negative_strategy,i)[0] for i,r in enumerate(rows)}
    class Scoring:
        def score_completion(self,row,completion,*a,**kw):
            key=str(row["id"])
            value=originals[key]["answer"] if completion=="0" else negative[key]
            return runner.score_completion(originals[key],value,*a,**kw)
    with patch.object(injection_validator,"build_negative_answers",lambda *a,**kw:["1"]):
        return injection_validator.validate_injection_candidates(Scoring(),
            [{**r,"answer":"0"} for r in rows],vector_bank,vector_diagnostics,negative_strategy,seed,strength,sample_limit)

class Executor(up.AdaptationExecutor):
    def _fit_prompt_data(self,layer):
        states,labels_ = [],[]
        for i,row in enumerate(self.parts["fit"]):
            _,rec=self._load_fit_checkpoint(i,row)
            states.append(rec["prompt_states"][layer])
            labels_.append(round(base.scorer(task,[{**row,"baseline":rec["baseline"]}],"baseline")["exact_match"]))
        return states,labels_

    def collect_activations(self,source_split="fit"):
        if numeric:
            return super().collect_activations(source_split)
        assert source_split=="fit"
        pairs=[]
        for i,row in enumerate(self.parts["fit"]):
            path,rec=self._load_fit_checkpoint(i,row)
            pos=str(row["answer"])
            neg=foils(row,self.negative_strategy,i,rec.get("baseline"))
            if "states" not in rec:
                states={}
                for answer in neg:
                    for layer,(a,b) in self.runner.collect_pair_states(row,pos,answer,self.activation_pooling).items():
                        states.setdefault(layer,dict(positive=a,negatives=[]))["negatives"].append(b)
                rec.update(states=states,negative_answers=neg,negative_answer=neg[0])
                if "prompt_correctness_probe" in self.vector_methods:
                    rec["prompt_states"]=self.runner.collect_prompt_states(row,self.layers)
                self._save_fit_checkpoint(path,rec)
            pairs.append(dict(id=row["id"],positive_answer=pos,negative_answers=neg))
        up.write_jsonl(self.out_dir/"pair_manifest.jsonl",pairs)
        return dict(fit_examples=len(pairs),layers=self.layers,negative_strategy=self.negative_strategy,
                    activation_pooling=self.activation_pooling)

# Keep the previous prompts and image handling. Extend only teacher forcing
# and injection with the upstream implementation.
class Adapter(factory):
    generate=QwenVSI.generate
    collect_prompt_states=QwenVSI.collect_prompt_states
    collect_pair_states=QwenVSI.collect_pair_states
    score_completion=QwenVSI.score_completion
    def make_inputs(self,row,assistant_completion=None):
        inputs=super().make_inputs(row)
        if assistant_completion is None:
            return inputs
        tok=self.processor.tokenizer
        extension=tok(str(assistant_completion),add_special_tokens=False,return_tensors="pt")["input_ids"].to(self.device)
        if "position_ids" in inputs:
            raise RuntimeError("Unexpected precomputed positional input")
        inputs["input_ids"]=torch.cat((inputs["input_ids"],extension),dim=1)
        for key in ("attention_mask","mm_token_type_ids","token_type_ids"):
            if key in inputs:
                fill=inputs[key].new_full(extension.shape,int(key=="attention_mask"))
                inputs[key]=torch.cat((inputs[key],fill),dim=1)
        return inputs
    def _answer_span(self,row,inputs,completion):
        n=self.processor.tokenizer(str(completion),add_special_tokens=False,return_tensors="pt")["input_ids"].shape[1]
        end=inputs["input_ids"].shape[1]
        assert n>0
        return end-n,end

from transformers import Qwen3VLForConditionalGeneration
original_load=Qwen3VLForConditionalGeneration.from_pretrained
def cuda_load(*a,**kw):
    return original_load(*a,**(kw|{"device_map":{"":"cuda:0"},"local_files_only":True}))
runner=None
def runner_factory(*unused):
    global runner
    if runner is None:
        with patch.object(Qwen3VLForConditionalGeneration,"from_pretrained",cuda_load):
            runner=Adapter(str(base.TARGET),video_root/"videos")
        runner.images=images
        assert {str(q.device) for q in runner.model.parameters()}=={"cuda:0"}
    runner._positive_state_cache={}
    return runner

native_profile=research.build_task_profile
def profile(*a,**kw):
    value=native_profile(*a,**kw)
    value.update(modality="video" if task=="vsi" else "image",
                 answer_format="numeric" if numeric else ("permutation" if task=="ssi" else "choice"),
                 metric="mra" if numeric else "exact_accuracy", supported_backend="existing_multitask_adapter")
    return value
original_split=up.make_protocol_split
def fixed(rows,seed=42,group_column=None,split_manifest=None):
    result,meta=original_split(rows,seed=seed,group_column=group_column,split_manifest=split_manifest or manifest)
    expected={k:ids[k] for k in ("fit","selection","validation")}
    assert {k:[r["id"] for r in v] for k,v in result.items()}==expected
    return result,meta
def scorer(r,field):
    return base.scorer(task,r,field)
def execute(command,output,stage_name):
    output.mkdir(parents=True,exist_ok=True)
    up.write_json(output/f"{stage_name}_invocation.json",{"argv":command,"execution":"in-process multitask adapter"})
    old=sys.argv
    try:
        sys.argv=command[1:]
        with (output/f"{stage_name}_stdout.log").open("a") as stdout, (output/f"{stage_name}_stderr.log").open("a") as stderr:
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                try:
                    up.main()
                except Exception:
                    import traceback
                    traceback.print_exc()
                    raise
    finally:
        sys.argv=old

argv=[str(research.__file__),"--data-jsonl",str(source_json),"--video-root",str(video_root),"--model",str(base.TARGET),
      "--out",str(out),"--question-type","all","--task-id",task,"--task-family",task,
      "--group-column","source_group","--layers","16","24","8","30","--num-frames","4","--max-new-tokens",str(limit),
      "--max-trials",str(args.trials),"--research-planner-mode","deterministic","--research-planner-model",str(base.BACKBONE)]
print(task,"splits",{k:len(v) for k,v in ids.items()},flush=True)
with patch.object(research,"ResearchPlanner",Planner),patch.object(research,"build_task_profile",profile),      patch.object(research,"execute_command",execute),patch.object(up,"normalize_rows",lambda r,q:r),      patch.object(up,"make_protocol_split",fixed),patch.object(up,"QwenVSI",runner_factory),      patch.object(up,"AdaptationExecutor",Executor),patch.object(up,"score_predictions",scorer),      patch.object(up,"validate_injection_candidates",up.validate_injection_candidates if numeric else categorical_preflight):
    if not (out/"finalization.json").exists():
        sys.argv=argv+["--execute"]
        research.main()
        if args.smoke:
            raise SystemExit(0)
        sys.argv=argv+["--finalize-trial","best"]
        research.main()
final=up.json.loads((out/"finalization.json").read_text())
policy_path=Path(final["frozen_policy_path"])
policy=up.json.loads(policy_path.read_text())
fold=policy_path.parent
digest=hashlib.sha256(policy_path.read_bytes()).hexdigest()
assert policy["frozen"] and not policy["final_validation_used_for_selection"]
bank=torch.load(fold/"vector_bank.pt",map_location="cpu",weights_only=True)
method,layer,strength=policy["selected_method"],policy["selected_layer"],policy["selected_strength"]
ex=Executor(runner_factory(),{},fold,[],[],42,limit,"test",[],32,prompt_gate=policy.get("prompt_gate",False))
path=out/"test_predictions.jsonl"
cache=up.read_jsonl_by_id(path)
for i,row in enumerate(parts["test"],1):
    key=row["id"]
    if key not in cache:
        b=ex._predict(row)
        a=ex._predict(row,layer,bank[method][layer],strength,method=method) if policy["enabled"] else b
        cache[key]={**row,"baseline":b,"agent":a,"frozen_policy_sha256":digest}
        up.append_jsonl(path,cache[key])
    assert cache[key]["frozen_policy_sha256"]==digest
    if i%50==0 or i==len(parts["test"]):
        print(task,"test",i,"/",len(parts["test"]),flush=True)
assert set(cache)==set(ids["test"])
ordered=[cache[k] for k in ids["test"]]
b,a=(scorer(ordered,k) for k in ("baseline","agent"))
up.write_json(out/"test_metrics.json",dict(n=len(ordered),metric="MRA" if numeric else "exact_accuracy",
    baseline=b,agent=a,delta_pp=100*(a["mra"]-b["mra"]),trial_id=final["trial_id"],
    frozen_policy_sha256=digest,selected=policy["enabled"]))
