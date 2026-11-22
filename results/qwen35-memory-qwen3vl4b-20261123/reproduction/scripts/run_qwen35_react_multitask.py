"""Qwen3.5 planner with ReAct's CAA executor and Qwen3-VL-4B task adapters."""
import argparse
import fcntl
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from run_frozen_multitask import (ROOT, TASKS, LAYERS, STRENGTHS, load, split_task,
                                  collect, numeric_mra, spatial_correct, additional_correct)
from run_vsi import QwenVSI, average_contrast, parse_number, format_number, make_negative_answer

REV = "07568a8753311a0456224ce58c7fbd6803e9b015"
SRC = ROOT / "third_party/steering_agent-07568a8/scripts"
sys.path.insert(0, str(SRC))
import run_react_adaptation as react
sys.path.remove(str(SRC))
PRIOR = ROOT / "results/frozen-toolbox-multitask-20261122/seed-42"
BACKBONE = ROOT.parents[1] / "models/Qwen3.5-9B"
TARGET = ROOT.parent / "image-token-selector/models/Qwen3-VL-4B-Instruct"


def scorer(task, rows, field):
    numeric = task in ("vsi", "cv")
    def exact(row):
        if numeric:
            return parse_number(row[field]) == parse_number(row["answer"])
        fn = additional_correct if "format" in row else spatial_correct
        return fn(row[field], row)
    acc = sum(exact(r) for r in rows) / len(rows)
    return dict(n=len(rows), exact_match=acc, mra=(
        sum(numeric_mra(r[field], r["answer"]) for r in rows) / len(rows)
        if numeric else acc))


class Executor(react.AdaptationExecutor):
    def _predict(self, row, layer=None, direction=None, strength=0.0):
        return QwenVSI.generate(self.runner, row, layer, direction, strength, self.max_new_tokens)

    def analyze_task(self):
        fit = self.parts["fit"]
        result = dict(task=self.task, metric=self.metric, counts={k:len(v) for k,v in self.parts.items()},
                      fit_questions=[r["question"] for r in fit[:3]])
        react.write_json(self.out_dir / "task_profile.json", result)
        return result

    def construct_vectors(self):
        samples = {layer: [] for layer in self.layers}
        records = []
        for i, row in enumerate(self.parts["fit"]):
            baseline = self._predict(row)
            answer = row["answer"]
            if self.task in ("vsi", "cv"):
                number = parse_number(answer)
                pos = format_number(number)
                neg = make_negative_answer(number, parse_number(baseline), self.seed + i)
            else:
                pos = answer
                neg = answer[1:] + answer[:1] if self.task == "ssi" else ("B" if answer == "A" else "A")
            inputs = self.runner.make_inputs(row)
            p = collect(self.runner, inputs, pos, self.layers)
            n = collect(self.runner, inputs, neg, self.layers)
            for layer in self.layers:
                samples[layer].append((p[layer], n[layer]))
            records.append({**row, "baseline":baseline,"positive":pos,"negative":neg})
        self.directions = {k:average_contrast(v) for k,v in samples.items()}
        torch.save(self.directions, self.out_dir / "directions.pt")
        react.write_jsonl(self.out_dir / "fit_baseline.jsonl", records)
        result = {}
        for layer, values in samples.items():
            dif = torch.stack([a-b for a,b in values])
            avg = self.directions[layer]
            result[layer] = dict(mean_norm=float(avg.norm()),
                                 mean_pair_norm=float(dif.norm(dim=-1).mean()),
                                 mean_cosine=float(torch.nn.functional.cosine_similarity(dif, avg[None], dim=-1).mean()))
        return dict(layer_statistics=result, fit_baseline=scorer(self.task,records,"baseline"))

    def select_parameters(self):
        with patch.object(react,"score_predictions",lambda rows,field:scorer(self.task,rows,field)):
            result = super().select_parameters()
        self.policy["gate"] = f"enable only when candidate {self.metric} exceeds selection baseline"
        react.write_json(self.out_dir / "policy.json",self.policy)
        return result

    def final_validation(self):
        self.final_report = self.evaluate_split("validation")
        return self.final_report

    def evaluate_split(self, split):
        path = self.out_dir / f"{split}_predictions.jsonl"
        records = react.read_jsonl_by_id(path)
        enabled = self.policy["enabled"]
        layer = self.policy["selected_layer"]
        strength = self.policy["selected_strength"]
        direction = self.directions[layer] if enabled else None
        rows = self.parts[split]
        for i,row in enumerate(rows):
            key = str(row["id"])
            if key not in records:
                baseline = self._predict(row)
                agent = self._predict(row,layer,direction,strength) if enabled else baseline
                record = {**row,"baseline":baseline,"agent":agent}
                react.append_jsonl(path,record)
                records[key] = record
            if i % 100 == 0:
                print(f"{self.task} {split} {i+1}/{len(rows)}",flush=True)
        ordered = [records[str(row["id"])] for row in rows]
        base,agent = (scorer(self.task,ordered,key) for key in ("baseline","agent"))
        report = dict(n=len(rows),metric=self.metric,baseline=base,agent=agent,
                      delta_pp=100*(agent["mra"]-base["mra"]),selected=enabled)
        react.write_json(self.out_dir / f"{split}_metrics.json", report)
        return report

    def export_adapted_model(self):
        selected = self.policy["selected_layer"]
        path = self.out_dir / "adapted_model.pt"
        torch.save(dict(model=self.target_model,policy=self.policy,
                        direction=self.directions.get(selected), counts={k:len(v) for k,v in self.parts.items()}),path)
        return dict(artifact=str(path),policy_enabled=self.policy["enabled"])


class Planner(react.ReActPlanner):
    def __init__(self, executor, model, device, lock):
        self.ex = executor
        self.model = model
        self.device = device
        self.lock = lock

    def decide(self, state):
        action, reason = super().decide(state)
        if action != "SELECT_PARAMETERS":
            return action, reason
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
        layers,strengths = list(self.ex.layers), list(self.ex.strengths)
        prompt = ("You are selecting a bounded activation steering sweep for Qwen3-VL-4B. "
                  "Use only the following direction-fit diagnostics. Choose exactly two distinct "
                  "layers and two distinct strengths from the allowed lists. We will test their "
                  "Cartesian product on a separate selection split. Return only a JSON object "
                  'with keys "layers" and "strengths".\n' + json.dumps(dict(
                      task=state.task_profile, fit=state.vector_observation,
                      allowed_layers=layers, allowed_strengths=strengths),ensure_ascii=False))
        device = torch.device(self.device)
        with self.lock.open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            processor = AutoProcessor.from_pretrained(self.model,local_files_only=True)
            model = Qwen3_5ForConditionalGeneration.from_pretrained(
                self.model,local_files_only=True,dtype=torch.bfloat16,device_map={"":str(device)},
                attn_implementation="sdpa").eval()
            chat = [{"role":"user","content":prompt}]
            template = processor.apply_chat_template(chat,tokenize=False,add_generation_prompt=True,enable_thinking=False)
            inputs = processor.tokenizer(template,add_special_tokens=False,return_tensors="pt").to(device)
            with torch.inference_mode():
                result = model.generate(**inputs,do_sample=False,max_new_tokens=192)
            text = processor.tokenizer.decode(result[0,inputs.input_ids.shape[1]:],skip_special_tokens=True)
            print(f"{self.ex.task} planner CUDA {device}: {text}",flush=True)
            del result, inputs, model
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
        match = re.search(r"\{[^{}]*\}",text)
        try:
            d = json.loads(match.group()) if match else {}
            ll,ss = d["layers"],d["strengths"]
            if not (len(set(ll)) == len(ll) == len(set(ss)) == len(ss) == 2
                    and all(type(i) is int and i in layers for i in ll)
                    and all(type(i) in (float,int) and i in strengths for i in ss)):
                raise ValueError("invalid shortlist")
        except (KeyError,ValueError,TypeError):
            react.write_json(self.ex.out_dir/"planner.json",dict(prompt=prompt,response=text,valid=False))
            raise RuntimeError("Backbone did not return a valid shortlist; see planner.json.") from None
        self.ex.layers,self.ex.strengths = sorted(ll),sorted(ss)
        policy = dict(prompt=prompt,response=text,valid=True,layers=self.ex.layers,strengths=self.ex.strengths)
        react.write_json(self.ex.out_dir/"planner.json",policy)
        return action, f"Qwen3.5 shortlist: layers {ll}; strengths {ss}."


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset",required=True,choices=TASKS)
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--scratch",required=True,type=Path)
    ap.add_argument("--data-root",type=Path,default=ROOT.parents[1]/"datasets")
    ap.add_argument("--backbone",type=Path,default=BACKBONE)
    ap.add_argument("--target",type=Path,default=TARGET)
    ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--prepare-only",action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(3)
    random.seed(42)
    torch.manual_seed(42)
    rows,images,source,video_root,factory = load(args.dataset,args.data_root)
    parts,official = split_task(rows,42,False)
    ids = {k:[str(r["id"]) for r in v] for k,v in parts.items()}
    assert ids == json.loads((PRIOR/args.dataset/"protocol.json").read_text())["ids"], args.dataset
    if args.smoke:
        parts = {k:v[:2] for k,v in parts.items()}
    metric = "MRA" if args.dataset in ("vsi","cv") else "exact_accuracy"
    manifest = dict(task=args.dataset,source=str(source),revision=REV,backbone=str(args.backbone),
                    target=str(args.target),metric=metric,seed=42,smoke=args.smoke,
                    ids={k:[str(r["id"]) for r in v] for k,v in parts.items()},
                    layers=list(LAYERS), strengths=list(STRENGTHS),official_test_rows_in_full_test=official,
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    args.out.mkdir(parents=True,exist_ok=True)
    path = args.out/"protocol.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise RuntimeError("Existing protocol differs; choose a fresh output directory.")
    react.write_json(path,manifest)
    print(args.dataset,{k:len(v) for k,v in parts.items()},flush=True)
    if args.prepare_only or (args.out/"test_metrics.json").is_file():
        return
    if torch.cuda.device_count() != 2:
        raise RuntimeError("Expose one target GPU followed by one planner GPU.")
    from transformers import Qwen3VLForConditionalGeneration
    original_load = Qwen3VLForConditionalGeneration.from_pretrained
    def load_target(*items, **kw):
        kw["device_map"] = {"": "cuda:0"}
        return original_load(*items, **kw)
    with patch.object(Qwen3VLForConditionalGeneration, "from_pretrained", load_target):
        runner = factory(str(args.target),video_root/"videos")
    runner.images = images
    assert {str(p.device) for p in runner.model.parameters()} == {"cuda:0"}
    print(f"{args.dataset} target CUDA {runner.device}: {torch.cuda.get_device_name(0)}",flush=True)
    ex = Executor(runner,parts,args.out,list(LAYERS),list(STRENGTHS),42,
                  24 if args.dataset=="ssi" else 4,manifest["source_sha256"])
    ex.task,ex.metric,ex.target_model = args.dataset,metric,str(args.target)
    planner = Planner(ex,str(args.backbone),"cuda:1",args.scratch/"planner.lock")
    react.ReActAdaptationAgent(ex,args.out,planner=planner).run()
    report = ex.evaluate_split("test")
    print(json.dumps(report),flush=True)


if __name__ == "__main__":
    main()
