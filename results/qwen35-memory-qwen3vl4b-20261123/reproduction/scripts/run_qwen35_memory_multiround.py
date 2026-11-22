"""Multi-turn Qwen3.5 planning over the ReAct adaptation selection tool."""
import argparse
import hashlib
import json
import random
from pathlib import Path
from unittest.mock import patch

import torch
import run_qwen35_react_multitask as base
from serve_steering_planner import request
from steering_experiment_memory import ExperimentMemory

react = base.react
MIN_ROUNDS, MAX_ROUNDS = 2, 3


class MultiRoundExecutor(base.Executor):
    def select_parameters(self):
        # All messages in this conversation are based on fit and selection only.
        path = self.out_dir / "planner_rounds.jsonl"
        previous = self.memory.load()
        chat = [{"role": "user", "content": (
            "You plan activation steering sweeps for Qwen3-VL-4B. "
            "Each action runs one decoder layer at all allowed strengths on the "
            "parameter-selection examples. Choose informative untested layers to "
            "improve the selection metric. After two sweeps you may stop or try one "
            "more. Reply with just the letter of your chosen action.\n"
            + json.dumps({"fit_profile": self.profile, "fit_observation": self.fit,
                          "strengths": self.strengths}, ensure_ascii=False))}]
        remaining = list(self.layers)
        results = []
        root = self.out_dir
        for step in range(1, MAX_ROUNDS + 1):
            options = {chr(ord("A") + i): layer for i, layer in enumerate(remaining)}
            if len(results) >= MIN_ROUNDS:
                options["S"] = None
            chat[-1]["content"] += (
                "\nAvailable actions: " + "; ".join(
                    f"{label}: {'stop and freeze best measured candidate' if layer is None else f'test layer {layer}'}"
                    for label, layer in options.items())
            )
            recalled = previous[step - 1] if step <= len(previous) else None
            if recalled is not None:
                assert recalled["input"] == chat[-1]["content"] and recalled["action"] in options
                choice, probs = recalled["action"], recalled["action_probabilities"]
            else:
                choice, probs = self.choose(chat, options)
            layer = options[choice]
            trace = {"turn": step, "input": chat[-1]["content"], "action": choice,
                     "action_probabilities": probs, "layer": layer}
            chat.append({"role": "assistant", "content": choice})
            if layer is None:
                if recalled is None:
                    self.memory.remember(trace)
                break
            remaining.remove(layer)
            if recalled is not None:
                result = recalled["tool_observation"]
            else:
                self.out_dir = root / "selection_rounds" / f"round-{step}"
                self.out_dir.mkdir(parents=True, exist_ok=True)
                self.layers = [layer]
                # A previously interrupted run may have selected a different action.
                # Never append predictions across two different candidate configurations.
                existing = react.read_jsonl_by_id(self.out_dir / "selection_predictions.jsonl")
                allowed = {react.candidate_key(layer, s) for s in self.strengths}
                if any(({k for k in row if k.startswith("layer_")} != allowed) for row in existing.values()):
                    raise RuntimeError(f"Incompatible selection cache in {self.out_dir}")
                try:
                    super().select_parameters()
                finally:
                    self.out_dir = root
                result = {"selection_baseline": self.policy["selection_baseline"],
                          "candidates": self.policy["candidates"]}
            results.append(result)
            trace["tool_observation"] = result
            if recalled is None:
                self.memory.remember(trace)
            if step < MAX_ROUNDS:
                # The next model call retains previous actions and results in the chat history.
                chat.append({"role":"user","content":"Selection tool returned: " + json.dumps(result)
                             + "\nUse these measured results to choose the next action."})
        react.write_jsonl(path, self.memory.turns)
        assert MIN_ROUNDS <= len(results) <= MAX_ROUNDS
        baseline = results[0]["selection_baseline"]
        assert all(r["selection_baseline"] == baseline for r in results)
        candidates = [candidate for r in results for candidate in r["candidates"]]
        best = max(candidates, key=lambda r: (r["mra"],r["exact_match"],-r["strength"],-r["layer"]))
        enabled = best["mra"] > baseline["mra"] + 1e-12
        self.policy = dict(enabled=enabled, selection_baseline=baseline, candidates=candidates,
                           selection_size=len(self.parts["selection"]),
                           selection_ids=[str(r["id"]) for r in self.parts["selection"]],
                           gate=f"enable only when candidate {self.metric} exceeds selection baseline",
                           best_candidate=best, selected_layer=best["layer"] if enabled else None,
                           selected_strength=best["strength"] if enabled else 0.0,
                           search_rounds=len(results), planner_turns=step,
                           final_validation_used_for_selection=False)
        react.write_json(root / "policy.json", self.policy)
        return dict(search_rounds=len(results), planner_turns=step, best_candidate=best, enabled=enabled)

    def analyze_task(self):
        self.profile = super().analyze_task()
        return self.profile

    def construct_vectors(self):
        fit_checkpoint = self.out_dir / "fit_observation.json"
        if fit_checkpoint.is_file():
            self.fit = json.loads(fit_checkpoint.read_text())
            self.directions = torch.load(self.out_dir / "directions.pt", map_location="cpu", weights_only=True)
        else:
            self.fit = super().construct_vectors()
            react.write_json(fit_checkpoint, self.fit)
        return self.fit

    def choose(self, chat, options):
        result = request(self.endpoint, {"chat":chat, "labels":list(options)})
        choice = result["action"]
        print(f"{self.task} resident planner: turn {(len(chat)+1)//2}, {choice} → {options[choice]}",flush=True)
        return choice, result["probabilities"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset",required=True,choices=base.TASKS)
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--planner-socket",required=True,type=Path)
    ap.add_argument("--data-root",type=Path,default=base.ROOT.parents[1]/"datasets")
    ap.add_argument("--backbone",type=Path,default=base.BACKBONE)
    ap.add_argument("--target",type=Path,default=base.TARGET)
    ap.add_argument("--smoke",action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(3)
    random.seed(42)
    torch.manual_seed(42)
    rows,images,source,video_root,factory = base.load(args.dataset,args.data_root)
    parts,official = base.split_task(rows,42,False)
    ids = {k:[str(r["id"]) for r in v] for k,v in parts.items()}
    assert ids == json.loads((base.PRIOR/args.dataset/"protocol.json").read_text())["ids"], args.dataset
    if args.smoke:
        parts = {k:v[:2] for k,v in parts.items()}
        ids = {k:v[:2] for k,v in ids.items()}
    metric = "MRA" if args.dataset in ("vsi","cv") else "exact_accuracy"
    ex_sources = (Path(__file__),Path(base.__file__),Path(react.__file__))
    ex_sources += (Path("scripts/steering_experiment_memory.py"), Path("scripts/serve_steering_planner.py"))
    sources = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ex_sources}
    manifest = dict(task=args.dataset,source=str(source),revision=base.REV,backbone=str(args.backbone),
                    target=str(args.target),metric=metric,seed=42,smoke=args.smoke,ids=ids,
                    layers=list(base.LAYERS),strengths=list(base.STRENGTHS),
                    official_test_rows_in_full_test=official,source_sha256=sources,
                    memory="isolated task journal",
                    min_rounds=MIN_ROUNDS,max_rounds=MAX_ROUNDS)
    args.out.mkdir(parents=True,exist_ok=True)
    path = args.out/"protocol.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise RuntimeError("Existing protocol differs; choose a fresh output directory.")
    react.write_json(path,manifest)
    print(args.dataset,{k:len(v) for k,v in parts.items()},flush=True)
    if (args.out/"test_metrics.json").is_file():
        return
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose only the target GPU.")
    if request(args.planner_socket, {"health": True})["model"] != str(args.backbone.resolve()):
        raise RuntimeError("Resident planner model does not match the requested backbone.")
    from transformers import Qwen3VLForConditionalGeneration
    original_load = Qwen3VLForConditionalGeneration.from_pretrained
    def load_target(*items, **kw):
        kw["device_map"] = {"":"cuda:0"}
        return original_load(*items, **kw)
    with patch.object(Qwen3VLForConditionalGeneration,"from_pretrained",load_target):
        runner = factory(str(args.target),video_root/"videos")
    runner.images = images
    assert {str(p.device) for p in runner.model.parameters()} == {"cuda:0"}
    print(f"{args.dataset} target CUDA {runner.device}: {torch.cuda.get_device_name(0)}",flush=True)
    ex = MultiRoundExecutor(runner,parts,args.out,list(base.LAYERS),list(base.STRENGTHS),42,
                            24 if args.dataset=="ssi" else 4,sources[Path(__file__).name])
    ex.task,ex.metric,ex.target_model = args.dataset,metric,str(args.target)
    context = hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    ex.memory = ExperimentMemory(args.out/"memory.jsonl",context)
    ex.endpoint = args.planner_socket
    # This stage scheduler always invokes the feedback loop before any held-out inference.
    react.ReActAdaptationAgent(ex,args.out).run()
    print(json.dumps(ex.evaluate_split("test")),flush=True)


if __name__ == "__main__":
    main()
