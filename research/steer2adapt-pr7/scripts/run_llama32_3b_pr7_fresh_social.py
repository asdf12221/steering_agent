"""Use only the available memory on a requested GPU for the 3B social evaluation."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import run_llama31_pr7_steer2adapt_bo as bo

TASK = "social"
MODEL = "Llama-3.2-3B-Instruct"
MIB = 1024**2


class SmallLlama(bo.pr7.Llama):
    def __init__(self, limit_mib):
        free, total = torch.cuda.mem_get_info(0)
        if free < (limit_mib + 1024) * MIB:
            raise RuntimeError(f"Insufficient shared GPU headroom: {free // MIB} MiB free")
        torch.cuda.set_per_process_memory_fraction(limit_mib * MIB / total, device=0)
        path = bo.pr7.ROOT.parents[1] / "models" / MODEL
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0},
        ).eval()
        labels = [self.tokenizer.encode(letter, add_special_tokens=False) for letter in "AB"]
        if any(len(label) != 1 for label in labels):
            raise ValueError("A and B must each be one token")
        self.labels = [label[0] for label in labels]
        if self.model.config.num_hidden_layers <= max(bo.LAYERS):
            raise ValueError("Target does not contain the configured steering layers")


def small_partition(task, seed, scope, baseline_pool=None):
    if task != TASK or baseline_pool is None:
        raise ValueError("Requires the social calibration-pool scores from the 3B target")
    rows, test = scope["pool"], scope["test"]
    _, _, historical = bo.history.settings(task, seed)
    old_split = json.loads((historical / "metrics.json").read_text())["test_ids"]
    if [row[0] for row in test] != old_split or len(test) != 1571:
        raise ValueError("Held-out rows differ from the previous social evaluation")
    rng = np.random.default_rng(seed)
    good, bad = np.flatnonzero(baseline_pool > 0), np.flatnonzero(baseline_pool <= 0)
    if min(len(good), len(bad)) < 6:
        raise ValueError("Calibration pool needs six rows on each side of the 3B split")
    for draw in range(1, 33):
        indices = list(rng.choice(good, 6, replace=False)) + list(rng.choice(bad, 6, replace=False))
        fit = [rows[i] for i in indices]
        # BF16 can change a near-tied option ordering with different padding.
        # Check the balance in the actual calibration batch before freezing it.
        margin = scope["margins"](scope["scores"](fit))
        if (margin[:6] > 0).all() and (margin[6:] <= 0).all():
            print(f"Seed {seed} calibration accepted on draw {draw}", flush=True)
            return fit, test, None, None
    raise ValueError(f"Could not draw a balanced calibration batch for seed {seed}")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--gpu-mib", type=int, default=7424)
    parser.add_argument("--seeds", type=int, nargs="+", choices=bo.history.SEEDS, required=True)
    args = parser.parse_args()
    revision = subprocess.check_output(["git", "-C", str(bo.pr7.REPO), "rev-parse", "HEAD"], text=True).strip()
    if revision != bo.pr7.HEAD:
        raise ValueError(f"Unexpected PR revision {revision}")
    features = json.loads((args.out / "reviewed_features.json").read_text())
    bo.pr7.LAYERS = bo.LAYERS
    model = SmallLlama(args.gpu_mib)
    scope = bo.history.evaluator(TASK, model)
    baseline_pool = scope["margins"](scope["scores"](scope["pool"]))
    print("3B calibration pool:", len(baseline_pool), "rows,", int((baseline_pool > 0).sum()),
          "unsteered correct", flush=True)
    # The existing optimizer continues to score and fit as before. Only its
    # calibration partition is supplied by the new target's baseline.
    bo.history.choose_partition = small_partition
    for seed in args.seeds:
        bo.run_seed(TASK, seed, model, scope, features, baseline_pool, args.out / str(seed))
    print("Peak reserved MiB:", torch.cuda.max_memory_reserved() // MIB, flush=True)


if __name__ == "__main__":
    main()

