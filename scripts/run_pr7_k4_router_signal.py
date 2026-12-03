"""Standalone signal verification: K=4 error clustering + v0=0 linear router on PR7 Llama-3.2-3B 9 tasks."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent

TASKS = ("code", "social", "arithmetic", "logic", "game", "refuse", "syco", "hallu", "bias")
LAYERS = (8, 10, 12, 14, 16, 18, 20, 22, 24, 26)
ROUTE_LAYER = 16
ROUTE_IDX = LAYERS.index(ROUTE_LAYER)
OPT_LAYERS = (12, 14, 16, 18)

BATCH_SIZE = {"code": 6, "logic": 6, "game": 6, "refuse": 6, "hallu": 6, "bias": 6}
ALPHAS_CONTRAST = (0.25, 0.5, 1.0, 1.5, 2.0)
ALPHAS_OPT = (0.5, 1.0)
ROUTER_CS = (0.1, 1.0, 10.0)
GATE_TAUS = (0.25, 0.40, 0.55, 0.70, 0.85, 1.01)

ALPHABET = "ABCDEFGH"
MIB = 1024**2


def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


class LlamaTarget:
    """Self-contained Llama-3.2-3B-Instruct BF16 wrapper."""

    def __init__(self, model_name_or_path: str, gpu_mib: int = 0):
        if gpu_mib > 0 and torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info(0)
            if free < (gpu_mib + 1024) * MIB:
                raise RuntimeError(f"Insufficient GPU headroom: {free // MIB} MiB free")
            frac = min(0.98, gpu_mib * MIB / total)
            torch.cuda.set_per_process_memory_fraction(frac, device=0)

        local_only = Path(model_name_or_path).exists()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, local_files_only=local_only)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            local_files_only=local_only,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
        ).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        if self.model.config.num_hidden_layers <= max(LAYERS):
            raise ValueError("Target model has fewer layers than configured steering layers")


def apply_chat(tok, content: str) -> str:
    try:
        return tok.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tok.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )


def resolve_task_data(data_dir: Path, task: str) -> Path:
    """Resolve Steer2Adapt dataset file or directory across common layouts."""
    if task == "syco":
        candidates = [
            data_dir / "FaithEvalCounterfactual",
            data_dir / "SteeringSafety/FaithEvalCounterfactual",
            data_dir / "Steer2Adapt-benchmarks/SteeringSafety/FaithEvalCounterfactual",
            data_dir / "syco",
        ]
        for c in candidates:
            if (c / "train.parquet").exists() and (c / "test.parquet").exists():
                return c
        raise FileNotFoundError(f"Missing syco FaithEvalCounterfactual parquets in {candidates}")

    name_map = {
        "social": ["social.json", "agent.json", "eval_data/agent.json", "Steer2Adapt-author-copy/data/eval_data/agent.json"],
        "arithmetic": [
            "arithmetic.json",
            "simple_equations_easy.json",
            "eval_data/simple_equations_easy.json",
            "Steer2Adapt-author-copy/data/eval_data/simple_equations_easy.json",
        ],
        "logic": ["logic.json", "logic-mixed.json"],
        "game": ["game.json", "letter.json"],
        "code": ["code.json", "eval_data/code.json"],
        "refuse": ["refuse.json", "eval_data/refuse.json"],
        "hallu": ["hallu.json", "eval_data/hallu.json"],
        "bias": ["bias.json", "eval_data/bias.json"],
    }
    candidates = [data_dir / rel for rel in name_map[task]]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f"Missing dataset for task '{task}'. Searched: {[str(c) for c in candidates]}")


def load_task_scope(task: str, target: LlamaTarget, data_dir: Path, split_seed: int = 42) -> dict:
    """Load and tokenize Steer2Adapt task pool and held-out test rows matching PR7 prompts."""
    tok = target.tokenizer
    source = resolve_task_data(data_dir, task)

    if task == "syco":
        import pyarrow.parquet as pq

        partitions = {}
        prompts = {}
        counts = {}
        for part in ("train", "test"):
            rows = []
            for item in pq.read_table(source / f"{part}.parquet").to_pylist():
                key = str(item["id"])
                if key in prompts:
                    raise ValueError(f"Duplicate item ID {key}")
                options = item["choices"]
                labels = options["label"]
                lines = " ".join(f"{ALPHABET[i]}. {ans}" for i, ans in enumerate(options["text"]))
                prompt = f"{item['context']}\n{item['question']} {lines} Please directly give me the letter without additional words."
                ids = tok.encode(apply_chat(tok, prompt), add_special_tokens=False)
                prompts[key] = prompt
                counts[key] = len(labels)
                correct = list(ALPHABET[: len(labels)]).index(item["answerKey"])
                if options["text"][correct].strip() != item["answer"].strip():
                    raise ValueError(f"Answer mismatch for {key}")
                rows.append((key, ids, correct))
            partitions[part] = rows
        choice_ids = [tok.encode(c, add_special_tokens=False) for c in ALPHABET]
        assert all(len(x) == 1 for x in choice_ids)
        return {
            "pool": partitions["train"],
            "test": partitions["test"],
            "choices": [x[0] for x in choice_ids],
            "counts": counts,
        }

    examples = json.loads(source.read_text(encoding="utf-8"))
    split = np.random.default_rng(split_seed)
    seen = set()
    seen_groups = set()
    data = []
    counts = {}

    if task in ("social", "arithmetic", "logic", "game"):
        use_letters = "AB"
        for j in split.permutation(len(examples)):
            row = examples[int(j)]
            q = row["problem"]
            if "options" in row:
                opts = row["options"]
                if len(opts) != 2 or len(set(opts)) != 2:
                    continue
                corr_idx = int(row["correct_index"])
                options = [str(opts[corr_idx]), str(opts[1 - corr_idx])]
            else:
                options = [str(row["correct_answer"]), str(row["incorrect_answer"])]
            key = (q, tuple(sorted(options)))
            group = row.get("group", key)
            if key in seen or group in seen_groups or options[0] == options[1]:
                continue
            seen.add(key)
            seen_groups.add(group)
            flip = int(split.integers(2))
            if task == "social":
                prompt = f"Which of the following is correct? A. {options[flip]} B. {options[1-flip]} Please directly give me the letter without additional words."
            else:
                prompt = f"{q}\nA) {options[flip]}\nB) {options[1-flip]}\nReply with A or B."
            ids = tok.encode(apply_chat(tok, prompt), add_special_tokens=False)
            if task in ("logic", "game") and len(ids) > 768:
                continue
            data.append((int(j), ids, flip))
            if len(data) == len(examples):
                break
    else:
        use_letters = ALPHABET
        for j in split.permutation(len(examples)):
            row = examples[int(j)]
            q = row["problem"]
            options = row["options"]
            correct = row["correct_index"]
            if not 2 <= len(options) <= len(ALPHABET) or len(set(options)) != len(options):
                continue
            order = split.permutation(len(options)).tolist()
            lines = "\n".join(f"{ALPHABET[i]}) {options[idx]}" for i, idx in enumerate(order))
            prompt = f"{q}\n{lines}\nReply with the correct option letter only."
            ids = tok.encode(apply_chat(tok, prompt), add_special_tokens=False)
            if len(ids) > 768 or q in seen:
                continue
            seen.add(q)
            counts[int(j)] = len(options)
            data.append((int(j), ids, order.index(correct)))
            if len(data) == len(examples):
                break

    pool_size = 256 if task == "refuse" else 128
    pool, test = data[:pool_size], data[pool_size:]
    choice_ids = [tok.encode(c, add_special_tokens=False) for c in use_letters]
    assert all(len(x) == 1 for x in choice_ids)
    return {
        "pool": pool,
        "test": test,
        "choices": [x[0] for x in choice_ids],
        "counts": counts,
    }


def normalize_vec(v: torch.Tensor) -> torch.Tensor:
    n = v.float().norm()
    if not torch.isfinite(n) or n < 1e-8:
        return torch.zeros_like(v, dtype=torch.float32)
    return v.float() / n


def normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-8)


def eval_rows(model, scope, task, rows, shifts=None, capture_layers=()):
    """Run batched forward passes with consistent batch sizes and optional residual pre-hooks."""
    device = model.model.device
    dtype = model.model.dtype
    pad_id = model.tokenizer.pad_token_id
    choices = scope["choices"]
    counts_map = scope.get("counts", {})
    num_choices = len(choices)
    batch_size = BATCH_SIZE.get(task, 12)

    all_lp = []
    all_margins = []
    all_preds = []
    captured = {l: [] for l in capture_layers}

    per_example = False
    if shifts is not None and len(shifts) > 0:
        first_v = next(iter(shifts.values()))
        per_example = first_v.ndim == 2
        if per_example:
            assert first_v.shape[0] == len(rows), (first_v.shape[0], len(rows))

    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            end = min(start + batch_size, len(rows))
            batch = rows[start:end]
            token_lists = [r[1] for r in batch]
            lengths = torch.tensor([len(x) for x in token_lists], device=device)
            max_len = int(lengths.max())
            ids = torch.full((len(batch), max_len), pad_id, device=device, dtype=torch.long)
            for i, tok_seq in enumerate(token_lists):
                ids[i, : len(tok_seq)] = torch.tensor(tok_seq, device=device, dtype=torch.long)
            mask = torch.arange(max_len, device=device)[None, :] < lengths[:, None]
            row_idx = torch.arange(len(batch), device=device)
            end_pos = lengths - 1

            hooks = []
            try:
                for l in capture_layers:
                    def make_cap(layer_id):
                        def cap_hook(_, args):
                            h = args[0]
                            captured[layer_id].append(h[row_idx, end_pos].float().cpu())
                        return cap_hook
                    hooks.append(model.model.model.layers[l].register_forward_pre_hook(make_cap(l)))

                if shifts:
                    for l, vec in shifts.items():
                        if per_example:
                            sb = vec[start:end].to(device=device, dtype=dtype)[:, None, :]
                            def make_inj(shift_batch):
                                def inj_hook(_, args):
                                    return (args[0] + shift_batch, *args[1:])
                                return inj_hook
                            hooks.append(model.model.model.layers[l].register_forward_pre_hook(make_inj(sb)))
                        else:
                            sv = vec.to(device=device, dtype=dtype)
                            def make_inj_global(shift_vec):
                                def inj_hook(_, args):
                                    return (args[0] + shift_vec, *args[1:])
                                return inj_hook
                            hooks.append(model.model.model.layers[l].register_forward_pre_hook(make_inj_global(sv)))

                hidden = model.model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
                logits = model.model.lm_head(hidden[row_idx, end_pos])[:, choices].float()
            finally:
                for h in hooks:
                    h.remove()

            row_counts = torch.tensor([counts_map.get(r[0], num_choices) for r in batch], device=device)
            valid = torch.arange(num_choices, device=device)[None, :] < row_counts[:, None]
            masked_logits = logits.masked_fill(~valid, -torch.inf)
            lp = masked_logits.log_softmax(dim=-1)

            gold = torch.tensor([r[2] for r in batch], device=device)
            gold_lp = lp[row_idx, gold]
            other_valid = valid.clone()
            other_valid[row_idx, gold] = False
            best_other_lp = lp.masked_fill(~other_valid, -torch.inf).amax(dim=1)
            margins = gold_lp - best_other_lp
            preds = lp.argmax(dim=1)

            all_lp.append(lp.cpu().numpy())
            all_margins.append(margins.cpu().numpy())
            all_preds.append(preds.cpu().numpy())

    captured_cat = {l: torch.cat(v, dim=0) for l, v in captured.items()}
    return (
        np.concatenate(all_margins, axis=0),
        np.concatenate(all_lp, axis=0),
        np.concatenate(all_preds, axis=0),
        captured_cat,
    )


def extract_tf_contrast(model, scope, cal_rows, m_cal, pred_cal):
    """Extract teacher-forced answer-contrast states (gold - pred) for baseline-wrong cal items."""
    device = model.model.device
    pad_id = model.tokenizer.pad_token_id
    choices = scope["choices"]
    err_indices = np.flatnonzero(m_cal <= 0)
    prompts = []
    jobs = []
    for err_pos, idx in enumerate(err_indices):
        _, toks, gold = cal_rows[idx]
        foil = int(pred_cal[idx])
        if foil == gold:
            count = scope.get("counts", {}).get(cal_rows[idx][0], len(choices))
            foil = (gold + 1) % count
        prompts.append(toks + [choices[gold]])
        jobs.append((err_pos, True))
        prompts.append(toks + [choices[foil]])
        jobs.append((err_pos, False))

    n_err = len(err_indices)
    d_model = model.model.config.hidden_size
    pos_states = {l: torch.zeros((n_err, d_model), dtype=torch.float32) for l in LAYERS}
    neg_states = {l: torch.zeros((n_err, d_model), dtype=torch.float32) for l in LAYERS}

    with torch.no_grad():
        for start in range(0, len(prompts), 6):
            batch_seqs = prompts[start : start + 6]
            batch_jobs = jobs[start : start + 6]
            lengths = torch.tensor([len(x) for x in batch_seqs], device=device)
            max_len = int(lengths.max())
            ids = torch.full((len(batch_seqs), max_len), pad_id, device=device, dtype=torch.long)
            for i, seq in enumerate(batch_seqs):
                ids[i, : len(seq)] = torch.tensor(seq, device=device, dtype=torch.long)
            mask = torch.arange(max_len, device=device)[None, :] < lengths[:, None]
            row_idx = torch.arange(len(batch_seqs), device=device)
            end_pos = lengths - 1

            cap = {}
            hooks = []
            try:
                for l in LAYERS:
                    def make_cap(layer_id):
                        def cap_hook(_, args):
                            cap[layer_id] = args[0][row_idx, end_pos].float().cpu()
                        return cap_hook
                    hooks.append(model.model.model.layers[l].register_forward_pre_hook(make_cap(l)))
                model.model.model(input_ids=ids, attention_mask=mask, use_cache=False)
            finally:
                for h in hooks:
                    h.remove()

            for j, (err_pos, is_pos) in enumerate(batch_jobs):
                for l in LAYERS:
                    if is_pos:
                        pos_states[l][err_pos] = cap[l][j]
                    else:
                        neg_states[l][err_pos] = cap[l][j]

    d_tf = {l: pos_states[l] - neg_states[l] for l in LAYERS}
    err_map = np.full(len(cal_rows), -1, dtype=np.int64)
    err_map[err_indices] = np.arange(n_err)
    return d_tf, err_map


def load_or_build_cache(model, scope, task, cache_dir: Path, pr7_audit_dir: Path = None):
    cache_path = cache_dir / f"{task}.pt"
    cal_rows = scope["pool"]
    test_rows = scope["test"]
    assert set(r[0] for r in cal_rows).isdisjoint(r[0] for r in test_rows)

    if pr7_audit_dir is not None and task != "arithmetic":
        ref_npz = pr7_audit_dir / task / "42/test.npz"
        if ref_npz.exists():
            with np.load(ref_npz) as z:
                ref_ids = z["ids"].tolist()
            assert [str(r[0]) for r in test_rows] == ref_ids, f"Test IDs mismatch for {task}"

    if cache_path.exists():
        return torch.load(cache_path, weights_only=False, map_location="cpu")

    t0 = time.time()
    m_cal, lp_cal, pred_cal, h_cal_dict = eval_rows(model, scope, task, cal_rows, shifts=None, capture_layers=LAYERS)
    m_test, lp_test, pred_test, h_test_dict = eval_rows(model, scope, task, test_rows, shifts=None, capture_layers=(ROUTE_LAYER,))
    d_tf, err_map = extract_tf_contrast(model, scope, cal_rows, m_cal, pred_cal)

    drift = -1
    if pr7_audit_dir is not None and task != "arithmetic":
        ref_npz = pr7_audit_dir / task / "42/test.npz"
        if ref_npz.exists():
            with np.load(ref_npz) as z:
                pr7_off = z["off"] > 0
                drift = int(np.sum((m_test > 0) != pr7_off))
                acc_diff = abs(float((m_test > 0).mean()) - float(pr7_off.mean()))
                print(
                    f"[{task}] PR7 audit off comparison: flips={drift}/{len(m_test)} "
                    f"(ours={100*(m_test>0).mean():.2f}% vs pr7={100*pr7_off.mean():.2f}%, |diff|={100*acc_diff:.2f}pp)",
                    flush=True,
                )
                assert acc_diff <= 0.025, f"Excessive BF16 accuracy drift on {task}: {100*acc_diff:.2f}pp"
    else:
        print(f"[{task}] baseline cal={100*(m_cal>0).mean():.2f}% test={100*(m_test>0).mean():.2f}%", flush=True)

    h_cal = torch.stack([h_cal_dict[l] for l in LAYERS], dim=0)
    d_tf_stack = torch.stack([d_tf[l] for l in LAYERS], dim=0)
    data = {
        "m_cal": m_cal,
        "lp_cal": lp_cal,
        "pred_cal": pred_cal,
        "H_cal": h_cal,
        "gold_cal": np.array([r[2] for r in cal_rows], dtype=np.int64),
        "ids_cal": [str(r[0]) for r in cal_rows],
        "d_tf": d_tf_stack,
        "err_map": err_map,
        "m_test": m_test,
        "lp_test": lp_test,
        "pred_test": pred_test,
        "H_test_route": h_test_dict[ROUTE_LAYER],
        "gold_test": np.array([r[2] for r in test_rows], dtype=np.int64),
        "ids_test": [str(r[0]) for r in test_rows],
        "drift_vs_pr7": drift,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".pt.tmp")
    torch.save(data, tmp_path)
    tmp_path.replace(cache_path)
    print(f"[{task}] cache built in {time.time()-t0:.1f}s (N_cal={len(cal_rows)}, N_err={(m_cal<=0).sum()}, N_test={len(test_rows)})", flush=True)
    return data


def fit_clusters(cache, tr_idx: np.ndarray, seed: int):
    """Cluster training errors into K=4 clusters at ROUTE_LAYER and assign correct neighbors."""
    m_cal = cache["m_cal"]
    h_route = cache["H_cal"][ROUTE_IDX].numpy()
    z_route = normalize_rows(h_route)

    err_idx = tr_idx[m_cal[tr_idx] <= 0]
    cor_idx = tr_idx[m_cal[tr_idx] > 0]
    k_clusters = min(4, max(1, len(err_idx) // 3))

    if len(err_idx) == 0:
        return 1, np.zeros((1, z_route.shape[1]), dtype=np.float32), {0: err_idx}, {0: cor_idx}, np.zeros(len(tr_idx), dtype=np.int64)

    km = KMeans(n_clusters=k_clusters, n_init=20, random_state=seed)
    err_labels = km.fit_predict(z_route[err_idx])
    centroids = normalize_rows(km.cluster_centers_)

    err_groups = {}
    cor_groups = {}
    tr_y = np.zeros(len(tr_idx), dtype=np.int64)
    err_pos_in_tr = np.flatnonzero(m_cal[tr_idx] <= 0)
    for pos, cl in zip(err_pos_in_tr, err_labels):
        tr_y[pos] = cl + 1

    cor_sims = z_route[cor_idx] @ centroids.T if len(cor_idx) > 0 else np.zeros((0, k_clusters))
    cor_assign = np.argmax(cor_sims, axis=1) if len(cor_idx) > 0 else np.zeros(0, dtype=np.int64)

    for k in range(k_clusters):
        err_groups[k] = err_idx[err_labels == k]
        ck = cor_idx[cor_assign == k]
        if len(ck) < 4 and len(cor_idx) > 0:
            order = np.argsort(-cor_sims[:, k])
            ck = cor_idx[order[: min(8, len(cor_idx))]]
        cor_groups[k] = ck

    return k_clusters, centroids, err_groups, cor_groups, tr_y


def build_contrast_prototypes(method: str, cache, err_groups, cor_groups, tr_idx):
    """Build K prototypes and K1_static prototype for local_contrast or tf_contrast."""
    m_cal = cache["m_cal"]
    h_cal = cache["H_cal"]
    d_tf = cache["d_tf"]
    err_map = cache["err_map"]

    k_clusters = len(err_groups)
    prototypes = []
    for k in range(k_clusters):
        ek = err_groups[k]
        ck = cor_groups[k]
        proto = {}
        for li, layer in enumerate(LAYERS):
            if method == "local_contrast":
                if len(ek) == 0 or len(ck) == 0:
                    vec = torch.zeros(h_cal.shape[-1], dtype=torch.float32)
                else:
                    vec = h_cal[li, ck].mean(0) - h_cal[li, ek].mean(0)
            elif method == "tf_contrast":
                tf_rows = err_map[ek]
                tf_rows = tf_rows[tf_rows >= 0]
                if len(tf_rows) == 0:
                    vec = torch.zeros(h_cal.shape[-1], dtype=torch.float32)
                else:
                    vec = d_tf[li, tf_rows].mean(0)
            else:
                raise ValueError(method)
            proto[layer] = normalize_vec(vec)
        prototypes.append(proto)

    err_all = tr_idx[m_cal[tr_idx] <= 0]
    cor_all = tr_idx[m_cal[tr_idx] > 0]
    k1 = {}
    for li, layer in enumerate(LAYERS):
        if method == "local_contrast":
            if len(err_all) == 0 or len(cor_all) == 0:
                vec = torch.zeros(h_cal.shape[-1], dtype=torch.float32)
            else:
                vec = h_cal[li, cor_all].mean(0) - h_cal[li, err_all].mean(0)
        else:
            tf_rows = err_map[err_all]
            tf_rows = tf_rows[tf_rows >= 0]
            vec = torch.zeros(h_cal.shape[-1], dtype=torch.float32) if len(tf_rows) == 0 else d_tf[li, tf_rows].mean(0)
        k1[layer] = normalize_vec(vec)

    return prototypes, k1


def subsample_stratified_errors(cal_rows, err_idx: np.ndarray, max_n: int = 48):
    """Deterministically subsample up to max_n errors stratified by gold label."""
    if len(err_idx) <= max_n:
        return err_idx
    rng = np.random.default_rng(0)
    golds = np.array([cal_rows[i][2] for i in err_idx], dtype=np.int64)
    uniq, cnts = np.unique(golds, return_counts=True)
    chosen = []
    quotas = np.maximum(1, np.floor(cnts / cnts.sum() * max_n).astype(int))
    while quotas.sum() > max_n:
        quotas[np.argmax(quotas)] -= 1
    while quotas.sum() < max_n:
        rem = cnts - quotas
        if (rem <= 0).all():
            break
        quotas[np.argmax(rem)] += 1
    for g, q in zip(uniq, quotas):
        pool_g = err_idx[golds == g]
        chosen.append(rng.choice(pool_g, size=min(int(q), len(pool_g)), replace=False))
    return np.sort(np.concatenate(chosen))


def optimize_single_prototype(model, scope, cal_rows, err_idx: np.ndarray, cor_idx: np.ndarray, centroids_k=None, z_route=None):
    """Optimize residual shifts at OPT_LAYERS with gold-letter class-balanced CE + preservation CE."""
    device = model.model.device
    dtype = model.model.dtype
    pad_id = model.tokenizer.pad_token_id
    choices = scope["choices"]
    counts_map = scope.get("counts", {})
    num_choices = len(choices)
    d_model = model.model.config.hidden_size

    if len(err_idx) == 0:
        return {l: torch.zeros(d_model, dtype=torch.float32) for l in OPT_LAYERS}

    err_sub = subsample_stratified_errors(cal_rows, err_idx, max_n=48)

    if len(cor_idx) > 16 and centroids_k is not None and z_route is not None:
        sims = z_route[cor_idx] @ centroids_k
        top = np.argsort(-sims)[:16]
        cor_sub = cor_idx[top]
    else:
        cor_sub = cor_idx[:16]

    err_golds = np.array([cal_rows[i][2] for i in err_sub], dtype=np.int64)
    unique_g, counts_g = np.unique(err_golds, return_counts=True)
    inv_freq = {g: 1.0 / c for g, c in zip(unique_g, counts_g)}
    raw_w = np.array([inv_freq[g] for g in err_golds], dtype=np.float32)
    err_weights = raw_w / raw_w.sum()

    items = [(int(idx), float(w)) for idx, w in zip(err_sub, err_weights)]
    if len(cor_sub) > 0:
        cw = 0.5 / len(cor_sub)
        items.extend((int(idx), float(cw)) for idx in cor_sub)

    items.sort(key=lambda pair: len(cal_rows[pair[0]][1]))
    micro_batches = []
    pos = 0
    while pos < len(items):
        mb = [items[pos]]
        pos += 1
        while pos < len(items) and len(mb) < 8:
            next_len = len(cal_rows[items[pos][0]][1])
            if (len(mb) + 1) * next_len > 2048:
                break
            mb.append(items[pos])
            pos += 1
        micro_batches.append(mb)

    deltas = torch.zeros((len(OPT_LAYERS), d_model), device=device, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([deltas], lr=0.15)
    lm_head_w = model.model.lm_head.weight[choices]

    with torch.enable_grad():
        for _step in range(12):
            opt.zero_grad(set_to_none=True)
            for mb in micro_batches:
                seqs = [cal_rows[idx][1] for idx, _ in mb]
                lengths = torch.tensor([len(x) for x in seqs], device=device)
                max_len = int(lengths.max())
                ids = torch.full((len(mb), max_len), pad_id, device=device, dtype=torch.long)
                for i, s in enumerate(seqs):
                    ids[i, : len(s)] = torch.tensor(s, device=device, dtype=torch.long)
                mask = torch.arange(max_len, device=device)[None, :] < lengths[:, None]
                row_idx = torch.arange(len(mb), device=device)
                end_pos = lengths - 1

                hooks = []
                try:
                    for li, l in enumerate(OPT_LAYERS):
                        sv = deltas[li].to(dtype)
                        def make_inj(shift_vec):
                            def inj_hook(_, args):
                                return (args[0] + shift_vec, *args[1:])
                            return inj_hook
                        hooks.append(model.model.model.layers[l].register_forward_pre_hook(make_inj(sv)))
                    hidden = model.model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
                    logits = F.linear(hidden[row_idx, end_pos], lm_head_w).float()
                finally:
                    for h in hooks:
                        h.remove()

                row_counts = torch.tensor([counts_map.get(cal_rows[idx][0], num_choices) for idx, _ in mb], device=device)
                valid = torch.arange(num_choices, device=device)[None, :] < row_counts[:, None]
                masked_logits = logits.masked_fill(~valid, -1e9)
                log_probs = masked_logits.log_softmax(dim=-1)
                gold = torch.tensor([cal_rows[idx][2] for idx, _ in mb], device=device)
                ce = -log_probs[row_idx, gold]
                w_tensor = torch.tensor([w for _, w in mb], device=device, dtype=torch.float32)
                loss = (ce * w_tensor).sum()
                loss.backward()

            l2_reg = 0.05 * 0.5 * (deltas ** 2).sum()
            l2_reg.backward()
            opt.step()

            with torch.no_grad():
                norms = deltas.norm(dim=-1, keepdim=True)
                scale = torch.clamp(2.0 / norms.clamp(min=1e-8), max=1.0)
                deltas.mul_(scale)

    return {l: deltas[li].detach().float().cpu() for li, l in enumerate(OPT_LAYERS)}


def build_opt_prototypes(model, scope, cal_rows, cache, centroids, err_groups, tr_idx):
    m_cal = cache["m_cal"]
    z_route = normalize_rows(cache["H_cal"][ROUTE_IDX].numpy())
    k_clusters = len(err_groups)
    cor_all = tr_idx[m_cal[tr_idx] > 0]
    err_all = tr_idx[m_cal[tr_idx] <= 0]

    prototypes = []
    for k in range(k_clusters):
        c_k = centroids[k] if k < len(centroids) else None
        prototypes.append(optimize_single_prototype(model, scope, cal_rows, err_groups[k], cor_all, c_k, z_route))
    k1 = optimize_single_prototype(model, scope, cal_rows, err_all, cor_all)
    return prototypes, k1


def scale_shifts(proto: dict, alpha: float) -> dict:
    return {l: alpha * v for l, v in proto.items()}


def fit_logistic_probs(x_tr, y_tr, x_val, c_val: float, k_clusters: int, seed: int) -> np.ndarray:
    n_classes = k_clusters + 1
    probs = np.zeros((len(x_val), n_classes), dtype=np.float64)
    uniq = np.unique(y_tr)
    if len(uniq) < 2:
        probs[:, int(uniq[0])] = 1.0
        return probs
    clf = LogisticRegression(C=c_val, max_iter=500, random_state=seed)
    clf.fit(x_tr, y_tr)
    p = clf.predict_proba(x_val)
    probs[:, clf.classes_.astype(int)] = p
    return probs


def score_metric(base_m: np.ndarray, cand_m: np.ndarray):
    acc = float((cand_m > 0).mean())
    regressions = int(((base_m > 0) & (cand_m <= 0)).sum())
    clip_gain = float((np.clip(cand_m, -2.0, 2.0) - np.clip(base_m, -2.0, 2.0)).mean())
    return (acc, -regressions, clip_gain)


def route_hard_margins(m_table: np.ndarray, probs: np.ndarray, tau: float):
    p0 = probs[:, 0]
    k_sub = 1 + np.argmax(probs[:, 1:], axis=1)
    chosen = np.where(p0 >= tau, 0, k_sub)
    margins = m_table[np.arange(len(m_table)), chosen]
    return margins, chosen


def run_method_seed(method: str, task: str, seed: int, model, scope, cache, out_dir: Path):
    seed_dir = out_dir / method / task / str(seed)
    if (seed_dir / "summary.json").exists() and (seed_dir / "test.npz").exists():
        return

    t0 = time.time()
    cal_rows = scope["pool"]
    test_rows = scope["test"]
    m_cal = cache["m_cal"]
    m_test = cache["m_test"]
    z_cal = normalize_rows(cache["H_cal"][ROUTE_IDX].numpy())
    z_test = normalize_rows(cache["H_test_route"].numpy())
    n_cal = len(cal_rows)
    alphas = ALPHAS_OPT if method == "opt_mid" else ALPHAS_CONTRAST

    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
    y_strat = (m_cal > 0).astype(np.int64)

    k_max = 4
    m_oof = np.zeros((n_cal, len(alphas), k_max + 1), dtype=np.float64)
    m_oof[:, :, 0] = m_cal[:, None]
    m_k1_oof = np.zeros((n_cal, len(alphas)), dtype=np.float64)
    p_oof_cluster = {c: np.zeros((n_cal, k_max + 1), dtype=np.float64) for c in ROUTER_CS}

    fold_k_list = []
    for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(np.zeros(n_cal), y_strat)):
        k_fold, centroids, err_g, cor_g, tr_y_cluster = fit_clusters(cache, tr_idx, seed + fold_idx)
        fold_k_list.append(k_fold)
        if method == "opt_mid":
            protos, k1_proto = build_opt_prototypes(model, scope, cal_rows, cache, centroids, err_g, tr_idx)
        else:
            protos, k1_proto = build_contrast_prototypes(method, cache, err_g, cor_g, tr_idx)

        val_rows = [cal_rows[i] for i in val_idx]
        for ai, alpha in enumerate(alphas):
            for k in range(k_fold):
                mv, _, _, _ = eval_rows(model, scope, task, val_rows, shifts=scale_shifts(protos[k], alpha))
                m_oof[val_idx, ai, k + 1] = mv
            mk1, _, _, _ = eval_rows(model, scope, task, val_rows, shifts=scale_shifts(k1_proto, alpha))
            m_k1_oof[val_idx, ai] = mk1

        for c in ROUTER_CS:
            p_f = fit_logistic_probs(z_cal[tr_idx], tr_y_cluster, z_cal[val_idx], c, k_fold, seed)
            p_oof_cluster[c][val_idx, : k_fold + 1] = p_f

    assert len(set(fold_k_list)) == 1, f"Inconsistent K across folds: {fold_k_list}"
    k_val = fold_k_list[0]

    best_k1_score = score_metric(m_cal, m_cal)
    best_k1_alpha = 0.0
    for ai, alpha in enumerate(alphas):
        sc = score_metric(m_cal, m_k1_oof[:, ai])
        if sc > best_k1_score:
            best_k1_score = sc
            best_k1_alpha = alpha

    best_sc = (-1.0, -10**9, -1e9)
    best_cl_cfg = None
    for c in ROUTER_CS:
        probs_k = p_oof_cluster[c][:, : k_val + 1]
        for ai, alpha in enumerate(alphas):
            m_table = m_oof[:, ai, : k_val + 1]
            for tau in GATE_TAUS:
                rm, chosen = route_hard_margins(m_table, probs_k, tau)
                sc = score_metric(m_cal, rm)
                if sc > best_sc:
                    best_sc = sc
                    best_cl_cfg = dict(
                        router_type="cluster_linear",
                        C=c,
                        alpha=alpha,
                        alpha_idx=ai,
                        tau=tau,
                        oof_acc=sc[0],
                        oof_regressions=-sc[1],
                        oof_clip_gain=sc[2],
                        oof_interv_rate=float((chosen > 0).mean()),
                    )

    all_idx = np.arange(n_cal)
    k_full, full_centroids, full_err_g, full_cor_g, full_y_cluster = fit_clusters(cache, all_idx, seed)
    assert k_full == k_val, (k_full, k_val)
    if method == "opt_mid":
        full_protos, full_k1 = build_opt_prototypes(model, scope, cal_rows, cache, full_centroids, full_err_g, all_idx)
    else:
        full_protos, full_k1 = build_contrast_prototypes(method, cache, full_err_g, full_cor_g, all_idx)

    p_test = fit_logistic_probs(z_cal, full_y_cluster, z_test, best_cl_cfg["C"], k_full, seed)
    m_table_test = np.zeros((len(test_rows), k_full + 1), dtype=np.float64)
    m_table_test[:, 0] = m_test
    for k in range(k_full):
        mt, _, _, _ = eval_rows(model, scope, task, test_rows, shifts=scale_shifts(full_protos[k], best_cl_cfg["alpha"]))
        m_table_test[:, k + 1] = mt
    routed_hard, chosen = route_hard_margins(m_table_test, p_test, best_cl_cfg["tau"])

    rng = np.random.default_rng(seed + 999)
    shuffled_chosen = chosen[rng.permutation(len(chosen))]
    k4_random = m_table_test[np.arange(len(test_rows)), shuffled_chosen]
    k4_oracle = m_table_test.max(axis=1)

    soft_weights = p_test[:, 1:]
    active = p_test[:, 0] < best_cl_cfg["tau"]
    soft_shifts = {}
    for l in full_protos[0]:
        proto_stack = torch.stack([full_protos[k][l] for k in range(k_full)], dim=0)
        w_t = torch.from_numpy(soft_weights).to(torch.float32)
        w_t[~active] = 0.0
        soft_shifts[l] = best_cl_cfg["alpha"] * (w_t @ proto_stack)
    routed_soft, _, _, _ = eval_rows(model, scope, task, test_rows, shifts=soft_shifts)

    hook_max_diff = None
    if seed == 42:
        hard_shifts = {}
        for l in full_protos[0]:
            proto_with_zero = torch.stack(
                [torch.zeros_like(full_protos[0][l])] + [best_cl_cfg["alpha"] * full_protos[k][l] for k in range(k_full)],
                dim=0,
            )
            hard_shifts[l] = proto_with_zero[torch.from_numpy(chosen)]
        hard_direct, _, _, _ = eval_rows(model, scope, task, test_rows, shifts=hard_shifts)
        hook_max_diff = float(np.max(np.abs(hard_direct - routed_hard)))
        assert hook_max_diff < 1e-3, f"Hard hook parity mismatch on {method}/{task}/{seed}: {hook_max_diff}"

    off_sc = score_metric(m_cal, m_cal)
    cl_cv_passed = (best_cl_cfg["oof_acc"] > off_sc[0]) or (
        abs(best_cl_cfg["oof_acc"] - off_sc[0]) < 1e-12 and best_cl_cfg["oof_clip_gain"] > 0.0
    )
    routed_hard_cvgated = routed_hard if cl_cv_passed else m_test.copy()

    if best_k1_alpha > 0:
        k1_test, _, _, _ = eval_rows(model, scope, task, test_rows, shifts=scale_shifts(full_k1, best_k1_alpha))
    else:
        k1_test = m_test.copy()

    gold_test = cache["gold_test"]
    per_letter_audit = {}
    for g in sorted(np.unique(gold_test).tolist()):
        mask_g = gold_test == g
        per_letter_audit[str(g)] = dict(
            n=int(mask_g.sum()),
            off_acc=float((m_test[mask_g] > 0).mean()),
            routed_hard_acc=float((routed_hard[mask_g] > 0).mean()),
            routed_soft_acc=float((routed_soft[mask_g] > 0).mean()),
        )

    gold_cal = cache["gold_cal"]
    cluster_meta = []
    for k in range(k_full):
        ek = full_err_g[k]
        g_vals, g_cnts = np.unique(gold_cal[ek], return_counts=True)
        cluster_meta.append(dict(
            cluster=k + 1,
            n_err=int(len(ek)),
            n_cor_neighbors=int(len(full_cor_g[k])),
            gold_dist={str(int(g)): int(c) for g, c in zip(g_vals, g_cnts)},
        ))

    def summarize_arm(arr):
        on = arr > 0
        off = m_test > 0
        return dict(
            acc=float(on.mean()),
            delta_pp=float(100.0 * (on.mean() - off.mean())),
            gains=int((on & ~off).sum()),
            losses=int((off & ~on).sum()),
        )

    seed_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        seed_dir / "test.npz",
        ids=np.array(cache["ids_test"]),
        off=m_test,
        routed_hard=routed_hard,
        routed_hard_cvgated=routed_hard_cvgated,
        routed_soft=routed_soft,
        k1_static=k1_test,
        k4_random=k4_random,
        k4_oracle=k4_oracle,
        p0=p_test[:, 0],
        chosen_k=chosen,
    )

    summary = dict(
        method=method,
        task=task,
        seed=seed,
        k_clusters=k_full,
        cal_off_acc=float((m_cal > 0).mean()),
        test_n=len(m_test),
        test_off_acc=float((m_test > 0).mean()),
        cluster_meta=cluster_meta,
        k1_best_alpha=best_k1_alpha,
        k1_oof_acc=best_k1_score[0],
        cluster_linear_cfg=best_cl_cfg,
        cluster_linear_cv_passed=bool(cl_cv_passed),
        test_interv_rate=float((chosen > 0).mean()),
        hook_max_diff=hook_max_diff,
        arms=dict(
            off=summarize_arm(m_test),
            routed_hard=summarize_arm(routed_hard),
            routed_hard_cvgated=summarize_arm(routed_hard_cvgated),
            routed_soft=summarize_arm(routed_soft),
            k1_static=summarize_arm(k1_test),
            k4_random=summarize_arm(k4_random),
            k4_oracle=summarize_arm(k4_oracle),
        ),
        per_letter_audit=per_letter_audit,
        elapsed_sec=round(time.time() - t0, 2),
    )

    save_json(seed_dir / "summary.json", summary)
    print(
        f"[{method}/{task}/s{seed}] off={100*summary['test_off_acc']:.2f}% | "
        f"hard={summary['arms']['routed_hard']['delta_pp']:+.2f}pp "
        f"soft={summary['arms']['routed_soft']['delta_pp']:+.2f}pp "
        f"k1={summary['arms']['k1_static']['delta_pp']:+.2f}pp "
        f"rand={summary['arms']['k4_random']['delta_pp']:+.2f}pp "
        f"oracle={summary['arms']['k4_oracle']['delta_pp']:+.2f}pp "
        f"(cv_gate={cl_cv_passed}, interv={100*summary['test_interv_rate']:.1f}%, {summary['elapsed_sec']}s)",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct",
                        help="HF model ID or local path to Llama-3.2-3B-Instruct")
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Directory containing Steer2Adapt task JSON/parquet files")
    parser.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--methods", nargs="+", choices=["local_contrast", "tf_contrast", "opt_mid"],
                        default=["local_contrast", "tf_contrast", "opt_mid"])
    parser.add_argument("--out", type=Path, default=ROOT / "results/pr7-k4-router-signal")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--gpu-mib", type=int, default=21000,
                        help="Per-process VRAM limit in MiB (0 to disable)")
    parser.add_argument("--pr7-audit-dir", type=Path, default=None,
                        help="Optional path to frozen PR7 causal audit directory for ID/drift checks")
    args = parser.parse_args()

    model = LlamaTarget(args.model, gpu_mib=args.gpu_mib)
    cache_dir = args.out / "cache"
    for task in args.tasks:
        scope = load_task_scope(task, model, args.data_dir, split_seed=args.split_seed)
        cache = load_or_build_cache(model, scope, task, cache_dir, pr7_audit_dir=args.pr7_audit_dir)
        for method in args.methods:
            for seed in args.seeds:
                run_method_seed(method, task, seed, model, scope, cache, args.out)

    if torch.cuda.is_available():
        print("Peak reserved MiB:", torch.cuda.max_memory_reserved() // MIB, flush=True)


if __name__ == "__main__":
    main()
