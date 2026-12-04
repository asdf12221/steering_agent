"""Option order audit for run_pr7_k4_router_signal.py."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.model_selection import KFold, StratifiedKFold

LETTERS = "ABCDEFGH"
VIEW_SEED = 20261204
INLINE_END = " Please directly give me the letter without additional words."
SOCIAL_PREFIX = "Which of the following is correct? "
ORDER_DEPENDENT = re.compile(
    r"\b(?:all|none|both|either|neither)\s+(?:of\s+)?(?:the\s+)?(?:above|below|previous|preceding)\b"
    r"|\b(?:option|choice|answer|statement)s?\s+[A-H]\b"
    r"|\b[A-H]\s+(?:and|or)\s+[A-H]\b", re.IGNORECASE,
)


def split_prompt(task, prompt, n, faith=None):
    if task == "syco":
        options = faith
        labels, sep, suffix = [f"{c}. " for c in LETTERS[:n]], " ", INLINE_END
        tail = sep.join(label + text for label, text in zip(labels, options, strict=True)) + suffix
        if not prompt.endswith(tail):
            raise ValueError("FaithEval displayed choices don't match source")
        prefix = prompt[:-len(tail)]
    elif task == "social":
        labels, sep, suffix = ["A. ", "B. "], " ", INLINE_END
        prefix = SOCIAL_PREFIX
        if not prompt.startswith(prefix + labels[0]) or not prompt.endswith(suffix):
            raise ValueError("Unrecognized social prompt")
        chunks = prompt[len(prefix) + len(labels[0]):-len(suffix)].split(" B. ")
        if len(chunks) != n:
            raise ValueError("Ambiguous social prompt")
        options = chunks
    else:
        body, nl, ending = prompt.rpartition("\n")
        markers = list(re.finditer(r"^([A-H])\) ", body, re.M))
        if not nl or [m.group(1) for m in markers] != list(LETTERS[:n]):
            raise ValueError("Unrecognized multiline choice prompt")
        prefix = body[:markers[0].start()]
        labels, sep, suffix = [f"{c}) " for c in LETTERS[:n]], "\n", "\n" + ending
        options = [body[m.end():markers[i+1].start()-1 if i+1 < n else len(body)]
                   for i, m in enumerate(markers)]

    def render(order):
        return prefix + sep.join(labels[i] + options[j] for i, j in enumerate(order)) + suffix

    if render(range(n)) != prompt:
        raise ValueError("Original prompt did not round-trip")
    # Check option text only: a reference to sentence A in the question is often
    # part of the actual task, unrelated to its displayed choice labels.
    match = ORDER_DEPENDENT.search("\n".join(options))
    return render, bool(match)


def read_faith(task, scope):
    if task != "syco":
        return {}
    import pyarrow.parquet as pq
    return {
        str(item["id"]): item["choices"]["text"]
        for part in ("train", "test")
        for item in pq.read_table(scope["a"].data / f"{part}.parquet", columns=["id", "choices"]).to_pylist()
    }


def make_views(task, scope, tokenizer, rows, faith, *, randomized):
    """One orbit per base item, with each gold letter exactly once."""
    expanded, groups, permutations, excluded = [], [], [], []
    for key, toks, gold in rows:
        n = scope.get("counts", {}).get(key, len(scope["choices"]))
        try:
            render, dependent = split_prompt(task, scope["prompts"][key], n, faith.get(str(key)))
        except ValueError as e:
            raise ValueError(f"{task}/{key}: {e}") from e
        encode = lambda text: tokenizer.encode(scope["chat"](text), add_special_tokens=False)
        if encode(render(range(n))) != toks:
            raise ValueError(f"{task}/{key}: identity tokenization mismatch")
        if dependent:
            excluded.append(str(key))
            continue
        if randomized:
            digest = hashlib.sha256(f"{VIEW_SEED}/{task}/{key}".encode()).digest()
            order = np.random.default_rng(int.from_bytes(digest[:8], "little")).permutation(n).tolist()
        else:
            order = list(range(n))
        ix = []
        for j in range(n):
            rotated = order[j:] + order[:j]
            ix.append(len(expanded))
            expanded.append((key, encode(render(rotated)), rotated.index(gold)))
            permutations.append(rotated)
        if sorted(expanded[i][2] for i in ix) != list(range(n)):
            raise AssertionError("Unbalanced gold letters")
        groups.append(np.asarray(ix))
    return expanded, groups, permutations, excluded


def letter_basis(model, scope):
    """Orthonormal basis for centered output weights of scored label tokens."""
    ids = []
    for letter in "ABCD":
        tok = model.tokenizer.encode(letter, add_special_tokens=False)
        if len(tok) != 1:
            raise ValueError(f"Expected a single token for label {letter}")
        ids.append(tok[0])
    ids = list(dict.fromkeys(ids + scope["choices"]))
    w = model.model.lm_head.weight[ids].detach().float().cpu().double()
    _, s, vh = torch.linalg.svd(w[1:] - w[0], full_matrices=False)
    return vh[s > s.max() * 1e-10].T.float().contiguous()


def orthogonalize(proto, basis, *, normalize=False):
    result = {}
    for layer, x in proto.items():
        y = x.float().cpu()
        y = y - (y @ basis) @ basis.T
        if normalize and y.norm() > 1e-8:
            y = y / y.norm()
        result[layer] = y
    return result


def flat_groups(groups, indices):
    return np.concatenate([groups[i] for i in indices]) if len(indices) else np.empty(0, dtype=int)


def orbit_audit(rows, groups, indices):
    by_n = {}
    for i in indices:
        ix = groups[i]
        hist = by_n.setdefault(len(ix), Counter())
        hist.update(rows[j][2] for j in ix)
    for n, hist in by_n.items():
        if set(hist) != set(range(n)) or len(set(hist.values())) != 1:
            raise AssertionError(f"Unbalanced cluster at cardinality {n}: {hist}")
    return {n: dict(sorted(hist.items())) for n, hist in by_n.items()}


def prepare_test(r, model, scope, task, faith):
    views, groups, orders, skipped = make_views(task, scope, model.tokenizer,
                                                 scope["test"], faith, randomized=True)
    rows_by_id = {row[0]: row for row in scope["test"]}
    original_rows = [rows_by_id[views[ix[0]][0]] for ix in groups]
    ids = np.array([str(x[0]) for x in original_rows])
    original_idx = np.array([i for i, row in enumerate(scope["test"]) if str(row[0]) not in set(skipped)])
    assert ids.tolist() == [str(scope["test"][i][0]) for i in original_idx]
    counts = np.asarray([len(ix) for ix in groups])
    shuffled_group = np.repeat(np.arange(len(groups)), counts)
    width = max(counts)
    padded_orders = np.full((len(views), width), -1, dtype=int)
    for i, order in enumerate(orders):
        padded_orders[i, :len(order)] = order
    out = dict(rows=original_rows + views, ids=ids, original_idx=original_idx, test_views=views, groups=groups,
               group=np.r_[np.arange(len(groups)), shuffled_group],
               view=np.r_[np.full(len(groups), -1), np.concatenate([np.arange(n) for n in counts])],
               orders=np.concatenate([np.where(np.arange(width) < counts[:, None], np.arange(width), -1),
                                      padded_orders]),
               skip=skipped)
    # Evaluate original in its historical batch layout for replay parity.
    m0, _, _, h0 = r.eval_rows(model, scope, task, scope["test"], capture_layers=(r.ROUTE_LAYER,))
    m1, _, _, h1 = r.eval_rows(model, scope, task, views, capture_layers=(r.ROUTE_LAYER,))
    out["off"] = np.r_[m0[original_idx], m1]
    out["z"] = r.normalize_rows(torch.cat([h0[r.ROUTE_LAYER][original_idx], h1[r.ROUTE_LAYER]]).numpy())
    return out


def test_shifts(r, model, scope, task, panel, shifts):
    if not shifts or not any(torch.count_nonzero(v).item() for v in shifts.values()):
        return panel["off"].copy()
    a, _, _, _ = r.eval_rows(model, scope, task, scope["test"], shifts)
    b, _, _, _ = r.eval_rows(model, scope, task, panel["test_views"], shifts)
    return np.r_[a[panel["original_idx"]], b]


def prepare_calibration(r, model, scope, task, faith, need_tf):
    rows, groups, _, excluded = make_views(task, scope, model.tokenizer, scope["pool"], faith, randomized=False)
    n_views = np.array([len(ix) for ix in groups])
    m, lp, _, states = r.eval_rows(model, scope, task, rows, capture_layers=(r.ROUTE_LAYER,))
    z = r.normalize_rows(states[r.ROUTE_LAYER].numpy())
    group_z = torch.from_numpy(np.stack([z[ix].mean(axis=0) for ix in groups]))
    # An item enters error clustering if any order is wrong; every view stays
    # in the same cluster even if model correctness changes under permutation.
    m_group = np.array([m[ix].min() for ix in groups])
    group_cache = {"m_cal": m_group, "H_cal": {r.ROUTE_IDX: group_z}}
    maps = dict(scope)
    maps["counts"] = {rows[ix[0]][0]: len(ix) for ix in groups}
    result = dict(rows=rows, groups=groups, m=m, group_cache=group_cache, z=z,
                  weight=np.repeat(1.0 / n_views, n_views), excluded=excluded, scope=maps)
    if need_tf:
        idx = flat_groups(groups, np.flatnonzero(m_group <= 0))
        non_gold = lp.copy()
        non_gold[np.arange(len(rows)), [x[2] for x in rows]] = -np.inf
        result["d_tf"], result["err_map"] = r.extract_tf_contrast(
            model, maps, rows, m, non_gold.argmax(axis=1), indices=idx)
    return result


def build_balanced(r, model, method, data, basis, split, seed):
    groups, rows = data["groups"], data["rows"]
    k, centroids, errors, correct, y = r.fit_clusters(data["group_cache"], split, seed)
    all_correct = split[data["group_cache"]["m_cal"][split] > 0]
    group_z = r.normalize_rows(data["group_cache"]["H_cal"][r.ROUTE_IDX].numpy())
    audit = []
    protos = []
    for j in range(k):
        err = errors[j]
        meta = dict(cluster=j+1, n_items=len(err), gold_by_option_count=orbit_audit(rows, groups, err))
        if method == "tf_contrast":
            ix = flat_groups(groups, err)
            if len(ix):
                view_w = torch.from_numpy(data["weight"][ix]).float()
                view_w /= view_w.sum()
                tf_idx = data["err_map"][ix]
                assert (tf_idx >= 0).all()
                proto = {layer: view_w @ data["d_tf"][layer][tf_idx] for layer in r.LAYERS}
            else:
                proto = {layer: torch.zeros(basis.shape[0]) for layer in r.LAYERS}
        else:
            # Cap in units of whole questions so subsampling cannot unbalance an orbit.
            if len(err) > 48:
                err = np.sort(np.random.default_rng(seed + j).choice(err, 48, replace=False))
            meta["fit_gold_by_option_count"] = orbit_audit(rows, groups, err)
            nearest = all_correct[np.argsort(-(group_z[all_correct] @ centroids[j]))[:16]]
            proto = r.optimize_single_prototype(model, data["scope"], rows, flat_groups(groups, err),
                                                flat_groups(groups, nearest), balanced_orbits=True,
                                                letter_basis=basis)
        projected = orthogonalize(proto, basis, normalize=(method == "tf_contrast"))
        meta["fp32_max_basis_dot"] = max(float((v @ basis).abs().max()) for v in projected.values())
        if meta["fp32_max_basis_dot"] > 1e-5:
            raise AssertionError(f"Projection residual {meta['fp32_max_basis_dot']}")
        meta["injected_dtype_max_basis_dot"] = max(
            float((v.to(model.model.dtype).float() @ basis).abs().max()) for v in projected.values())
        protos.append(projected)
        audit.append(meta)
    return protos, np.repeat(y, [len(groups[i]) for i in split]), audit


def fit_debiased(r, model, scope, task, seed, method, data, basis):
    group_m = data["group_cache"]["m_cal"]
    groups, rows, z, m, w = (data[k] for k in ("groups", "rows", "z", "m", "weight"))
    alphas = r.ALPHAS_OPT if method == "opt_mid" else r.ALPHAS_CONTRAST
    y_strat = group_m > 0
    counts = np.bincount(y_strat)
    if len(counts) == 2 and counts.min() >= 4:
        cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed).split(group_m, y_strat)
    else:
        cv = KFold(n_splits=4, shuffle=True, random_state=seed).split(group_m)
    table = np.repeat(m[:, None, None], len(alphas), axis=1).repeat(5, axis=2)
    probs = {c: np.zeros((len(rows), 5)) for c in r.ROUTER_CS}
    group_audit = []
    for fold, (tr, va) in enumerate(cv):
        protos, y, audit = build_balanced(r, model, method, data, basis, tr, seed + fold)
        group_audit.append(audit)
        train, val = flat_groups(groups, tr), flat_groups(groups, va)
        val_rows = [rows[i] for i in val]
        for ai, a in enumerate(alphas):
            for k, p in enumerate(protos, 1):
                table[val, ai, k], *_ = r.eval_rows(model, scope, task, val_rows, r.scale_shifts(p, a))
        for c in r.ROUTER_CS:
            probs[c][val, :len(protos)+1] = r.fit_logistic_probs(
                z[train], y, z[val], c, len(protos), seed, sample_weight=w[train])
    # Evaluate each calibration item with equal weight across its views.
    def score(candidate):
        return (float(np.average(candidate > 0, weights=w)),
                -float(np.average((m > 0) & (candidate <= 0), weights=w)),
                float(np.average(np.clip(candidate, -2, 2) - np.clip(m, -2, 2), weights=w)))
    best, cfg = score(m), dict(C=r.ROUTER_CS[0], alpha=0., tau=0.)
    for c in r.ROUTER_CS:
        for ai, a in enumerate(alphas):
            for tau in r.GATE_TAUS:
                candidate, _ = r.route_hard_margins(table[:, ai], probs[c], tau)
                s = score(candidate)
                if s > best:
                    best, cfg = s, dict(C=c, alpha=a, tau=tau)
    cfg["oof_acc"] = best[0]
    protos, y, audit = build_balanced(r, model, method, data, basis, np.arange(len(groups)), seed)
    return dict(protos=protos, cfg=cfg, z=z, y=y, weights=w, clusters=audit,
                fold_clusters=group_audit, excluded_cal=data["excluded"])


def fit_legacy(r, model, scope, cache, method, task, seed, prior):
    summary = json.loads((prior / method / task / str(seed) / "summary.json").read_text())
    idx = np.arange(len(scope["pool"]))
    k, centroids, errors, correct, y = r.fit_clusters(cache, idx, seed)
    for j in range(k):
        counts = {str(key): val for key, val in Counter(cache["gold_cal"][errors[j]].tolist()).items()}
        if counts != summary["cluster_meta"][j]["gold_dist"]:
            raise ValueError(f"Legacy reconstruction cluster mismatch: {task}/{method}/{seed}/{j}")
    if method == "opt_mid":
        protos, _ = r.build_opt_prototypes(model, scope, scope["pool"], cache, centroids, errors, idx,
                                            include_k1=False)
    else:
        protos, _ = r.build_contrast_prototypes(method, cache, errors, correct, idx)
    z = r.normalize_rows(cache["H_cal"][r.ROUTE_IDX].numpy())
    return dict(protos=protos, cfg=summary["cluster_linear_cfg"], z=z, y=y,
                weights=None, clusters=summary["cluster_meta"])


def evaluate_policy(r, model, scope, task, seed, panel, policy):
    cfg, protos = policy["cfg"], policy["protos"]
    p = r.fit_logistic_probs(policy["z"], policy["y"], panel["z"], cfg["C"], len(protos), seed,
                            sample_weight=policy["weights"])
    arms = [panel["off"]] + [
        test_shifts(r, model, scope, task, panel, r.scale_shifts(proto, cfg["alpha"])) for proto in protos
    ]
    table = np.stack(arms, axis=1)
    hard, chosen = r.route_hard_margins(table, p, cfg["tau"])
    # Randomize route choices separately by view and option count to preserve
    # both intervention rate and prototype mixture within each comparison.
    rng = np.random.default_rng(seed + 999)
    randomized = chosen.copy()
    lengths = (panel["orders"] >= 0).sum(axis=1)
    for length in np.unique(lengths):
        for view in np.unique(panel["view"]):
            ix = np.flatnonzero((lengths == length) & (panel["view"] == view))
            randomized[ix] = chosen[rng.permutation(ix)]
    rand = table[np.arange(len(table)), randomized]
    return dict(off=panel["off"], routed_hard=hard, k4_random=rand, chosen=chosen, p0=p[:, 0])


@torch.inference_mode()
def controls(r, model, scope, task, seed, panel):
    from run_pr7_feature_identity_audit import combine, make_generic, same_magnitude
    root = Path(json.loads((r.PR7_AUDIT_DIR / "manifest.json").read_text())["source"])
    src = root / "legacy_bo" / task / str(seed)
    p = json.loads((src / "frozen_policy.json").read_text())
    split = json.loads((src / "split.json").read_text())
    allowed = set(map(str, split["test"])) - set(map(str, split["fit"]))
    common = np.isin(panel["ids"], list(allowed))[panel["group"]]
    if not common.any():
        raise ValueError(f"No common holdout for controls: {task}/{seed}")
    shifts = dict(pr7_generic=None, pr7_equal=None)
    if names := p["features"]:
        by_id = {row[0]: row for row in scope.get("data", scope["pool"]+scope["test"])}
        fit = [by_id[k] for k in split["fit"]]
        specs = json.loads((root / task / "eligible_features.json").read_text())
        neutral, = {f["control_instruction"] for f in specs if f["name"] in names}
        bank = torch.load(src / "bases.pt", weights_only=True, map_location=model.model.device)
        w = [p["weights"][name] for name in names]
        real = combine(bank, w)
        shifts = dict(pr7_generic=same_magnitude(combine(make_generic(model, scope, fit, len(names), neutral), w), real),
                      pr7_equal=same_magnitude(combine(bank, np.ones(len(names))), real))
    arms = {name: test_shifts(r, model, scope, task, panel, delta) if delta else panel["off"].copy()
            for name, delta in shifts.items()}
    return dict(**arms, common=common)


def atomic_npz(path, **data):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(path)


def atomic_policy(path, data):
    tmp = path.with_suffix(".tmp.pt")
    torch.save(data, tmp)
    tmp.replace(path)


def run_audit(args, r):
    if args.option_audit == "preflight":
        from transformers import AutoTokenizer
        model = SimpleNamespace(tokenizer=AutoTokenizer.from_pretrained(
            r.ROOT.parents[1] / "models/Llama-3.2-3B-Instruct", local_files_only=True),
            model=SimpleNamespace(device="cpu"))
        model.tokenizer.pad_token = model.tokenizer.eos_token
    else:
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Each audit worker must be assigned exactly one GPU by launch_pr7_k4_option_audit.sh")
        model = r.SmallLlama(args.gpu_mib)
        for p in model.model.parameters():
            p.requires_grad_(False)
    for task in args.tasks:
        scope = r.prepare_scope(task, model)
        assert set(x[0] for x in scope["pool"]).isdisjoint(x[0] for x in scope["test"])
        faith = read_faith(task, scope)
        legacy = None
        # A completed campaign must not revisit already recorded tasks/seeds.
        mode = args.option_audit
        if mode == "preflight":
            record = {}
            for key in ("pool", "test"):
                v, groups, _, skipped = make_views(task, scope, model.tokenizer, scope[key], faith,
                                                    randomized=(key == "test"))
                record[key] = dict(items=len(groups), views=len(v), excluded=skipped,
                                   option_count_histogram=dict(Counter(map(len, groups))))
            args.out.mkdir(parents=True, exist_ok=True)
            r.bo.save(args.out / f"preflight-{task}.json", record)
            print(task, record, flush=True)
            continue
        jobs = [(method, seed) for method in args.methods for seed in args.seeds
                if not (args.out / mode / method / task / str(seed) / "summary.json").exists()]
        if not jobs:
            continue
        if mode == "legacy":
            legacy = torch.load(args.legacy_out / "cache" / f"{task}.pt", weights_only=False, map_location="cpu")
            for name, key in (("cal", "pool"), ("test", "test")):
                if legacy[f"ids_{name}"] != [str(row[0]) for row in scope[key]]:
                    raise ValueError(f"Legacy {key} IDs changed for {task}")
        panel = prepare_test(r, model, scope, task, faith)
        if mode == "debias":
            basis = letter_basis(model, scope)
            cal = prepare_calibration(r, model, scope, task, faith, any(m == "tf_contrast" for m, _ in jobs))
        for method, seed in jobs:
            dst = args.out / mode / method / task / str(seed)
            dst.mkdir(parents=True, exist_ok=True)
            if (dst / "policy.pt").exists():
                policy = torch.load(dst / "policy.pt", weights_only=False, map_location="cpu")
            else:
                policy = (fit_legacy(r, model, scope, legacy, method, task, seed, args.legacy_out) if mode == "legacy"
                          else fit_debiased(r, model, scope, task, seed, method, cal, basis))
                atomic_policy(dst / "policy.pt", policy)
            ars = evaluate_policy(r, model, scope, task, seed, panel, policy)
            replay = None
            n = len(panel["ids"])
            if mode == "legacy":
                with np.load(args.legacy_out / method / task / str(seed) / "test.npz") as old:
                    ix = panel["original_idx"]
                    replay = {key: dict(
                        flips=int(np.sum((ars[key][:n] > 0) != (old[key][ix] > 0))),
                        max_margin_diff=float(np.max(np.abs(ars[key][:n] - old[key][ix]))),
                    ) for key in ("off", "routed_hard")}
                    replay["route_disagreements"] = int(np.sum(ars["chosen"][:n] != old["chosen_k"][ix]))
                    ars["archive_off"] = old["off"][ix]
                    ars["archive_routed_hard"] = old["routed_hard"][ix]
            else:
                ctl_path = args.out / "controls" / task / f"{seed}.npz"
                if not ctl_path.exists():
                    ctl_path.parent.mkdir(parents=True, exist_ok=True)
                    atomic_npz(ctl_path, **controls(r, model, scope, task, seed, panel),
                               ids=panel["ids"], group=panel["group"], view=panel["view"])
                with np.load(ctl_path) as ctl:
                    for key in ("ids", "group", "view"):
                        np.testing.assert_array_equal(ctl[key], panel[key])
                    ars.update({key: ctl[key] for key in ("pr7_generic", "pr7_equal", "common")})
            atomic_npz(dst / "test.npz", **ars, ids=panel["ids"], group=panel["group"],
                       view=panel["view"], permutations=panel["orders"], gold=[row[2] for row in panel["rows"]])
            summary = dict(task=task, method=method, seed=seed, mode=mode, cfg=policy["cfg"],
                           cluster_audit=policy["clusters"], fold_clusters=policy.get("fold_clusters"),
                           excluded_cal=policy.get("excluded_cal"), excluded_test=panel["skip"],
                           n_items=n, replay=replay)
            r.bo.save(dst / "summary.json", summary)
            delta = (ars["routed_hard"] > 0).astype(float) - (ars["off"] > 0)
            orbit = np.bincount(panel["group"][n:], delta[n:]) / np.bincount(panel["group"][n:])
            print(mode, task, method, seed, "original/shuffled-orbit pp",
                  round(100*delta[:n].mean(), 2), round(100*orbit.mean(), 2), "replay", replay, flush=True)
