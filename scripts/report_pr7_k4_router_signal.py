"""Paired item-clustered bootstrap report for the K=4 router signal verification."""
import argparse
import json
from pathlib import Path

import numpy as np

TASKS = ("code", "social", "arithmetic", "logic", "game", "refuse", "syco", "hallu", "bias")
FOCUS5 = ("code", "arithmetic", "logic", "syco", "hallu")
EX_BIAS = ("code", "social", "arithmetic", "logic", "game", "refuse", "syco", "hallu")
SEEDS = (42, 43, 44, 45, 46)
DRAWS = 5000


def load_aligned_task(out_dir: Path, method: str, task: str, pr7_audit_dir: Path = None):
    """Load per-seed margins, optionally aligned by ID with frozen PR7 audit and identity controls."""
    has_pr7 = bool(
        pr7_audit_dir is not None
        and (pr7_audit_dir / task / "42/test.npz").exists()
        and (pr7_audit_dir / "identity" / task / "42/test.npz").exists()
    )
    arm_names = ["off"]
    if has_pr7:
        arm_names.extend(["pr7_off", "pr7_real", "pr7_generic", "pr7_equal"])
    arm_names.extend(["k1_static", "routed_hard", "routed_hard_cvgated", "routed_soft", "k4_random", "k4_oracle"])

    seed_rows = []
    full_off_accs = []
    full_hard_accs = []
    full_soft_accs = []
    summaries = []
    for seed in SEEDS:
        our_npz = np.load(out_dir / method / task / str(seed) / "test.npz")
        summary = json.loads((out_dir / method / task / str(seed) / "summary.json").read_text(encoding="utf-8"))
        summaries.append(summary)

        our_ids = [str(x) for x in our_npz["ids"].tolist()]
        full_off_accs.append(float((our_npz["off"] > 0).mean()))
        full_hard_accs.append(float((our_npz["routed_hard"] > 0).mean()))
        full_soft_accs.append(float((our_npz["routed_soft"] > 0).mean()))

        if has_pr7:
            audit_npz = np.load(pr7_audit_dir / task / str(seed) / "test.npz")
            ident_npz = np.load(pr7_audit_dir / "identity" / task / str(seed) / "test.npz")
            aud_ids = [str(x) for x in audit_npz["ids"].tolist()]
            id_ids = [str(x) for x in ident_npz["ids"].tolist()]
            assert aud_ids == id_ids, f"PR7 audit vs identity mismatch for {task}/{seed}"
            if task != "arithmetic":
                assert our_ids == aud_ids, f"Exact ID mismatch for {task}/{seed}"
                idx_our = np.arange(len(our_ids))
                idx_aud = np.arange(len(aud_ids))
                common_ids = our_ids
            else:
                aud_pos = {k: i for i, k in enumerate(aud_ids)}
                pairs = [(i, aud_pos[k], k) for i, k in enumerate(our_ids) if k in aud_pos]
                idx_our = np.array([p[0] for p in pairs], dtype=np.int64)
                idx_aud = np.array([p[1] for p in pairs], dtype=np.int64)
                common_ids = [p[2] for p in pairs]
            hits = {
                "off": (our_npz["off"][idx_our] > 0),
                "pr7_off": (audit_npz["off"][idx_aud] > 0),
                "pr7_real": (audit_npz["real"][idx_aud] > 0),
                "pr7_generic": (ident_npz["generic"][idx_aud] > 0),
                "pr7_equal": (ident_npz["equal"][idx_aud] > 0),
                "k1_static": (our_npz["k1_static"][idx_our] > 0),
                "routed_hard": (our_npz["routed_hard"][idx_our] > 0),
                "routed_hard_cvgated": (our_npz["routed_hard_cvgated"][idx_our] > 0),
                "routed_soft": (our_npz["routed_soft"][idx_our] > 0),
                "k4_random": (our_npz["k4_random"][idx_our] > 0),
                "k4_oracle": (our_npz["k4_oracle"][idx_our] > 0),
            }
        else:
            common_ids = our_ids
            hits = {
                "off": (our_npz["off"] > 0),
                "k1_static": (our_npz["k1_static"] > 0),
                "routed_hard": (our_npz["routed_hard"] > 0),
                "routed_hard_cvgated": (our_npz["routed_hard_cvgated"] > 0),
                "routed_soft": (our_npz["routed_soft"] > 0),
                "k4_random": (our_npz["k4_random"] > 0),
                "k4_oracle": (our_npz["k4_oracle"] > 0),
            }
        seed_rows.append((common_ids, np.stack([hits[a] for a in arm_names], axis=-1)))

    return arm_names, seed_rows, summaries, has_pr7, dict(
        full_off=100.0 * float(np.mean(full_off_accs)),
        full_hard=100.0 * float(np.mean(full_hard_accs)),
        full_soft=100.0 * float(np.mean(full_soft_accs)),
    )


def bootstrap_task(arm_names, seed_rows, rng):
    """Item-clustered paired bootstrap."""
    keys = sorted({k for ids, _ in seed_rows for k in ids})
    idx_map = {k: i for i, k in enumerate(keys)}
    n_arms = len(arm_names)
    acc_mat = np.zeros((len(keys), len(SEEDS), n_arms), dtype=np.float64)
    used = np.zeros((len(keys), len(SEEDS)), dtype=np.float64)
    per_seed = []

    for si, (ids, hits) in enumerate(seed_rows):
        ix = [idx_map[k] for k in ids]
        per_seed.append((100.0 * hits.mean(axis=0)).tolist())
        acc_mat[ix, si, :] = hits.astype(np.float64)
        used[ix, si] = 1.0

    flat = acc_mat.reshape(len(keys), -1)
    sampled = np.empty((DRAWS, n_arms), dtype=np.float64)
    for b in range(0, DRAWS, 100):
        draws = rng.integers(len(keys), size=(100, len(keys)))
        mult = np.zeros((100, len(keys)), dtype=np.float64)
        np.add.at(mult, (np.arange(100)[:, None], draws), 1.0)
        num = (mult @ flat).reshape(100, len(SEEDS), n_arms)
        den = mult @ used
        assert (den > 0).all()
        sampled[b : b + 100] = 100.0 * (num / den[:, :, None]).mean(axis=1)

    per_seed_arr = np.array(per_seed)
    mean_dict = dict(zip(arm_names, per_seed_arr.mean(axis=0).tolist()))
    return dict(
        n_aligned=int(np.mean([len(r[0]) for r in seed_rows])),
        mean=mean_dict,
        per_seed=per_seed_arr,
        samples=sampled,
    )


def contrast_stats(panel_tasks, task_stats, arm_names, target_arm, ref_arm):
    ti = arm_names.index(target_arm)
    ri = arm_names.index(ref_arm)
    per_seed_diff = np.mean([task_stats[t]["per_seed"][:, ti] - task_stats[t]["per_seed"][:, ri] for t in panel_tasks], axis=0)
    draws_diff = np.mean([task_stats[t]["samples"][:, ti] - task_stats[t]["samples"][:, ri] for t in panel_tasks], axis=0)
    ci = np.quantile(draws_diff, [0.025, 0.975]).tolist()
    task_diffs = [task_stats[t]["mean"][target_arm] - task_stats[t]["mean"][ref_arm] for t in panel_tasks]
    return dict(
        delta=float(np.mean(per_seed_diff)),
        ci=ci,
        per_seed=per_seed_diff.tolist(),
        pos_seeds=int((per_seed_diff > 1e-9).sum()),
        pos_tasks=int(sum(d > 1e-9 for d in task_diffs)),
        n_tasks=len(panel_tasks),
    )


def diff_in_diff_stats(panel_tasks, task_stats, arm_names, target_arm, pr7_ref_arm):
    """Compare (target_arm - off) against (pr7_ref_arm - pr7_off)."""
    ti = arm_names.index(target_arm)
    oi = arm_names.index("off")
    ri = arm_names.index(pr7_ref_arm)
    poi = arm_names.index("pr7_off")

    per_seed_diff = np.mean(
        [
            (task_stats[t]["per_seed"][:, ti] - task_stats[t]["per_seed"][:, oi])
            - (task_stats[t]["per_seed"][:, ri] - task_stats[t]["per_seed"][:, poi])
            for t in panel_tasks
        ],
        axis=0,
    )
    draws_diff = np.mean(
        [
            (task_stats[t]["samples"][:, ti] - task_stats[t]["samples"][:, oi])
            - (task_stats[t]["samples"][:, ri] - task_stats[t]["samples"][:, poi])
            for t in panel_tasks
        ],
        axis=0,
    )
    ci = np.quantile(draws_diff, [0.025, 0.975]).tolist()
    task_diffs = [
        (task_stats[t]["mean"][target_arm] - task_stats[t]["mean"]["off"])
        - (task_stats[t]["mean"][pr7_ref_arm] - task_stats[t]["mean"]["pr7_off"])
        for t in panel_tasks
    ]
    return dict(
        delta=float(np.mean(per_seed_diff)),
        ci=ci,
        per_seed=per_seed_diff.tolist(),
        pos_seeds=int((per_seed_diff > 1e-9).sum()),
        pos_tasks=int(sum(d > 1e-9 for d in task_diffs)),
        n_tasks=len(panel_tasks),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--methods", nargs="+", default=["local_contrast", "tf_contrast", "opt_mid"])
    parser.add_argument("--pr7-audit-dir", type=Path, default=None,
                        help="Optional path to frozen PR7 causal audit dir for direct & DiD comparisons")
    args = parser.parse_args()

    rng = np.random.default_rng(20261202)
    aggregate = {}
    md = ["# PR7 Llama-3.2-3B K=4 隐状态聚类 + 线性路由器快速信号验证", ""]

    for method in args.methods:
        if not (args.out / method).exists():
            continue
        task_stats = {}
        task_summaries = {}
        full_arith = None
        arm_names = None
        has_pr7 = False
        for task in TASKS:
            if not (args.out / method / task / "46/test.npz").exists():
                print(f"Skipping incomplete {method}/{task}", flush=True)
                continue
            a_names, seed_rows, summaries, task_has_pr7, full_info = load_aligned_task(
                args.out, method, task, pr7_audit_dir=args.pr7_audit_dir
            )
            arm_names = a_names
            has_pr7 = task_has_pr7
            task_stats[task] = bootstrap_task(a_names, seed_rows, rng)
            task_summaries[task] = summaries
            if task == "arithmetic":
                full_arith = full_info

        if len(task_stats) < len(TASKS):
            print(f"Method {method} missing tasks ({len(task_stats)}/9), skipping report.", flush=True)
            continue

        panels = {"focus5": FOCUS5, "ex_bias": EX_BIAS, "all9": TASKS}
        method_agg = {"tasks": {}, "panels": {}, "has_pr7_audit": has_pr7}
        for t in TASKS:
            method_agg["tasks"][t] = {
                "n_aligned": task_stats[t]["n_aligned"],
                "mean": task_stats[t]["mean"],
                "interv_rate": float(np.mean([s["test_interv_rate"] for s in task_summaries[t]])),
                "cv_pass_seeds": int(sum(bool(s["cluster_linear_cv_passed"]) for s in task_summaries[t])),
                "oof_acc": float(np.mean([s["cluster_linear_cfg"]["oof_acc"] for s in task_summaries[t]])),
                "cal_off_acc": float(task_summaries[t][0]["cal_off_acc"]),
            }

        routed_arms = ["routed_hard", "routed_hard_cvgated", "routed_soft"]
        refs = ["off", "k1_static", "k4_random"]
        if has_pr7:
            refs = ["off", "pr7_off", "pr7_real", "pr7_generic", "pr7_equal", "k1_static", "k4_random"]

        for pname, ptasks in panels.items():
            panel_means = {a: float(np.mean([task_stats[t]["mean"][a] for t in ptasks])) for a in arm_names}
            contrasts = {}
            did_contrasts = {}
            for r_arm in routed_arms:
                contrasts[r_arm] = {ref: contrast_stats(ptasks, task_stats, arm_names, r_arm, ref) for ref in refs}
                if has_pr7:
                    did_contrasts[r_arm] = {
                        ref: diff_in_diff_stats(ptasks, task_stats, arm_names, r_arm, ref)
                        for ref in ("pr7_real", "pr7_generic", "pr7_equal")
                    }
            if has_pr7:
                contrasts["pr7_real_vs_pr7_off"] = contrast_stats(ptasks, task_stats, arm_names, "pr7_real", "pr7_off")
            contrasts["k1_static_vs_off"] = contrast_stats(ptasks, task_stats, arm_names, "k1_static", "off")
            method_agg["panels"][pname] = {"mean": panel_means, "contrasts": contrasts, "diff_in_diff": did_contrasts}

        aggregate[method] = method_agg

        md.append(f"## 方法: `{method}`")
        md.append("")
        if has_pr7:
            md.append("| 任务 | N(aligned) | OurOff | PR7Off | PR7静态 | 通用方向 | 正等权 | K1静态 | K4硬路由 | K4硬+CV门 | K4软路由 | 随机路由 | K4 Oracle | 干预率 | CV过门 |")
            md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        else:
            md.append("| 任务 | N | Off | K1静态 | K4硬路由 | K4硬+CV门 | K4软路由 | 随机路由 | K4 Oracle | 干预率 | CV过门 |")
            md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

        for t in TASKS:
            m = task_stats[t]["mean"]
            tm = method_agg["tasks"][t]
            if has_pr7:
                md.append(
                    f"| {t} | {tm['n_aligned']} | {m['off']:.2f} | {m['pr7_off']:.2f} | {m['pr7_real']:.2f} | {m['pr7_generic']:.2f} | "
                    f"{m['pr7_equal']:.2f} | {m['k1_static']:.2f} | {m['routed_hard']:.2f} | "
                    f"{m['routed_hard_cvgated']:.2f} | {m['routed_soft']:.2f} | {m['k4_random']:.2f} | "
                    f"{m['k4_oracle']:.2f} | {100*tm['interv_rate']:.1f}% | {tm['cv_pass_seeds']}/5 |"
                )
            else:
                md.append(
                    f"| {t} | {tm['n_aligned']} | {m['off']:.2f} | {m['k1_static']:.2f} | {m['routed_hard']:.2f} | "
                    f"{m['routed_hard_cvgated']:.2f} | {m['routed_soft']:.2f} | {m['k4_random']:.2f} | "
                    f"{m['k4_oracle']:.2f} | {100*tm['interv_rate']:.1f}% | {tm['cv_pass_seeds']}/5 |"
                )

        for pname, label in (("focus5", "5项零收益聚焦"), ("ex_bias", "去bias 8项宏平均"), ("all9", "全9项宏平均")):
            pm = method_agg["panels"][pname]["mean"]
            if has_pr7:
                md.append(
                    f"| **{label}** | | {pm['off']:.2f} | {pm['pr7_off']:.2f} | {pm['pr7_real']:.2f} | {pm['pr7_generic']:.2f} | "
                    f"{pm['pr7_equal']:.2f} | {pm['k1_static']:.2f} | {pm['routed_hard']:.2f} | "
                    f"{pm['routed_hard_cvgated']:.2f} | {pm['routed_soft']:.2f} | {pm['k4_random']:.2f} | "
                    f"{pm['k4_oracle']:.2f} | | |"
                )
            else:
                md.append(
                    f"| **{label}** | | {pm['off']:.2f} | {pm['k1_static']:.2f} | {pm['routed_hard']:.2f} | "
                    f"{pm['routed_hard_cvgated']:.2f} | {pm['routed_soft']:.2f} | {pm['k4_random']:.2f} | "
                    f"{pm['k4_oracle']:.2f} | | |"
                )
        if full_arith and has_pr7:
            md.append("")
            md.append(
                f"> 注：`arithmetic` 上表为与 PR7 988 题严格交集的共同留出子集（~860 题）；"
                f"本实验完整 872 题上 `off={full_arith['full_off']:.2f}%`, "
                f"`routed_hard={full_arith['full_hard']:.2f}%`, `routed_soft={full_arith['full_soft']:.2f}%`。"
            )
        md.append("")
        md.append("### 配对 Bootstrap 对比 (5,000次按题ID聚类重采样，95% CI)")
        md.append("")
        if has_pr7:
            md.append("| 面板 | 路由变体 | 对照组 | 直接Δ (pp) | 直接 95% CI | Diff-in-Diff Δ (pp) | DiD 95% CI | 正收益任务 | 正收益种子 |")
            md.append("|---|---|---|---:|---|---:|---|---:|---:|")
            ref_list = (
                ("off", "Baseline(off)"),
                ("pr7_real", "PR7静态"),
                ("pr7_generic", "通用方向"),
                ("pr7_equal", "正等权"),
                ("k1_static", "同池K=1静态"),
                ("k4_random", "K=4随机路由"),
            )
        else:
            md.append("| 面板 | 路由变体 | 对照组 | Δ (pp) | 95% CI | 正收益任务 | 正收益种子 |")
            md.append("|---|---|---|---:|---|---:|---:|")
            ref_list = (
                ("off", "Baseline(off)"),
                ("k1_static", "同池K=1静态"),
                ("k4_random", "K=4随机路由"),
            )

        for pname, plabel in (("focus5", "5项聚焦"), ("ex_bias", "去bias 8项"), ("all9", "全9项")):
            for r_arm in routed_arms:
                for ref, rlabel in ref_list:
                    c = method_agg["panels"][pname]["contrasts"][r_arm][ref]
                    if has_pr7:
                        if ref in ("pr7_real", "pr7_generic", "pr7_equal"):
                            d = method_agg["panels"][pname]["diff_in_diff"][r_arm][ref]
                            did_str = f"{d['delta']:+.2f} | [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]"
                        else:
                            did_str = "- | -"
                        md.append(
                            f"| {plabel} | {r_arm} | {rlabel} | {c['delta']:+.2f} | "
                            f"[{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}] | {did_str} | {c['pos_tasks']}/{c['n_tasks']} | {c['pos_seeds']}/5 |"
                        )
                    else:
                        md.append(
                            f"| {plabel} | {r_arm} | {rlabel} | {c['delta']:+.2f} | "
                            f"[{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}] | {c['pos_tasks']}/{c['n_tasks']} | {c['pos_seeds']}/5 |"
                        )
        md.append("")
        md.append("### 诊断与防捷径审计")
        md.append("")
        md.append("| 任务 | 校准Off | OOF路由Acc | 5种子平均 Gains/Losses (hard) | 逐金标字母Δ (pp, routed_hard - off) |")
        md.append("|---|---:|---:|---|---|")
        for t in TASKS:
            sums = task_summaries[t]
            g_avg = np.mean([s["arms"]["routed_hard"]["gains"] for s in sums])
            l_avg = np.mean([s["arms"]["routed_hard"]["losses"] for s in sums])
            letters = sorted(sums[0]["per_letter_audit"].keys())
            letter_deltas = []
            for lt in letters:
                d_lt = np.mean([100.0 * (s["per_letter_audit"][lt]["routed_hard_acc"] - s["per_letter_audit"][lt]["off_acc"]) for s in sums])
                letter_deltas.append(f"{lt}:{d_lt:+.1f}")
            tm = method_agg["tasks"][t]
            md.append(
                f"| {t} | {100*tm['cal_off_acc']:.1f}% | {100*tm['oof_acc']:.1f}% | "
                f"+{g_avg:.1f} / -{l_avg:.1f} | {', '.join(letter_deltas)} |"
            )
        md.append("")

    md.append("## 总结与 GO / NO-GO 判定")
    md.append("")
    best_ex_bias = None
    for m, agg in aggregate.items():
        for r_arm in ("routed_hard", "routed_soft", "routed_hard_cvgated"):
            c_off = agg["panels"]["ex_bias"]["contrasts"][r_arm]["off"]
            c_rand = agg["panels"]["ex_bias"]["contrasts"][r_arm]["k4_random"]
            cand = (c_off["delta"], m, r_arm, agg["has_pr7_audit"], c_off, c_rand, agg)
            if best_ex_bias is None or cand[0] > best_ex_bias[0]:
                best_ex_bias = cand

    if best_ex_bias is not None:
        delta, m, r_arm, has_pr7_flag, c_off, c_rand, agg = best_ex_bias
        md.append(f"- 最优去 bias 8 项方案：`{m}` / `{r_arm}`")
        md.append(f"  - vs 同运行 Off: **{c_off['delta']:+.2f} pp** (95% CI `[{c_off['ci'][0]:+.2f}, {c_off['ci'][1]:+.2f}]`)")
        md.append(f"  - vs K=4 随机路由: **{c_rand['delta']:+.2f} pp** (95% CI `[{c_rand['ci'][0]:+.2f}, {c_rand['ci'][1]:+.2f}]`)")
        if has_pr7_flag:
            c_gen = agg["panels"]["ex_bias"]["contrasts"][r_arm]["pr7_generic"]
            c_eq = agg["panels"]["ex_bias"]["contrasts"][r_arm]["pr7_equal"]
            d_gen = agg["panels"]["ex_bias"]["diff_in_diff"][r_arm]["pr7_generic"]
            d_eq = agg["panels"]["ex_bias"]["diff_in_diff"][r_arm]["pr7_equal"]
            go = delta >= 3.0 and c_off["ci"][0] > 0 and d_gen["ci"][0] > 0 and d_eq["ci"][0] > 0
            md.append(f"  - vs 通用方向 (直接 / DiD): **{c_gen['delta']:+.2f} pp** / **{d_gen['delta']:+.2f} pp** (DiD 95% CI `[{d_gen['ci'][0]:+.2f}, {d_gen['ci'][1]:+.2f}]`)")
            md.append(f"  - vs 正等权 (直接 / DiD): **{c_eq['delta']:+.2f} pp** / **{d_eq['delta']:+.2f} pp** (DiD 95% CI `[{d_eq['ci'][0]:+.2f}, {d_eq['ci'][1]:+.2f}]`)")
        else:
            go = delta >= 3.0 and c_off["ci"][0] > 0 and c_rand["ci"][0] > 0
        verdict = "GO (达到 +3 pp 阈值且显著胜过对照组)" if go else "NO-GO / WEAK SIGNAL"
        md.append(f"- 结论：**{verdict}**")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "aggregate.json").write_text(json.dumps(aggregate, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.out / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[-10:]), flush=True)


if __name__ == "__main__":
    main()
