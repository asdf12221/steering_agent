"""Paired question-cluster bootstrap for the PR7 option-order audit."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from report_pr7_k4_router_signal import DRAWS, EX_BIAS, SEEDS, bootstrap_task, contrast_stats

PRIORITY = ("game", "arithmetic", "logic")
LEGACY_REQUESTED = ("code", "logic", "game", "arithmetic", "syco", "hallu")
METHODS = {"tf_contrast": 3., "opt_mid": 6.}
REFS = ("pr7_generic", "pr7_equal", "k4_random")


def bootstrap_rng(*keys):
    digest = hashlib.sha256("/".join(("20261204", *keys)).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def values(z, name):
    row = z[name] > 0
    group, view = z["group"], z["view"]
    shuffled = view >= 0
    count = np.bincount(group[shuffled])
    cycled = np.bincount(group[shuffled], weights=row[shuffled]) / count
    changed = shuffled & ((z["permutations"] >= 0) &
                          (z["permutations"] != np.arange(z["permutations"].shape[1]))).any(axis=1)
    changed_mean = np.bincount(group[changed], weights=row[changed]) / np.bincount(group[changed])
    assert (count >= 2).all() and len(cycled) == len(row[view == -1])
    return {"original": row[view == -1].astype(float), "single": row[view == 0].astype(float),
            "orbit": cycled, "changed": changed_mean, "all_orders": (cycled == 1).astype(float)}


def archived_replay(z):
    orig = z["view"] == -1
    return {arm: 100. * ((z[arm][orig] > 0).mean() - (z[f"archive_{arm}"] > 0).mean())
            for arm in ("off", "routed_hard")}


def load_seed(path, mode, common_only):
    with np.load(path / "test.npz") as z:
        orig = z["view"] == -1
        ids = z["ids"].tolist()
        keep = z["common"][orig] if common_only else np.ones(len(ids), dtype=bool)
        arms = {k: values(z, k) for k in ("off", "routed_hard", "k4_random")}
        if mode == "debias":
            arms.update({k: values(z, k) for k in REFS[:2]})
        base, hard = arms["off"], arms["routed_hard"]
        tests = {
            "original_gain": hard["original"] - base["original"],
            "single_gain": hard["single"] - base["single"],
            "orbit_gain": hard["orbit"] - base["orbit"],
            "changed_gain": hard["changed"] - base["changed"],
            "all_orders_gain": hard["all_orders"] - base["all_orders"],
            "order_sensitive": (hard["original"] - base["original"]) - (hard["orbit"] - base["orbit"]),
        }
        if mode == "legacy":
            tests.update({f"accuracy_drop_{p}": hard["original"] - hard[p]
                          for p in ("single", "orbit", "changed")})
        for ref in (r for r in REFS if r in arms):
            for p in ("single", "orbit", "changed"):
                tests[f"{p}_vs_{ref}"] = hard[p] - arms[ref][p]
        tests["zero"] = np.zeros(len(ids))
        use = keep[z["group"]]
        gold = z["gold"]
        hit = (z["routed_hard"] > 0).astype(float) - (z["off"] > 0)
        letter = {str(int(g)): dict(n=int(mask.sum()), delta_pp=100. * float(hit[mask].mean()))
                  for g in np.unique(gold)
                  if (mask := ((gold == g) & use & ~orig)).any()}
        accuracies = {a: {view: 100. * float(v[keep].mean()) for view, v in vals.items()} for a, vals in arms.items()}
        extra = dict(n=int(keep.sum()), letters=letter, accuracies=accuracies)
        if mode == "legacy":
            extra["archive_accuracy_drifts_pp"] = archived_replay(z)
        return list(tests), (np.asarray(ids)[keep].tolist(), np.column_stack(list(tests.values()))[keep]), extra


def ci(stats):
    lo, hi = stats["ci"]
    return f'{stats["delta"]:+.2f} [{lo:+.2f}, {hi:+.2f}]'


def write(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(data)
    tmp.replace(path)


def compare_retraining(out, method):
    names = ["original_change", "orbit_change", "order_sensitivity_change", "zero"]
    stats = {}
    for task in EX_BIAS:
        seed_rows = []
        for seed in SEEDS:
            paths = [out / mode / method / task / str(seed) for mode in ("legacy", "debias")]
            if not all((p / "summary.json").exists() for p in paths):
                break
            with np.load(paths[0] / "test.npz") as old, np.load(paths[1] / "test.npz") as new:
                for field in ("ids", "group", "view", "permutations", "gold"):
                    np.testing.assert_array_equal(old[field], new[field])
                keep = new["common"][new["view"] == -1]
                po, pn = values(old, "routed_hard"), values(new, "routed_hard")
                bo, bn = values(old, "off"), values(new, "off")
                change = {p: pn[p] - bn[p] - (po[p] - bo[p]) for p in ("original", "orbit")}
                x, y = change["original"], change["orbit"]
                seed_rows.append((new["ids"][keep].tolist(), np.column_stack(
                    [x, y, x - y, np.zeros_like(x)])[keep]))
        if len(seed_rows) == len(SEEDS):
            stats[task] = bootstrap_task(names, seed_rows, bootstrap_rng("retraining", method, task))
    panels = [(task, (task,)) for task in EX_BIAS]
    panels += [("三项优先任务", PRIORITY), ("去 bias 八项", EX_BIAS)]
    return {
        label: {name: contrast_stats(tasks, stats, names, name, "zero") for name in names[:-1]}
        for label, tasks in panels if set(tasks).issubset(stats)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    output = {}
    md = [
        "# PR7 K=4：选项置换与字母去偏审计", "",
        "所有差值均为百分点（pp），括号内为 95% CI。每项任务按原始题 ID 配对重采样 5,000 次，"
        "同一道题的所有置换及种子一起抽样；先对题内视图均值，再对种子和任务等权宏平均。", "",
        "主列「平衡置换」每题先独立随机排列选项，再均匀平均该排列的全部循环位移；同时报告"
        "「单次」随机排列和「仅改序」作为敏感性检查。原顺序和置换顺序均与各自的 Off 比较。"
        "「顺序敏感差」为两种顺序下增益之差，可能包含提示顺序效应，不是字母捷径的因果份额。", "",
        "「各位置全答对」要求一道题在该轮所有选项位移下均答对；二选一任务必须在原序和交换后都答对。", "",
        "通用方向和正等权在同一置换面板上重新评分；只统计所有比较臂在该种子下共同留出的题。"
        "历史重建与存档误差见 aggregate.json。", "",
    ]
    for mode in ("legacy", "debias"):
        output[mode] = {}
        for method, target in METHODS.items():
            md.extend([f"## {mode} / {method}", ""])
            task_stats, task_rows, replay = {}, {}, {}
            names = None
            common_only = mode == "debias"
            for task in EX_BIAS:
                paths = [args.out / mode / method / task / str(seed) for seed in SEEDS]
                if not all((p / "summary.json").exists() and (p / "test.npz").exists() for p in paths):
                    continue
                rows, extra, checks = [], [], []
                for p in paths:
                    names, row, ex = load_seed(p, mode, common_only)
                    rows.append(row)
                    extra.append(ex)
                    checks.append(json.loads((p / "summary.json").read_text())["replay"])
                task_stats[task] = bootstrap_task(names, rows, bootstrap_rng(mode, method, task))
                task_rows[task] = extra
                replay[task] = checks
            out = output[mode][method] = {"tasks": {}, "panels": {}, "replay": replay}
            if not task_stats:
                md.extend(["等待该方法首个任务的全部 5 个种子。", ""])
                continue

            def describe(tasks):
                return {name: contrast_stats(tasks, task_stats, names, name, "zero")
                        for name in names if name != "zero"}

            md.extend(["| 面板 | 题数/任务数 | 原顺序增益 | 平衡置换增益 | 单次随机增益 | 仅改序增益 | 各位置全答对增益 | 顺序敏感差 |",
                       "|---|---:|---:|---:|---:|---:|---:|---:|"])
            fields = ("original_gain", "orbit_gain", "single_gain", "changed_gain", "all_orders_gain",
                      "order_sensitive")
            for task in EX_BIAS:
                if task not in task_stats:
                    continue
                stats = describe((task,))
                out["tasks"][task] = {"contrasts": stats, "by_seed": task_rows[task]}
                n = task_stats[task]["n_aligned"]
                md.append(f"| {task} | {n} | " + " | ".join(ci(stats[k]) for k in fields) + " |")
            for label, tasks in (("三项优先任务", PRIORITY), ("去 bias 八项", EX_BIAS)):
                if not set(tasks).issubset(task_stats):
                    continue
                stats = describe(tasks)
                out["panels"][label] = stats
                md.append(f"| **{label}** | {len(tasks)} 项 | " + " | ".join(ci(stats[k]) for k in fields) + " |")
            md.append("")
            if mode == "legacy":
                exact = [(task, seed, x) for task, items in replay.items() for seed, x in zip(SEEDS, items)]
                bad = [(t, s) for t, s, x in exact if x["route_disagreements"] or
                       any(x[k]["flips"] for k in ("off", "routed_hard"))]
                md.extend([f"历史顺序复核：{len(exact)-len(bad)}/{len(exact)} 组的预测正确性和路由选择完全一致。", ""])
                if bad:
                    peak = max(exact, key=lambda item: item[2]["routed_hard"]["flips"])
                    task, seed, audit = peak
                    md.extend(["存在复现差异：" + "、".join(f"{t}/{s}" for t, s in bad) +
                               f"。最多为 {task}/{seed} 的 {audit['routed_hard']['flips']} 题正确性改变。"
                               "顺序差使用本次同环境复跑的原顺序，不能当作存档原型的精确重放。", ""])
            if mode == "debias":
                md.extend(["| 面板（平衡置换） | 胜通用方向 | 胜正等权 | 胜随机路由 |",
                           "|---|---:|---:|---:|"])
                for task, r in out["tasks"].items():
                    stats = r["contrasts"]
                    md.append(f"| {task} | " + " | ".join(ci(stats[f"orbit_vs_{ref}"]) for ref in REFS) + " |")
                for label, stats in out["panels"].items():
                    md.append(f"| **{label}** | " + " | ".join(ci(stats[f"orbit_vs_{ref}"]) for ref in REFS) + " |")
                md.append("")
                if stats := out["panels"].get("去 bias 八项"):
                    vs_positive = all(stats[f"orbit_vs_{ref}"]["ci"][0] > 0 for ref in REFS)
                    gain_point = stats["orbit_gain"]["delta"] > target
                    gain_ci = stats["orbit_gain"]["ci"][0] > target
                    out["gate"] = dict(target_pp=target, gain_point_pass=gain_point, gain_ci_pass=gain_ci,
                                       three_controls_pass=vs_positive, go=gain_ci and vs_positive)
                    md.extend([f"过关门槛（去 bias 八项）：收益点估计 > +{target:g} pp："
                               f"{'达到' if gain_point else '未达到'}；95% CI 下界 > +{target:g} pp："
                               f"{'达到' if gain_ci else '未达到'}；三个对照的 95% CI 下界均 > 0："
                               f"{'达到' if vs_positive else '未达到'}。"
                               f"严格判定：**{'GO' if out['gate']['go'] else 'NO-GO'}**。", ""])
                else:
                    md.extend(["去 bias 八项门槛：待 8 项各 5 个种子齐备。", ""])
        if mode == "legacy":
            md.extend(["## 六项旧原型的准确率下降", "",
                       "原顺序准确率减去置换准确率，正数表示掉点，负数表示换序后更准。"
                       "这里是绝对准确率的差；上表的「顺序敏感差」衡量相对 Off 的增益变化。", "",
                       "| 任务 | tf：单次随机 | opt：单次随机 | tf：平衡置换 | opt：平衡置换 |",
                       "|---|---:|---:|---:|---:|"])
            for task in LEGACY_REQUESTED:
                cols = []
                for metric in ("accuracy_drop_single", "accuracy_drop_orbit"):
                    for method in METHODS:
                        stats = output[mode][method]["tasks"].get(task)
                        cols.append(ci(stats["contrasts"][metric]) if stats else "等待 5 种子")
                md.append(f"| {task} | " + " | ".join(cols) + " |")
            md.append("")
    output["paired_retraining"] = {}
    for method in METHODS:
        stats = compare_retraining(args.out, method)
        output["paired_retraining"][method] = stats
        if not stats:
            continue
        md.extend([f"## 配对比较：{method} 去偏重训减旧重建", "",
                   "同一批题、置换和种子；正值表示重训后提高。", "",
                   "| 面板 | 原顺序收益变化 | 平衡置换收益变化 | 顺序敏感差变化 |",
                   "|---|---:|---:|---:|"])
        for label, row in stats.items():
            md.append(f"| {label} | " + " | ".join(ci(s) for s in row.values()) + " |")
        md.append("")
    md.extend(["字母子空间投影约束的是原型与 A/B/C/D（或其它实际计分字母）输出权重差的直接内积；"
               "中间层后还有非线性变换及 BF16 转换。置换后保留的收益是抗顺序变化的证据，不能证明所有捷径已被排除。", ""])
    write(args.out / "README.md", "\n".join(md))
    write(args.out / "aggregate.json", json.dumps(output, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
