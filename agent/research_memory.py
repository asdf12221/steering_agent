"""Durable experiment memory scoped to a single adaptation task and output directory.

The JSONL event log is authoritative; summaries are derived views. Trial
selection never uses final-validation metrics or information from other tasks.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


class ExperimentMemory:
    """Crash-recoverable ledger with idempotent trial IDs and unique signatures."""

    def __init__(self, directory: Path | str) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.events_path = self.directory / "experiment_events.jsonl"
        self.summary_path = self.directory / "memory_summary.json"
        self.events: list[dict[str, Any]] = []
        if self.events_path.exists():
            for line_number, line in enumerate(self.events_path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                    if not isinstance(event, dict) or "type" not in event:
                        raise ValueError("invalid event structure")
                    self.events.append(event)
                except (ValueError, json.JSONDecodeError) as exc:
                    raise RuntimeError(f"Corrupt experiment memory line {line_number}: {exc}") from exc

    def append(self, kind: str, **fields: Any) -> dict[str, Any]:
        event = {"type": kind, "time": now_utc(), **fields}
        encoded = json.dumps(event, ensure_ascii=False, sort_keys=True, allow_nan=False)
        with self.events_path.open("a", encoding="utf-8") as output:
            output.write(encoded + "\n")
            output.flush()
            os.fsync(output.fileno())
        self.events.append(event)
        self.save_summary()
        return event

    def trial_events(self) -> dict[str, dict[str, Any]]:
        trials: dict[str, dict[str, Any]] = {}
        for event in self.events:
            trial_id = event.get("trial_id")
            if not trial_id:
                continue
            if event["type"] == "trial_start":
                trials[trial_id] = {
                    "trial_id": trial_id,
                    "signature": event["signature"],
                    "proposal": event["proposal"],
                    "status": "running",
                    "started_at": event["time"],
                }
            elif event["type"] in {"trial_complete", "trial_failure"} and trial_id in trials:
                trial = trials[trial_id]
                trial["status"] = "completed" if event["type"] == "trial_complete" else "failed"
                trial["result"] = event.get("result", {})
                trial["finished_at"] = event["time"]
        return trials

    def used_signatures(self) -> set[str]:
        return {t["signature"] for t in self.trial_events().values()}

    def pending(self) -> dict[str, Any] | None:
        for trial in reversed(list(self.trial_events().values())):
            if trial["status"] == "running":
                return trial
        return None

    def start_trial(self, proposal: dict[str, Any]) -> dict[str, Any]:
        pending = self.pending()
        if pending is not None:
            if pending["signature"] == canonical_hash(proposal["config"]):
                return pending
            raise RuntimeError(
                f"Unfinished {pending['trial_id']} must be resumed before starting a new trial."
            )
        signature = canonical_hash(proposal["config"])
        if signature in self.used_signatures():
            raise ValueError("Repeated experiment configuration: adjust a factor or split rotation.")
        trial_id = f"trial-{len(self.trial_events()) + 1:04d}"
        self.append("trial_start", trial_id=trial_id, signature=signature, proposal=proposal)
        return self.trial_events()[trial_id]

    def finish_trial(self, trial_id: str, result: dict[str, Any]) -> None:
        trial = self.trial_events().get(trial_id)
        if not trial or trial["status"] != "running":
            raise ValueError(f"Trial {trial_id} is not pending.")
        self.append("trial_complete", trial_id=trial_id, result=result)

    def fail_trial(self, trial_id: str, error: str, category: str = "execution_failure") -> None:
        trial = self.trial_events().get(trial_id)
        if not trial or trial["status"] != "running":
            raise ValueError(f"Trial {trial_id} is not pending.")
        self.append("trial_failure", trial_id=trial_id, result={
            "error": str(error)[:2000], "category": category,
        })

    def summary(self) -> dict[str, Any]:
        trials = list(self.trial_events().values())
        completed = [t for t in trials if t["status"] == "completed"]
        failures = [t for t in trials if t["status"] == "failed"]
        valid = [
            t for t in completed
            if t.get("result", {}).get("selection_mean_delta_mra") is not None
        ]
        best = max(valid, key=lambda t: t["result"]["selection_mean_delta_mra"]) if valid else None
        methods: dict[str, int] = {}
        negatives: dict[str, int] = {}
        poolings: dict[str, int] = {}
        for trial in trials:
            config = trial["proposal"]["config"]
            for method in config.get("vector_methods", []):
                methods[method] = methods.get(method, 0) + 1
            negative = config.get("negative_strategy", "")
            negatives[negative] = negatives.get(negative, 0) + 1
            pooling = config.get("activation_pooling", "")
            poolings[pooling] = poolings.get(pooling, 0) + 1

        method_evidence: dict[str, dict[str, Any]] = {}

        def add_method_evidence(
            method: str, delta: float, fold_count: int,
            positive_folds: int, no_eligible_folds: int = 0,
        ) -> None:
            record = method_evidence.setdefault(method, {
                "development_trials": 0, "total_delta_mra": 0.0,
                "positive_trials": 0, "replicated_positive_trials": 0,
                "no_eligible_folds": 0,
            })
            record["development_trials"] += 1
            record["total_delta_mra"] += delta
            record["positive_trials"] += int(delta > 0)
            record["replicated_positive_trials"] += int(
                fold_count >= 2 and positive_folds == fold_count
            )
            record["no_eligible_folds"] += no_eligible_folds

        for trial in completed:
            result = trial.get("result", {})
            candidate_results = result.get("multi_round_validation", {}).get("candidates", [])
            if candidate_results:
                # Batch scans must attribute evidence to each actual candidate,
                # never copy the campaign winner's score onto every method.
                for candidate in candidate_results:
                    delta = candidate.get("mean_delta_mra")
                    if delta is None:
                        continue
                    add_method_evidence(
                        str(candidate["method"]), float(delta),
                        int(candidate.get("fold_count", 0)),
                        int(candidate.get("positive_folds", 0)),
                    )
                continue
            delta = result.get("selection_mean_delta_mra")
            methods_in_trial = trial["proposal"]["config"].get("vector_methods", [])
            # Legacy/single-method trials can be attributed to that method.
            # A multi-method result without candidate-level metrics is ambiguous.
            if delta is None or len(methods_in_trial) != 1:
                continue
            fold_results = result.get("fold_results", [])
            add_method_evidence(
                str(methods_in_trial[0]), float(delta), len(fold_results),
                sum(float(item.get("delta_mra", 0.0)) > 0 for item in fold_results),
                sum(item.get("status") == "no_eligible_vectors" for item in fold_results),
            )
        for record in method_evidence.values():
            count = record["development_trials"]
            record["mean_selection_delta_mra"] = record.pop("total_delta_mra") / count
        failure_causes: dict[str, int] = {}
        for trial in failures:
            category = trial.get("result", {}).get("category", "unknown")
            failure_causes[category] = failure_causes.get(category, 0) + 1
        no_gain_streak = 0
        for trial in reversed([t for t in trials if t["status"] != "running"]):
            if trial["status"] == "completed" and (
                trial.get("result", {}).get("selection_mean_delta_mra") or 0.0
            ) > 0:
                break
            no_gain_streak += 1
        return {
            "schema_version": 1,
            "total_attempts": len(trials),
            "completed": len(completed),
            "failed": len(failures),
            "running": len([t for t in trials if t["status"] == "running"]),
            "positive_selection_trials": sum(
                (t.get("result", {}).get("selection_mean_delta_mra") or 0.0) > 0
                for t in completed
            ),
            "negative_or_tied_selection_trials": sum(
                (t.get("result", {}).get("selection_mean_delta_mra") or 0.0) <= 0
                for t in completed
            ),
            "best_selection_trial": {
                "trial_id": best["trial_id"],
                "config": best["proposal"]["config"],
                "selection_mean_delta_mra": best["result"]["selection_mean_delta_mra"],
                "fold_results": best["result"].get("fold_results", []),
            } if best else None,
            "coverage": {
                "methods": methods,
                "negative_strategies": negatives,
                "activation_pooling": poolings,
            },
            "method_development_evidence": method_evidence,
            "failure_causes": failure_causes,
            "no_improvement_streak": no_gain_streak,
            "research_inference": (
                "Use only this task's Fit-only vector diagnostics and this task's "
                "50-question Selection results (plus complementary-fold replication "
                "when enabled) to prioritize experiments. Never interpret a single "
                "small gain as convergence or read another task's experiment memory."
            ),
            "recent_trials": [
                {
                    "trial_id": t["trial_id"], "status": t["status"],
                    "hypothesis": t["proposal"].get("hypothesis"),
                    "config": t["proposal"]["config"],
                    "result": t.get("result"),
                }
                for t in trials[-8:]
            ],
            "stopping_rule": (
                "A small improvement or a streak of zero improvements never stops the search. "
                "Only the explicit trial budget, an infrastructure blocker, or user cancellation does."
            ),
            "final_validation_used_for_search": False,
        }

    def save_summary(self) -> None:
        payload = json.dumps(self.summary(), ensure_ascii=False, indent=2, allow_nan=False)
        temp = self.summary_path.with_suffix(".json.tmp")
        temp.write_text(payload + "\n", encoding="utf-8")
        temp.replace(self.summary_path)
