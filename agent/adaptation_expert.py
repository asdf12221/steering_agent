"""ReAct adaptation expert: plan, validate, call tools, and record observations."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from agent.plan_validator import PlanValidator
from agent.tool_registry import ToolRegistry


@dataclass
class ExpertState:
    task_profile: dict[str, Any] | None = None
    task_feature_observation: dict[str, Any] | None = None
    model_profile: dict[str, Any] | None = None
    search_space_observation: dict[str, Any] | None = None
    baseline_observation: dict[str, Any] | None = None
    activation_observation: dict[str, Any] | None = None
    feature_activation_observation: dict[str, Any] | None = None
    vector_observation: dict[str, Any] | None = None
    vector_analysis: dict[str, Any] | None = None
    composition_observation: dict[str, Any] | None = None
    injection_validation_observation: dict[str, Any] | None = None
    selection_observation: dict[str, Any] | None = None
    policy_frozen: bool = False
    validation_observation: dict[str, Any] | None = None
    export_observation: dict[str, Any] | None = None
    completed_actions: list[str] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)
    step: int = 0
    finished: bool = False

    def observe(self, action: str, result: dict[str, Any]) -> None:
        slots = {
            "inspect_model": "model_profile",
            "analyze_task": "task_profile",
            "propose_task_features": "task_feature_observation",
            "configure_search_space": "search_space_observation",
            "run_fit_baseline": "baseline_observation",
            "collect_activations": "activation_observation",
            "collect_feature_activations": "feature_activation_observation",
            "build_steering_vectors": "vector_observation",
            "construct_vectors": "vector_observation",
            "analyze_vectors": "vector_analysis",
            "compose_vectors": "composition_observation",
            "validate_injection": "injection_validation_observation",
            "select_parameters": "selection_observation",
            "final_validation": "validation_observation",
            "export_adapter": "export_observation",
        }
        slot = slots.get(action)
        if slot:
            setattr(self, slot, result)
        if action == "freeze_policy":
            self.policy_frozen = True
        if action == "export_adapter":
            self.finished = True
        self.completed_actions.append(action)


class Planner(Protocol):
    name: str

    def plan(
        self, observation: dict[str, Any], available_tools: list[dict[str, Any]]
    ) -> dict[str, Any]: ...


class AdaptationExpert:
    def __init__(
        self,
        registry: ToolRegistry,
        planner: Planner,
        out_dir: Path,
        max_steps: int = 16,
        validator: PlanValidator | None = None,
        stop_after: str = "export_adapter",
    ) -> None:
        self.registry = registry
        self.planner = planner
        self.out_dir = out_dir
        self.max_steps = max_steps
        self.validator = validator or PlanValidator()
        self.stop_after = stop_after
        if stop_after not in {"freeze_policy", "export_adapter"}:
            raise ValueError("stop_after must be freeze_policy or export_adapter.")
        self.state = ExpertState()
        self.trajectory_path = out_dir / "react_trajectory.jsonl"

    def _observation(self) -> dict[str, Any]:
        return {
            "task_profile": self.state.task_profile,
            "task_feature_observation": self.state.task_feature_observation,
            "model_profile": self.state.model_profile,
            "search_space_observation": self.state.search_space_observation,
            "baseline_observation": self.state.baseline_observation,
            "activation_observation": self.state.activation_observation,
            "feature_activation_observation": self.state.feature_activation_observation,
            "vector_observation": self.state.vector_observation,
            "vector_analysis": self.state.vector_analysis,
            "composition_observation": self.state.composition_observation,
            "injection_validation_observation": self.state.injection_validation_observation,
            "selection_observation": self.state.selection_observation,
            "policy_frozen": self.state.policy_frozen,
            "validation_observation": self.state.validation_observation,
            "completed_actions": list(self.state.completed_actions),
            "recent_history": self.state.history[-4:],
            "data_protocol": {"fit": 50, "selection": 50, "final_validation": 100},
            "constraints": [
                "Task feature hypotheses must be grounded only in the fit-only task profile.",
                "Feature-positive/control activations and all candidate vectors may use fit rows only.",
                "Only selection rows may validate injection or compare and choose strategies.",
                "Run validate_injection before select_parameters; only passing candidates may be searched.",
                "Final validation is read-only and may not change the policy.",
                "Use only registered tools; never generate or execute Python code.",
            ],
        }

    def _append_event(self, event: dict[str, Any]) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        with self.trajectory_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    def run(self) -> ExpertState:
        while not self.state.finished and self.state.step < self.max_steps:
            available = self.registry.describe(self.state)
            if not available:
                raise RuntimeError("Adaptation expert has no available tools before completion.")
            observation = self._observation()
            raw_plan = self.planner.plan(observation, available)
            plan = self.validator.validate(raw_plan, self.state, available)
            result = self.registry.call(plan["action"], plan["arguments"], self.state)
            self.state.observe(plan["action"], result)
            if plan["action"] == self.stop_after:
                self.state.finished = True
            event = {
                "step": self.state.step + 1,
                "planner": self.planner.name,
                "thought": plan["reason"],
                "action": plan["action"],
                "arguments": plan["arguments"],
                "observation": result,
            }
            self.state.history.append(event)
            self._append_event(event)
            self.state.step += 1
        if not self.state.finished:
            raise RuntimeError(
                f"Adaptation expert reached max_steps={self.max_steps} before {self.stop_after}."
            )
        return self.state
