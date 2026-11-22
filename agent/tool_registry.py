"""Typed, allow-listed tool registry used by the adaptation expert."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    handler: Callable[..., dict[str, Any]]
    required_args: tuple[str, ...] = ()
    optional_args: tuple[str, ...] = ()
    enabled_when: Callable[[Any], bool] = lambda _state: True

    def public_schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "required_arguments": list(self.required_args),
            "optional_arguments": list(self.optional_args),
        }


class ToolRegistry:
    """Registry that only executes explicitly registered Python callables."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"Tool already registered: {spec.name}")
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise ValueError(f"Unknown tool: {name}") from exc

    def available(self, state: Any) -> list[ToolSpec]:
        return [spec for spec in self._tools.values() if spec.enabled_when(state)]

    def call(self, name: str, arguments: dict[str, Any], state: Any) -> dict[str, Any]:
        spec = self.get(name)
        if not spec.enabled_when(state):
            raise PermissionError(f"Tool is not available in the current state: {name}")
        if not isinstance(arguments, dict):
            raise TypeError("Tool arguments must be a JSON object.")
        keys = set(arguments)
        allowed = set(spec.required_args) | set(spec.optional_args)
        missing = set(spec.required_args) - keys
        unknown = keys - allowed
        if missing:
            raise ValueError(f"Tool {name} is missing arguments: {sorted(missing)}")
        if unknown:
            raise ValueError(f"Tool {name} received unsupported arguments: {sorted(unknown)}")
        result = spec.handler(**arguments)
        if not isinstance(result, dict):
            raise TypeError(f"Tool {name} must return a dictionary observation.")
        return result

    def describe(self, state: Any) -> list[dict[str, Any]]:
        return [spec.public_schema() for spec in self.available(state)]
