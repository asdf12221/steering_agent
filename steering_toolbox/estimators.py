"""Steering artifact estimators."""
from __future__ import annotations
from dataclasses import dataclass
import torch

def _as_tensor(value) -> torch.Tensor:
    return torch.as_tensor(value, dtype=torch.float32)

def _pool(states: torch.Tensor, pooling: str) -> torch.Tensor:
    if states.ndim == 2:
        return states
    if states.ndim != 3:
        raise ValueError("Activations must have shape [examples, hidden] or [examples, sequence, hidden].")
    if pooling == "last":
        return states[:, -1, :]
    if pooling == "mean":
        return states.mean(dim=1)
    if pooling == "none":
        raise ValueError("'none' pooling preserves sequence positions and is only valid for ActAdd.")
    raise ValueError("pooling must be 'last', 'mean', or 'none'.")

@dataclass
class CAAEstimator:
    """Contrastive Activation Addition: mean positive-minus-negative activation."""
    pooling: str = "last"

    def fit(self, positive, negative) -> torch.Tensor:
        pos, neg = _as_tensor(positive), _as_tensor(negative)
        if pos.shape != neg.shape:
            raise ValueError("Positive and negative activation tensors must have identical shapes.")
        if pos.ndim == 1:
            return pos - neg
        if pos.ndim == 2:
            return (pos - neg).mean(dim=0)
        if pos.ndim != 3:
            raise ValueError("Expected [examples, hidden] or [examples, sequence, hidden] activations.")
        if self.pooling == "none":
            return (pos - neg).mean(dim=0)
        return (_pool(pos, self.pooling) - _pool(neg, self.pooling)).mean(dim=0)

@dataclass
class ActAddEstimator:
    """Single-pair, position-aware activation difference (prompt-position vector)."""
    def fit(self, positive, negative) -> torch.Tensor:
        pos, neg = _as_tensor(positive), _as_tensor(negative)
        if pos.shape != neg.shape:
            raise ValueError("Positive and negative activation tensors must have identical shapes.")
        if pos.ndim not in (1, 2):
            raise ValueError("ActAdd expects one activation [hidden] or [sequence, hidden] per prompt.")
        return pos - neg

@dataclass
class RidgeDirectionEstimator:
    """Dual-ridge discriminative direction; labels 1 should indicate the target state."""
    ridge: float = 1.0
    normalize: bool = True

    def fit(self, states, labels) -> torch.Tensor:
        x = _as_tensor(states)
        y = _as_tensor(labels).reshape(-1)
        if x.ndim != 2 or x.shape[0] != y.numel():
            raise ValueError("states must be [n, hidden] and align with labels.")
        if x.shape[0] < 3:
            raise ValueError("At least three examples are required.")
        if self.ridge <= 0:
            raise ValueError("ridge must be positive.")
        center = x.mean(dim=0)
        centered = x - center
        target = y - y.mean()
        gram = centered @ centered.T
        dual = torch.linalg.solve(
            gram + self.ridge * torch.eye(gram.shape[0], dtype=gram.dtype),
            target,
        )
        direction = centered.T @ dual
        norm = torch.linalg.vector_norm(direction)
        if not torch.isfinite(norm) or float(norm) < 1e-8:
            raise ValueError("The fitted ridge direction is degenerate.")
        return direction / norm if self.normalize else direction


def _binary_auc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    scores = scores.detach().float().reshape(-1)
    labels = labels.detach().reshape(-1).to(dtype=torch.bool)
    positive, negative = scores[labels], scores[~labels]
    if positive.numel() == 0 or negative.numel() == 0:
        raise ValueError("AUC requires both positive and negative labels.")
    comparisons = positive[:, None] - negative[None, :]
    return float(((comparisons > 0).float() + 0.5 * (comparisons == 0).float()).mean())


@dataclass
class LinearProbeArtifact:
    """A fitted binary linear probe, including its calibrated decision threshold."""
    weight: torch.Tensor
    bias: torch.Tensor
    threshold: float
    validation_auc: float | None = None

    def score(self, states) -> torch.Tensor:
        x = _as_tensor(states).to(self.weight.device)
        return x @ self.weight + self.bias


@dataclass
class RidgeProbeEstimator:
    """Fit a ridge-regression binary probe without requiring scikit-learn."""
    ridge: float = 1.0

    def fit(self, states, labels, *, validation_states=None, validation_labels=None) -> LinearProbeArtifact:
        x = _as_tensor(states)
        y = _as_tensor(labels).reshape(-1)
        if x.ndim != 2 or x.shape[0] != y.numel():
            raise ValueError("states must be [n, hidden] and align with labels.")
        if self.ridge <= 0 or torch.unique(y).numel() != 2:
            raise ValueError("ridge must be positive and labels must contain two classes.")
        if not torch.all((y == 0) | (y == 1)):
            raise ValueError("RidgeProbeEstimator expects binary labels encoded as 0 and 1.")
        center = x.mean(dim=0)
        centered = x - center
        target = y - y.mean()
        gram = centered @ centered.T
        dual = torch.linalg.solve(
            gram + self.ridge * torch.eye(gram.shape[0], dtype=gram.dtype),
            target,
        )
        weight = centered.T @ dual
        norm = torch.linalg.vector_norm(weight)
        if not torch.isfinite(norm) or float(norm) < 1e-8:
            raise ValueError("The fitted probe is degenerate.")
        bias = y.mean() - center @ weight
        train_scores = x @ weight + bias
        positive_mean = train_scores[y == 1].mean()
        negative_mean = train_scores[y == 0].mean()
        threshold = float((positive_mean + negative_mean) / 2)
        validation_auc = None
        if validation_states is not None or validation_labels is not None:
            if validation_states is None or validation_labels is None:
                raise ValueError("Provide both validation_states and validation_labels.")
            vx = _as_tensor(validation_states)
            vy = _as_tensor(validation_labels).reshape(-1)
            if vx.ndim != 2 or vx.shape[1] != x.shape[1] or vx.shape[0] != vy.numel():
                raise ValueError("Validation states and labels have incompatible shapes.")
            if torch.unique(vy).numel() != 2 or not torch.all((vy == 0) | (vy == 1)):
                raise ValueError("Validation labels must contain both binary classes.")
            validation_scores = vx @ weight + bias
            validation_auc = _binary_auc(validation_scores, vy)
            # Calibrate the operating threshold on validation data by balanced accuracy.
            unique = torch.unique(validation_scores).sort().values
            candidates = torch.cat([
                unique[:1] - 1e-6,
                (unique[:-1] + unique[1:]) / 2,
                unique[-1:] + 1e-6,
            ])
            best = (-1.0, threshold)
            for candidate in candidates:
                predicted = validation_scores >= candidate
                tpr = predicted[vy == 1].float().mean()
                tnr = (~predicted[vy == 0]).float().mean()
                balanced = float((tpr + tnr) / 2)
                if balanced > best[0]:
                    best = (balanced, float(candidate))
            threshold = best[1]
        return LinearProbeArtifact(
            weight=weight.detach(), bias=bias.detach(),
            threshold=threshold, validation_auc=validation_auc,
        )


@dataclass
class CASTArtifact:
    """Condition detector plus a separate contrastive behavior direction."""
    behavior_direction: torch.Tensor
    condition_probe: LinearProbeArtifact

    def to_rule(self, *, name: str, target: str, strength: float = 1.0,
                positions: str = "last", gate_scope: str = "request"):
        from .gates import LinearProbeGate
        from .pipeline import SteeringRule
        return SteeringRule(
            name=name, target=target, vector=self.behavior_direction,
            strength=strength,
            gate=LinearProbeGate(
                weight=self.condition_probe.weight,
                bias=self.condition_probe.bias,
                threshold=self.condition_probe.threshold,
            ),
            positions=positions, gate_scope=gate_scope,
            metadata={"method": "CAST-style", "condition_probe_auc": self.condition_probe.validation_auc},
        )


@dataclass
class CASTEstimator:
    """Fit a CAST-style condition probe and an independent CAA behavior direction.

    Condition activations/labels train the trigger. Positive/negative behavior
    activations train what to add. Keeping these datasets separate avoids
    conflating detection with intervention efficacy.
    """
    ridge: float = 1.0
    pooling: str = "last"

    def fit(self, condition_states, condition_labels, behavior_positive,
            behavior_negative, *, validation_states=None, validation_labels=None) -> CASTArtifact:
        probe = RidgeProbeEstimator(ridge=self.ridge).fit(
            condition_states, condition_labels,
            validation_states=validation_states, validation_labels=validation_labels,
        )
        direction = CAAEstimator(pooling=self.pooling).fit(
            behavior_positive, behavior_negative
        )
        return CASTArtifact(behavior_direction=direction, condition_probe=probe)


@dataclass
class ITIHeadArtifact:
    """Per-head probe directions ranked on a disjoint validation split."""
    directions: torch.Tensor
    selected_heads: tuple[int, ...]
    validation_auc: torch.Tensor
    thresholds: torch.Tensor

    def to_rule(self, *, name: str, target: str, strength: float = 1.0,
                positions: str = "all", gate_scope: str = "token",
                hook_type: str = "input"):
        from .pipeline import SteeringRule
        from .transforms import HeadwiseAdditiveTransform
        transform = HeadwiseAdditiveTransform(
            num_heads=int(self.directions.shape[0]),
            selected_heads=self.selected_heads,
        )
        return SteeringRule(
            name=name, target=target, vector=self.directions,
            strength=strength, transform=transform, positions=positions,
            gate_scope=gate_scope, hook_type=hook_type,
            metadata={"method": "ITI-style", "selected_heads": list(self.selected_heads),
                      "validation_auc": self.validation_auc.tolist()},
        )


@dataclass
class ITIHeadEstimator:
    """Fit a binary probe per attention head and select heads by validation AUC.

    Inputs must be pre-output-projection head activations shaped
    [examples, heads, head_dim]. A separate validation set is mandatory.
    """
    ridge: float = 1.0

    def fit(self, train_activations, train_labels, validation_activations,
            validation_labels, *, top_k: int = 5) -> ITIHeadArtifact:
        train = _as_tensor(train_activations)
        valid = _as_tensor(validation_activations)
        y = _as_tensor(train_labels).reshape(-1)
        vy = _as_tensor(validation_labels).reshape(-1)
        if train.ndim != 3 or valid.ndim != 3 or train.shape[1:] != valid.shape[1:]:
            raise ValueError("Head activations must align as [examples, heads, head_dim].")
        if train.shape[0] != y.numel() or valid.shape[0] != vy.numel():
            raise ValueError("Activation rows must align with their labels.")
        if top_k < 1 or top_k > train.shape[1]:
            raise ValueError("top_k must be between 1 and the number of heads.")
        directions, aucs, thresholds = [], [], []
        for head in range(train.shape[1]):
            probe = RidgeProbeEstimator(ridge=self.ridge).fit(
                train[:, head, :], y,
                validation_states=valid[:, head, :], validation_labels=vy,
            )
            directions.append(probe.weight / torch.linalg.vector_norm(probe.weight).clamp_min(1e-8))
            aucs.append(probe.validation_auc)
            thresholds.append(probe.threshold)
        auc_tensor = torch.tensor(aucs, dtype=torch.float32)
        selected = tuple(torch.argsort(auc_tensor, descending=True)[:top_k].tolist())
        return ITIHeadArtifact(
            directions=torch.stack(directions),
            selected_heads=selected,
            validation_auc=auc_tensor,
            thresholds=torch.tensor(thresholds, dtype=torch.float32),
        )


@dataclass
class PairedStateMapEstimator:
    """Fit a low-rank residual map from paired source/target representations.

    This is a reusable ReFT-style building block, not a reproduction of the
    canonical LoReFT training objective.
    """
    ridge: float = 1.0

    def fit(self, source_states, target_states, *, rank: int = 4):
        from .transforms import LowRankInterventionTransform
        source, target = _as_tensor(source_states), _as_tensor(target_states)
        if source.ndim != 2 or target.shape != source.shape:
            raise ValueError("Paired states must have identical [examples, hidden] shapes.")
        if source.shape[0] < 3 or self.ridge <= 0:
            raise ValueError("At least three pairs and a positive ridge are required.")
        if rank < 1 or rank > source.shape[1]:
            raise ValueError("rank must be between 1 and hidden_size.")
        center = source.mean(dim=0)
        delta = target - source
        offset = delta.mean(dim=0)
        centered = source - center
        centered_delta = delta - offset
        gram = centered.T @ centered
        mapping = torch.linalg.solve(
            gram + self.ridge * torch.eye(gram.shape[0], dtype=gram.dtype),
            centered.T @ centered_delta,
        )
        u, singular, vh = torch.linalg.svd(mapping, full_matrices=False)
        actual_rank = min(rank, int((singular > 1e-8).sum()))
        if actual_rank < 1:
            raise ValueError("Paired-state map is degenerate.")
        root = singular[:actual_rank].clamp_min(0).sqrt()
        left = u[:, :actual_rank] * root.unsqueeze(0)
        right = root.unsqueeze(1) * vh[:actual_rank, :]
        energy = singular[:actual_rank].square().sum() / singular.square().sum().clamp_min(1e-8)
        return LowRankInterventionTransform(
            left_factor=left, right_factor=right, center=center,
            offset=offset, explained_energy=float(energy),
        )
