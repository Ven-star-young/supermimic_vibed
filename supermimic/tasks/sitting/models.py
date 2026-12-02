"""Sitting-specific Actor, differentiable dynamics and privileged Critic."""

import torch
from torch import nn
from torch.nn import functional as F

from ...rl.geometry import GeometryEncoder, encode_geometry
from ...rl.models import RunningNorm, mlp, run_mlp
from .dynamics import SittingDynamics


class SittingPolicy(nn.Module):
    """Dynamic history, future-goal latent, optional current contacts and geometry."""

    def __init__(self, geometry_bank, *, geometry_encoder=None, history_length=10, goal_frames=10,
                 hidden=(2048, 1024, 512, 256), contact_enabled=False):
        super().__init__()
        self.hist = history_length
        self.contact_enabled = contact_enabled
        self.goal_frames = goal_frames
        self.future_goal_dim = (88 if contact_enabled else 73) * goal_frames
        self.geometry_bank = geometry_bank
        self.geometry_encoder = geometry_encoder if geometry_encoder is not None else GeometryEncoder()
        self.enc = mlp(self.future_goal_dim, list(hidden), 32)
        self.dec = mlp((117 if contact_enabled else 102) * history_length + 32 + 64
                       + (15 if contact_enabled else 0), list(hidden), 29)
        with torch.no_grad():
            self.dec[-1].weight.mul_(0.01)
            self.dec[-1].bias.zero_()
        self.obs_norm = RunningNorm(102)
        self.goal_norm = RunningNorm(73 * goal_frames)

    def normalized_goal(self, goal):
        if not self.contact_enabled:
            return self.goal_norm(goal)
        frames = goal[..., :self.future_goal_dim].reshape(*goal.shape[:-1], self.goal_frames, 88)
        physical = self.goal_norm(frames[..., :73].flatten(-2)).reshape(*goal.shape[:-1], self.goal_frames, 73)
        return torch.cat((physical, frames[..., 73:]), -1).flatten(-2)

    def forward(self, history, goal, geometry_ids=None):
        if geometry_ids is None:
            if len(self.geometry_bank.keys) != 1:
                raise ValueError("Sitting policy requires geometry IDs when the bank has multiple chairs")
            geometry_ids = torch.zeros(history.shape[:-2], dtype=torch.long, device=history.device)
        if geometry_ids.shape != history.shape[:-2]:
            raise ValueError("Geometry IDs must match the policy batch dimensions")
        with torch.no_grad():
            geometry = encode_geometry(self.geometry_bank, self.geometry_encoder, geometry_ids)
        z = torch.tanh(run_mlp(self.enc, self.normalized_goal(goal)))
        observations = self.obs_norm(history[..., :102])
        if self.contact_enabled:
            observations = torch.cat((observations, history[..., 102:117]), -1)
            return run_mlp(self.dec, torch.cat((observations.flatten(-2), z,
                                               goal[..., self.future_goal_dim:], geometry), -1))
        return run_mlp(self.dec, torch.cat((observations.flatten(-2), z, geometry), -1))

    @torch.no_grad()
    def update_normalizers(self, history, goal):
        self.obs_norm.update(history[..., -1, :102])
        future = goal[..., :self.future_goal_dim]
        if self.contact_enabled:
            future = future.reshape(*goal.shape[:-1], self.goal_frames, 88)[..., :73].flatten(-2)
        self.goal_norm.update(future)


class SittingWorldModel(nn.Module):
    """Physical increments plus optional absolute contact logits, conditioned on geometry."""

    def __init__(self, geometry_bank, *, geometry_encoder=None, hidden=(2048, 2048, 2048),
                 contact_cfg=None):
        super().__init__()
        self.contact_enabled = contact_cfg is not None and contact_cfg.enabled
        self.contact_weight = contact_cfg.wm_contact_weight if self.contact_enabled else 0.
        self.dynamics = SittingDynamics(self.contact_enabled)
        self.geometry_bank = geometry_bank
        self.geometry_encoder = geometry_encoder if geometry_encoder is not None else GeometryEncoder()
        self.in_dim = self.dynamics.input_dim
        self.net = mlp(self.in_dim, list(hidden), self.dynamics.output_dim, act=nn.SiLU, layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.in_norm = RunningNorm(160)
        self.out_norm = RunningNorm(82, eps=1e-4)

    def encode_geometry(self, context):
        return encode_geometry(self.geometry_bank, self.geometry_encoder, context[..., 45].long())

    def numeric_inputs(self, S, action, normalized_context):
        return torch.cat((self.dynamics.features(S[:10]), action, normalized_context[..., :45]), -1)

    def inputs(self, S, action, normalized_context):
        return torch.cat((self.numeric_inputs(S, action, normalized_context),
                          self.encode_geometry(normalized_context), *S[10:]), -1)

    def forward(self, S, action, normalized_context):
        numeric = self.in_norm(self.numeric_inputs(S, action, normalized_context))
        return run_mlp(self.net, torch.cat((numeric, self.encode_geometry(normalized_context), *S[10:]), -1))

    def step(self, S, action, normalized_context):
        output = self(S, action, normalized_context)
        delta = output[..., :82] * self.out_norm.std() + self.out_norm.mean
        if self.contact_enabled:
            delta = torch.cat((delta, output[..., 82:].sigmoid()), -1)
        return self.dynamics.integrate(S, delta)

    def targets(self, S, S1):
        return self.dynamics.targets(S[:10], S1[:10])

    def state_error(self, predicted, actual):
        return self.dynamics.state_error(predicted, actual)

    def prediction_loss(self, predicted, actual, scale):
        physical = (self.state_error(predicted, actual) / scale).square().mean(-1)
        if not self.contact_enabled:
            return physical
        contact = F.binary_cross_entropy(predicted[-1].clamp(1e-6, 1 - 1e-6), actual[-1],
                                         reduction="none").mean(-1)
        return physical + self.contact_weight * contact

    @torch.no_grad()
    def contact_diagnostics(self, predicted, actual_state, mask):
        if not self.contact_enabled:
            return {}
        probabilities, targets = predicted[-1], actual_state[-1]
        valid = mask.unsqueeze(-1).expand_as(targets).to(targets.dtype)
        total = valid.sum().clamp_min(1)
        positive, truth = probabilities >= .5, targets >= .5
        tp = (positive & truth).to(targets.dtype) * valid
        fp = (positive & ~truth).to(targets.dtype) * valid
        positives = (truth.to(targets.dtype) * valid).sum()
        predictions = (positive.to(targets.dtype) * valid).sum()
        bce = F.binary_cross_entropy(probabilities.clamp(1e-6, 1 - 1e-6), targets, reduction="none")
        return {
            "wm_contact_bce": (bce * valid).sum() / total,
            "wm_contact_brier": ((probabilities - targets).square() * valid).sum() / total,
            "wm_contact_positive_rate": predictions / total,
            "wm_contact_target_positive_rate": positives / total,
            "wm_contact_precision": tp.sum() / predictions.clamp_min(1),
            "wm_contact_recall": tp.sum() / positives.clamp_min(1),
            "wm_contact_false_positive_rate": fp.sum() / (total - positives).clamp_min(1),
        }

    @torch.no_grad()
    def update_normalizers(self, S, action, raw_context, S1):
        context = self.dynamics.normalize_context(raw_context)
        self.in_norm.update(self.numeric_inputs(S, action, context))
        self.out_norm.update(self.targets(S, S1))


class SittingCritic(nn.Module):
    """Current privileged state and future references; geometry bypasses running statistics."""

    geometry_start = 217
    geometry_end = 281

    def __init__(self, goal_frames=10, contact_enabled=False):
        super().__init__()
        self.contact_enabled = contact_enabled
        self.in_dim = 281 + (73 + 9) * goal_frames
        if contact_enabled:
            self.in_dim += 15 * (goal_frames + 2)
            # Keep actual contacts, reference contacts and geometry in their
            # original units, even when positive labels are exceptionally rare.
            indices = list(range(self.geometry_start))
            for frame in range(goal_frames):
                indices.extend(range(296 + frame * 88, 296 + frame * 88 + 73))
            indices.extend(range(296 + 88 * goal_frames + 15, self.in_dim))
            self.register_buffer("numeric_indices", torch.tensor(indices), persistent=False)
        self.net = mlp(self.in_dim, [256, 128], 1)
        self.norm = RunningNorm(len(indices) if contact_enabled else self.in_dim - 64)

    def numeric_inputs(self, features):
        if self.contact_enabled:
            return features[..., self.numeric_indices]
        return torch.cat((features[..., :self.geometry_start], features[..., self.geometry_end:]), -1)

    def forward(self, features):
        numeric = self.norm(self.numeric_inputs(features))
        if self.contact_enabled:
            inputs = features.clone()
            inputs[..., self.numeric_indices] = numeric
            return run_mlp(self.net, inputs).squeeze(-1)
        inputs = torch.cat((numeric[..., :self.geometry_start],
                            features[..., self.geometry_start:self.geometry_end],
                            numeric[..., self.geometry_start:]), -1)
        return run_mlp(self.net, inputs).squeeze(-1)

    @torch.no_grad()
    def update_normalizers(self, features):
        self.norm.update(self.numeric_inputs(features))
