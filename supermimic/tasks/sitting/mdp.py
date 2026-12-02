"""Tracking heads plus one object pose reward and privileged object features."""

from dataclasses import dataclass

import torch

from ...mdp import MDP
from ...rotations import mat_to_6d, so3_log, yaw_mat
from .dynamics import SittingDynamics


@dataclass(frozen=True)
class ObjectRewardCfg:
    weight: float = 1.0
    position_std: float = 0.1
    orientation_std: float = 0.4

    def __post_init__(self):
        if self.weight < 0 or self.position_std <= 0 or self.orientation_std <= 0:
            raise ValueError("Object reward requires a nonnegative weight and positive error scales")


class SittingMDP(MDP):
    def __init__(self, *args, object_reward_cfg=None, contact_cfg=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.object_reward_cfg = ObjectRewardCfg() if object_reward_cfg is None else object_reward_cfg
        self.contact_cfg = contact_cfg
        self.contact_enabled = contact_cfg is not None and contact_cfg.enabled
        self.contact_geometry = None
        extra = 24 if self.contact_enabled else 9
        self.obs_noise = torch.cat((self.obs_noise, self.obs_noise.new_zeros(extra)))
        self.obs_scale = torch.cat((self.obs_scale, self.obs_scale.new_ones(extra)))

    @property
    def observation_dim(self):
        return super().observation_dim + 9 + (15 if self.contact_enabled else 0)

    @property
    def critic_feature_dim(self):
        return super().critic_feature_dim + 15 + 6 + 12 + 64 + (15 if self.contact_enabled else 0)

    @property
    def max_step_reward(self):
        maximum = super().max_step_reward + self.object_reward_cfg.weight * self.control_dt
        if self.contact_enabled:
            maximum += (self.contact_cfg.match_weight + self.contact_cfg.distance_weight) * self.control_dt
        return maximum

    def obs(self, S, a_prev, xi, f):
        robot = super().obs(S[:6], a_prev, xi[..., :33], f)
        Ht = yaw_mat(S[1]).transpose(-1, -2)
        position = (Ht @ (S[6] - S[0]).unsqueeze(-1)).squeeze(-1)
        orientation = mat_to_6d(Ht @ S[7])
        return torch.cat((robot, position, orientation, *S[10:]), -1)

    def reward(self, S, f, a, a_prev, terms=False, context=None):
        robot = super().reward(S[:6], f, a, a_prev, terms=terms)
        cfg, motion = self.object_reward_cfg, self.motion
        e_position = (S[6] - motion.object_p[f]).square().sum(-1)
        e_orientation = so3_log(motion.object_R[f].transpose(-1, -2) @ S[7]).square().sum(-1)
        value = cfg.weight * self.control_dt * torch.exp(
            -e_position / cfg.position_std**2 - e_orientation / cfg.orientation_std**2
        )
        object_value = value
        contact_diagnostics = {}
        if self.contact_enabled:
            if context is None or self.contact_geometry is None:
                raise ValueError("Contact rewards require episode context and chair geometry")
            contact_cfg = self.contact_cfg
            target = self.motion.contact_labels[f] * context[..., 46:61]
            actual = S[-1]
            positive, negative = target.sum(-1), (1 - target).sum(-1)
            sensitivity = torch.where(positive > 0, (target * actual).sum(-1) / positive.clamp_min(1), 1.)
            specificity = torch.where(negative > 0, ((1 - target) * (1 - actual)).sum(-1)
                                      / negative.clamp_min(1), 1.)
            match = (sensitivity + specificity) * .5
            distance = self.contact_geometry.distances(S, context[..., 45].long())
            on = torch.exp(-distance.square() / contact_cfg.distance_std**2)
            off = ((contact_cfg.clearance - distance) / contact_cfg.clearance).clamp(0, 1)
            shaping = (target * on - (1 - target) * off).mean(-1)
            match_reward = self.control_dt * contact_cfg.match_weight * match
            distance_reward = self.control_dt * contact_cfg.distance_weight * shaping
            value = value + match_reward + distance_reward
            contact_diagnostics = {"contact_match": match_reward, "contact_distance": distance_reward,
                                   "contact_balanced_accuracy": match}
        if terms:
            reward, diagnostics = robot
            return reward + value, {
                **diagnostics, "object_pose": object_value,
                "e_object_pos": e_position, "e_object_ori": e_orientation,
                **contact_diagnostics,
            }
        return robot + value

    def termination(self, S, f):
        return super().termination(S[:6], f)

    def soft_termination(self, S, f, tz=None, tt=None):
        return super().soft_termination(S[:6], f, tz, tt)

    def critic_features(self, S, f, xi, geometry=None):
        robot = super().critic_features(S[:6], f, xi[..., :33])
        Ht = yaw_mat(S[1]).transpose(-1, -2)
        e_position = (Ht @ (self.motion.object_p[f] - S[6]).unsqueeze(-1)).squeeze(-1)
        e_orientation = so3_log(S[7].transpose(-1, -2) @ self.motion.object_R[f])
        # The runner supplies the world model's current encoder output. None is
        # useful for tensor-only inspection; never create an unrelated encoder.
        geometry = xi.new_zeros((*xi.shape[:-1], 64)) if geometry is None else geometry.detach()
        if geometry.shape != (*xi.shape[:-1], 64):
            raise ValueError("Critic geometry must have shape (..., 64)")
        objects = torch.cat((SittingDynamics.object_features(S), e_position, e_orientation,
                             xi[..., 33:45], geometry), -1)
        return torch.cat((robot, objects, *S[10:]), -1)
