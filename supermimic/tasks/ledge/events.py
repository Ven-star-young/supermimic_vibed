"""Deterministic outward loading over the narrow ledge, without extra observations."""

from dataclasses import dataclass
import math
from numbers import Real

import torch
from mjlab.managers.manager_base import ManagerTermBase

from .assets import selected_asset


@dataclass(kw_only=True)
class LedgeForceCfg:
    magnitude_n: float = 0.0
    ramp_width_m: float = .10
    application_point: tuple[float, float, float] = (-.066643, 0., .212466)

    def __post_init__(self):
        for name in ("magnitude_n", "ramp_width_m"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"Ledge force {name} must be a finite number")
        if self.magnitude_n < 0 or self.ramp_width_m <= 0:
            raise ValueError("Ledge force magnitude must be nonnegative and ramp width positive")
        point = self.application_point
        if (not isinstance(point, (tuple, list)) or len(point) != 3
                or any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) for v in point)):
            raise ValueError("Ledge force application_point must contain three finite coordinates")
        x, y, z = point
        # The same torso-local rear patch used by the ledge contact geometry.
        if not (x < -.025 and abs(y) < .13 and .05 < z < .38):
            raise ValueError("Ledge force application_point must lie in the legal torso rear patch")
        self.application_point = tuple(point)


class LedgeOutwardForce(ManagerTermBase):
    """Prepare a world +Y wrench for the next control step, including after RSI.

    The ramp depends only on current root X in scene coordinates. The force and
    point-equivalent torque are sampled once per control step and held through
    its physics substeps; this is not a substep follower-force controller.
    Play always clears the wrench while retaining the training force config.
    """

    def __init__(self, cfg, env):
        super().__init__(env)
        self.robot = env.scene["robot"]
        self.body_id = self.robot.body_names.index("torso_link")
        self.global_body_id = int(self.robot.indexing.body_ids[self.body_id])
        command_cfg = env.cfg.commands["motion"]
        self.cfg = command_cfg.outward_force_cfg
        _, scene = selected_asset(command_cfg)
        center, half_size = scene["platform_center"][1], scene["platform_half_size"][1]
        self.low, self.high = float(center[0] - half_size[0]), float(center[0] + half_size[0])
        if 2 * self.cfg.ramp_width_m > self.high - self.low:
            raise ValueError("Ledge force ramps must fit within the narrow ledge")
        self.point = torch.tensor(self.cfg.application_point, device=env.device, dtype=torch.float32)
        self.force = torch.zeros(env.num_envs, 1, 3, device=env.device)
        self.torque = torch.zeros_like(self.force)

    def _write(self, env_ids):
        ids = slice(None) if env_ids is None else env_ids
        self.robot.write_external_wrench_to_sim(
            self.force[ids], self.torque[ids], body_ids=[self.body_id], env_ids=env_ids)

    @torch.no_grad()
    def reset(self, env_ids=None):
        # Class-event reset runs after the command writes the RSI pose. Clear
        # any previous wrench before refreshing that newly written pose.
        ids = slice(None) if env_ids is None else env_ids
        self.force[ids] = 0.
        self.torque[ids] = 0.
        self._write(env_ids)
        self(self._env, env_ids)

    @torch.no_grad()
    def __call__(self, env, env_ids=None):
        command = env.command_manager.get_term("motion")
        ids = slice(None) if env_ids is None else env_ids
        self.force[ids] = 0.
        self.torque[ids] = 0.
        if not command.cfg.play and self.cfg.magnitude_n > 0:
            # state() refreshes kinematics once per control tick and removes
            # each environment's origin from root position.
            x = command.state()[0][ids, 0]
            data, body = env.sim.data, self.global_body_id
            rotation = data.xmat[ids, body].reshape(-1, 3, 3)
            point_world = data.xpos[ids, body] + rotation @ self.point
            lever = point_world - data.xipos[ids, body]
            finite = torch.isfinite(x) & torch.isfinite(lever).all(-1)
            entry = ((x - self.low) / self.cfg.ramp_width_m).clamp(0., 1.)
            exit = ((self.high - x) / self.cfg.ramp_width_m).clamp(0., 1.)
            smooth = lambda u: u ** 3 * (10 + u * (-15 + 6 * u))
            magnitude = self.cfg.magnitude_n * smooth(entry) * smooth(exit)
            self.force[ids, 0, 1] = torch.where(finite, magnitude, 0.)
            # xipos includes the per-environment torso COM randomization.
            # Invalid terminal worlds are reset by Replay after env.step;
            # avoid writing NaN wrenches during that intervening event pass.
            lever = torch.where(finite[:, None], lever, 0.)
            self.torque[ids, 0] = torch.cross(lever, self.force[ids, 0], dim=-1)
        self._write(env_ids)
        # This metric describes the commanded wrench for the next control step.
        if "outward_force_n" not in command.metrics:
            command.metrics["outward_force_n"] = torch.zeros(env.num_envs, device=env.device)
        command.metrics["outward_force_n"].copy_(self.force[:, 0, 1])
