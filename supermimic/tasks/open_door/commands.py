"""Synchronized G1/hinge reference resets using the existing motion command."""

from dataclasses import dataclass, field
import math
from typing import Literal

import torch

from ...mdp.commands import MotionCommand, MotionCommandCfg
from ...mdp.events import ReferenceResetCfg, reset_robot_to_reference
from .assets import door_context
from .mdp import DoorRewardCfg
from .events import DoorCloserCfg, DoorRandomizationCfg


@dataclass(kw_only=True)
class DoorCommandCfg(MotionCommandCfg):
    motion_files: tuple[str, ...] = ()
    door_xml: str | None = None
    actor_observation: Literal["state", "proprio"] = "state"
    use_tactile: bool = False
    tactile_layout: str = "original_outer"
    tactile_contact_distance_m: float = 0.004
    tactile_counts_full_scale_depth_m: float = 0.010
    tactile_counts_exponent: float = 1.0
    door_mass: float = 8.0
    door_damping: float = 5.0
    door_friction: float = 0.5
    robot_door_friction: float = 0.7
    door_stiffness: float = 20.0
    door_spring_reference: float = -0.1
    door_reward_cfg: DoorRewardCfg = field(default_factory=DoorRewardCfg)
    door_randomization_cfg: DoorRandomizationCfg = field(default_factory=DoorRandomizationCfg)
    closer_cfg: DoorCloserCfg = field(default_factory=DoorCloserCfg)
    reset_max_penetration: float = 0.01
    reset_attempts: int = 8

    def __post_init__(self):
        if self.actor_observation not in ("state", "proprio"):
            raise ValueError("actor_observation must be state or proprio")
        if not isinstance(self.use_tactile, bool):
            raise ValueError("use_tactile must be boolean")
        if self.use_tactile and self.history_length != 10:
            raise ValueError("Tactile experts require history_length=10")
        values = (self.door_mass, self.door_damping, self.door_friction,
                  self.robot_door_friction, self.door_stiffness)
        if any(not math.isfinite(v) or v < 0 for v in values) or self.door_mass == 0:
            raise ValueError("Door physical parameters must be finite/nonnegative, with positive mass")
        if not math.isfinite(self.door_spring_reference):
            raise ValueError("Door spring reference must be finite")
        if (not math.isfinite(self.reset_max_penetration) or self.reset_max_penetration < 0
                or type(self.reset_attempts) is not int or self.reset_attempts < 1):
            raise ValueError("Reset penetration must be nonnegative and reset_attempts a positive integer")
        if self.closer_cfg.enabled:
            if self.closer_cfg.hold_torque <= self.door_friction:
                raise ValueError("Closer holding torque must exceed nominal hinge friction")
            if (self.door_randomization_cfg.enabled
                    and self.closer_cfg.hold_torque_range[0] <= self.door_randomization_cfg.hinge_friction[1]):
                raise ValueError("Minimum closer holding torque must exceed maximum randomized hinge friction")

    def build(self, env):
        return DoorCommand(self, env)


class DoorCommand(MotionCommand):
    def build_task(self):
        from .task import build_task
        return build_task(device=self.device, play=self.cfg.play, cfg=self._env.cfg)

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.door = self.scene["door"]
        if tuple(self.door.joint_names) != ("door_hinge",) or self.door.is_actuated or not self.door.is_fixed_base:
            raise ValueError("OpenDoor requires exactly one passive fixed-base hinge")
        self.xi[:, 33:] = torch.as_tensor(door_context(self.motion.door_metadata, cfg), device=self.device)
        if cfg.closer_cfg.enabled:
            self._reset_robot_geom = torch.zeros(env.sim.mj_model.ngeom, dtype=torch.bool, device=self.device)
            self._reset_robot_geom[self.robot.indexing.geom_ids] = True
            for name in ("reset_resample_count", "reset_clean_fallback", "reset_penetration_m"):
                self.metrics[name] = torch.zeros(self.num_envs, device=self.device)

    def reset_reference(self, env_ids):
        if not (self.cfg.closer_cfg.enabled and self.cfg.reset_noise and not self.cfg.play):
            super().reset_reference(env_ids)
            theta, omega = self.motion.door_ref_state(self.time_steps[env_ids])
            self.door.write_joint_state_to_sim(theta[:, None], omega[:, None], env_ids=env_ids)
            return
        # Install the matching hinge pose before screening randomized robot states.
        theta, omega = self.motion.door_ref_state(self.time_steps[env_ids])
        self.door.write_joint_state_to_sim(theta[:, None], omega[:, None], env_ids=env_ids)
        self.metrics["reset_resample_count"][env_ids] = 0
        self.metrics["reset_clean_fallback"][env_ids] = 0
        pending = env_ids
        for attempt in range(self.cfg.reset_attempts):
            reset_robot_to_reference(self._env, pending, self.cfg.reset_cfg, command=self)
            depth = self._reset_penetration(pending)
            self.metrics["reset_resample_count"][pending] = attempt
            self.metrics["reset_penetration_m"][pending] = depth
            pending = pending[depth > self.cfg.reset_max_penetration]
            if not len(pending):
                return
        # Preserve a physically admissible reference instead of accepting a deeply
        # intersecting sample after bounded retries. Record this changed sampling.
        clean = ReferenceResetCfg(position=(0., 0., 0.), rotation=(0., 0., 0.),
            linear_velocity=(0., 0., 0.), angular_velocity=(0., 0., 0.), joint_position=0.)
        reset_robot_to_reference(self._env, pending, clean, command=self)
        depth = self._reset_penetration(pending)
        self.metrics["reset_clean_fallback"][pending] = 1
        self.metrics["reset_penetration_m"][pending] = depth
        if bool((depth > self.cfg.reset_max_penetration).any()):
            raise ValueError("Unperturbed door reference exceeds reset_max_penetration")

    def _reset_penetration(self, env_ids):
        self._env.sim.forward()
        data = self._env.sim.data
        if bool(data.overflow.any()):
            raise RuntimeError("Physics overflow while validating randomized door resets")
        count = int(data.nacon.item())
        pair = data.contact.geom[:count].long()
        robot = self._reset_robot_geom[pair.clamp_min(0)]
        valid = (pair >= 0).all(-1) & (robot[:, 0] ^ robot[:, 1])
        distance = data.contact.dist[:count][valid]
        if not bool(torch.isfinite(distance).all()):
            raise FloatingPointError("Nonfinite contact distance during door reset")
        minimum = torch.full((self.num_envs,), torch.inf, device=self.device)
        minimum.scatter_reduce_(0, data.contact.worldid[:count][valid].long(), distance, reduce="amin")
        return (-minimum[env_ids]).clamp_min(0.)
