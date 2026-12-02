"""Synchronized G1/chair references and scene geometry metadata."""
from dataclasses import dataclass, field

import torch

from motion_data.collision import DEFAULT_CACHE_DIR
from ...mdp.commands import MotionCommand, MotionCommandCfg
from ...rotations import mat_to_quat
from ...rl.geometry import GeometryBank
from .assets import selected_asset
from .events import ObjectPhysicsCfg
from .mdp import ObjectRewardCfg
from .contacts import ContactConfig, body_group_index


def geometry_id(env, command_name="motion"):
    """Lookup metadata, deliberately separate from numerical actor observations."""
    return env.command_manager.get_term(command_name).xi[:, 45:46]


@dataclass(kw_only=True)
class SittingCommandCfg(MotionCommandCfg):
    object_entity_name: str = "chair"
    motion_files: tuple[str, ...] = ()
    object_motion_file: str | None = None
    collision_cache_dir: str = str(DEFAULT_CACHE_DIR)
    collision_profile: str = "default"
    object_physical_cfg: ObjectPhysicsCfg = field(default_factory=ObjectPhysicsCfg)
    object_reward_cfg: ObjectRewardCfg = field(default_factory=ObjectRewardCfg)
    contact_cfg: ContactConfig = field(default_factory=ContactConfig)

    def build(self, env):
        return SittingCommand(self, env)


class SittingCommand(MotionCommand):
    asset_loader = staticmethod(selected_asset)

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.geometry_bank = GeometryBank()
        asset = self.asset_loader(cfg)
        self.xi[:, 45] = self.geometry_bank.add(asset.key, asset.points, asset.extent)
        self.task.geometry_keys = tuple(self.geometry_bank.keys)
        self.task.bind_contact_geometry(self.geometry_bank.keys)
        self._initialize_contacts()

    def _initialize_contacts(self):
        if not self.task.contact_cfg.enabled:
            return
        sensor = self.scene["chair_contact"]
        self._contact_group_ids = torch.tensor([body_group_index(name) for name in sensor.primary_names],
                                                device=self.device, dtype=torch.long)
        self.xi[:, 46:61] = 1.

    def actual_contacts(self):
        # force_history is copied after real physics substeps. A later
        # command.state()/sim.forward() only refreshes live sensordata.
        forces = self.scene["chair_contact"].data.force_history[:, :, 0]
        contact = (forces.norm(dim=-1) > self.cfg.contact_cfg.force_threshold).to(self.xi.dtype)
        groups = self._contact_group_ids.expand(self.num_envs, -1)
        return contact.new_zeros((self.num_envs, 15)).scatter_reduce_(1, groups, contact, reduce="amax")

    def _reset_contact_command(self, env_ids):
        if not self.task.contact_cfg.enabled or len(env_ids) == 0:
            return
        probabilities = self.xi.new_tensor(self.cfg.contact_cfg.mode_probabilities)
        modes = torch.multinomial(probabilities, len(env_ids), replacement=True)
        active = self.motion.contact_active_groups[self.motion.clip_id[self.time_steps[env_ids]]]
        # Single-off samples only groups that occur somewhere in this clip.
        # Empty clips retain the original command instead of sampling a phantom group.
        candidate = torch.rand(active.shape, device=self.device).masked_fill(~active, -1).argmax(-1)
        mask = self.xi.new_ones((len(env_ids), 15))
        single = (modes == 1) & active.any(-1)
        rows = single.nonzero().flatten()
        mask[rows, candidate[rows]] = 0.
        mask[modes == 2] = 0.
        self.xi[env_ids, 46:61] = mask
        self.scene["chair_contact"].reset(env_ids)

    def build_task(self):
        from .task import build_task
        return build_task(self.cfg.motion_dir, device=self.device, play=self.cfg.play, cfg=self._env.cfg)

    def reset_reference(self, env_ids):
        super().reset_reference(env_ids)
        self._reset_contact_command(env_ids)
        position, rotation, velocity, angular_velocity = self.motion.object_ref_state(self.time_steps[env_ids])
        chair = self.scene[self.cfg.object_entity_name]
        pose = torch.cat((position + self.scene.env_origins[env_ids], mat_to_quat(rotation)), -1)
        chair.write_root_link_pose_to_sim(pose, env_ids=env_ids)
        chair.write_root_link_velocity_to_sim(torch.cat((velocity, angular_velocity), -1), env_ids=env_ids)
