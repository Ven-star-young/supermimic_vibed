"""OpenDoor reference-tracking task assembly and checkpoint schema."""

import json
import re
from dataclasses import asdict, replace

import torch

from motion_data import load_motion
from ...assets.g1.g1_constants import G1_JOINT_NAMES
from ...assets.g1.kinematics import G1Kinematics
from ..base import TrackingTask
from ..g1_tracking.task import validate_env_cfg
from .dynamics import DoorDynamics
from .mdp import DoorMDP
from .models import Critic, Policy, WorldModel
from .motion import DoorMotionLib
from .geometry import DoorGeometry
from .assets import select_motion_files


class OpenDoorTask(TrackingTask):
    task_name = "g1_open_door"
    geometry_cls = DoorGeometry
    mdp_cls = DoorMDP

    @staticmethod
    def select_motion_files(command):
        files = select_motion_files(command)
        for path in files:
            region = load_motion(path).get("door_contact_region")
            # Legacy back references predate the explicit contact-region label.
            if region is not None and (region.shape != () or region.item() != "back"):
                raise ValueError(f"{path}: back-opening task cannot load a different door_contact_region")
        return files

    def make_policy(self, history_length, goal_frames, geometry_bank=None):
        return Policy(history_length=history_length, goal_frames=goal_frames,
                      use_tactile=self.mdp.tactile is not None, proprio_only=self.mdp.proprio_only)

    def make_world_model(self, geometry_bank=None, geometry_encoder=None):
        return WorldModel(dynamics=self.dynamics)

    def make_critic(self, goal_frames):
        return Critic(goal_frames, feature_dim=self.dimensions.critic_features)

    def make_teacher_policy(self, metadata, history_length, goal_frames):
        """Build the full-state teacher for a student with the same tactile mapping."""
        if self.name != "g1_open_door" or not self.mdp.proprio_only:
            raise ValueError("Teacher supervision requires a back-opening proprio student")
        expected = self.checkpoint_metadata()
        expected.pop("actor_observation_mode", None)
        expected["actor_observation"] = "robot93,door_hinge_relative3,door_normal3,sin_cos_theta,omega"
        expected["dimensions"]["observation"] += 9
        if self.mdp.tactile is not None:
            expected["actor_observation"] += ",tactile_counts112,tactile_valid112"
        if json.dumps(metadata, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError("Teacher full-state/task/tactile contract differs from the student task")
        return Policy(history_length, goal_frames, use_tactile=self.mdp.tactile is not None)

    def teacher_observation(self, state, context, student_frame):
        """Share the student's actual noisy sensors; insert only privileged door features."""
        if student_frame.shape[-1] != self.dimensions.observation or not self.mdp.proprio_only:
            raise ValueError("Expected a proprio student observation frame")
        return torch.cat((student_frame[..., :93], self.dynamics.door_features(state, context),
                          student_frame[..., 93:]), dim=-1)

    def checkpoint_metadata(self):
        command = self.env_cfg.commands["motion"]
        metadata = {
            "name": self.name, "schema_version": 2,
            "dynamics_schema": "open-door-g1-hinge-v1",
            "dimensions": asdict(self.dimensions),
            "state": "g1_p3_quat_wxyz4_v3_w3_q29_qd29,hinge_theta_omega",
            "context": "robot33,hinge_xyz3,door_dims3,door_physics7",
            "actor_observation": "robot93,door_hinge_relative3,door_normal3,sin_cos_theta,omega",
            "actor_goal": "robot73+door_theta+0.1*door_omega=75/frame",
            "geometry": None,
            "door_asset": {key: value.tolist() for key, value in self.motion.door_metadata.items()},
            "door_physics": {key: getattr(self.env_cfg.commands["motion"], key) for key in (
                "door_mass", "door_damping", "door_friction", "robot_door_friction",
                "door_stiffness", "door_spring_reference")},
            "door_randomization": asdict(self.env_cfg.commands["motion"].door_randomization_cfg),
            "model": {"actor_hidden": [2048, 1024, 512, 256], "goal_latent": 32,
                      "world_model_hidden": [2048, 2048, 2048], "critic_hidden": [256, 128]},
            "control_dt": self.mdp.control_dt,
            "door_reward": asdict(self.mdp.door_reward_cfg),
            "robot_reward": asdict(self.mdp.cfg),
            "observation": asdict(self.mdp.observation_cfg),
            "termination": asdict(self.mdp.termination_cfg),
        }
        if self.dynamics.near_closed:
            metadata.update(
                schema_version=3, dynamics_schema="open-door-g1-near-closed-v1",
                context=("robot33,hinge_xyz3,door_dims3,mass,opening_damping,hinge_friction,"
                         "ground_friction,robot_door_friction,peak_torque,hold_torque,"
                         "release_angle,closing_damping"),
                door_closer=asdict(command.closer_cfg),
                training_reset=dict(
                    reset_noise=command.reset_noise, reset_cfg=asdict(command.reset_cfg),
                    physical_cfg=asdict(command.physical_cfg),
                    reset_max_penetration=command.reset_max_penetration,
                    reset_attempts=command.reset_attempts),
            )
        if self.mdp.proprio_only:
            metadata["actor_observation_mode"] = "proprio"
            metadata["actor_observation"] = "robot93"
        if self.mdp.tactile is not None:
            metadata["tactile"] = self.mdp.tactile.metadata
            metadata["actor_observation"] += ",tactile_counts112,tactile_valid112"
            metadata["model"]["tactile_latent"] = 64
        # Schema 3 has additional nested parameter/reset tuples. Keep its saved
        # representation stable through both torch checkpoints and JSON reports.
        return json.loads(json.dumps(metadata)) if self.dynamics.near_closed else metadata

    def validate_checkpoint(self, checkpoint):
        from .events import DoorCloserCfg, DoorRandomizationCfg

        metadata = checkpoint.get("task")
        if metadata and "door_randomization" in metadata:
            # JSON stores tuples as lists; preserve strict value comparison while
            # accepting either representation of a validated sampling range.
            try:
                values = metadata["door_randomization"]
                if set(values) != set(asdict(self.env_cfg.commands["motion"].door_randomization_cfg)):
                    raise ValueError("Door randomization fields do not match the task schema")
                randomization = DoorRandomizationCfg(**values)
            except (TypeError, ValueError) as exc:
                raise ValueError("Invalid OpenDoor checkpoint door_randomization") from exc
            checkpoint = {**checkpoint, "task": {
                **metadata, "door_randomization": asdict(randomization),
            }}
        if metadata and metadata.get("schema_version") == 3:
            try:
                values = metadata["door_closer"]
                if set(values) != set(asdict(self.env_cfg.commands["motion"].closer_cfg)):
                    raise ValueError("Door closer fields do not match the task schema")
                closer = DoorCloserCfg(**values)
                if not closer.enabled:
                    raise ValueError("Schema 3 requires the near-closed door model")
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("Invalid near-closed door checkpoint") from exc
            checkpoint = {**checkpoint, "task": json.loads(json.dumps({
                **checkpoint["task"], "door_closer": asdict(closer)}))}
        super().validate_checkpoint(checkpoint)

    def validate_world_model_checkpoint(self, checkpoint):
        """Allow back/side transfer only when the learned physical mapping agrees."""
        metadata = checkpoint.get("task")
        if (not isinstance(metadata, dict)
                or metadata.get("name") not in ("g1_open_door", "g1_open_door_side")
                or metadata.get("schema_version") not in (2, 3)):
            raise ValueError("World-model initialization requires an OpenDoor schema-2/3 checkpoint")

        def contract(values):
            # Rewards, reference motions and Actor/Critic definitions do not enter
            # the WM. Physics values and DR ranges are inputs through context;
            # dynamics_schema identifies their semantics and normalization.
            result = {key: values[key] for key in (
                "dynamics_schema", "state", "context", "geometry", "door_asset", "control_dt")}
            result["dimensions"] = {key: values["dimensions"][key]
                                    for key in ("state", "action", "context")}
            result["world_model_hidden"] = values["model"]["world_model_hidden"]
            # Metadata may have passed through JSON, which changes tuples to lists.
            return json.loads(json.dumps(result, allow_nan=False))

        try:
            source, target = contract(metadata), contract(self.checkpoint_metadata())
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid OpenDoor world-model checkpoint metadata") from exc
        differences = [key for key in target if source[key] != target[key]]
        if differences:
            raise ValueError(f"OpenDoor world-model checkpoint mismatch: {', '.join(differences)}")

    def validate_student_initialization(self, student, teacher):
        """Reuse a DAgger actor and teacher dynamics/value under the same task."""
        if self.name != "g1_open_door" or not self.mdp.proprio_only:
            raise ValueError("Student MBRL initialization requires back-opening with actor_observation=proprio")
        if teacher.get("train_cfg", {}).get("no_critic", False):
            raise ValueError("Teacher checkpoint must contain a trained Critic")
        use_tactile = self.mdp.tactile is not None
        expected_kind = "open_door_tactile_student" if use_tactile else "open_door_proprio_student"
        expected_policy = {"history_length": 10, "goal_frames": 10, "proprio_dim": 93,
                           "tactile_channels": 112 if use_tactile else 0,
                           "tactile_latent_dim": 64 if use_tactile else 0, "action_dim": 29,
                           "history_order": "oldest_to_newest",
                           "tactile_units": "uint8_counts" if use_tactile else None}
        if (student.get("kind") != expected_kind or student.get("schema_version") != 1
                or student.get("policy_config") != expected_policy):
            raise ValueError("Student checkpoint input schema does not match the MBRL actor")
        current = self.checkpoint_metadata()
        canonical = lambda value: json.dumps(value, sort_keys=True, allow_nan=False)
        for label, source in (("student", student.get("expert_task")), ("teacher", teacher.get("task"))):
            self.validate_world_model_checkpoint({"task": source})
            fields = ("name", "door_physics", "door_randomization", "door_reward", "robot_reward",
                      "observation", "termination", "actor_goal")
            if self.dynamics.near_closed:
                fields += ("door_closer", "training_reset")
            if any(canonical(source.get(key)) != canonical(current[key]) for key in fields):
                raise ValueError(f"{label} checkpoint task, physics, reward or observation contract differs")
            if source["dimensions"].get("critic_features") != self.dimensions.critic_features:
                raise ValueError(f"{label} checkpoint Critic feature schema differs")
            if source["dimensions"].get("goal_per_frame") != self.dimensions.goal_per_frame:
                raise ValueError(f"{label} checkpoint goal feature schema differs")
        if use_tactile:
            source = student.get("tactile_metadata", {})
            target = self.mdp.tactile.metadata
            for key in ("layout", "geometry_sha256", "channel_abi_sha256", "target_geom"):
                if source.get(key) != target[key]:
                    raise ValueError(f"Student tactile input differs: {key}")
            response = source.get("counts_response", {})
            for key in ("contact_distance_m", "full_scale_depth_m", "exponent", "units"):
                if response.get(key) != target[key]:
                    raise ValueError(f"Student tactile mapping differs: {key}")


def build_task(motion_dir=None, *, device="cuda:0", play=False, motion=None, kin=None, cfg=None,
               task_cls=OpenDoorTask):
    if cfg is None:
        from .env_cfgs import make_env_cfg
        cfg = make_env_cfg(play)
    validate_env_cfg(cfg)
    command = cfg.commands["motion"]
    if command.actor_observation == "proprio" and task_cls.task_name != "g1_open_door":
        raise ValueError("Student MBRL currently supports back-opening only")
    kin = G1Kinematics(device) if kin is None else kin
    if motion is None:
        selected = replace(command, motion_dir=motion_dir) if motion_dir is not None else command
        files = task_cls.select_motion_files(selected)
        expected_dynamics = ("open-door-g1-near-closed-v1" if selected.closer_cfg.enabled
                             else "open-door-g1-hinge-v1")
        for path in files:
            marker = load_motion(path).get("door_dynamics_schema")
            if (selected.closer_cfg.enabled or marker is not None) and (
                    marker is None or marker.shape != () or marker.item() != expected_dynamics):
                raise ValueError(f"{path}: reference door_dynamics_schema must be {expected_dynamics}")
        motion = DoorMotionLib(files, kin, device)
    joints = cfg.scene.entities["robot"].init_state.joint_pos
    defaults = []
    for name in G1_JOINT_NAMES:
        value = 0.0
        for pattern, position in joints.items():
            if re.fullmatch(pattern, name):
                value = position
        defaults.append(value)
    metadata = motion.door_metadata
    dynamics = DoorDynamics(float(metadata["base_yaw"]), float(metadata["joint_axis"][2]),
                            near_closed=command.closer_cfg.enabled)
    geometry = task_cls.geometry_cls(kin, metadata, device)
    tactile = None
    if command.use_tactile:
        if task_cls.task_name != "g1_open_door":
            raise ValueError("The tactile expert experiment currently supports back-opening only")
        from ...tactile import G1TactileSensorCfg
        from .tactile import DoorTactile
        tactile = DoorTactile(geometry, G1TactileSensorCfg(
            name="tactile", target_entity="door", layout=command.tactile_layout,
            contact_distance_m=command.tactile_contact_distance_m,
            counts_full_scale_depth_m=command.tactile_counts_full_scale_depth_m,
            counts_exponent=command.tactile_counts_exponent))
    mdp = task_cls.mdp_cls(
        kin, motion, torch.tensor(defaults, device=device), cfg=command.reward_cfg,
        observation_cfg=command.observation_cfg, termination_cfg=command.termination_cfg,
        control_dt=cfg.sim.mujoco.timestep * cfg.decimation,
        door_reward_cfg=command.door_reward_cfg,
        dynamics=dynamics, geometry=geometry, tactile=tactile,
        proprio_only=command.actor_observation == "proprio",
    )
    return task_cls(task_cls.task_name, motion, mdp, dynamics, cfg,
                    modeled_entities=("robot", "door"))
