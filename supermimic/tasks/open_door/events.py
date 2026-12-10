"""Per-episode door physics, shared by the simulator and Replay context."""

from dataclasses import dataclass
import math

import torch
import warp as wp
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields

from ...mdp.events import default_model_value


@dataclass(kw_only=True)
class DoorCloserCfg:
    """Near-closed torque peak and coupled, episode-constant randomization."""

    enabled: bool = False
    hold_torque: float = 12.0
    peak_ratio: float = 1.5
    release_angle: float = math.radians(10.0)
    damping_ratio: float = 20.0 / 18.0
    hold_torque_range: tuple[float, float] = (6.0, 14.0)
    peak_ratio_range: tuple[float, float] = (1.3, 2.0)
    release_angle_range: tuple[float, float] = (math.radians(5.0), math.radians(15.0))
    damping_ratio_range: tuple[float, float] = (0.9, 1.6)
    energy_limit: float = 1.0

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise ValueError("Door closer enabled must be boolean")
        for name in ("hold_torque", "peak_ratio", "release_angle", "damping_ratio", "energy_limit"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Door closer {name} must be finite and positive")
        for name in ("hold_torque_range", "peak_ratio_range", "release_angle_range", "damping_ratio_range"):
            bounds = tuple(getattr(self, name))
            if (len(bounds) != 2 or any(isinstance(v, bool) or not math.isfinite(v) for v in bounds)
                    or not 0 < bounds[0] <= bounds[1]):
                raise ValueError(f"Door closer {name} needs finite ordered positive bounds")
            setattr(self, name, bounds)
        if self.peak_ratio < 1 or self.peak_ratio_range[0] < 1:
            raise ValueError("Door closer peak torque must not be below holding torque")


@wp.kernel
def _door_closer_passive(
    context: wp.array2d(dtype=float),
    qpos: wp.array2d(dtype=float),
    qvel: wp.array2d(dtype=float),
    damping: wp.array2d(dtype=float),
    spring_force: wp.array2d(dtype=float),
    damper_force: wp.array2d(dtype=float),
    passive_force: wp.array2d(dtype=float),
    qadr: int,
    dof: int,
):
    world = wp.tid()
    theta = wp.max(qpos[world, qadr], 0.0)
    omega = qvel[world, dof]
    peak, hold = context[world, 44], context[world, 45]
    angle = context[world, 46]
    torque = hold + (peak - hold) * wp.exp(-2.302585092994046 * wp.pow(theta / angle, 2.0))
    target_damping = context[world, 40]
    if omega < 0.0:
        target_damping = context[world, 47]
    # Native passive forces were formed with the previous direction's damping.
    # Correct that RHS and update the coefficient read by implicitfast's Jacobian.
    correction = -(target_damping - damping[world, dof]) * omega
    damping[world, dof] = target_damping
    spring_force[world, dof] -= torque
    damper_force[world, dof] += correction
    passive_force[world, dof] += correction - torque


def install_door_closer(env, env_ids=None, command_name="motion"):
    """Capture the custom passive force in both native step and forward graphs."""
    del env_ids
    command = env.command_manager.get_term(command_name)
    if not command.cfg.closer_cfg.enabled or hasattr(command, "_closer_passive"):
        return
    sim = env.sim
    if command.xi.shape[-1] != 48 or sim.wp_model.dof_damping.shape[0] != env.num_envs:
        raise ValueError("Near-closed door requires context48 and per-world damping")
    joint = int(env.scene["door"].indexing.joint_ids[0])
    qadr, dof = int(sim.mj_model.jnt_qposadr[joint]), int(sim.mj_model.jnt_dofadr[joint])
    context = wp.from_torch(command.xi)
    previous = sim.wp_model.callback.passive

    def passive(model, data):
        if previous is not None:
            previous(model, data)
        wp.launch(_door_closer_passive, dim=data.nworld,
                  inputs=[context, data.qpos, data.qvel, model.dof_damping,
                          data.qfrc_spring, data.qfrc_damper, data.qfrc_passive, qadr, dof],
                  device=context.device)

    command._closer_passive = passive
    sim.wp_model.callback.passive = passive
    # The context view is stable; later resets update its values in place.
    if sim.wp_device.is_cuda:
        wp.get_stream(sim.wp_device).wait_stream(wp.stream_from_torch(torch.cuda.current_stream(env.device)))
    sim.create_graph()


@dataclass(kw_only=True)
class DoorRandomizationCfg:
    enabled: bool = True
    mass: tuple[float, float] = (5.0, 15.0)
    damping: tuple[float, float] = (2.5, 7.5)
    hinge_friction: tuple[float, float] = (0.25, 0.75)
    stiffness: tuple[float, float] = (10.0, 30.0)
    robot_friction: tuple[float, float] = (0.3, 1.2)

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise ValueError("Door randomization enabled must be boolean")
        for name in ("mass", "damping", "hinge_friction", "stiffness", "robot_friction"):
            bounds = tuple(getattr(self, name))
            if (len(bounds) != 2 or any(not math.isfinite(v) for v in bounds)
                    or not 0 <= bounds[0] <= bounds[1] or (name == "mass" and bounds[0] == 0)):
                raise ValueError(f"Door {name} needs finite ordered nonnegative bounds (mass must be positive)")
            setattr(self, name, bounds)


@requires_model_fields("body_mass", "body_inertia", "dof_damping", "dof_frictionloss",
                       "jnt_stiffness", "geom_friction", recompute=RecomputeLevel.set_const)
def randomize_door_physics(env, env_ids=None, command_name="motion", physics=None):
    cmd = env.command_manager.get_term(command_name)
    cfg, sim = cmd.cfg, env.sim
    randomization = cfg.door_randomization_cfg
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    door = env.scene["door"]
    joint = int(door.indexing.joint_ids[0])
    # A fixed-base entity has a mocap parent; the hinged child owns the mass.
    body = int(sim.mj_model.jnt_bodyid[joint])
    dof = int(sim.mj_model.jnt_dofadr[joint])
    panel = int(sim.mj_model.geom("door/door_panel").id)

    def sample(name, nominal, bounds=None):
        # Evaluation supplies the same explicit table for every checkpoint.
        # Keep play=True so robot/reset/sensor noise remain disabled.
        if physics is not None and name in physics:
            return torch.as_tensor(physics[name], dtype=torch.float32, device=env.device)[ids]
        if physics is not None and bounds is None:
            raise ValueError(f"Explicit door physics is missing {name}")
        values = torch.empty(len(ids), device=env.device)
        if physics is not None or cfg.play or not randomization.enabled:
            return values.fill_(nominal)
        return values.uniform_(*(getattr(randomization, name) if bounds is None else bounds))

    mass = sample("mass", cfg.door_mass)
    damping = sample("damping", cfg.door_damping)
    friction = sample("hinge_friction", cfg.door_friction)
    closer = cfg.closer_cfg
    stiffness = torch.zeros_like(mass) if closer.enabled else sample("stiffness", cfg.door_stiffness)
    contact_friction = sample("robot_friction", cfg.robot_door_friction)
    # Scale from immutable asset defaults, so repeated resets cannot compound
    # inertia changes. Shape and COM stay fixed: mass determines the inertia.
    ratio = mass / default_model_value(sim, "body_mass", ids, body)
    inertia = default_model_value(sim, "body_inertia", ids, body) * ratio[:, None]
    cmd.xi[ids, 39] = mass
    cmd.xi[ids, 40] = damping
    cmd.xi[ids, 41] = friction
    cmd.xi[ids, 43] = contact_friction
    if closer.enabled:
        hold = sample("hold_torque", closer.hold_torque, closer.hold_torque_range)
        peak = hold * sample("peak_ratio", closer.peak_ratio, closer.peak_ratio_range)
        angle = sample("release_angle", closer.release_angle, closer.release_angle_range)
        eta = sample("damping_ratio", closer.damping_ratio, closer.damping_ratio_range)
        values = torch.stack((mass, damping, friction, contact_friction, hold, peak, angle, eta), -1)
        valid = ((mass > 0) & (damping >= 0) & (friction >= 0) & (contact_friction >= 0)
                 & (hold > friction) & (peak >= hold) & (angle > 0) & (eta > 0))
        if not bool(torch.isfinite(values).all() & valid.all()):
            raise ValueError("Invalid closer physics: require positive mass/angle/eta and peak >= hold > hinge friction")
        # The validated geometry is a uniform box with a vertical edge hinge.
        width, thickness = cmd.xi[ids, 36], cmd.xi[ids, 38]
        hinge_inertia = mass * (width.square() / 3.0 + thickness.square() / 12.0)
        eta = torch.maximum(eta, (hinge_inertia / (2.0 * closer.energy_limit)).sqrt())
        cmd.xi[ids, 42] = cmd.xi[ids, 0]  # Effective foot-ground friction.
        cmd.xi[ids, 44] = peak
        cmd.xi[ids, 45] = hold
        cmd.xi[ids, 46] = angle
        cmd.xi[ids, 47] = torch.maximum(damping, eta * peak)
    else:
        # Ground friction (42), spring reference (45) and geometry stay intact.
        cmd.xi[ids, 44] = stiffness
    if sim.wp_device.is_cuda:
        wp.get_stream(sim.wp_device).wait_stream(wp.stream_from_torch(torch.cuda.current_stream(env.device)))
    sim.model.body_mass[ids, body] = mass
    sim.model.body_inertia[ids, body] = inertia
    sim.model.dof_damping[ids, dof] = damping
    sim.model.dof_frictionloss[ids, dof] = friction
    sim.model.jnt_stiffness[ids, joint] = stiffness
    sim.model.geom_friction[ids, panel, 0] = contact_friction
