"""Load and verify the passive door paired with the converted motion files."""

from pathlib import Path

import mujoco
import numpy as np

from motion_data import load_motion
from motion_data.door import validate_door_asset
from ...assets import DATA_DIR


DEFAULT_MOTION_DIR = DATA_DIR / "motions" / "open_door_prepared"


def select_motion_files(cfg):
    path = Path(cfg.motion_dir)
    files = (list(map(Path, cfg.motion_files)) if cfg.motion_files else
             [path] if path.is_file() else sorted(path.glob("*.npz")))
    if not files:
        raise FileNotFoundError(f"No OpenDoor motions in {path}; run motion_data.converters.gmr first")
    return files


def door_xml_path(cfg):
    return Path(cfg.door_xml) if cfg.door_xml else select_motion_files(cfg)[0].with_suffix(".xml")


def make_door_spec(cfg):
    path = door_xml_path(cfg)
    for file in select_motion_files(cfg):
        clip = load_motion(file)
        marker = clip.get("door_dynamics_schema")
        if marker is not None:
            if np.asarray(marker).shape != ():
                raise ValueError(f"{file}: door_dynamics_schema must be a scalar string")
            marker = np.asarray(marker).item()
        expected = "open-door-g1-near-closed-v1" if cfg.closer_cfg.enabled else "open-door-g1-hinge-v1"
        if marker != expected and (marker is not None or cfg.closer_cfg.enabled):
            raise ValueError(f"{file}: door reference dynamics {marker!r} does not match {expected!r}")
        validate_door_asset(clip, path)
    spec = mujoco.MjSpec.from_file(str(path))
    hinge, panel = spec.joint("door_hinge"), spec.geom("door_panel")
    hinge.damping[0] = cfg.door_damping
    hinge.frictionloss = cfg.door_friction
    hinge.stiffness[0] = 0.0 if cfg.closer_cfg.enabled else cfg.door_stiffness
    hinge.springref = 0.0 if cfg.closer_cfg.enabled else cfg.door_spring_reference
    panel.mass = cfg.door_mass
    panel.priority = 1
    panel.friction = [cfg.robot_door_friction, .005, .0001]
    return spec


def door_context(metadata, cfg):
    """Raw context after robot33, with the selected model's physical parameters."""
    half = metadata["panel_half_size"]
    floor_friction = (cfg.physical_cfg.evaluation_friction if cfg.play
                      else cfg.physical_cfg.friction[0])
    context = [*metadata["hinge_pos"], 2 * half[1], 2 * half[2], 2 * half[0],
               cfg.door_mass, cfg.door_damping, cfg.door_friction, floor_friction,
               cfg.robot_door_friction]
    closer = cfg.closer_cfg
    if closer.enabled:
        peak = closer.hold_torque * closer.peak_ratio
        inertia = cfg.door_mass * ((2 * half[1])**2 / 3.0 + (2 * half[0])**2 / 12.0)
        eta = max(closer.damping_ratio, (inertia / (2.0 * closer.energy_limit))**0.5)
        context.extend((peak, closer.hold_torque, closer.release_angle, max(cfg.door_damping, eta * peak)))
    else:
        context.extend((cfg.door_stiffness, cfg.door_spring_reference))
    return np.asarray(context, dtype=np.float32)


def configure_scene(spec):
    for geom in spec.geoms:
        if geom.type == mujoco.mjtGeom.mjGEOM_PLANE:
            geom.contype, geom.conaffinity = 1, 0
    from mujoco_warp._src import collision_convex
    collision_convex.MJ_MAX_EPAHORIZON = max(collision_convex.MJ_MAX_EPAHORIZON, 64)
