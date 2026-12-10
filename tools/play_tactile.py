"""Deploy a Sitting/OpenDoor policy with live G1 points and 112 tactile channels.

Run from the project root:
  .venv/bin/python tools/play_tactile.py --task sitting
  .venv/bin/python tools/play_tactile.py --task open_door
  .venv/bin/python tools/play_tactile.py --task open_door_side
  .venv/bin/python tools/play_tactile.py --task open_door --checkpoint path/to/model_10.pt
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import html
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import viser
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.viewer import ViserPlayViewer

from motion_data.chair_split import load_split
from supermimic.distillation.open_door.models import (
    OpenDoorStudentPolicy, TactileHistory, split_open_door_history, load_open_door_student,
)
from supermimic.camera import configure_depth_camera, depth_observation
from supermimic.rl.runner import SuperMimicRunner
from supermimic.scripts import play_policy
from supermimic.scripts.evaluate import _policy_config, _restore_open_door_config, _sha256
from supermimic.tactile import G1TactileSensorCfg


ROOT = Path(__file__).resolve().parents[1]
PRESETS = {
    "sitting": ("logs/cuhk_sitting_deployment/model_10000.pt", None, None),
    "open_door": ("logs/wm_transfer/back_model_10000.pt",
        "Mjlab-SuperMimic-OpenDoor-Unitree-G1",
        "data/motions/open_door_prepared/video1_g1_door_video45_centered_asset.npz"),
    "open_door_side": ("logs/side_policy_playback/2026-11-01_01-14-42_fresh_ac_model10000/model_10000_actor.pt",
        "Mjlab-SuperMimic-OpenDoorSide-Unitree-G1",
        "data/motions/open_door_prepared/video6_g1_door_video45_right_side_asset.npz"),
}
ZONE_LABELS = {"chest": "Chest", "back": "Back", "left_arm": "Left arm",
               "right_arm": "Right arm", "left_shoulder": "Left shoulder", "right_shoulder": "Right shoulder"}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=tuple(PRESETS), default="sitting")
    parser.add_argument("--checkpoint", type=Path, help="Teacher policy or OpenDoor student checkpoint")
    parser.add_argument("--reference", type=Path, help="One task-compatible motion NPZ")
    parser.add_argument("--split", type=Path, help="Sitting training split; defaults to the checkpoint's sibling")
    parser.add_argument("--data-root", type=Path, help="Relocated Sitting motion data")
    parser.add_argument("--partition", choices=("train", "test", "all"), default="all")
    parser.add_argument("--index", type=int, default=0, help="Sitting reference index within the sorted partition")
    parser.add_argument("--layout", choices=("original_outer", "inner_arms_v1"),
                        help="Defaults to the student's saved layout, or original_outer for teachers")
    parser.add_argument("--counts-full-scale-mm", type=float,
                        help="Effective depth giving 255 counts; defaults to the student setting or 10 mm")
    parser.add_argument("--counts-exponent", type=float,
                        help="Positive count exponent; defaults to the student setting or 1")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--port", type=int, default=8089)
    parser.add_argument("--paused", action="store_true", help="Open at the initial state; press Play to start")
    parser.add_argument("--camera-view", action="store_true",
                        help="Register the shared HDMI camera and show its live RGB/depth feeds")
    parser.add_argument("--door-protocol", type=Path, help="Saved initialization protocol.json to replay")
    parser.add_argument("--door-scenario", help="Exact initialization scenario name from that protocol")
    parser.add_argument("--door-policy", choices=("D", "DT", "teacher"), default="D",
                        help="Frozen policy to replay with --door-protocol (default: D)")
    parser.add_argument("--door-physics-scale", type=float,
                        help="Scale door (mass, stiffness, damping, hinge friction) by lambda*(8,20,5,.5)")
    return parser


def scaled_door_physics(scale, robot_friction, num_envs=1):
    """Explicit evaluation physics; keep the checkpoint's task contract intact."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Door physics scale must be finite and positive")
    return {"mass": [8. * scale] * num_envs, "stiffness": [20. * scale] * num_envs,
            "damping": [5. * scale] * num_envs, "hinge_friction": [.5 * scale] * num_envs,
            "robot_friction": [robot_friction] * num_envs}


def door_playback_case(args):
    """Resolve a saved scene and selected policy without regenerating its samples."""
    if args.door_protocol is None:
        if args.door_scenario is not None:
            raise ValueError("--door-scenario requires --door-protocol")
        return None
    if getattr(args, "door_physics_scale", None) is not None:
        raise ValueError("--door-physics-scale cannot override saved --door-protocol physics")
    if not args.door_scenario:
        raise ValueError("--door-protocol requires an exact --door-scenario")
    if any(getattr(args, key) is not None for key in ("layout", "counts_full_scale_mm", "counts_exponent")):
        raise ValueError("Protocol playback uses the saved tactile sensor mapping")
    spec = json.loads(args.door_protocol.expanduser().read_text())
    candidates = [row for row in spec["scenarios"]["initialization"] if row["name"] == args.door_scenario]
    if len(candidates) != 1:
        raise ValueError(f"Expected one saved scenario named {args.door_scenario}")
    row = candidates[0]
    if row["perturbation"]:
        raise ValueError("This viewer replays initialization offsets, not in-episode interventions")
    if args.door_policy == "teacher":
        path, digest = Path(spec["teacher"]), spec["teacher_sha256"]
    else:
        runs = [run for run in spec["runs"] if run["modality"] == args.door_policy]
        if len(runs) != 1 or len(runs[0]["checkpoints"]) != 1:
            raise ValueError("Playback requires one frozen checkpoint for the selected modality")
        path = Path(runs[0]["checkpoints"][0])
        source = Path(spec["selection_source"])
        if _sha256(source) != spec["selection_sha256"]:
            raise ValueError("Frozen selection file changed")
        selected = next(item for item in json.loads(source.read_text())["selected"]
                        if item["run_name"] == runs[0]["name"])
        if path.resolve() != Path(selected["checkpoint"]).resolve():
            raise ValueError("Protocol and selection disagree about the policy")
        digest = selected["checkpoint_sha256"]
    if _sha256(path) != digest:
        raise ValueError("Frozen checkpoint bytes changed")
    reference = Path(spec["reference"])
    if _sha256(reference) != spec["reference_sha256"] or _sha256(reference.with_suffix(".xml")) != spec["door_xml_sha256"]:
        raise ValueError("Reference or door asset differs from the evaluated files")
    if args.checkpoint is not None and args.checkpoint.expanduser().resolve() != path.resolve():
        raise ValueError("--checkpoint conflicts with the selected protocol policy")
    if args.reference is not None and args.reference.expanduser().resolve() != reference.resolve():
        raise ValueError("--reference conflicts with the protocol")
    args.checkpoint, args.reference = path, reference
    args.task = "open_door_side" if spec["task"] == "g1_open_door_side" else "open_door"
    args.seed = 0  # Same deterministic play initialization as the evaluation.
    return row


def install_door_playback_reset(native, scenario):
    """Replay the same initial frame/XY/yaw on the first reset and every loop."""
    from supermimic.rotations import mat_to_quat, so3_exp

    command = native.command_manager.get_term("motion")
    frame = scenario["initial_frame"]
    if not int(command.motion.clip_start[0]) <= frame < int(command.motion.clip_end[0]):
        raise ValueError("Playback frame is outside the selected reference")
    offset = torch.tensor(scenario["initial_offset_world_m"], device=native.device)
    yaw = float(scenario.get("initial_yaw_offset_rad", 0.))
    if (offset.shape != (3,) or not bool(torch.isfinite(offset).all()) or offset[2] != 0
            or not np.isfinite(yaw) or abs(yaw) > np.pi):
        raise ValueError("Invalid saved XY/yaw initialization")
    original_reset = command.reset_reference

    def reset_reference(env_ids):
        command.curriculum.reset(env_ids, torch.full_like(env_ids, frame))
        original_reset(env_ids)
        position, rotation, velocity, omega, *_ = command.motion.ref_state(command.time_steps[env_ids])
        if yaw:
            angle = torch.zeros(len(env_ids), 3, device=native.device)
            angle[:, 2] = yaw
            rotation = so3_exp(angle) @ rotation
        pose = torch.cat((position + offset + native.scene.env_origins[env_ids], mat_to_quat(rotation)), -1)
        command.robot.write_root_link_pose_to_sim(pose, env_ids=env_ids)
        if yaw:
            command.robot.write_root_link_velocity_to_sim(torch.cat((velocity, omega), -1), env_ids=env_ids)

    command.reset_reference = reset_reference
    native.door_playback_scenario = scenario


def load_deployment(args):
    """Return env, frozen policy, inference callable, checkpoint path, and reference.

    Tactile student inference owns history; call its ``reset()`` after resetting
    the environment. The viewer invokes this callback automatically.
    """
    scenario = door_playback_case(args)
    physics_scale = getattr(args, "door_physics_scale", None)
    if physics_scale is not None:
        if args.task == "sitting":
            raise ValueError("--door-physics-scale requires an OpenDoor task")
        scaled_door_physics(physics_scale, 0.)  # Validate before opening a checkpoint.
    if args.task != "sitting" and (args.split or args.data_root or args.partition != "all" or args.index):
        raise ValueError("--split/--data-root/--partition/--index are Sitting options; use --reference for a door motion")
    default_checkpoint, task_id, default_reference = PRESETS[args.task]
    checkpoint_path = (args.checkpoint or ROOT / default_checkpoint).expanduser().resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    kind = checkpoint.get("kind")
    student = kind in ("open_door_tactile_student", "open_door_proprio_student",
                       "open_door_depth_student", "open_door_tactile_depth_student")
    use_depth = False
    policy_geom_names = None
    expert_tactile = None if student else checkpoint.get("task", {}).get("tactile")
    if student:
        if args.task == "sitting":
            raise ValueError("OpenDoor students require --task open_door or open_door_side")
        saved = checkpoint["config"]
        policy_geom_names = saved.get("tactile_geom_names")
        policy = load_open_door_student(checkpoint)
        use_tactile, use_depth = policy.use_tactile, policy.use_depth
        response_cfg = G1TactileSensorCfg(name="tactile", layout=saved["tactile_layout"],
            contact_distance_m=saved["tactile_contact_distance_m"],
            counts_full_scale_depth_m=saved["tactile_counts_full_scale_depth_m"],
            counts_exponent=saved["tactile_counts_exponent"])
        metadata = checkpoint["tactile_metadata"]
        response = metadata["counts_response"]
        if (metadata["layout"] != response_cfg.layout
                or metadata["contact_distance_m"] != response_cfg.contact_distance_m
                or response["contact_distance_m"] != response_cfg.contact_distance_m
                or response["full_scale_depth_m"] != response_cfg.counts_full_scale_depth_m
                or response["exponent"] != response_cfg.counts_exponent):
            raise ValueError("Student tactile config and saved sensor metadata disagree")
        task_checkpoint = {"task": checkpoint["expert_task"]}
    else:
        response_cfg = (G1TactileSensorCfg(name="tactile", layout=expert_tactile["layout"],
            contact_distance_m=expert_tactile["contact_distance_m"],
            counts_full_scale_depth_m=expert_tactile["full_scale_depth_m"],
            counts_exponent=expert_tactile["exponent"]) if expert_tactile else G1TactileSensorCfg(name="tactile"))
        task_checkpoint = checkpoint
    overrides = {}
    if args.layout is not None:
        overrides["layout"] = args.layout
    if args.counts_full_scale_mm is not None:
        overrides["counts_full_scale_depth_m"] = args.counts_full_scale_mm / 1000.
    if args.counts_exponent is not None:
        overrides["counts_exponent"] = args.counts_exponent
    if student and use_tactile and any(getattr(response_cfg, key) != value for key, value in overrides.items()):
        print("Warning: explicit tactile overrides change the student's training input mapping.", flush=True)
    if expert_tactile and any(getattr(response_cfg, key) != value for key, value in overrides.items()):
        raise ValueError("Tactile expert playback must use its saved layout and counts mapping")
    response_cfg = replace(response_cfg, **overrides)
    manifest = None
    if args.task == "sitting":
        options = play_policy.build_parser().parse_args(["--checkpoint", str(checkpoint_path)])
        for key in ("split", "data_root", "partition", "index", "reference", "seed", "device"):
            setattr(options, key, getattr(args, key))
        manifest, root = load_split(options.split or checkpoint_path.parent / "split.json", options.data_root)
        paths = play_policy.resolve_references(options, manifest, root)
        if not 0 <= args.index < len(paths):
            raise ValueError(f"Reference index {args.index} out of range; found {len(paths)}")
        reference = paths[args.index]
        play_policy.reference_identity(checkpoint, manifest, reference, options)
        cfg = play_policy.make_deployment_cfg(checkpoint, reference, options)
        train_cfg = checkpoint["train_cfg"]
    else:
        saved_reference = Path(checkpoint["config"]["motion_dir"]).expanduser() if student else None
        reference = (args.reference or (saved_reference if saved_reference is not None and saved_reference.is_file()
                                       else ROOT / default_reference)).expanduser().resolve()
        cfg = load_env_cfg(task_id, play=True)
        _restore_open_door_config(cfg, task_checkpoint)
        if physics_scale is not None and cfg.commands["motion"].closer_cfg.enabled:
            raise ValueError("--door-physics-scale is a linear-door control; near-closed playback uses "
                             "the checkpoint's closer parameters.")
        command = cfg.commands["motion"]
        command.motion_dir = str(reference)
        command.motion_files = ()
        command.door_xml = str(reference.with_suffix(".xml"))
        for field in ("history_length", "goal_frames"):
            setattr(command, field, _policy_config(checkpoint)[field])
        train_cfg = asdict(load_rl_cfg(task_id))
        if scenario is not None:
            from motion_data import load_motion
            clip = load_motion(reference)
            cfg.episode_length_s = max(cfg.episode_length_s, (len(clip["root_pos"]) - 1) / float(clip["fps"]) + 1)
            cfg.events["door_physics"].params["physics"] = {key: [value] for key, value in scenario["physics"].items()}
        elif physics_scale is not None:
            cfg.events["door_physics"].params["physics"] = scaled_door_physics(
                physics_scale, command.robot_door_friction)
    cfg.scene.num_envs, cfg.auto_reset, cfg.seed = 1, False, args.seed
    if use_depth or args.camera_view:
        cfg = configure_depth_camera(cfg, rgb=args.camera_view)
    for sensor in cfg.scene.sensors:
        if sensor.name == "tactile":
            sensor.layout = response_cfg.layout
            sensor.contact_distance_m = response_cfg.contact_distance_m
            sensor.counts_full_scale_depth_m = response_cfg.counts_full_scale_depth_m
            sensor.counts_exponent = response_cfg.counts_exponent
            if args.task != "sitting" and policy_geom_names is not None:
                sensor.geom_name = None
                sensor.geom_names = tuple(policy_geom_names)
    display_sensor_name = "tactile"
    if args.task != "sitting":
        import mujoco
        asset = mujoco.MjSpec.from_file(str(reference.with_suffix(".xml")))
        available = {geom.name for geom in asset.geoms}
        targets = tuple(name for name in ("door_panel", "door_wall_latch", "door_wall_hinge") if name in available)
        sensor_cfg = next(sensor for sensor in cfg.scene.sensors if sensor.name == "tactile")
        policy_targets = sensor_cfg.geom_names or (sensor_cfg.geom_name,)
        if len(targets) > 1 and tuple(policy_targets) != targets:
            # The environment display must not silently alter an old policy's
            # training-time observation. Both sensors use identical skin points.
            display_sensor_name = "tactile_environment"
            cfg.scene.sensors += (replace(sensor_cfg, name=display_sensor_name,
                                          geom_name=None, geom_names=targets),)
    native = ManagerBasedRlEnv(cfg, device=args.device)
    native.tactile_display_sensor_name = display_sensor_name
    native.door_physics_scale = physics_scale
    try:
        if scenario is not None:
            install_door_playback_reset(native, scenario)
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        env = RslRlVecEnvWrapper(native)
        if student:
            from supermimic.rl import models as rl_models
            rl_models.AMP_DTYPE = None
            native.command_manager.get_term("motion").task.validate_checkpoint(task_checkpoint)
            sensor = native.scene["tactile"]
            # Always enforce the channel ABI and backend semantics. Geometry may
            # differ only when the user explicitly selected a different layout.
            for key in ("backend", "channel_abi_sha256", "target_geom", "query_scope",
                        "signed_distance_convention"):
                if sensor.metadata[key] != metadata[key]:
                    raise ValueError(f"Student tactile metadata mismatch: {key}")
            if sensor.metadata.get("target_geoms") != metadata.get("target_geoms"):
                raise ValueError("Student tactile target surfaces differ from checkpoint")
            if response_cfg.layout == metadata["layout"] and sensor.metadata["geometry_sha256"] != metadata["geometry_sha256"]:
                raise ValueError("Student tactile point geometry differs from the saved layout")
            for key in ("units", "distance", "formula", "channel_pooling", "invalid_counts"):
                if sensor.metadata["counts_response"][key] != response[key]:
                    raise ValueError(f"Student tactile response mismatch: {key}")
            policy = policy.to(args.device)
            history = TactileHistory(native.num_envs, native.device) if use_tactile else None

            @torch.no_grad()
            def inference(observations):
                proprio = split_open_door_history(observations["policy_history"],
                    expert_observation_dim=saved.get("expert_observation_dim", 102))
                depth = depth_observation(native) if use_depth else None
                if history is None:
                    return policy(proprio, observations["goal"], depth=depth)
                sensor.update(0.)
                reading = sensor.data
                counts, valid = history.update(reading.channel_counts, reading.channel_valid,
                                               native.common_step_counter)
                return policy(proprio, observations["goal"], counts, valid, depth=depth)

            if history is not None:
                inference.reset = history.reset
            return env, policy, inference, checkpoint_path, reference
        runner = SuperMimicRunner(env, train_cfg | {"amp": "none", "no_compile": True}, device=args.device)
        if manifest is not None:
            play_policy.load_actor(runner, checkpoint, manifest)
        else:
            runner.load(str(checkpoint_path), load_cfg={"actor": True}, map_location=args.device)
        if scenario is not None:
            from supermimic.rl import models as rl_models
            rl_models.AMP_DTYPE = None
        runner.pi.eval().requires_grad_(False)
        assert runner.wm is runner.critic is runner.buffer is None
        return env, runner.pi, runner.get_inference_policy(), checkpoint_path, reference
    except BaseException:
        native.close()
        raise


def tactile_colors(distance_mm, contact, valid, mode, limit_mm, counts):
    """One fixed display scale shared by point markers and channel cells."""
    if mode in ("Counts (0-255)", "Force counts (0-255)"):
        strength = counts.astype(float) / 255.
    elif mode == "Contact":
        strength = contact.astype(float)
    else:
        strength = np.clip(1. - np.nan_to_num(distance_mm, nan=limit_mm, posinf=limit_mm) / limit_mm, 0., 1.)
    cold, hot = np.array([34, 65, 90]), np.array([255, 115, 45])
    colors = (cold + strength[..., None] * (hot - cold)).astype(np.uint8)
    colors[~valid] = (110, 110, 110)
    return colors


def display_channel_indices(zones):
    """Map body-view cells to the unchanged 112-vector (not packet indices).

    The saved ABI uses the unfolded garment's 206-first back order. A rear
    view is rotated 180 degrees: raw 58 starts the upper left (PDF page 17).
    """
    result, offset = {}, 0
    for zone in zones:
        count = zone["channel_count"]
        grid = np.arange(offset, offset + count).reshape(zone["display_grid_shape"])
        result[zone["name"]] = grid[::-1, ::-1] if zone["name"] == "back" else grid
        offset += count
    return result


def channel_image(distance_mm, contact, valid, zones, mode, limit_mm, counts, *,
                  show_raw_ids=False, selected_channel=None):
    """Draw anatomical views without reordering the sensor output or mapping."""
    image = Image.new("RGB", (448, 650), (17, 24, 35))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=13)
    title = ImageFont.load_default(size=15)
    caption = ImageFont.load_default(size=10)
    colors = tactile_colors(distance_mm, contact, valid, mode, limit_mm, counts)
    grids = display_channel_indices(zones)
    raw_indices = np.array([raw for zone in zones for raw in zone["raw_indices_1based"]])
    # Torso grids use full width; paired arms and shoulders sit side by side.
    origins = [(16, 38), (16, 258), (16, 450), (232, 450), (16, 548), (232, 548)]
    for zone, (x, y) in zip(zones, origins, strict=True):
        grid = grids[zone["name"]]
        rows, cols = grid.shape
        active = int(contact[grid].sum())
        draw.text((x, y - 30), f"{ZONE_LABELS[zone['name']]}  {active}/{grid.size}", font=title, fill=(225, 231, 240))
        orientation = ("FRONT: robot R -> L | top -> waist" if zone["name"] == "chest" else
                       "REAR: robot L -> R | top -> waist" if zone["name"] == "back" else
                       "neck -> arm" if "shoulder" in zone["name"] else
                       "shoulder -> hand")
        draw.text((x, y - 12), orientation, font=caption, fill=(170, 190, 210))
        for row in range(rows):
            for col in range(cols):
                i = int(grid[row, col])
                left, top = x + col * 52, y + row * 30
                outline = ((70, 225, 255) if i == selected_channel else
                           (255, 245, 210) if contact[i] and valid[i] else None)
                draw.rounded_rectangle((left, top, left + 48, top + 26), radius=3,
                    fill=tuple(colors[i]), outline=outline, width=2)
                if show_raw_ids:
                    value = f"#{raw_indices[i]}"
                elif not valid[i]:
                    value = "--"
                else:
                    value = (f"{distance_mm[i]:.1f}" if mode == "Distance (mm)" else
                             str(int(counts[i] if mode in ("Counts (0-255)", "Force counts (0-255)") else contact[i])))
                draw.text((left + 24, top + 13), value, font=font, fill="white", anchor="mm")
    draw.text((16, 609), "White: contact | Cyan: selected channel | Gray: invalid", font=font, fill=(190, 203, 218))
    legend = ("Labels: raw packet indices (1-based); colors: output" if show_raw_ids else
              "Normal force counts / initial scale: 0 to 255" if mode == "Force counts (0-255)" else
              "Synthetic counts / uncalibrated: 0 to 255" if mode == "Counts (0-255)" else
              f"Distance colors: 0 to {limit_mm} mm" if mode == "Distance (mm)" else
              "Contact: 0 = inactive, 1 = active")
    draw.text((16, 630), legend, font=font, fill=(190, 203, 218))
    return np.asarray(image)


class TactileViewer(ViserPlayViewer):
    def __init__(self, env, policy, server, checkpoint, reference, *, paused=False, mapping_locked=False,
                 tactile_diagnostic_only=False):
        super().__init__(env, policy, viser_server=server)
        self.cfg = replace(self.cfg, elevation=20., azimuth=120., distance=2.8)
        self.checkpoint, self.reference = checkpoint, reference
        self._is_paused, self._restart_at, self._episode = paused, None, 1
        self._mapping_locked = mapping_locked
        self._tactile_diagnostic_only = tactile_diagnostic_only
        native = self.env.unwrapped
        display_name = getattr(native, "tactile_display_sensor_name", "tactile")
        policy_sensor = native.scene["tactile"]
        policy_targets = policy_sensor.metadata.get("target_geoms") or [policy_sensor.metadata["target_geom"]]
        self._policy_touch_description = ("None (diagnostic display only)" if tactile_diagnostic_only else
                                          "Geometric counts: " + ", ".join(policy_targets))
        self._touch_sources = ({"Environment: door + walls (diagnostic)": display_name,
                                "Checkpoint sensor": "tactile"} if display_name != "tactile" else
                               {"Checkpoint sensor": "tactile"})
        abi = ROOT / "supermimic/assets/g1/tactile/upper-body-channel-layout.json"
        self.zones = json.loads(abi.read_text())["zones"]

    def setup(self):
        super().setup()
        gui = self._server.gui
        tactile_cfg = self.env.unwrapped.scene[next(iter(self._touch_sources.values()))].cfg
        # Keep tactile output above the stock tabs, visible alongside playback controls.
        with gui.add_folder("G1 Tactile (diagnostic only)" if self._tactile_diagnostic_only else "G1 Tactile", order=-1):
            if self._tactile_diagnostic_only:
                gui.add_markdown("Tactile values are displayed for diagnostics and are not policy inputs.")
            self._summary = gui.add_markdown("")
            gui.add_markdown("**Policy tactile input:** " + html.escape(self._policy_touch_description))
            self._touch_source = gui.add_dropdown("Touch display", tuple(self._touch_sources))
            self._touch_source.on_update(lambda _: self.request_action("CUSTOM", "tactile_redraw"))
            scenario = getattr(self.env.unwrapped, "door_playback_scenario", None)
            if scenario is not None:
                dx, dy, _ = scenario["initial_offset_world_m"]
                yaw = np.degrees(scenario.get("initial_yaw_offset_rad", 0.))
                gui.add_markdown(f"**Scenario:** {html.escape(scenario['name'])}\n\n"
                                 f"Start: {scenario['start_time_s']:g} s · XY: ({dx*100:.2f}, {dy*100:.2f}) cm · yaw: {yaw:.2f}°")
            scale = getattr(self.env.unwrapped, "door_physics_scale", None)
            self._door_physics_description = None
            if scale is not None:
                with gui.add_folder("Door physics"):
                    options = tuple(dict.fromkeys(f"{value:g}" for value in (1., 2., 2.5, 3., scale)))
                    self._door_scale = gui.add_dropdown("Lambda", options, initial_value=f"{scale:g}")
                    self._door_scale.on_update(lambda event: self.request_action(
                        "CUSTOM", ("door_physics_scale", float(event.target.value))))
                    self._door_physics_description = gui.add_markdown("")
                    gui.add_markdown("Changing lambda restarts the episode from the same reference start. "
                                     "The policy and tactile count scale stay fixed.")
            playback = gui.add_button_group("Playback", ("Play / Pause", "Step", "Reset"))

            @playback.on_click
            def control(event):
                {"Play / Pause": self.request_toggle_pause,
                 "Step": self.request_single_step, "Reset": self.request_reset}[event.target.value]()

            self._heatmap = gui.add_image(np.zeros((650, 448, 3), dtype=np.uint8), format="png")
            self._counts_description = gui.add_markdown("")
            with gui.add_folder("Channel inspection", expand_by_default=False):
                self._raw_ids = gui.add_checkbox("Show raw channel IDs", initial_value=False)
                layout = self.env.unwrapped.scene["tactile"].layout
                self._channel_options = ["None"] + [
                    f"{name.removeprefix('upper_body.')} | raw {raw + 1} | vector {i}"
                    for i, (name, raw) in enumerate(zip(layout.channel_names, layout.raw_indices, strict=True))]
                self._channel = gui.add_dropdown("Highlight channel", self._channel_options)
                self._channel_details = gui.add_markdown("Select a channel to highlight its member points in cyan.")
            with gui.add_folder("Display", expand_by_default=False):
                self._mode = gui.add_dropdown("Output", ("Force counts (0-255)", "Counts (0-255)",
                                                         "Distance (mm)", "Contact"))
                self._full_scale = gui.add_number("Counts full-scale depth (mm)",
                    initial_value=tactile_cfg.counts_full_scale_depth_m * 1000., min=0., step=.1,
                    disabled=self._mapping_locked, hint="Smaller positive depths give higher synthetic counts.")
                self._exponent = gui.add_number("Counts exponent", initial_value=tactile_cfg.counts_exponent,
                    min=0., step=.1, disabled=self._mapping_locked,
                    hint="Below 1 increases low responses; above 1 reduces them.")
                self._limit = gui.add_slider("Color range (mm)", min=4., max=100., step=1., initial_value=20.)
                self._points = gui.add_checkbox("Show 464 points", initial_value=True)
                self._loop = gui.add_checkbox("Loop policy", initial_value=True)
                gui.add_markdown(f"**Policy:** {html.escape(self.checkpoint.name)}\n\n"
                                 f"**Reference:** {html.escape(self.reference.name)}\n\n"
                                 f"Open surfaces use proximity only. Contact threshold: {tactile_cfg.contact_distance_m * 1000:g} mm.")
            for control in (self._mode, self._limit, self._points, self._full_scale, self._exponent,
                            self._raw_ids, self._channel):
                control.on_update(lambda _: self.request_action("CUSTOM", "tactile_redraw"))
        self._scene.request_update()

    def _handle_custom_action(self, action, payload):
        if payload == "tactile_redraw":
            self._scene.needs_update = True
            return True
        if isinstance(payload, tuple) and len(payload) == 2 and payload[0] == "door_physics_scale":
            native = self.env.unwrapped
            scale = float(payload[1])
            command = native.command_manager.get_term("motion")
            physics = scaled_door_physics(scale, command.cfg.robot_door_friction, native.num_envs)
            # EventManager owns a copy of its configs. Change the actual reset term
            # on the main loop thread, then let reset update model fields and xi.
            native.event_manager.get_term_cfg("door_physics").params["physics"] = physics
            native.cfg.events["door_physics"].params["physics"] = physics
            native.door_physics_scale = scale
            self.reset_environment()
            return True
        return super()._handle_custom_action(action, payload)

    def _execute_step(self):
        # Single-step at a terminal state starts the next episode cleanly.
        if self._restart_at is not None:
            self.reset_environment()
        success = super()._execute_step()
        if success:
            native = self.env.unwrapped
            command = native.command_manager.get_term("motion")
            if bool(native.sim.data.overflow.any()) or not bool(torch.isfinite(command.dynamics.pack(command.state())).all()):
                raise RuntimeError("Invalid physics state during policy playback")
            if bool(native.reset_buf[0]) or int(command.time_steps[0]) >= int(command.motion.clip_end[0]):
                self._restart_at = time.monotonic() + 1.0
                self._sim_budget = 0.0
                if not self._loop.value:
                    self.pause()
                    self._sync_ui_state()
        return success

    def _step_physics(self, dt):
        if self._restart_at is not None:
            self._sim_budget = 0.0
            if not self._loop.value:
                self.pause()
                self._sync_ui_state()
                return
            if time.monotonic() < self._restart_at:
                return
            self.reset_environment()
        super()._step_physics(dt)

    def reset_environment(self):
        self._restart_at = None
        super().reset_environment()
        self._episode += 1
        self._scene.request_update()

    def resume(self):
        if self._restart_at is not None and not self._loop.value:
            self.reset_environment()
        super().resume()

    def _handle_gui_reset(self, all_envs=False):
        self.reset_environment()

    def _submit_scene_update_if_needed(self, sim, has_pending_updates):
        if not self._should_submit_scene_update(self._counter, self._is_paused, has_pending_updates):
            return
        # Keep the robot, skin markers and heatmap in one frame. Rendering is
        # synchronous here, so the background viewer cannot sample a later pose.
        with self._sim_lock, self._server.atomic():
            self._update_tactile()
            self._scene.update(sim.data)
            self._server.flush()
        self._pending_update_reasons.clear()
        self._scene.needs_update = False

    def _update_tactile(self):
        native = self.env.unwrapped
        if self._door_physics_description is not None:
            xi = native.command_manager.get_term("motion").xi[0]
            self._door_physics_description.content = (
                f"**λ = {native.door_physics_scale:g}** · Applied door physics\n\n"
                f"m **{float(xi[39]):g} kg** · k **{float(xi[44]):g} N·m/rad**\n\n"
                f"b **{float(xi[40]):g} N·m·s/rad** · τf **{float(xi[41]):g} N·m**")
        sensor = native.scene[self._touch_sources[self._touch_source.value]]
        # UI callbacks only request a redraw. Apply mapping edits on this main thread.
        full_scale_mm, exponent = self._full_scale.value, self._exponent.value
        valid_mapping = True
        if not self._mapping_locked:
            try:
                response_cfg = replace(sensor.cfg, counts_full_scale_depth_m=full_scale_mm / 1000.,
                                       counts_exponent=exponent)
            except ValueError:
                valid_mapping = False
                self._full_scale.value = full_scale_mm = sensor.cfg.counts_full_scale_depth_m * 1000.
                self._exponent.value = exponent = sensor.cfg.counts_exponent
            else:
                sensor.cfg.counts_full_scale_depth_m = response_cfg.counts_full_scale_depth_m
                sensor.cfg.counts_exponent = response_cfg.counts_exponent
        geometry_description = (
            "**Displayed surfaces:** " + html.escape(", ".join(sensor.metadata.get("target_geoms") or [sensor.metadata["target_geom"]])) + "\n\n" +
            f"**Synthetic counts / uncalibrated** · Full-scale depth **{full_scale_mm:g} mm** · "
            f"Exponent **{exponent:g}**\n\n"
            "Smaller full-scale depth raises sensitivity. Color scale stays at 0–255."
            + ("\n\nMapping is fixed during student playback." if self._mapping_locked else "")
            + ("\n\nMapping parameters are outside the supported positive range; previous values restored." if not valid_mapping else ""))
        sensor.update(0.)
        reading = sensor.data
        fields = ("point_positions_w", "point_normals_w", "surface_distance_m", "geometric_contact", "valid",
                  "channel_surface_distance_m", "channel_geometric_contact", "channel_valid",
                  "point_counts", "channel_counts", "point_normal_force_N", "point_tangential_force_w",
                  "point_force_counts", "channel_normal_force_N", "channel_tangential_force_w",
                  "channel_force_counts", "force_point_positions_w", "force_point_normals_w")
        values = {name: getattr(reading, name)[0].detach().cpu().numpy().copy() for name in fields}
        channel_mm = values["channel_surface_distance_m"] * 1000
        mode, limit = self._mode.value, self._limit.value
        force_mode = mode == "Force counts (0-255)"
        force_valid = bool(reading.force_sample_valid[0])
        force_time = float(reading.force_sample_time_s[0])
        point_counts = values["point_force_counts"] if force_mode else values["point_counts"]
        channel_counts = values["channel_force_counts"] if force_mode else values["channel_counts"]
        point_contact = values["point_normal_force_N"] > 0 if force_mode else values["geometric_contact"]
        channel_contact = values["channel_normal_force_N"] > 0 if force_mode else values["channel_geometric_contact"]
        point_valid = np.full(464, force_valid) if force_mode else values["valid"]
        channel_valid = np.full(112, force_valid) if force_mode else values["channel_valid"]
        self._limit.visible = mode == "Distance (mm)"
        self._full_scale.visible = self._exponent.visible = not force_mode
        if force_mode:
            response = sensor.metadata["force_response"]
            sample = f"Last physics sample: **{force_time:.3f} s**" if force_valid else "Waiting for a physics step."
            self._counts_description.content = (
                "**Normal force counts / initial scale** · "
                f"Full scale **{response['full_scale_N']:.2f} N**\n\n"
                f"Reference: {response['robot_mass_kg']:.3f} kg × "
                f"{response['gravity_mps2']:g} m/s² × μ {response['ground_friction']:g}.\n\n"
                "This is a starting scale, not a sensor load limit.\n\n"
                "Force display is diagnostic; the checkpoint keeps its original tactile input.\n\n" + sample)
        else:
            self._counts_description.content = geometry_description
        selected = self._channel_options.index(self._channel.value) - 1
        selected_points = np.zeros(len(sensor.layout.point_ids), dtype=bool)
        if selected >= 0:
            members = sensor.layout.channel_members[selected]
            selected_points[members] = True
            links = ", ".join(dict.fromkeys(sensor.layout.link_names[i] for i in members))
            details = (
                f"**{sensor.layout.channel_names[selected]}** · raw **{sensor.layout.raw_indices[selected] + 1}** "
                f"(1-based) · vector **{selected}** (0-based)\n\n"
                f"**{len(members)} member points** on {links}\n\n"
                f"Counts **{int(channel_counts[selected])}** · "
                f"Distance **{channel_mm[selected]:.2f} mm** · Valid **{bool(channel_valid[selected])}**")
            if force_valid:
                tangent = np.linalg.norm(values["point_tangential_force_w"], axis=-1)
                channel_tangent = np.linalg.norm(values["channel_tangential_force_w"][selected])
                details += (
                    f"\n\nNormal **{values['channel_normal_force_N'][selected]:.3f} N** · "
                    f"Tangential magnitude **{channel_tangent:.3f} N** · "
                    f"Force counts **{int(values['channel_force_counts'][selected])}**\n\n"
                    "Probe | Normal (N) | Tangential magnitude (N) | Force counts\n"
                    "--- | ---: | ---: | ---:\n" + "\n".join(
                        f"{i} | {values['point_normal_force_N'][i]:.3f} | {tangent[i]:.3f} | "
                        f"{int(values['point_force_counts'][i])}" for i in members))
            else:
                details += "\n\nForce sample unavailable until the next physics step."
            self._channel_details.content = details
        else:
            self._channel_details.content = "Select a channel to highlight its member points in cyan."
        self._heatmap.image = channel_image(channel_mm, channel_contact,
            channel_valid, self.zones, mode, limit, channel_counts,
            show_raw_ids=self._raw_ids.value, selected_channel=selected if selected >= 0 else None)
        command = native.command_manager.get_term("motion")
        frame = int(command.time_steps[0] - command.motion.clip_start[0])
        self._summary.content = (f"**Episode {self._episode} · Frame {frame}/{int(command.motion.clip_len[0]) - 1} · "
            f"{frame * native.step_dt:.2f} s**\n\n"
            f"Geometry contact: points **{values['geometric_contact'].sum()}/464** · "
            f"channels **{values['channel_geometric_contact'].sum()}/112**\n\n"
            f"{('Force' if force_mode else 'Geometric')} counts: nonzero channels "
            f"**{np.count_nonzero((channel_counts > 0) & channel_valid)}/112** · "
            f"Peak **{int(channel_counts.max())}/255**")
        if force_mode and force_valid:
            self._summary.content += (
                f"\n\nUnassigned contact normal load: **{float(reading.unassigned_normal_force_N[0]):.3f} N** "
                "(outside probe coverage).")
        if self._points.value or selected >= 0:
            colors = tactile_colors(values["surface_distance_m"] * 1000,
                point_contact, point_valid, mode, limit, point_counts) / 255.
            # Display-only lift avoids z-fighting; measured points stay unchanged.
            prefix = "force_" if force_mode and force_valid else ""
            positions = values[prefix + "point_positions_w"] + .001 * values[prefix + "point_normals_w"]
            for i, (point, color) in enumerate(zip(positions, colors, strict=True)):
                if selected_points[i]:
                    color = np.array([70, 225, 255]) / 255.
                elif not self._points.value:
                    continue
                if np.isfinite(point).all():
                    self._scene.add_sphere(point, .006 if selected_points[i] else .004, (*color, 1.))


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not 1 <= args.port <= 65535 or args.index < 0 or not 0 <= args.seed < 2**32:
        raise ValueError("Invalid port, reference index or seed")
    env, policy, inference, checkpoint, reference = load_deployment(args)
    server = None
    before = play_policy.policy_digest(policy)
    student = isinstance(policy, OpenDoorStudentPolicy)
    diagnostic_only = not getattr(policy, "use_tactile", False)
    label = "G1 Policy / Tactile Diagnostics" if diagnostic_only else "G1 Policy + Tactile"
    if getattr(policy, "use_depth", False):
        label = "G1 Depth Policy / Tactile Diagnostics" if diagnostic_only else "G1 Depth + Tactile Policy"
    try:
        server = viser.ViserServer(host="127.0.0.1", port=args.port, label=label)
        viewer = TactileViewer(env, inference, server, checkpoint, reference, paused=args.paused,
                              mapping_locked=bool(getattr(policy, "use_tactile", False)),
                              tactile_diagnostic_only=diagnostic_only)
        print(f"[{args.task}] {checkpoint}\nReference: {reference}\nOpen http://127.0.0.1:{server.get_port()}", flush=True)
        viewer.run()
        if viewer._last_error:
            raise RuntimeError(viewer._last_error)
        if play_policy.policy_digest(policy) != before:
            raise RuntimeError("Policy parameters changed during deployment")
    finally:
        if server is not None:
            server.stop()
        env.close()


if __name__ == "__main__":
    main()
