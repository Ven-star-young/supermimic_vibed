"""Paired depth/tactile DAgger evaluation: plan, development, select, holdout, report."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import time

from supermimic.rl.evaluation_report import atomic_write_report
from supermimic.distillation.open_door.evaluation import (
    build_scenarios, paired_report, select_checkpoint,
    build_initialization_scenarios, report_initialization,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/open_door_evaluation.json"
PHYSICS_FIELDS = dict(mass="door_mass", damping="door_damping", hinge_friction="door_friction",
                      stiffness="door_stiffness", robot_friction="robot_door_friction")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def resolve(path):
    path = Path(path).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def save_once(path, value):
    """A changed protocol/selection requires a new output directory."""
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(value)):
            raise ValueError(f"Existing artifact differs; use a new output directory: {path}")
    else:
        atomic_write_report(path, value)


def load_protocol(config):
    import torch
    from supermimic.camera import HDMI_CAMERA_METADATA

    spec = json.loads(config.read_text())
    if spec.get("schema_version") != 1:
        raise ValueError("Expected schema_version=1 evaluation config")
    if not spec.get("runs") or len(set(spec["train_seeds"])) != len(spec["train_seeds"]):
        raise ValueError("Require runs and distinct training seeds")
    teacher_path, reference = resolve(spec["teacher"]), resolve(spec["reference"])
    teacher = torch.load(teacher_path, map_location="cpu", weights_only=False, mmap=True)
    task = teacher["task"]
    if task.get("dynamics_schema") == "open-door-g1-near-closed-v1":
        raise ValueError("This five-axis evaluation protocol is for linear doors; near-closed checkpoints "
                         "need coupled closer scenarios. Use supermimic.scripts.evaluate for nominal evaluation.")
    if (task["name"] not in ("g1_open_door", "g1_open_door_side") or task.get("tactile")
            or task["dimensions"]["observation"] != 102
            or teacher["policy_config"]["history_length"] != 10
            or teacher["policy_config"]["goal_frames"] != 10):
        raise ValueError("Protocol requires a full-state 102D, non-tactile OpenDoor teacher")
    distribution = task["door_randomization"]
    if not distribution["enabled"] and "initialization" not in spec:
        raise ValueError("This train-range protocol requires a randomized teacher")
    train_ranges = {key: list(distribution[key]) for key in PHYSICS_FIELDS}
    if spec.get("train_ranges", train_ranges) != train_ranges:
        raise ValueError("Configured train ranges differ from saved teacher training distribution")
    spec["train_ranges"] = train_ranges
    nominal = {key: task["door_physics"][field] for key, field in PHYSICS_FIELDS.items()}
    names, keys = set(), set()
    for run in spec["runs"]:
        name = run["name"]
        key = (run["modality"], run["seed"], run["goal_mode"])
        if (not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in names or key in keys
                or run["modality"] not in ("D", "DT") or run["goal_mode"] not in ("full", "no_door")
                or run["seed"] not in spec["train_seeds"]):
            raise ValueError(f"Invalid/duplicate run: {run}")
        names.add(name)
        keys.add(key)
        if "checkpoints" not in run:
            first, last = spec.get("rounds", [1, 16])
            if not 1 <= first <= last:
                raise ValueError("rounds must be [first,last] with 1 <= first <= last")
            run["checkpoints"] = [str(Path(run["directory"]) / f"model_{i}.pt")
                                  for i in range(first, last + 1)]
        run["checkpoints"] = [str(resolve(path)) for path in run["checkpoints"]]
        if not run["checkpoints"] or len(set(run["checkpoints"])) != len(run["checkpoints"]):
            raise ValueError(f"Empty/duplicate checkpoint candidates for {name}")
        if len({Path(path).stem for path in run["checkpoints"]}) != len(run["checkpoints"]):
            raise ValueError(f"Checkpoint output names collide for {name}")
        if any(not re.fullmatch(r"model_\d+", Path(path).stem) for path in run["checkpoints"]):
            raise ValueError("Candidates must be numbered model_<round>.pt checkpoints")
    for goal_mode in {run["goal_mode"] for run in spec["runs"]}:
        for seed in spec["train_seeds"]:
            if any((modality, seed, goal_mode) not in keys for modality in ("D", "DT")):
                raise ValueError("Every goal mode needs D and DT for every planned training seed")
    code_files = [Path(__file__), ROOT / "supermimic/distillation/open_door/evaluation.py",
                  ROOT / "supermimic/distillation/open_door/models.py",
                  ROOT / "supermimic/tasks/open_door/evaluation.py",
                  ROOT / "supermimic/tasks/open_door_side/evaluation.py",
                  ROOT / "supermimic/tasks/open_door/events.py", ROOT / "supermimic/camera.py",
                  ROOT / "supermimic/tactile.py", ROOT / "supermimic/rl/models.py",
                  ROOT / "supermimic/distillation/sitting/models.py",
                  ROOT / "supermimic/assets/g1/g1_constants.py"]
    if "initialization" in spec:
        code_files += [ROOT / "supermimic/mdp/events.py", ROOT / "supermimic/mdp/native.py"]
    spec.update(teacher=str(teacher_path), reference=str(reference), task=task["name"],
                teacher_sha256=sha256(teacher_path), reference_sha256=sha256(reference),
                door_xml=str(reference.with_suffix(".xml")),
                door_xml_sha256=sha256(reference.with_suffix(".xml")),
                teacher_task=task, camera_metadata=HDMI_CAMERA_METADATA, nominal=nominal,
                precision="float32; AMP and TF32 disabled",
                versions={name: importlib.metadata.version(name) for name in ("torch", "numpy", "mujoco", "mjlab")},
                code_sha256={str(path.relative_to(ROOT)): sha256(path) for path in code_files})
    if "initialization" in spec:
        from dataclasses import asdict
        from supermimic.mdp.events import ReferenceResetCfg
        reset_defaults = asdict(ReferenceResetCfg())
        if spec["initialization"]["id_half_width_m"] != list(reset_defaults["position"][:2]):
            raise ValueError("Initialization ID range must match the existing XY reset defaults")
        if ("id_yaw_half_width_rad" in spec["initialization"]
                and spec["initialization"]["id_yaw_half_width_rad"] != reset_defaults["rotation"][2]):
            raise ValueError("Yaw ID bound must match the existing reset rotation-vector Z bound")
        spec["initialization_training_range_source"] = dict(
            reset_defaults=reset_defaults,
            provenance="current DAgger environment defaults; historical checkpoint does not save reset_cfg")
        source = resolve(spec["selection_source"])
        selection = json.loads(source.read_text())
        original = json.loads(source.with_name("protocol.json").read_text())
        if selection["protocol_sha256"] != identity(original):
            raise ValueError("Source selection identity differs from its source protocol")
        if any(spec[key] != original[key] for key in ("teacher_sha256", "reference_sha256", "door_xml_sha256")):
            raise ValueError("Initialization reference/teacher differs from the frozen selection experiment")
        selected = {row["run_name"]: row for row in selection["selected"]}
        for run in spec["runs"]:
            row = selected[run["name"]]
            if (run["checkpoints"] != [row["checkpoint"]]
                    or any(run[key] != row[key] for key in ("modality", "seed", "goal_mode"))
                    or sha256(run["checkpoints"][0]) != row["checkpoint_sha256"]):
                raise ValueError("Initialization uses the previously selected checkpoints without reselection")
        spec.update(selection_source=str(source), selection_sha256=sha256(source))
        spec["scenarios"] = {"initialization": build_initialization_scenarios(spec, nominal)}
    else:
        spec["scenarios"] = {split: build_scenarios(spec, split, nominal)
                             for split in ("development", "holdout")}
    # JSON normalization also removes tuple/list ambiguity in checkpoint metadata.
    return json.loads(json.dumps(spec)), teacher


def training_signature(checkpoint):
    """Compare training budgets; on-policy DAgger trajectories need not coincide."""
    excluded = {"expert_checkpoint", "output_dir", "motion_dir", "seed", "device", "use_tactile",
                "tactile_include_valid", "tactile_geom_names", "mask_door_goal", "max_dataset_gib"}
    return {key: value for key, value in checkpoint["config"].items() if key not in excluded}


def validate_student(checkpoint, run, spec):
    saved = checkpoint["config"]
    if (not saved.get("use_depth") or saved.get("use_tactile") != (run["modality"] == "DT")
            or (saved.get("use_tactile") and saved.get("tactile_include_valid", True))
            or saved.get("seed") != run["seed"]
            or bool(saved.get("mask_door_goal", False)) != (run["goal_mode"] == "no_door")):
        raise ValueError(f"Student modality/seed/goal mask differs from run {run['name']}")
    if identity(checkpoint["expert_task"]) != identity(spec["teacher_task"]):
        raise ValueError("Student teacher task metadata differs from the frozen teacher")
    if Path(saved["motion_dir"]).name != Path(spec["reference"]).name:
        raise ValueError("Student reference filename differs from protocol")
    if checkpoint.get("reference_sha256", spec["reference_sha256"]) != spec["reference_sha256"]:
        raise ValueError("Student training reference hash differs from protocol")
    teacher_hash = checkpoint.get("expert_checkpoint_sha256")
    if teacher_hash is not None and teacher_hash != spec["teacher_sha256"]:
        raise ValueError("Student teacher bytes differ from protocol")
    saved_teacher = Path(checkpoint.get("expert_checkpoint", saved["expert_checkpoint"]))
    if teacher_hash is None and saved_teacher.parts[-2:] != Path(spec["teacher"]).parts[-2:]:
        raise ValueError("Legacy student teacher run/checkpoint does not match protocol")
    if checkpoint.get("camera_metadata") != spec["camera_metadata"]:
        raise ValueError("Student camera metadata differs from protocol")
    return "hashed" if teacher_hash and checkpoint.get("reference_sha256") else "legacy names/task only"


def make_env(spec, teacher, scenarios, device, *, student_checkpoint=None):
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg
    from motion_data import load_motion
    from supermimic.camera import configure_depth_camera
    from supermimic.scripts.evaluate import _restore_open_door_config

    task_id = ("Mjlab-SuperMimic-OpenDoorSide-Unitree-G1" if spec["task"] == "g1_open_door_side"
               else "Mjlab-SuperMimic-OpenDoor-Unitree-G1")
    cfg = load_env_cfg(task_id, play=True)
    cfg.auto_reset, cfg.scene.num_envs = False, len(scenarios)
    cfg.seed = 0  # Exact start; no reset/robot/observation/action randomization in play.
    _restore_open_door_config(cfg, teacher)
    command = cfg.commands["motion"]
    command.motion_dir, command.motion_files, command.door_xml = spec["reference"], (), spec["door_xml"]
    command.history_length, command.goal_frames = 10, 10
    if student_checkpoint is not None:
        saved = student_checkpoint["config"]
        for sensor in cfg.scene.sensors:
            if sensor.name == "tactile":
                if saved.get("tactile_geom_names") is not None:
                    sensor.geom_name = None
                    sensor.geom_names = tuple(saved["tactile_geom_names"])
                sensor.layout = saved["tactile_layout"]
                sensor.contact_distance_m = saved["tactile_contact_distance_m"]
                sensor.counts_full_scale_depth_m = saved["tactile_counts_full_scale_depth_m"]
                sensor.counts_exponent = saved["tactile_counts_exponent"]
    clip = load_motion(spec["reference"])
    duration = (len(clip["root_pos"]) - 1) / float(clip["fps"])
    exp = spec.get("experiment")
    if exp is not None:
        if not 0 <= exp["contact_window_s"][0] < exp["contact_window_s"][1] <= duration:
            raise ValueError("Contact window must lie inside the full reference")
        if not 0 <= exp["perturbation_time_s"] < duration - exp["recovery_deadline_s"]:
            raise ValueError("Reference needs a full recovery interval after the intervention")
    cfg.episode_length_s = max(cfg.episode_length_s, duration + 1)
    cfg.events["door_physics"].params["physics"] = {
        key: [scenario["physics"][key] for scenario in scenarios] for key in PHYSICS_FIELDS}
    native = ManagerBasedRlEnv(configure_depth_camera(cfg), device=device)
    try:
        native.command_manager.get_term("motion").task.validate_checkpoint(teacher)
    except BaseException:
        native.close()
        raise
    return native


def teacher_runner(checkpoint, device):
    import torch
    from supermimic.distillation.open_door.models import FrozenOpenDoorExpert
    from supermimic.tasks.open_door.models import Policy

    policy = FrozenOpenDoorExpert(Policy()).to(device)
    policy.load_checkpoint(checkpoint)

    class Runner:
        def get_inference_policy(self, device=None):
            @torch.no_grad()
            def inference(obs):
                return policy(obs["policy_history"], obs["goal"])
            return inference
    return Runner(), policy


def result_files(output, split):
    return sorted((output / split).glob("*/*/*_eval.json"))


def check_result(result, protocol_hash):
    if result.get("protocol_sha256") != protocol_hash:
        raise ValueError("Result belongs to a different protocol/code version")


def check_scenarios(result, planned):
    keys = tuple(planned[0])
    actual = [{key: row[key] for key in keys} for row in result["per_trial"]]
    if identity(actual) != identity(planned):
        raise ValueError("Result is missing, reorders or changes planned scenarios")


def check_candidate(result, run, path, spec):
    expected = dict(run_name=run["name"], modality=run["modality"], seed=run["seed"],
                    goal_mode=run["goal_mode"], checkpoint=str(Path(path).resolve()),
                    iteration=int(Path(path).stem.rsplit("_", 1)[-1]), task=spec["task"],
                    reference_sha256=spec["reference_sha256"], teacher_sha256=spec["teacher_sha256"],
                    precision=spec["precision"], camera_metadata=spec["camera_metadata"])
    for key, value in expected.items():
        if result.get(key) != value:
            raise ValueError(f"Result {key} differs from the planned run/checkpoint: {run['name']}")


def evaluate_run(args, spec, teacher, protocol_hash, run, path, condition, split, selection_hash):
    import torch
    from supermimic.camera import depth_observation
    from supermimic.distillation.open_door.models import make_evaluation_runner
    from supermimic.scripts.play_policy import policy_digest
    from supermimic.tasks.open_door.evaluation import evaluate_door_sweep, summarize_door_trials

    is_teacher = run["modality"] == "teacher"
    checkpoint = teacher if is_teacher else torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    provenance = "hashed" if is_teacher else validate_student(checkpoint, run, spec)
    checkpoint_hash = sha256(path)
    target = args.output / split / run["name"] / condition / f"{path.stem}_eval.json"
    if target.exists():
        result = json.loads(target.read_text())
        check_result(result, protocol_hash)
        check_scenarios(result, spec["scenarios"][split])
        check_candidate(result, run, path, spec)
        if result.get("split") != split or result.get("condition") != condition:
            raise ValueError(f"Result has the wrong split/condition: {target}")
        if result["checkpoint_sha256"] != checkpoint_hash or result.get("selection_sha256") != selection_hash:
            raise ValueError(f"Result identity changed: {target}")
        print(f"Already evaluated: {run['name']}/{condition}/{path.name}", flush=True)
        return result
    started, trials, diagnostics = time.monotonic(), [], []
    scenarios = spec["scenarios"][split]
    for offset in range(0, len(scenarios), args.batch_size):
        batch = scenarios[offset:offset + args.batch_size]
        native = make_env(spec, teacher, batch, args.device,
                          student_checkpoint=None if is_teacher else checkpoint)
        try:
            runner, policy = (teacher_runner(teacher, args.device) if is_teacher else
                              make_evaluation_runner(native, checkpoint, args.device, condition=condition,
                                  delay_steps=spec["tactile"]["delay_steps"],
                                  shuffle_seed=spec["tactile"]["shuffle_seed"]))
            before = policy_digest(policy)
            native.reset()
            depth = depth_observation(native)
            if not bool(torch.isfinite(depth).all()) or float(depth.std()) <= 1e-6:
                raise ValueError("Depth camera produced invalid/constant frames")
            diagnostics.append(dict(min_m=float(depth.min()), max_m=float(depth.max()), std_m=float(depth.std())))
            record = (target.with_name(f"{path.stem}_batch{offset:04d}.npz") if args.record else None)
            result = evaluate_door_sweep(native, runner, batch, record=record, experiment=spec.get("experiment"),
                initialization={"require_precontact": True} if "initialization" in spec else None)
            trials.extend(result["per_trial"])
            if policy_digest(policy) != before:
                raise RuntimeError("Policy weights or normalizers changed during evaluation")
            print(f"{run['name']}/{condition}/{path.name}: {len(trials)}/{len(scenarios)} scenarios", flush=True)
        finally:
            native.close()
        del policy, runner, native
        torch.cuda.empty_cache()
    result.update(per_trial=trials, summaries={} if "initialization" in spec else summarize_door_trials(trials),
                  run_name=run["name"], modality=run["modality"], seed=run["seed"], goal_mode=run["goal_mode"],
                  split=split, condition=condition, checkpoint=str(path), checkpoint_sha256=checkpoint_hash,
                  iteration=int(path.stem.rsplit("_", 1)[-1]), protocol_sha256=protocol_hash,
                  selection_sha256=selection_hash, reference_sha256=spec["reference_sha256"],
                  teacher_sha256=spec["teacher_sha256"], task=spec["task"], precision=spec["precision"],
                  camera_metadata=spec["camera_metadata"], source_provenance=provenance,
                  training_signature=None if is_teacher else training_signature(checkpoint),
                  depth_diagnostics=diagnostics, policy_unchanged=True, batch_size=args.batch_size,
                  elapsed_seconds=time.monotonic() - started)
    atomic_write_report(target, result)
    return result


def write_initialization_report(args, spec, protocol_hash):
    files = result_files(args.output, "initialization")
    results = [json.loads(path.read_text()) for path in files]
    expected = {run["name"]: run for run in spec["runs"]}
    expected["teacher"] = dict(name="teacher", modality="teacher", seed=-1, goal_mode="full",
                               checkpoints=[spec["teacher"]])
    if len(results) != len(expected) or {row["run_name"] for row in results} != set(expected):
        raise ValueError("Initialization report requires every planned student and the teacher reference")
    for result in results:
        run = expected[result["run_name"]]
        check_result(result, protocol_hash)
        check_scenarios(result, spec["scenarios"]["initialization"])
        check_candidate(result, run, run["checkpoints"][0], spec)
        if (result["split"] != "initialization" or result["condition"] != "on"
                or result["selection_sha256"] != spec["selection_sha256"]
                or sha256(result["checkpoint"]) != result["checkpoint_sha256"]):
            raise ValueError("Initialization result does not match the frozen selected policy")
    report = report_initialization(results)
    report.update(protocol_sha256=protocol_hash, selection_sha256=spec["selection_sha256"])
    atomic_write_report(args.output / "initialization_report.json", report)
    rows = []
    for result in results:
        for trial in result["per_trial"]:
            rows.append({**{key: result[key] for key in ("run_name", "modality", "seed", "goal_mode")},
                         **{key: value for key, value in trial.items() if key != "physics"}, **trial["physics"]})
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (args.output / "initialization_trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(value) if isinstance(value, (list, dict)) else value
                         for key, value in row.items()} for row in rows)
    init_cfg = spec["initialization"]
    yaw_enabled = "id_yaw_half_width_rad" in init_cfg
    lines = ["# G1 初始化位姿偏移评测", "",
        "门物性固定为 teacher 的名义参数；D/DT 使用前一实验已选定模型，未重新选模。",
        ("水平 XY 位置偏移与绕机器人 root 的世界 Z 轴 yaw 左乘扰动；关节状态与世界线/角速度保持参考值。"
         if yaw_enabled else "仅水平 XY 位置偏移，姿态、关节和速度取对应参考帧。") +
        "历史按训练 reset 方式重复当前观测，然后自然更新。Depth 为真实当前图像。", "",
        f"位置 ID 半宽为 {init_cfg['id_half_width_m']} m，OOD 扩展半宽为 {init_cfg['ood_half_width_m']} m，"
        "至少一轴必须超出 ID 范围。训练范围依据当前环境默认（历史 checkpoint 未保存 reset_cfg）。", "",
        (f"朝向 ID 半宽 {init_cfg['id_yaw_half_width_rad']} rad；OOD 绝对偏差在 "
         f"({init_cfg['id_yaw_half_width_rad']}, {init_cfg['ood_yaw_half_width_rad']}] rad。"
         "每个位置样本分别配对零/ID/OOD朝向，位置与朝向范围单独分组，不混为一个OOD总分。"
         if yaw_enabled else "本次没有朝向扰动。"), "",
        "非首帧结果只评价剩余参考完成且最终过门。初始化已接触门/墙等无效案例单列；"
        "不能把它们当作策略失败，也不能忽略其覆盖率。单个训练 seed 不给跨训练 seed 置信区间。", "",
        "| 起点(s) | 位置范围 | 朝向范围 | 计划 | 有效 | D 成功/有效 | DT 成功/有效 | Teacher 成功/有效 |", "|---:|---|---|---:|---:|---:|---:|---:|"]
    for group in dict.fromkeys(row["group"] for row in spec["scenarios"]["initialization"]):
        parts = {}
        for result in results:
            trials = [row for row in result["per_trial"] if row["group"] == group]
            valid = [row for row in trials if row["initial_valid"]]
            parts[result["modality"]] = (sum(row["completed_and_passed"] for row in valid), len(valid))
        first = next(row for row in rows if row["group"] == group)
        planned = sum(row["group"] == group for row in spec["scenarios"]["initialization"])
        cell = lambda pair: f"{pair[0]}/{pair[1]} ({pair[0]/pair[1]:.1%})" if pair[1] else "NA (0有效)"
        lines.append(f"| {first['start_time_s']:g} | {first['offset_regime']} | {first.get('yaw_regime', 'zero')} | {planned} | {parts['D'][1]} | "
                     f"{cell(parts['D'])} | {cell(parts['DT'])} | {cell(parts['teacher'])} |")
    lines += ["", "逐例偏移、初始化接触诊断、实际首次接触时间、终止原因及剩余参考覆盖率见 initialization_trials.csv。"
              "配对比较与共同完整样本门角/身体误差见 initialization_report.json。"]
    (args.output / "initialization_report.md").write_text("\n".join(lines) + "\n")
    print(f"Saved {args.output / 'initialization_report.md'}")


def freeze_selection(args, spec, protocol_hash):
    selected = []
    for run in spec["runs"]:
        candidates = []
        for source in run["checkpoints"]:
            path = args.output / "development" / run["name"] / "on" / f"{Path(source).stem}_eval.json"
            if not path.is_file():
                raise ValueError(f"Selection requires every planned development candidate: {path}")
            result = json.loads(path.read_text())
            check_result(result, protocol_hash)
            check_scenarios(result, spec["scenarios"]["development"])
            check_candidate(result, run, source, spec)
            if sha256(source) != result["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint changed since development evaluation: {source}")
            candidates.append(result)
        chosen = select_checkpoint(candidates)
        selected.append({key: chosen[key] for key in ("run_name", "modality", "seed", "goal_mode", "checkpoint",
                         "checkpoint_sha256", "iteration", "training_signature", "selection_rule", "selection_score")})
    for goal in {row["goal_mode"] for row in selected}:
        signatures = [row["training_signature"] for row in selected if row["goal_mode"] == goal]
        if len({identity(value) for value in signatures}) != 1:
            raise ValueError("Selected students have different DAgger budgets/input configurations")
    selection = dict(protocol_sha256=protocol_hash, selected=selected,
                     rule="development/on/train_random only; holdout never used for selection")
    save_once(args.output / "selection.json", selection)
    return selection


def write_report(args, spec, protocol_hash):
    selection_path = args.output / "selection.json"
    selection = json.loads(selection_path.read_text())
    if selection["protocol_sha256"] != protocol_hash:
        raise ValueError("Selection belongs to another protocol")
    results = [json.loads(path.read_text()) for path in result_files(args.output, "holdout")]
    selected_by_name = {row["run_name"]: row for row in selection["selected"]}
    runs_by_name = {run["name"]: run for run in spec["runs"]}
    if set(selected_by_name) != set(runs_by_name):
        raise ValueError("Frozen selection does not match the planned runs")
    expected, actual = set(), set()
    for row in selection["selected"]:
        for condition in (["on"] if row["modality"] == "D" else ["on", "zero", "delay", "shuffle"]):
            expected.add((row["run_name"], condition, row["checkpoint_sha256"]))
    for result in results:
        check_result(result, protocol_hash)
        check_scenarios(result, spec["scenarios"]["holdout"])
        if result.get("selection_sha256") != sha256(selection_path):
            raise ValueError("Holdout result predates the frozen selection")
        if result["modality"] != "teacher":
            chosen = selected_by_name[result["run_name"]]
            check_candidate(result, runs_by_name[result["run_name"]], chosen["checkpoint"], spec)
            if result["training_signature"] != chosen["training_signature"]:
                raise ValueError("Holdout training metadata differs from the selected checkpoint")
            actual.add((result["run_name"], result["condition"], result["checkpoint_sha256"]))
        else:
            check_candidate(result, dict(name="teacher", modality="teacher", seed=-1, goal_mode="full"),
                            spec["teacher"], spec)
            if result["checkpoint_sha256"] != spec["teacher_sha256"] or result["condition"] != "on":
                raise ValueError("Teacher result differs from the frozen privileged reference")
    if actual != expected:
        raise ValueError(f"Holdout roster incomplete or contains unselected checkpoints: missing={expected-actual}, extra={actual-expected}")
    report = paired_report(results, spec["train_seeds"], bootstrap_samples=spec["bootstrap"]["samples"],
                           bootstrap_seed=spec["bootstrap"]["seed"])
    report.update(protocol_sha256=protocol_hash, selection_sha256=sha256(selection_path))
    atomic_write_report(args.output / "report.json", report)
    lines = ["# OpenDoor depth / tactile holdout", "",
             "D = proprio + current depth + reference goal; DT adds 10-frame counts-only tactile.", "",
             "Three training seeds are the minimum planned replication, not a power guarantee. "
             "Confidence intervals resample training seeds and shared random scenarios; diagnostic boundaries are fixed. "
             "Teacher is a privileged reference, not a guaranteed mathematical upper bound.", ""]
    for goal, comparisons in report["goal_modes"].items():
        lines += [f"## Goal: {goal}", "", "| Scenario group | D success | DT success | DT − D (percentage points; 95% CI) |",
                  "|---|---:|---:|---:|"]
        for group, stats in comparisons["DT_minus_D"]["groups"].items():
            rates = {}
            for modality in ("D", "DT"):
                per_seed = []
                for result in results:
                    if (result["modality"], result["condition"], result["goal_mode"]) != (modality, "on", goal):
                        continue
                    values = [row["completed_and_passed"] for row in result["per_trial"] if row["group"] == group]
                    per_seed.append(sum(values) / len(values))
                rates[modality] = sum(per_seed) / len(per_seed)
            effect = stats["metrics"]["completed_and_passed"]
            ci = effect["ci95"]
            interval = f"[{100*ci[0]:.2f}, {100*ci[1]:.2f}]" if ci is not None else "not estimable"
            lines.append(f"| {group} | {rates['D']:.1%} | {rates['DT']:.1%} | {100*effect['effect']:+.2f}; {interval} |")
        lines += ["", "Detailed per-seed effects, contact-window coverage and sensor interventions are in report.json; "
                  "all individual trials are in trials.csv. Continuous error comparisons are conditional on both "
                  "policies completing the relevant interval; they must be read with success and paired coverage.", ""]
    lines += ["Sensor corruptions measure dependence on the sensor and do not eliminate the model-capacity confound. "
              "Synthetic counts are not calibrated force. Separately trained side policies replicate the protocol "
              "on another contact region; they do not establish zero-shot transfer.", ""]
    (args.output / "report.md").write_text("\n".join(lines))
    rows = []
    for result in results:
        for trial in result["per_trial"]:
            rows.append({**{key: result[key] for key in ("run_name", "modality", "seed", "goal_mode", "condition")},
                         **{key: value for key, value in trial.items() if key != "physics"}, **trial["physics"]})
    with (args.output / "trials.csv").open("w", newline="") as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(value) if isinstance(value, (list, dict)) else value
                         for key, value in row.items()} for row in rows)
    print(f"Saved {args.output / 'report.md'}, report.json and trials.csv")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "development", "select", "holdout", "report",
                                          "initialization", "initialization-report"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--runs", nargs="+", help="Evaluate named runs; selection/report still require the complete roster")
    parser.add_argument("--conditions", nargs="+", choices=("on", "zero", "delay", "shuffle"),
                        help="Holdout conditions; default all applicable conditions")
    parser.add_argument("--teacher", action="store_true", help="Evaluate only the privileged teacher reference")
    parser.add_argument("--batch-size", type=int, default=32, help="Parallel worlds; lower this for limited GPU memory")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--record", action="store_true", help="Also save per-batch full trajectories")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    spec, teacher = load_protocol(args.config)
    protocol_hash = identity(spec)
    save_once(args.output / "protocol.json", spec)
    if "initialization" in spec and args.action not in ("plan", "initialization", "initialization-report"):
        raise ValueError("Use initialization/initialization-report with an initialization protocol")
    if "initialization" not in spec and args.action in ("initialization", "initialization-report"):
        raise ValueError("Initialization evaluation requires an initialization protocol")
    if args.action == "plan":
        missing = {run["name"]: [path for path in run["checkpoints"] if not Path(path).is_file()] for run in spec["runs"]}
        print(json.dumps(dict(protocol_sha256=protocol_hash, teacher=spec["teacher"],
                              scenarios={key: len(value) for key, value in spec["scenarios"].items()},
                              runs={name: dict(missing=len(paths), first_missing=paths[0] if paths else None)
                                    for name, paths in missing.items()}), ensure_ascii=False, indent=2))
        return
    if args.action == "select":
        print(json.dumps(freeze_selection(args, spec, protocol_hash), ensure_ascii=False, indent=2))
        return
    if args.action == "report":
        write_report(args, spec, protocol_hash)
        return
    if args.action == "initialization-report":
        write_initialization_report(args, spec, protocol_hash)
        return
    split, selection_hash = args.action, None
    if split == "initialization":
        selection_hash = spec["selection_sha256"]
    chosen = {run["name"]: run["checkpoints"] for run in spec["runs"]}
    if split == "holdout":
        selection_path = args.output / "selection.json"
        selection = json.loads(selection_path.read_text())
        if selection["protocol_sha256"] != protocol_hash:
            raise ValueError("Frozen selection differs from current protocol")
        selection_hash = sha256(selection_path)
        chosen = {row["run_name"]: [row["checkpoint"]] for row in selection["selected"]}
        for row in selection["selected"]:
            if sha256(row["checkpoint"]) != row["checkpoint_sha256"]:
                raise ValueError("A selected checkpoint changed after freezing")
    runs = spec["runs"]
    if args.runs:
        if set(args.runs) - {run["name"] for run in runs}:
            raise ValueError("Unknown run filter")
        runs = [run for run in runs if run["name"] in args.runs]
    if args.teacher:
        runs = [dict(name="teacher", modality="teacher", seed=-1, goal_mode="full")]
        chosen["teacher"] = [spec["teacher"]]
    for run in runs:
        for path in chosen[run["name"]]:
            if not Path(path).is_file():
                raise FileNotFoundError(f"Planned student has not been trained: {path}")
    import torch
    import supermimic.rl.models as rl_models
    previous_amp = rl_models.AMP_DTYPE
    matmul_tf32, cudnn_tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    rl_models.AMP_DTYPE = None
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        for run in runs:
            conditions = (["on"] if split in ("development", "initialization") or run["modality"] != "DT"
                          else args.conditions or ["on", "zero", "delay", "shuffle"])
            for source in chosen[run["name"]]:
                for condition in conditions:
                    evaluate_run(args, spec, teacher, protocol_hash, run, Path(source), condition, split, selection_hash)
    finally:
        rl_models.AMP_DTYPE = previous_amp
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = matmul_tf32, cudnn_tf32


if __name__ == "__main__":
    main()
