"""Train one sitting policy across the training chairs, one chair per environment.

Single GPU:
  python -m supermimic.scripts.train_sitting --split data/splits/sitting_back_references_seed0.json
Two GPUs:
  torchrun --standalone --nproc_per_node=2 -m supermimic.scripts.train_sitting --num-envs 128
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from motion_data.chair_split import load_split
from motion_data.collision import COLLISION_PROFILES, DEFAULT_CACHE_DIR
from supermimic.rl import distributed
from supermimic.tasks.sitting.rl_cfg import make_runner_cfg


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", type=Path, default=Path("data/splits/sitting_back_references_seed0.json"))
    parser.add_argument("--data-root", type=Path, help="Relocate the motion NPZ files")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--collision-profile", choices=COLLISION_PROFILES, default="default")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, help="Override the configuration seed (default 0)")
    parser.add_argument("--num-envs", type=int, help="Override parallel environments per GPU (default 128)")
    parser.add_argument("--iterations", type=int, help="Additional learner iterations, including when resuming")
    parser.add_argument("--agent-json", "--config", type=Path,
                        help="Sitting training/task JSON; flat runner overrides are also accepted")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--resume", type=Path, help="Resume a full checkpoint from this experiment")
    parser.add_argument("--check", action="store_true", help="Validate references/caches and show effective configuration without simulation")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.check and distributed.world_size() > 1:
        parser.error("--check uses one process; torchrun is for training")
    from supermimic.tasks.sitting.experiment import TASK_CONFIG_FIELDS, SittingExperimentRunner, preflight, scene_cfg
    from motion_data.chair_split import scenes

    manifest, root = load_split(args.split, args.data_root)
    agent = asdict(make_runner_cfg())
    task_values, configured_envs = {}, 128
    if args.agent_json:
        values = json.loads(args.agent_json.read_text())
        if not isinstance(values, dict):
            parser.error("Configuration must be a JSON object")
        if "training" in values or "task" in values:
            if values.keys() - {"training", "task"}:
                parser.error("Configuration must contain only training and task objects")
            overrides, task_values = values.get("training", {}), values.get("task", {})
        else:
            overrides = values
            if "contact_cfg" in overrides:
                task_values["contact_cfg"] = overrides.pop("contact_cfg")
        if not isinstance(overrides, dict) or not isinstance(task_values, dict):
            parser.error("training and task must be JSON objects")
        configured_envs = overrides.pop("num_envs", configured_envs)
        if overrides.keys() - agent.keys():
            parser.error("Configuration contains unknown training fields")
        agent.update(overrides)
    if task_values.keys() - (set(TASK_CONFIG_FIELDS) | {"contact_cfg"}):
        parser.error("Configuration contains unknown Sitting task fields")
    contact_values = task_values.pop("contact_cfg", None)
    if contact_values is not None and not isinstance(contact_values, dict):
        parser.error("contact_cfg must be a JSON object")
    args.num_envs = configured_envs if args.num_envs is None else args.num_envs
    if type(args.num_envs) is not int or args.num_envs < 1:
        parser.error("num-envs must be a positive integer")
    args.seed = agent["seed"] if args.seed is None else args.seed
    agent["seed"] = args.seed
    contact_cfg = None
    if args.resume:
        import torch
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        values = saved.get("task", {}).get("contact")
        if values:
            # Omitted contact settings retain the checkpoint's values on resume.
            contact_values = values | (contact_values or {})
        del saved
    if contact_values is not None:
        from supermimic.tasks.sitting.contacts import ContactConfig
        try:
            contact_cfg = ContactConfig(**contact_values)
        except (TypeError, ValueError) as exc:
            parser.error(str(exc))
    iterations = args.iterations if args.iterations is not None else agent["max_iterations"]
    if type(iterations) is not int or iterations < 1:
        parser.error("iterations must be a positive integer")
    if args.check:
        try:
            checked = scene_cfg(root, scenes(manifest, "train")[0], cache_dir=args.cache_dir,
                num_envs=args.num_envs, seed=args.seed, collision_profile=args.collision_profile,
                contact_cfg=contact_cfg, task_overrides=task_values)
            checked.commands["motion"].gamma = agent["gamma"]
            preflight(manifest, root, args.cache_dir, "train", args.collision_profile, contact_cfg)
        except (TypeError, ValueError) as exc:
            parser.error(str(exc))
        task = {key: value for key, value in asdict(checked.commands["motion"]).items()
                if key in TASK_CONFIG_FIELDS or key == "contact_cfg"}
        task["episode_length_s"] = checked.episode_length_s
        task["contact_sensor_maxmatch"] = checked.sim.contact_sensor_maxmatch
        print(json.dumps({"training": agent | {"num_envs": args.num_envs, "max_iterations": iterations},
                          "task": task}, indent=2))
        print(f"Validated {len(manifest['train'])} training chairs; split={manifest['fingerprint']}")
        return
    args.device = str(distributed.initialize(args.device))
    runner = None
    try:
        run_dir = args.run_dir or (args.resume.parent if args.resume else
            Path("logs/sitting") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
        if distributed.active():
            if args.run_dir or args.resume:
                distributed.assert_same(str(run_dir), "experiment output directory")
            run_dir = Path(distributed.gather_objects(str(run_dir))[0])
        occupied = run_dir.exists() and any(run_dir.iterdir()) and not args.resume
        if distributed.active():
            occupied = any(distributed.gather_objects(occupied))
        if occupied:
            parser.error("run-dir is not empty; use another directory or --resume")
        runner = SittingExperimentRunner(manifest, root, args.cache_dir, agent,
            num_envs=args.num_envs, schedule_seed=args.seed, log_dir=run_dir,
            device=args.device, collision_profile=args.collision_profile, contact_cfg=contact_cfg,
            task_overrides=task_values)
        if args.resume:
            runner.load(args.resume)
        if distributed.primary():
            run_dir.mkdir(parents=True, exist_ok=True)
            native_cfg = runner.env.unwrapped.cfg
            snapshot = {**manifest, "data_root": os.path.relpath(root, run_dir.resolve())}
            (run_dir / "split.json").write_text(json.dumps(snapshot, indent=2) + "\n")
            (run_dir / "experiment.json").write_text(json.dumps(dict(
                split_file=str(args.split.resolve()), split_fingerprint=manifest["fingerprint"],
                data_root=str(root), cache_dir=str(args.cache_dir.resolve()),
                seed=args.seed, num_envs=args.num_envs, world_size=distributed.world_size(),
                collision_profile=args.collision_profile, iterations=iterations, agent=agent,
                contact=asdict(contact_cfg) if contact_cfg is not None else None,
                task={**{key: value for key, value in asdict(runner.env.unwrapped.command_manager.get_term("motion").cfg).items()
                         if key in TASK_CONFIG_FIELDS}, "episode_length_s": native_cfg.episode_length_s,
                      "contact_sensor_maxmatch": native_cfg.sim.contact_sensor_maxmatch},
                resume=str(args.resume.resolve()) if args.resume else None), indent=2) + "\n")
            print(f"[sitting] {len(manifest['train'])} training chairs | {args.num_envs} envs/GPU "
                  f"x {distributed.world_size()} GPUs | contact_sensor_maxmatch={native_cfg.sim.contact_sensor_maxmatch} "
                  f"| logs={run_dir}", flush=True)
        runner.learn(iterations)
    finally:
        if runner is not None:
            runner.close()
        distributed.shutdown()


if __name__ == "__main__":
    main()
