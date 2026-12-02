"""Prepare exact 50 Hz sitting contact labels and differentiable chair SDFs.

uv run --extra motion python tools/prepare_sitting_contacts.py \
    --split-manifest data/splits/sitting_back_references_seed0.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from motion_data.collision import COLLISION_PROFILES, DEFAULT_CACHE_DIR
from supermimic.tasks.sitting.contacts import ContactConfig, GROUP_NAMES, load_reference_contacts, prepare_reference_contacts


def _prepare(path, cfg, profile, overwrite):
    import torch
    torch.set_num_threads(1)
    target, sdf = prepare_reference_contacts(path, cfg, profile, overwrite=overwrite)
    labels, metadata = load_reference_contacts(path, cfg, profile)
    return dict(source=str(path), cache=str(target), sdf=str(sdf), frames=len(labels),
                active_groups=[name for name, active in zip(GROUP_NAMES, metadata["active_groups"]) if active],
                group_contact_frames=labels.sum(0).astype(int).tolist(),
                min_distance_m=float(metadata["signed_distances"].min()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motion", nargs="?", type=Path)
    parser.add_argument("--split-manifest", "--split", type=Path)
    parser.add_argument("--agent-json", type=Path, help="Sitting training JSON containing contact_cfg")
    parser.add_argument("--partition", choices=("train", "test", "all"), default="all")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--collision-cache-dir", type=Path)
    parser.add_argument("--profile", choices=COLLISION_PROFILES, default="default")
    parser.add_argument("--reference-distance", type=float)
    parser.add_argument("--sdf-resolution", type=float)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true", help="Regenerate caches, including stale entries")
    args = parser.parse_args()
    if (args.motion is None) == (args.split_manifest is None):
        parser.error("Provide either motion or --split-manifest")
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers and limit must be positive")
    fingerprint = None
    if args.split_manifest:
        from motion_data.chair_split import load_split, scenes, verify_files
        manifest, root = load_split(args.split_manifest, args.data_root)
        partitions = ("train", "test") if args.partition == "all" else (args.partition,)
        for partition in partitions:
            verify_files(manifest, root, partition)
        files = [root / clip["path"] for partition in partitions for scene in scenes(manifest, partition) for clip in scene["clips"]]
        fingerprint = manifest["fingerprint"]
    else:
        files = sorted(args.motion.glob("*.npz")) if args.motion.is_dir() else [args.motion]
    files = list(dict.fromkeys(files))[:args.limit]
    if not files or any(not path.is_file() for path in files):
        parser.error("No valid motion NPZ files selected")
    options = {}
    if args.agent_json:
        values = json.loads(args.agent_json.read_text())
        task = values.get("task", values) if isinstance(values, dict) else None
        if not isinstance(task, dict) or not isinstance(task.get("contact_cfg"), dict):
            parser.error("agent-json must contain task.contact_cfg")
        options = task["contact_cfg"]
    for field in ("cache_dir", "collision_cache_dir", "reference_distance", "sdf_resolution"):
        value = getattr(args, field)
        if value is not None:
            options[field] = str(value) if isinstance(value, Path) else value
    cfg = ContactConfig(**options)
    cache_dir = Path(cfg.cache_dir)
    records, failed = [], []
    print(f"Preparing {len(files)} references at 50 Hz, {len(GROUP_NAMES)} groups, profile={args.profile}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = {pool.submit(_prepare, path, cfg, args.profile, args.overwrite): path for path in files}
        for future in as_completed(pending):
            path = pending[future]
            try:
                record = future.result()
                records.append(record)
                print(f"[{len(records)}/{len(files)}] {path.name}: {record['frames']} frames, "
                      f"active={','.join(record['active_groups'])}, min={record['min_distance_m']:.4f}m", flush=True)
            except Exception as exc:
                failed.append(dict(source=str(path), error=str(exc)))
                print(f"FAILED {path.name}: {exc}", file=sys.stderr, flush=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    summary = dict(group_names=list(GROUP_NAMES), control_hz=50, collision_profile=args.profile,
                   reference_distance=cfg.reference_distance, split_fingerprint=fingerprint,
                   partition=args.partition, limit=args.limit,
                   records=sorted(records, key=lambda record: record["source"]), failures=failed)
    (cache_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Prepared {len(records)}, failed {len(failed)} -> {cache_dir}", flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
