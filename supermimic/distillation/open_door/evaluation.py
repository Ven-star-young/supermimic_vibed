"""Fixed door scenarios, development-only selection and paired holdout effects.

This module uses NumPy only. A training seed is a replicate; physics scenarios
are shared, crossed evaluation conditions, never independent training runs.
"""
from __future__ import annotations

import itertools
import json
import math
from numbers import Integral

import numpy as np


PHYSICS = ("mass", "damping", "hinge_friction", "stiffness", "robot_friction")
IDENTITY = ("protocol_sha256", "reference_sha256", "teacher_sha256", "precision")


def _seed(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value < 2**32:
        raise ValueError("Seeds must be integers in [0, 2**32)")
    return int(value)


def _bounds(values):
    if set(values) != set(PHYSICS):
        raise ValueError(f"Physics ranges require exactly {PHYSICS}")
    bounds = np.asarray([values[key] for key in PHYSICS], dtype=float)
    if (bounds.shape != (5, 2) or not np.isfinite(bounds).all()
            or (bounds[:, 0] < 0).any() or bounds[0, 0] <= 0
            or (bounds[:, 0] >= bounds[:, 1]).any()):
        raise ValueError("Require finite increasing physics bounds, positive mass and nonnegative other parameters")
    return bounds


def build_scenarios(protocol, split, nominal):
    """Build ID, strictly outside-training OOD, boundaries and paired interventions.

    Boundaries are diagnostic grids shared between splits. Random development
    and holdout samples have independent RNG streams; checkpoint selection uses
    development train_random only. Intervention rows intentionally share their
    base scenario's physics but have a different name and group.
    """
    train, ood = _bounds(protocol["train_ranges"]), _bounds(protocol["ood_ranges"])
    if (ood[:, 0] > train[:, 0]).any() or (ood[:, 1] < train[:, 1]).any() or np.array_equal(train, ood):
        raise ValueError("OOD bounds must contain and strictly extend training bounds")
    splits = protocol["splits"]
    if set(splits) != {"development", "holdout"} or split not in splits:
        raise ValueError("Require development and holdout splits")
    seeds = [_seed(splits[name]["seed"]) for name in ("development", "holdout")]
    if len(set(seeds)) != 2:
        raise ValueError("Development and holdout sampling seeds must differ")
    for settings in splits.values():
        count = settings["random_samples"]
        if isinstance(count, bool) or not isinstance(count, Integral) or count < 1:
            raise ValueError("Each split needs a positive integer random_samples")
    if set(nominal) != set(PHYSICS):
        raise ValueError("Nominal physics fields differ from the scenario schema")
    values = np.asarray([nominal[key] for key in PHYSICS], dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or values[0] <= 0:
        raise ValueError("Nominal physics must be finite and physical")
    if ((values < train[:, 0]) | (values > train[:, 1])).any():
        raise ValueError("Nominal physics must lie in the training range")
    settings, rows, seen = splits[split], [], set()
    rng = np.random.default_rng(_seed(settings["seed"]))

    def add(label, group, physics):
        signature = tuple(float(physics[key]) for key in PHYSICS)
        if signature in seen:
            return
        seen.add(signature)
        name = f"{split}/{label}"
        rows.append(dict(name=name, base_scenario_id=name, group=group,
                         physics=dict(zip(PHYSICS, signature)), perturbation=False))

    add("nominal", "nominal", nominal)
    include_boundaries = protocol.get("include_boundaries", True)
    include_perturbations = protocol.get("include_perturbations", True)
    if not isinstance(include_boundaries, bool) or not isinstance(include_perturbations, bool):
        raise ValueError("Scenario include flags must be boolean")
    for prefix, bounds in (("train", train), ("ood", ood)):
        for j, key in enumerate(PHYSICS if include_boundaries else ()):
            for side, value in zip(("low", "high"), bounds[j]):
                physics = {**nominal, key: float(value)}
                # A partially expanded box can have an ID boundary. Keep its
                # group honest instead of calling every expanded endpoint OOD.
                candidate = np.array([physics[k] for k in PHYSICS])
                outside = ((candidate < train[:, 0]) | (candidate > train[:, 1])).any()
                if prefix == "ood" and not outside:
                    continue
                add(f"{prefix}_{key}_{side}", f"{prefix}_one_factor", physics)
        for i, corner in enumerate(itertools.product(*bounds) if include_boundaries else ()):
            candidate = np.asarray(corner)
            if prefix == "ood" and not ((candidate < train[:, 0]) | (candidate > train[:, 1])).any():
                continue
            add(f"{prefix}_corner_{i:02d}", f"{prefix}_corners", dict(zip(PHYSICS, corner)))
        accepted = attempts = 0
        while accepted < settings["random_samples"]:
            attempts += 1
            if attempts > settings["random_samples"] * 10000:
                raise ValueError("OOD shell is too small for reliable rejection sampling; widen its bounds")
            candidate = rng.uniform(bounds[:, 0], bounds[:, 1])
            if prefix == "ood" and not ((candidate < train[:, 0]) | (candidate > train[:, 1])).any():
                continue
            previous = len(rows)
            add(f"{prefix}_random_{accepted:04d}", f"{prefix}_random", dict(zip(PHYSICS, candidate)))
            accepted += len(rows) > previous
    for row in tuple(rows):
        if include_perturbations and row["group"] in ("train_random", "ood_random"):
            rows.append({**row, "name": row["name"] + "/perturbed", "group": row["group"] + "_perturbed",
                         "physics": dict(row["physics"]), "perturbation": True})
    return rows


def build_initialization_scenarios(spec, nominal, control_dt=0.02):
    """Fixed physics, paired root XY offsets and optional yaw at RSI frames.

    The same offset samples occur at every start time. OOD samples are outside
    the ID rectangle in at least one coordinate, not merely drawn from a wider
    rectangle. Geometry validity is measured later, before any policy action;
    invalid samples stay in the planned roster and are never resampled.
    Configuring both yaw half-widths crosses each XY sample with zero, ID and
    OOD yaw. Yaw uses a separate RNG and is paired across XY regimes and times.
    Omitting both yaw fields preserves the original position-only roster.
    """
    cfg = spec["initialization"]
    fields = {"start_times_s", "id_half_width_m", "ood_half_width_m", "samples_per_regime", "seed"}
    if not fields <= set(cfg):
        raise ValueError(f"Initialization settings require {sorted(fields)}")
    if isinstance(control_dt, bool) or not math.isfinite(control_dt) or control_dt <= 0:
        raise ValueError("control_dt must be finite and positive")
    times = np.asarray(cfg["start_times_s"], dtype=float)
    if (times.ndim != 1 or not len(times) or not np.isfinite(times).all()
            or (times < 0).any() or (np.diff(times) <= 0).any()):
        raise ValueError("Start times must be finite, nonnegative, strictly increasing")
    steps = times / control_dt
    if not np.allclose(steps, np.rint(steps), rtol=0, atol=1e-7):
        raise ValueError("Start times must align exactly with the control clock")
    frames = np.rint(steps).astype(np.int64)
    widths = np.asarray([cfg["id_half_width_m"], cfg["ood_half_width_m"]], dtype=float)
    if widths.shape != (2, 2) or not np.isfinite(widths).all() or (widths <= 0).any():
        raise ValueError("ID/OOD half-widths need two finite positive XY values")
    inside, outside = widths
    if (outside < inside).any() or not (outside > inside).any():
        raise ValueError("OOD half-widths must contain and strictly extend the ID rectangle")
    count = cfg["samples_per_regime"]
    if isinstance(count, bool) or not isinstance(count, Integral) or count < 1:
        raise ValueError("samples_per_regime must be a positive integer")
    yaw_fields = {"id_yaw_half_width_rad", "ood_yaw_half_width_rad"}
    yaw_enabled = bool(yaw_fields & cfg.keys())
    if yaw_enabled:
        if not yaw_fields <= cfg.keys():
            raise ValueError("Initialization yaw requires both ID and OOD half-widths")
        yaw_inside = _number(cfg["id_yaw_half_width_rad"], "id_yaw_half_width_rad")
        yaw_outside = _number(cfg["ood_yaw_half_width_rad"], "ood_yaw_half_width_rad")
        if not 0 < yaw_inside < yaw_outside:
            raise ValueError("Yaw half-widths must be positive and OOD must strictly exceed ID")
    if set(nominal) != set(PHYSICS):
        raise ValueError("Nominal physics fields differ from the scenario schema")
    physics = {key: float(nominal[key]) for key in PHYSICS}
    if not all(math.isfinite(value) and value >= 0 for value in physics.values()) or physics["mass"] <= 0:
        raise ValueError("Nominal physics must be finite and physical")
    rng = np.random.default_rng(_seed(cfg["seed"]))
    offsets = [("nominal", "nominal", [0., 0., 0.])]
    seen = {(0., 0.)}
    for regime, bounds in (("id", inside), ("ood", outside)):
        accepted = attempts = 0
        while accepted < count:
            attempts += 1
            if attempts > count * 10000:
                raise ValueError("OOD position shell is too small; widen its bounds")
            xy = rng.uniform(-bounds, bounds)
            if regime == "ood" and not (np.abs(xy) > inside).any():
                continue
            point = tuple(float(value) for value in xy)
            if point in seen:
                continue
            seen.add(point)
            offsets.append((regime, f"{regime}_{accepted:04d}", [*point, 0.]))
            accepted += 1
    if yaw_enabled:
        # This stream never consumes the position RNG. Each sample index has
        # the same yaw in both XY regimes and at every reference start time.
        yaw_rng = np.random.default_rng(np.random.SeedSequence([_seed(cfg["seed"]), 1]))
        yaw_offsets = {
            "zero": np.zeros(count),
            "id": yaw_rng.uniform(-yaw_inside, yaw_inside, count),
            "ood": yaw_rng.uniform(np.nextafter(yaw_inside, yaw_outside), yaw_outside, count)
                   * yaw_rng.choice([-1., 1.], count),
        }
    rows = []
    for time_s, frame in zip(times, frames):
        for regime, sample_id, offset in offsets:
            yaw_regimes = (("zero",) if regime == "nominal" else ("zero", "id", "ood")) if yaw_enabled else (None,)
            for yaw_regime in yaw_regimes:
                group = f"t{int(frame):04d}_{regime}"
                if yaw_enabled:
                    group += f"_yaw_{yaw_regime}"
                name = f"{group}/{sample_id}"
                row = dict(name=name, base_scenario_id=name, group=group, physics=dict(physics),
                           perturbation=False, initial_frame=int(frame), start_time_s=float(time_s),
                           initial_offset_world_m=list(offset), offset_regime=regime, sample_id=sample_id)
                if yaw_enabled:
                    sample_index = 0 if regime == "nominal" else int(sample_id.rsplit("_", 1)[1])
                    row.update(initial_yaw_offset_rad=float(yaw_offsets[yaw_regime][sample_index]),
                               yaw_regime=yaw_regime)
                rows.append(row)
    return rows


def _canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _scenario_table(result):
    table = {}
    for row in result["per_trial"]:
        name = row["name"]
        if name in table:
            raise ValueError(f"Duplicate scenario {name}")
        if not isinstance(row.get("perturbation"), bool):
            raise ValueError("Every trial must identify whether intervention was planned")
        table[name] = {key: row[key] for key in ("group", "physics", "perturbation", "base_scenario_id")}
    if not table:
        raise ValueError("Result has no trials")
    return table


def _consistent(results, keys):
    for key in keys:
        if any(key not in row or row[key] is None for row in results):
            raise ValueError(f"Missing result identity: {key}")
        if len({_canonical(row[key]) for row in results}) != 1:
            raise ValueError(f"Incompatible result identity: {key}")
    if len({_canonical(_scenario_table(row)) for row in results}) != 1:
        raise ValueError("Results do not use the same complete scenario table")


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Expected finite metric {name}")
    return float(value)


def _flag(row, name):
    value = row[name]
    if not isinstance(value, bool):
        raise ValueError(f"Expected boolean metric {name}")
    return value


def select_checkpoint(results):
    """Rank one run's checkpoints on untouched development ID random scenarios."""
    results = list(results)
    if not results or any(row.get("split") != "development" or row.get("condition") != "on" for row in results):
        raise ValueError("Checkpoint selection requires development/on results only")
    _consistent(results, (*IDENTITY, "run_name", "modality", "seed", "goal_mode", "training_signature"))
    if len({row["checkpoint_sha256"] for row in results}) != len(results):
        raise ValueError("Duplicate checkpoint candidates")

    def score(result):
        rows = [row for row in result["per_trial"] if row["group"] == "train_random" and not row["perturbation"]]
        if not rows:
            raise ValueError("Development selection needs unperturbed train_random scenarios")
        completed = [row for row in rows if _flag(row, "reference_completed")]
        n = len(rows)
        # No survivor RMSE is not zero error. The first three criteria fully
        # precede these tie breakers, so all-failed models still rank honestly.
        error = lambda key: sum(_number(row[key], key) for row in completed) / len(completed) if completed else math.inf
        return (sum(_flag(row, "completed_and_passed") for row in rows) / n,
                len(completed) / n, sum(_number(row["reference_fraction"], "reference_fraction") for row in rows) / n,
                -error("door_angle_rmse_rad"), -error("body_mpjpe_m"), -int(result["iteration"]))

    chosen = max(sorted(results, key=lambda row: row["checkpoint"]), key=score)
    ranking = score(chosen)
    return dict(chosen, selection_score={
        "completed_and_passed_rate": ranking[0], "reference_completed_rate": ranking[1],
        "mean_reference_fraction": ranking[2],
        "completed_only_door_angle_rmse_rad": -ranking[3] if math.isfinite(ranking[3]) else None,
        "completed_only_body_mpjpe_m": -ranking[4] if math.isfinite(ranking[4]) else None,
        "iteration": chosen["iteration"]},
        selection_rule="development/on/train_random only; maximize joint success, completion, coverage, then minimize completed-only door RMSE, body MPJPE, iteration")


def _effect(a, b, eligible, seeds, rng, samples, random_scenarios):
    """Average paired differences within each seed, then weight seeds equally."""
    delta = np.where(eligible, a - b, np.nan)
    counts = eligible.sum(axis=1)

    def seed_means(values):
        finite = np.isfinite(values)
        return np.divide(np.where(finite, values, 0).sum(axis=-1), finite.sum(axis=-1),
                         out=np.full(values.shape[:-1], np.nan), where=finite.sum(axis=-1) > 0)

    means = seed_means(delta)
    valid_seeds = np.isfinite(means)
    effect = float(means[valid_seeds].mean()) if valid_seeds.any() else None
    draws = []
    n_seeds, n_scenarios = delta.shape
    for _ in range(samples):
        seed_ids = rng.integers(n_seeds, size=n_seeds)
        scenario_ids = rng.integers(n_scenarios, size=n_scenarios) if random_scenarios else np.arange(n_scenarios)
        # The same scenario draw is shared by every resampled training seed.
        boot = seed_means(delta[seed_ids][:, scenario_ids])
        if np.isfinite(boot).all():
            draws.append(float(boot.mean()))
    ci = np.quantile(draws, [0.025, 0.975]).tolist() if len(draws) == samples and n_seeds >= 3 else None
    return dict(effect=effect, ci95=ci, valid_bootstrap_samples=len(draws), bootstrap_samples=samples,
                planned_pairs=int(delta.size), eligible_pairs=int(eligible.sum()),
                paired_coverage=float(eligible.mean()), eligible_training_seeds=int(valid_seeds.sum()),
                per_seed=[dict(seed=seed, effect=float(value) if math.isfinite(value) else None,
                               eligible_pairs=int(count), planned_pairs=n_scenarios)
                          for seed, value, count in zip(seeds, means, counts)])


def paired_report(results, expected_seeds, bootstrap_samples=2000, bootstrap_seed=0):
    """Report DT-on minus D-on and DT corruptions minus DT-on, separately by goal.

    Success uses every planned scenario. Continuous tracking metrics use pairs
    where both policies completed their relevant window, with coverage shown.
    Recovery time is conditional on both policies recovering; its missing values
    are never converted to zero. Teacher is descriptive, not a paired baseline.
    """
    seeds = [_seed(seed) for seed in expected_seeds]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Expected training seeds must be nonempty and distinct")
    if isinstance(bootstrap_samples, bool) or not isinstance(bootstrap_samples, Integral) or bootstrap_samples < 100:
        raise ValueError("Use at least 100 bootstrap samples")
    rng = np.random.default_rng(_seed(bootstrap_seed))
    results = list(results)
    if not results or any(row.get("split") != "holdout" for row in results):
        raise ValueError("Paired reporting accepts holdout results only")
    students = [row for row in results if row.get("modality") != "teacher"]
    if not students:
        raise ValueError("No student results")
    # Separate tasks/references must be separate invocations, never aggregate.
    _consistent(results, (*IDENTITY, "task", "selection_sha256"))
    if any(row.get("modality") not in ("D", "DT") or row.get("goal_mode") not in ("full", "no_door")
           or row.get("condition") not in ("on", "zero", "delay", "shuffle") for row in students):
        raise ValueError("Unknown modality, goal mode or sensor condition")
    groups = list(dict.fromkeys(row["group"] for row in students[0]["per_trial"]))
    planned = _scenario_table(students[0])
    sections = {}
    for goal in sorted({row["goal_mode"] for row in students}):
        subset = [row for row in students if row["goal_mode"] == goal]
        _consistent(subset, ("training_signature", "camera_metadata"))
        indexed = {}
        for row in subset:
            key = (row["modality"], row["seed"], row["condition"])
            if row["seed"] not in seeds or key in indexed:
                raise ValueError("Duplicate or unplanned training-seed result")
            if row["modality"] == "D" and row["condition"] != "on":
                raise ValueError("Tactile corruption does not apply to D-only students")
            indexed[key] = row
        # A sensor intervention must use the selected DT-on policy, not another
        # checkpoint that happens to have the same modality and training seed.
        for seed in seeds:
            variants = [row for key, row in indexed.items() if key[:2] == ("DT", seed)]
            if len({row["checkpoint_sha256"] for row in variants}) > 1:
                raise ValueError("Tactile ablations use different checkpoints")
        comparisons = {}
        pairs = [("DT_minus_D", ("DT", "on"), ("D", "on"))]
        pairs += [(f"DT_{condition}_minus_on", ("DT", condition), ("DT", "on"))
                  for condition in ("zero", "delay", "shuffle")]
        for name, treatment, control in pairs:
            matched = [seed for seed in seeds if (treatment[0], seed, treatment[1]) in indexed
                       and (control[0], seed, control[1]) in indexed]
            missing = [seed for seed in seeds if seed not in matched]
            item = dict(expected_training_seeds=seeds, matched_training_seeds=matched,
                        missing_training_seeds=missing, exploratory=bool(missing or len(matched) < 3), groups={})
            comparisons[name] = item
            if not matched:
                continue
            a_results = [indexed[(treatment[0], seed, treatment[1])] for seed in matched]
            b_results = [indexed[(control[0], seed, control[1])] for seed in matched]
            lookup = [{row["name"]: row for row in result["per_trial"]} for result in a_results + b_results]
            for group in groups:
                names = [key for key, row in planned.items() if row["group"] == group]
                a_rows = [[lookup[i][key] for key in names] for i in range(len(matched))]
                b_rows = [[lookup[len(matched) + i][key] for key in names] for i in range(len(matched))]
                flat = [row for rows in a_rows + b_rows for row in rows]
                metrics = {}
                definitions = {
                    "completed_and_passed": "all", "reference_completed": "all",
                    "door_angle_rmse_rad": "episode", "body_mpjpe_m": "episode",
                    "door_peak_abs_error_rad": "episode", "action_rate_rms_per_s": "episode",
                    "contact_window_door_angle_rmse_rad": "window",
                    "contact_window_door_angle_max_error_rad": "window",
                    "contact_window_door_peak_abs_error_rad": "window",
                    "contact_window_action_rate_rms_per_s": "window",
                    "allowed_contact_substep_rate": "episode", "forbidden_door_substep_rate": "episode",
                    "contact_window_allowed_substep_rate": "window", "contact_window_forbidden_substep_rate": "window",
                    "recovered": "perturbed", "perturbation_applied": "perturbed",
                    "recovery_eligible": "perturbed", "recovered_and_passed": "perturbed",
                    "recovery_time_s": "recovered",
                }
                for metric, scope in definitions.items():
                    present = [metric in row for row in flat]
                    if not any(present):
                        continue
                    if not all(present):
                        raise ValueError(f"Metric schema differs across paired results: {metric}")
                    if scope in ("perturbed", "recovered") and not all(row["perturbation"] for row in flat):
                        continue

                    def value(row):
                        if scope in ("all", "perturbed"):
                            return float(_flag(row, metric))
                        return np.nan if row[metric] is None else _number(row[metric], metric)

                    a = np.array([[value(row) for row in rows] for rows in a_rows])
                    b = np.array([[value(row) for row in rows] for rows in b_rows])
                    eligible = np.isfinite(a) & np.isfinite(b)
                    if scope in ("all", "perturbed") and not eligible.all():
                        raise ValueError("Binary outcomes must cover every planned scenario")

                    def complete(row):
                        if scope == "episode":
                            return _flag(row, "reference_completed")
                        if scope == "window":
                            return _number(row["contact_window_coverage"], "contact_window_coverage") >= 1 - 1e-6
                        if scope == "recovered":
                            return _flag(row, "recovered")
                        return True

                    eligible &= np.array([[complete(a_row) and complete(b_row) for a_row, b_row in zip(ar, br)]
                                          for ar, br in zip(a_rows, b_rows)])
                    effect = _effect(a, b, eligible, matched, rng, bootstrap_samples, "random" in group)
                    if missing:
                        effect["ci95"] = None
                    effect["scope"] = scope
                    effect["direction"] = "treatment minus control; positive favors treatment only for success/recovery rates"
                    metrics[metric] = effect
                item["groups"][group] = dict(scenarios_per_seed=len(names), metrics=metrics)
        sections[goal] = comparisons
    teachers = [dict(checkpoint=row["checkpoint"], checkpoint_sha256=row["checkpoint_sha256"],
                     condition=row["condition"], summaries=row.get("summaries", {}))
                for row in results if row.get("modality") == "teacher"]
    return dict(schema_version=1, task=students[0]["task"], goal_modes=sections,
                teacher_references=teachers, expected_training_seeds=seeds,
                inference="Paired crossed bootstrap: training seeds resampled, shared random-scenario columns resampled once per draw; fixed nominal/boundary grids resample training seeds only. No frame-level replicates.",
                limitations="Three training seeds give limited uncertainty resolution. Conditional continuous errors describe joint survivors; consult paired coverage and unconditional success. Test-time tactile corruption tests policy dependence, not matched model capacity.")


def report_initialization(results):
    """Describe one frozen D/DT pair by time, XY and optional yaw, without CI.

    Invalid initial geometry is not a policy failure. We show both successes per
    planned case (a conservative coverage measure) and success among valid
    initializations. Paired errors use only jointly completed valid episodes.
    """
    results = list(results)
    if not results:
        raise ValueError("No initialization results")
    _consistent(results, (*IDENTITY, "task", "selection_sha256", "camera_metadata"))
    indexed = {}
    for result in results:
        modality = result.get("modality")
        if modality not in ("D", "DT", "teacher") or modality in indexed:
            raise ValueError("Initialization report expects one D, one DT and optionally one teacher")
        if result.get("condition") != "on":
            raise ValueError("Initialization robustness uses real sensor inputs only")
        indexed[modality] = result
    if not {"D", "DT"} <= indexed.keys():
        raise ValueError("Initialization report requires both frozen student policies")
    students = [indexed["D"], indexed["DT"]]
    _consistent(students, ("seed", "goal_mode", "training_signature"))
    seed = _seed(students[0]["seed"])
    if students[0]["goal_mode"] not in ("full", "no_door"):
        raise ValueError("Unknown student goal mode")
    init_fields = ("name", "group", "physics", "perturbation", "base_scenario_id", "initial_frame",
                   "start_time_s", "initial_offset_world_m", "offset_regime", "sample_id")
    yaw_fields = ("initial_yaw_offset_rad", "yaw_regime")
    yaw_enabled = any(key in row for result in results for row in result["per_trial"] for key in yaw_fields)
    if yaw_enabled:
        init_fields += yaw_fields
    tables, validity, reasons = [], [], []
    for result in results:
        table, valid, why = {}, {}, {}
        for row in result["per_trial"]:
            name = row["name"]
            if yaw_enabled:
                if any(key not in row for key in yaw_fields):
                    raise ValueError("Every yaw scenario requires the complete yaw metadata")
                yaw = _number(row["initial_yaw_offset_rad"], "initial_yaw_offset_rad")
                if row["yaw_regime"] not in ("zero", "id", "ood"):
                    raise ValueError("Unexpected initialization yaw regime")
                if row["yaw_regime"] == "zero" and yaw != 0:
                    raise ValueError("Zero-yaw scenarios must have exactly zero yaw offset")
                if row["offset_regime"] == "nominal" and row["yaw_regime"] != "zero":
                    raise ValueError("Nominal initialization requires zero yaw")
            table[name] = {key: row[key] for key in init_fields}
            if row["perturbation"] or row["offset_regime"] not in ("nominal", "id", "ood"):
                raise ValueError("Unexpected initialization scenario type")
            valid[name] = _flag(row, "initial_valid")
            why[name] = row["initial_invalid_reasons"]
            if not isinstance(why[name], list) or any(not isinstance(reason, str) for reason in why[name]):
                raise ValueError("Initial invalid reasons must be a list of strings")
            if valid[name] == bool(why[name]):
                raise ValueError("Initial validity and invalid reasons contradict each other")
            if not valid[name] and (row.get("completed_and_passed") or row.get("reference_completed")):
                raise ValueError("Invalid initialization cannot count as policy success")
            if valid[name]:
                if _flag(row, "completed_and_passed") and not _flag(row, "reference_completed"):
                    raise ValueError("Joint success requires reference completion")
        tables.append(table)
        validity.append(valid)
        reasons.append(why)
    if len({_canonical(table) for table in tables}) != 1:
        raise ValueError("Policies did not receive exactly the same initialization table")
    if len({_canonical(mask) for mask in validity}) != 1 or len({_canonical(why) for why in reasons}) != 1:
        raise ValueError("Initial geometry validity differs across policies")
    if len({_canonical(row["physics"]) for row in results[0]["per_trial"]}) != 1:
        raise ValueError("Initialization evaluation must keep door physics fixed")
    lookup = {modality: {row["name"]: row for row in result["per_trial"]}
              for modality, result in indexed.items()}
    first_rows = results[0]["per_trial"]
    group_names = list(dict.fromkeys(row["group"] for row in first_rows))
    yaw_zero = {}
    if yaw_enabled:
        for row in first_rows:
            if row["yaw_regime"] == "zero":
                key = (row["initial_frame"], row["offset_regime"], row["sample_id"])
                if key in yaw_zero:
                    raise ValueError("Duplicate matched zero-yaw initialization")
                yaw_zero[key] = row
    groups = {}
    error_metrics = ("door_angle_rmse_rad", "body_mpjpe_m", "root_position_rmse_m",
                     "door_peak_abs_error_rad", "action_rate_rms_per_s",
                     "allowed_contact_substep_rate", "forbidden_door_substep_rate")

    def mean(rows, key):
        values = [row[key] for row in rows if row.get(key) is not None]
        return sum(_number(value, key) for value in values) / len(values) if values else None

    for group in group_names:
        planned = [row for row in first_rows if row["group"] == group]
        names = [row["name"] for row in planned]
        phase_keys = ("initial_frame", "start_time_s", "offset_regime")
        if yaw_enabled:
            phase_keys += ("yaw_regime",)
        if any(len({_canonical(row[key]) for row in planned}) != 1 for key in phase_keys):
            raise ValueError("A group must have one start time and one offset/yaw regime")
        valid_names = [name for name in names if validity[0][name]]
        invalid_reasons = {}
        for name in names:
            for reason in reasons[0][name]:
                invalid_reasons[reason] = invalid_reasons.get(reason, 0) + 1
        item = dict(**{key: planned[0][key] for key in phase_keys}, planned_trials=len(names),
                    valid_initializations=len(valid_names), invalid_initializations=len(names) - len(valid_names),
                    valid_initialization_fraction=len(valid_names) / len(names),
                    invalid_reasons=invalid_reasons, policies={})
        for modality, result in indexed.items():
            rows = [lookup[modality][name] for name in valid_names]
            completed = [row for row in rows if _flag(row, "reference_completed")]
            successes = sum(_flag(row, "completed_and_passed") for row in rows)
            contact = [row for row in rows if row.get("first_door_contact_time_s") is not None]
            item["policies"][result["run_name"]] = dict(
                modality=modality, checkpoint=result["checkpoint"], checkpoint_sha256=result["checkpoint_sha256"],
                successes=successes, policy_failures=len(rows) - successes,
                valid_success_rate=successes / len(rows) if rows else None,
                planned_success_rate=successes / len(names),
                reference_completed=len(completed),
                valid_reference_completed_rate=len(completed) / len(rows) if rows else None,
                mean_remaining_reference_fraction=mean(rows, "reference_fraction"),
                made_door_contact=len(contact), contact_rate=len(contact) / len(rows) if rows else None,
                mean_first_door_contact_time_s=mean(contact, "first_door_contact_time_s"),
                completed_only={key: mean(completed, key) for key in error_metrics})
        paired_complete = [name for name in valid_names
                           if _flag(lookup["D"][name], "reference_completed")
                           and _flag(lookup["DT"][name], "reference_completed")]
        d_only = sum(_flag(lookup["D"][name], "completed_and_passed")
                     and not _flag(lookup["DT"][name], "completed_and_passed") for name in valid_names)
        dt_only = sum(_flag(lookup["DT"][name], "completed_and_passed")
                      and not _flag(lookup["D"][name], "completed_and_passed") for name in valid_names)
        metrics = {}
        for key in error_metrics:
            pairs = [(lookup["D"][name].get(key), lookup["DT"][name].get(key)) for name in paired_complete]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            if not pairs:
                metrics[key] = dict(D=None, DT=None, effect=None, eligible_pairs=0)
            else:
                d_value = sum(_number(a, key) for a, _ in pairs) / len(pairs)
                dt_value = sum(_number(b, key) for _, b in pairs) / len(pairs)
                metrics[key] = dict(D=d_value, DT=dt_value, effect=dt_value - d_value, eligible_pairs=len(pairs))
        item["DT_minus_D"] = dict(valid_pairs=len(valid_names), planned_pairs=len(names),
                                   DT_only_successes=dt_only, D_only_successes=d_only,
                                   valid_success_rate_difference=(dt_only - d_only) / len(valid_names) if valid_names else None,
                                   planned_success_rate_difference=(dt_only - d_only) / len(names),
                                   jointly_completed=len(paired_complete),
                                   joint_completion_coverage=len(paired_complete) / len(valid_names) if valid_names else None,
                                   common_completed_metrics=metrics, ci95=None)
        if yaw_enabled and planned[0]["yaw_regime"] != "zero":
            pairs = []
            for row in planned:
                zero = yaw_zero.get((row["initial_frame"], row["offset_regime"], row["sample_id"]))
                if zero is None or any(_canonical(row[key]) != _canonical(zero[key])
                                       for key in ("start_time_s", "initial_offset_world_m")):
                    raise ValueError("Yaw comparison requires a matched zero-yaw case with identical time and XY")
                if validity[0][row["name"]] and validity[0][zero["name"]]:
                    pairs.append((row["name"], zero["name"]))
            item["yaw_minus_zero"] = dict(
                planned_pairs=len(names), valid_pairs=len(pairs), paired_valid_coverage=len(pairs) / len(names),
                policies={result["run_name"]: dict(
                    modality=modality,
                    valid_success_rate_difference=sum(
                        int(_flag(lookup[modality][name], "completed_and_passed"))
                        - int(_flag(lookup[modality][zero], "completed_and_passed"))
                        for name, zero in pairs) / len(pairs) if pairs else None)
                    for modality, result in indexed.items()})
        groups[group] = item
    return dict(schema_version=2 if yaw_enabled else 1,
                experiment="fixed_door_initial_position_yaw_noise" if yaw_enabled else "fixed_door_initial_position_noise",
                task=results[0]["task"],
                training_seeds=[seed], goal_mode=students[0]["goal_mode"], exploratory=True, groups=groups,
                denominator="Invalid initial geometry is reported separately, not as policy failure. Planned success is successes/planned including unevaluable cases; valid success is successes/valid initializations.",
                completion="Completing the remaining reference and passing the door from a selected start frame; not a claim of executing the full reference from frame zero.",
                limitations="One frozen training-seed pair; no across-training-seed confidence interval. Start times and ID/OOD offset regimes are reported separately. Continuous errors describe common completed episodes, not all attempted initializations."
                            + (" Yaw regimes are separate; same-policy yaw-minus-zero success differences use only paired valid initializations with identical time and XY." if yaw_enabled else ""))
