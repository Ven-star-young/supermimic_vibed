"""Measured door-contact diagnostics, independent of training task heads."""

import torch


def _rotation_error_sq(actual, reference):
    """SO(3) geodesic error without the training loss's nonzero clamp floor."""
    relative = actual.transpose(-1, -2) @ reference
    sine = torch.linalg.vector_norm(torch.stack((
        relative[..., 2, 1] - relative[..., 1, 2],
        relative[..., 0, 2] - relative[..., 2, 0],
        relative[..., 1, 0] - relative[..., 0, 1]), -1), dim=-1) / 2
    cosine = (relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return torch.atan2(sine, cosine).square()


def summarize_door_trials(trials):
    """Equal weight per physical scenario; report survivor-only errors separately."""
    errors = ("door_angle_mae_rad", "door_angle_rmse_rad", "door_angle_max_error_rad",
              "door_peak_rad", "door_peak_error_rad", "door_peak_abs_error_rad",
              "root_position_rmse_m", "root_rotation_rmse_rad", "joint_position_rmse_rad",
              "body_mpjpe_m", "body_rotation_rmse_rad")

    def summary(rows):
        planned, invalid = len(rows), sum(not row.get("initial_valid", True) for row in rows)
        rows = [row for row in rows if row.get("initial_valid", True)]
        def means(values):
            return {key: sum(row[key] for row in values) / len(values) if values else None
                    for key in errors}
        completed = [row for row in rows if row["reference_completed"]]
        result = dict(n_trials=len(rows), n_reference_completed=len(completed),
                    **{key + "_rate": sum(row[key] for row in rows) / len(rows) if rows else None
                       for key in ("reference_completed", "terminated", "truncated_early",
                                   "root_crossed", "passed_door", "passed_door_at_end",
                                   "completed_and_passed")},
                    mean_reference_fraction=sum(row["reference_fraction"] for row in rows) / len(rows)
                    if rows else None,
                    mean_norm_return=sum(row["norm_return"] for row in rows) / len(rows) if rows else None,
                    executed_prefix=means(rows), completed_only=means(completed))
        if invalid or any("initial_valid" in row for row in rows):
            result.update(n_planned_trials=planned, n_invalid_initializations=invalid,
                          initialization_valid_rate=(planned - invalid) / planned if planned else None,
                          success_denominator="valid initializations; invalid cases reported separately")
        return result

    return {"all": summary(trials), **{
        group: summary([row for row in trials if row["group"] == group])
        for group in dict.fromkeys(row["group"] for row in trials)}}


@torch.no_grad()
def evaluate_door_sweep(native, runner, scenarios, record=None, clearance_margin_m=0.02, *, experiment=None,
                        initialization=None):
    """Run the legacy sweep, optionally measuring contact and perturbation recovery.

    ``experiment`` defines a reference-time contact window and a single signed
    hinge velocity increment. Only scenarios with ``perturbation=True`` receive
    the increment; these remain in the recovery denominator if they fail early.
    """
    if initialization is not None and experiment is not None:
        raise ValueError("Initialization sweeps and dynamic perturbations are separate experiments")
    contacts = None
    if experiment is not None or initialization is not None:
        if native.command_manager.get_term("motion").task.name == "g1_open_door_side":
            from ..open_door_side.evaluation import SideDoorContactMetrics
            contacts = SideDoorContactMetrics(native)
        else:
            contacts = DoorContactMetrics(native)
    try:
        return _evaluate_door_sweep(native, runner, scenarios, record, clearance_margin_m,
                                    experiment, contacts, initialization)
    finally:
        if contacts is not None:
            contacts.close()


def _evaluate_door_sweep(native, runner, scenarios, record, clearance_margin_m, experiment, contacts,
                         initialization=None):
    """Score one full reference under one fixed physical scenario per world.

    The caller installs scenario physics in reset events. Finished worlds are
    reset only to satisfy mjlab's manual-reset contract; their terminal values
    remain frozen and subsequent states never contribute to scores or records.
    Passage requires a directional pelvis crossing inside the actual wall
    opening, then every robot interaction geom's bounding sphere clearing the
    back of both walls. This is conservative, unlike sampled surface points.
    """
    import json
    import math
    from pathlib import Path

    import numpy as np

    command = native.command_manager.get_term("motion")
    motion, model, data = command.motion, native.sim.mj_model, native.sim.data
    n, device = native.num_envs, native.device
    if native.cfg.auto_reset or not command.cfg.play:
        raise ValueError("Door sweep requires auto_reset=False and play=True (fixed robot, no noise)")
    if len(motion.names) != 1 or len(scenarios) != n:
        raise ValueError("Door sweep requires a single reference and one scenario per world")
    if not math.isfinite(clearance_margin_m) or clearance_margin_m < 0:
        raise ValueError("Passage clearance margin must be finite and nonnegative")
    ids = torch.arange(n, device=device)
    start, end = int(motion.clip_start[0]), int(motion.clip_end[0])
    initial_frames = torch.full_like(ids, start)
    initial_yaw_offsets = None
    if initialization is not None:
        if set(initialization) != {"require_precontact"} or type(initialization["require_precontact"]) is not bool:
            raise ValueError("Initialization requires one boolean require_precontact field")
        if any(type(row.get("initial_frame")) is not int for row in scenarios):
            raise ValueError("Initialization scenarios require integer initial_frame")
        initial_frames = torch.tensor([row["initial_frame"] for row in scenarios], device=device)
        if bool(((initial_frames < start) | (initial_frames >= end)).any()):
            raise ValueError("Initialization frames must lie before this reference's final frame")
        offsets = torch.as_tensor([row["initial_offset_world_m"] for row in scenarios], device=device,
                                  dtype=torch.float32)
        if offsets.shape != (n, 3) or not bool(torch.isfinite(offsets).all()) or bool((offsets[:, 2] != 0).any()):
            raise ValueError("Initialization offsets must be finite horizontal [dx,dy,0] metres")
        if any("initial_yaw_offset_rad" in row or "yaw_regime" in row for row in scenarios):
            if any("initial_yaw_offset_rad" not in row for row in scenarios):
                raise ValueError("Yaw initialization scenarios require initial_yaw_offset_rad in every row")
            yaw_values = [row["initial_yaw_offset_rad"] for row in scenarios]
            if any(type(value) not in (int, float) or not math.isfinite(value) or abs(value) > math.pi
                   for value in yaw_values):
                raise ValueError("Initialization yaw offsets must be finite numbers in [-pi, pi] radians")
            if any("yaw_regime" in row and (not isinstance(row["yaw_regime"], str) or not row["yaw_regime"].strip())
                   for row in scenarios):
                raise ValueError("Initialization yaw_regime must be a nonempty string when supplied")
            initial_yaw_offsets = torch.tensor(yaw_values, device=device, dtype=motion.root_R.dtype)
        times = (initial_frames - start) * native.step_dt
        if any(not math.isclose(row["start_time_s"], float(times[i]), abs_tol=1e-5)
               for i, row in enumerate(scenarios)):
            raise ValueError("Scenario start_time_s must agree with the control-clock initial_frame")
    remaining_transitions = end - initial_frames
    if any(type(item.get("perturbation", False)) is not bool for item in scenarios):
        raise ValueError("Scenario perturbation must be boolean")
    planned_perturbation = torch.tensor([item.get("perturbation", False) for item in scenarios],
                                      dtype=torch.bool, device=device)
    if experiment is None and bool(planned_perturbation.any()):
        raise ValueError("Perturbation scenarios require an experiment definition")
    if experiment is not None:
        expected_fields = {"contact_window_s", "perturbation_time_s", "hinge_delta_velocity_rad_s",
                           "recovery_tolerance_rad", "recovery_hold_s", "recovery_deadline_s"}
        if set(experiment) != expected_fields:
            raise ValueError(f"Experiment requires exactly: {sorted(expected_fields)}")
        window = experiment["contact_window_s"]
        if (len(window) != 2 or not all(math.isfinite(x) for x in window)
                or not 0 <= window[0] < window[1] <= (end - start) * native.step_dt):
            raise ValueError("Contact window must lie within the reference duration")
        if not all(math.isfinite(experiment[key]) for key in expected_fields - {"contact_window_s"}):
            raise ValueError("Perturbation and recovery parameters must be finite")
        onset = experiment["perturbation_time_s"]
        deadline, hold = experiment["recovery_deadline_s"], experiment["recovery_hold_s"]
        if (not window[0] <= onset < window[1] or not 0 < hold <= deadline
                or onset + deadline > (end - start) * native.step_dt
                or experiment["recovery_tolerance_rad"] <= 0
                or experiment["hinge_delta_velocity_rad_s"] == 0):
            raise ValueError("Invalid perturbation time, velocity increment or recovery threshold")
        perturbation_step = math.ceil(onset / native.step_dt - 1e-8)
        recovery_hold_steps = math.ceil(hold / native.step_dt - 1e-8)
        window_times = torch.arange(1, end - start + 1, device=device) * native.step_dt
        window_mask = (window_times >= window[0] - 1e-6) & (window_times <= window[1] + 1e-6)
        planned_window_steps = int(window_mask.sum())
        if not planned_window_steps:
            raise ValueError("Contact window must include at least one control transition")
        window_ref_peak = float(motion.door_angle[start + 1:end + 1][window_mask].max())
    command.set_reset_frames(ids, initial_frames)
    if initialization is None:
        obs, _ = native.reset()
    else:
        # Apply the offset inside native reset, before forward/sense/history
        # backfill. A post-reset teleport would leave camera/history caches stale.
        from ...rotations import mat_to_quat, so3_exp
        original_reset = command.reset_reference

        def reset_with_offset(env_ids):
            original_reset(env_ids)
            position, rotation, linear_velocity, angular_velocity, *_ = motion.ref_state(command.time_steps[env_ids])
            if initial_yaw_offsets is not None:
                changed = initial_yaw_offsets[env_ids] != 0
                if bool(changed.any()):
                    yaw = torch.zeros(int(changed.sum()), 3, device=device, dtype=rotation.dtype)
                    yaw[:, 2] = initial_yaw_offsets[env_ids][changed]
                    rotation = rotation.clone()
                    rotation[changed] = so3_exp(yaw) @ rotation[changed]
            pose = torch.cat((position + offsets[env_ids] + native.scene.env_origins[env_ids],
                              mat_to_quat(rotation)), -1)
            command.robot.write_root_link_pose_to_sim(pose, env_ids=env_ids)
            if initial_yaw_offsets is not None and bool(changed.any()):
                # Free-joint qvel stores body-frame angular velocity: rewriting
                # the world velocity after the pose preserves its world value.
                velocity = torch.cat((linear_velocity[changed], angular_velocity[changed]), -1)
                command.robot.write_root_link_velocity_to_sim(velocity, env_ids=env_ids[changed])

        command.reset_reference = reset_with_offset
        try:
            obs, _ = native.reset()
        finally:
            command.reset_reference = original_reset
    if hasattr(runner, "reset"):
        runner.reset()
    state = command.state()
    physics_names = ("mass", "damping", "hinge_friction", "stiffness", "robot_friction")
    expected_physics = torch.tensor([[item["physics"][name] for name in physics_names]
                                    for item in scenarios], device=device)
    actual_physics = command.xi[:, [39, 40, 41, 44, 43]].clone()
    if command.cfg.closer_cfg.enabled:
        actual_physics[:, 3] = 0.  # The native linear spring is disabled.
        closer = command.cfg.closer_cfg
        requested = torch.tensor([[item["physics"].get(key, getattr(closer, key)) for key in
                                   ("hold_torque", "peak_ratio", "release_angle", "damping_ratio")]
                                  for item in scenarios], device=device)
        hold, ratio, angle, eta = requested.unbind(-1)
        peak = hold * ratio
        inertia = command.xi[:, 39] * (command.xi[:, 36].square() / 3 + command.xi[:, 38].square() / 12)
        closing = torch.maximum(command.xi[:, 40],
                                torch.maximum(eta, (inertia / (2 * closer.energy_limit)).sqrt()) * peak)
        expected_closer = torch.stack((peak, hold, angle, closing), -1)
        if not torch.allclose(command.xi[:, 44:48], expected_closer, atol=1e-6, rtol=1e-6):
            raise ValueError("Reset closer context does not match the requested scenarios")
    if not torch.allclose(actual_physics, expected_physics, atol=1e-6, rtol=1e-6):
        raise ValueError("Reset physics context does not match the requested scenarios")
    metadata = motion.door_metadata
    if abs(float(metadata["base_yaw"])) > 1e-6:
        raise ValueError("Passage evaluation currently requires the centered door asset")
    plane_x = float(metadata["hinge_pos"][0])
    side = 1.0 if float(motion.root_p[start, 0]) > plane_x else -1.0
    if abs(float(motion.root_p[start, 0]) - plane_x) < 1e-6:
        raise ValueError("Reference starts on the door plane; passage direction is ambiguous")
    try:
        walls = [model.geom("door/door_wall_" + name).id for name in ("latch", "hinge")]
    except KeyError as exc:
        raise ValueError("Door sweep passage requires paired door_wall_latch/hinge geometry") from exc
    wall_positions = data.geom_xpos[0, walls] - native.scene.env_origins[0]
    wall_rotations = data.geom_xmat[0, walls].reshape(2, 3, 3)
    wall_sizes = torch.tensor(model.geom_size[walls].copy(), device=device, dtype=wall_positions.dtype)
    wall_extent = (wall_rotations.abs() @ wall_sizes.unsqueeze(-1)).squeeze(-1)
    low, high = wall_positions - wall_extent, wall_positions + wall_extent
    aperture_low, aperture_high = float(high[0, 1]), float(low[1, 1])
    aperture_z_low, aperture_z_high = float(low[:, 2].max()), float(high[:, 2].min())
    wall_depth = plane_x - float(low[:, 0].min()) if side > 0 else float(high[:, 0].max()) - plane_x
    if aperture_high <= aperture_low or wall_depth < 0:
        raise ValueError("Invalid wall aperture or door plane")
    robot_geoms = native.scene["robot"].indexing.geom_ids
    interaction = torch.as_tensor(model.geom_conaffinity.copy(), device=device)[robot_geoms] & 2 != 0
    robot_geoms = robot_geoms[interaction]
    if not len(robot_geoms):
        raise ValueError("No robot interaction geometry for whole-body passage")
    radii = torch.as_tensor(model.geom_rbound.copy(), device=device, dtype=state[0].dtype)[robot_geoms]
    kin = command.mdp.kin
    body_ids = [model.body("robot/" + kin.body_names[i]).id for i in kin.tracked_idx]
    policy = runner.get_inference_policy(device=device)
    finished = torch.zeros(n, dtype=torch.bool, device=device)
    completed, failed, early, root_crossed, entered, passed, passed_at_end = [finished.clone() for _ in range(7)]
    initial_valid = torch.ones(n, dtype=torch.bool, device=device)
    initial_reasons = [[] for _ in scenarios]
    initial_door_contact, initial_wall_contact = finished.clone(), finished.clone()
    initial_min_distance = torch.full((n,), torch.inf, device=device)
    initial_root = state[0].clone()
    if initial_yaw_offsets is not None:
        initial_rotation, initial_linear_velocity, initial_angular_velocity = (value.clone() for value in state[1:4])
    if initialization is not None:
        if bool(data.overflow.any()):
            raise RuntimeError("Physics buffer overflow invalidates initialization screening")
        # Check collision candidates against the actual door and its two walls;
        # floor contact is expected and is not an invalid initialization.
        count = int(data.nacon.item())
        pair = data.contact.geom[:count].long()
        worlds = data.contact.worldid[:count].long()
        distance = data.contact.dist[:count]
        robot_mask = torch.zeros(model.ngeom, dtype=torch.bool, device=device)
        robot_mask[robot_geoms] = True
        door_geom = model.geom("door/door_panel").id
        valid_pair = (pair >= 0).all(-1)
        for targets, flag in (([door_geom], initial_door_contact), (walls, initial_wall_contact)):
            target = torch.tensor(targets, dtype=pair.dtype, device=device)
            is_target = torch.isin(pair, target)
            is_robot = robot_mask[pair.clamp_min(0)]
            relevant = valid_pair & ((is_target[:, 0] & is_robot[:, 1]) | (is_target[:, 1] & is_robot[:, 0]))
            if bool(relevant.any()):
                if not bool(torch.isfinite(distance[relevant]).all()):
                    raise FloatingPointError("Nonfinite robot-door/wall initialization distance")
                initial_min_distance.scatter_reduce_(0, worlds[relevant], distance[relevant], reduce="amin")
                hit = relevant & (distance <= 0)
                flag[worlds[hit]] = True
        initial_finite = torch.isfinite(torch.cat([value.reshape(n, -1) for value in state], -1)).all(-1)
        before_plane = side * (initial_root[:, 0] - plane_x) > 1e-6
        for i in range(n):
            if not bool(initial_finite[i]):
                initial_reasons[i].append("nonfinite_initial_state")
            if not bool(before_plane[i]):
                initial_reasons[i].append("initial_root_not_on_approach_side")
            if bool(initial_wall_contact[i]):
                initial_reasons[i].append("initial_robot_wall_contact_or_penetration")
            if initialization["require_precontact"] and bool(initial_door_contact[i]):
                initial_reasons[i].append("initial_robot_door_contact_or_penetration")
            initial_valid[i] = not initial_reasons[i]
        finished |= ~initial_valid
    steps = torch.zeros(n, dtype=torch.long, device=device)
    returns = torch.zeros(n, device=device)
    sums = torch.zeros(n, 7, device=device)
    max_error = torch.zeros(n, device=device)
    peak = state[6].squeeze(-1).clone()
    first_pass = torch.full((n,), -1.0, device=device)
    term_names = native.termination_manager.active_terms
    term_flags = torch.zeros(n, len(term_names), dtype=torch.bool, device=device)
    reason_names = ("height", "tilt", "hinge_lower_limit", "hinge_upper_limit", "door_penetration")
    reasons = torch.zeros(n, len(reason_names), dtype=torch.bool, device=device)
    previous_root = state[0].clone()
    frozen_state = [value.clone() for value in state]
    frozen_frames = command.time_steps.clone()
    trajectory = {}
    perturbation_applied = finished.clone()
    recovered = finished.clone()
    recovery_deviation = finished.clone()
    recovery_streak = torch.zeros_like(steps)
    recovery_time = torch.full((n,), -1.0, device=device)
    window_steps = torch.zeros_like(steps)
    window_error_sum = torch.zeros(n, device=device)
    window_max_error = torch.zeros(n, device=device)
    window_peak = torch.full((n,), -torch.inf, device=device)
    action_rate_sum = torch.zeros(n, device=device)
    action_rate_steps = torch.zeros_like(steps)
    window_action_rate_sum = torch.zeros(n, device=device)
    window_action_rate_steps = torch.zeros_like(steps)
    previous_action = None
    frozen_action = torch.zeros(n, 29, device=device)
    first_contact = torch.full((n,), -1., device=device)

    def capture(alive):
        values = dict(theta=frozen_state[6].squeeze(-1), ref_theta=motion.door_angle[frozen_frames],
                      omega=frozen_state[7].squeeze(-1), action=frozen_action,
                      root_p=frozen_state[0], ref_root_p=motion.root_p[frozen_frames],
                      root_R=frozen_state[1], ref_root_R=motion.root_R[frozen_frames],
                      q=frozen_state[4], ref_q=motion.q[frozen_frames],
                      frame=frozen_frames, alive=alive, passed_door=passed_at_end)
        for key, value in values.items():
            trajectory.setdefault(key, []).append(value.cpu().clone())

    if record is not None:
        capture(~finished)
    if initialization is not None and bool((~initial_valid).any()):
        # Excluded states must not destabilize other worlds in a batched step.
        # Their original poses and rejection reasons remain in the frozen record.
        invalid_ids = ids[~initial_valid]
        command.set_reset_frames(invalid_ids, torch.full_like(invalid_ids, start))
        obs, _ = native.reset(env_ids=invalid_ids)
        if hasattr(runner, "reset"):
            runner.reset(invalid_ids)
    while not bool(finished.all()):
        alive = ~finished
        if experiment is not None:
            apply = alive & planned_perturbation & ~perturbation_applied & (steps == perturbation_step)
            if bool(apply.any()):
                changed_ids = ids[apply]
                omega = command.state()[7][apply] + experiment["hinge_delta_velocity_rad_s"]
                native.scene["door"].write_joint_velocity_to_sim(omega, env_ids=changed_ids)
                native.sim.forward()
                command._forward_step = native.common_step_counter
                state = command.state()
                # Preserve the ten distinct control instants. Recomputing the
                # manager history would either leave its cached last frame stale
                # or advance it twice; replace only the existing newest frame.
                history = native.observation_manager.get_term_cfg("policy_history", "history").func
                newest = command.mdp.obs(state, native.action_manager.action, command.xi, command.time_steps)
                history.buffer[apply, -1] = newest[apply]
                obs = {**obs, "policy_history": history.buffer.flatten(1).clone(),
                       "state": command.dynamics.pack(state)}
                perturbation_applied |= apply
            next_time = (steps + 1) * native.step_dt
            in_window = alive & (next_time >= window[0] - 1e-6) & (next_time <= window[1] + 1e-6)
            contacts.begin_step(alive, in_window)
        elif contacts is not None:
            contacts.begin_step(alive)
        action = policy(obs)
        if not bool(torch.isfinite(action).all()):
            raise FloatingPointError("Nonfinite policy action invalidates door evaluation")
        if contacts is not None and previous_action is not None:
            rate = ((action - previous_action) / native.step_dt).square().mean(-1)
            action_rate_sum += torch.where(alive, rate, 0)
            action_rate_steps += alive
            if experiment is not None:
                window_action_rate_sum += torch.where(in_window, rate, 0)
                window_action_rate_steps += in_window
        previous_action = action.clone()
        frozen_action = torch.where(alive[:, None], action, frozen_action)
        obs, reward, terminated, truncated, _ = native.step(action)
        state = command.state()
        packed = torch.cat([value.reshape(n, -1) for value in state], -1)
        if not bool(torch.isfinite(packed).all() & torch.isfinite(reward).all()):
            raise FloatingPointError("Nonfinite simulator state or reward invalidates door evaluation")
        if bool(data.overflow.any()):
            raise RuntimeError("Physics buffer overflow invalidates door evaluation")
        frames = command.time_steps
        reached_end = frames >= end
        done = alive & (terminated | truncated | reached_end)
        completed |= alive & reached_end & ~terminated
        failed |= alive & terminated
        early |= alive & truncated & ~reached_end
        returns += torch.where(alive, reward, 0)
        steps += alive
        if initialization is not None:
            first_contact = torch.where(alive & (first_contact < 0) & (contacts.contact_steps.sum(-1) > 0),
                                        steps * native.step_dt, first_contact)
        theta = state[6].squeeze(-1)
        error = theta - motion.door_angle[frames]
        if experiment is not None:
            window_steps += in_window
            window_error_sum += torch.where(in_window, error.square(), 0)
            window_max_error = torch.where(in_window, torch.maximum(window_max_error, error.abs()), window_max_error)
            window_peak = torch.where(in_window, torch.maximum(window_peak, theta), window_peak)
            elapsed = (steps - perturbation_step) * native.step_dt
            watching = alive & perturbation_applied & ~recovered & (elapsed <= deadline + 1e-6)
            within = error.abs() <= experiment["recovery_tolerance_rad"]
            recovery_deviation |= watching & ~within
            recovery_streak = torch.where(watching & within & ~terminated, recovery_streak + 1,
                                          torch.zeros_like(recovery_streak))
            just_recovered = watching & (recovery_streak >= recovery_hold_steps)
            recovery_time = torch.where(just_recovered, elapsed, recovery_time)
            recovered |= just_recovered
        body_p = data.xpos[:, body_ids] - native.scene.env_origins[:, None]
        body_R = data.xmat[:, body_ids].reshape(n, len(body_ids), 3, 3)
        values = torch.stack((error.abs(), error.square(),
                              (state[0] - motion.root_p[frames]).square().sum(-1),
                              _rotation_error_sq(state[1], motion.root_R[frames]),
                              (state[4] - motion.q[frames]).square().mean(-1),
                              torch.linalg.vector_norm(body_p - motion.body_p[frames], dim=-1).mean(-1),
                              _rotation_error_sq(body_R, motion.body_R[frames]).mean(-1)), -1)
        if not bool(torch.isfinite(values).all()):
            raise FloatingPointError("Nonfinite tracking metric invalidates door evaluation")
        sums += torch.where(alive[:, None], values, 0)
        max_error = torch.where(alive, torch.maximum(max_error, error.abs()), max_error)
        peak = torch.where(alive, torch.maximum(peak, theta), peak)
        distance, previous_distance = side * (state[0][:, 0] - plane_x), side * (previous_root[:, 0] - plane_x)
        crossing = alive & (previous_distance > 0) & (distance <= 0)
        fraction = previous_distance / (previous_distance - distance).clamp_min(1e-12)
        at_plane = previous_root + fraction[:, None] * (state[0] - previous_root)
        inside = ((at_plane[:, 1] >= aperture_low) & (at_plane[:, 1] <= aperture_high)
                  & (at_plane[:, 2] >= aperture_z_low) & (at_plane[:, 2] <= aperture_z_high))
        entered = torch.where(crossing, inside, entered)
        entered &= ~(alive & (previous_distance <= 0) & (distance > 0))
        root_crossed |= crossing & inside
        centers = data.geom_xpos[:, robot_geoms] - native.scene.env_origins[:, None]
        clearance = (-side * (centers[..., 0] - plane_x) - radii).amin(-1)
        current_pass = entered & (clearance >= wall_depth + clearance_margin_m)
        first_pass = torch.where(alive & current_pass & ~passed, steps * native.step_dt, first_pass)
        passed |= alive & current_pass
        passed_at_end = torch.where(alive, current_pass, passed_at_end)
        previous_root = torch.where(alive[:, None], state[0], previous_root)
        for j, name in enumerate(term_names):
            term_flags[:, j] |= done & native.termination_manager.get_term(name)
        cfg = command.cfg.termination_cfg
        margins, _ = command.mdp._door_margins(state)
        detail = torch.stack(((state[0][:, 2] - motion.root_p[frames, 2]).abs() > cfg.height,
                              (state[1][:, 2, 2] - motion.root_R[frames, 2, 2]).abs() > cfg.tilt,
                              margins[:, 0] <= 0, margins[:, 1] <= 0,
                              margins[:, 2] <= 0 if margins.shape[1] > 2 else torch.zeros_like(alive)), -1)
        reasons |= (alive & terminated)[:, None] & detail
        for j, value in enumerate(state):
            frozen_state[j] = torch.where(alive.reshape(n, *([1] * (value.ndim - 1))), value, frozen_state[j])
        frozen_frames = torch.where(alive, frames, frozen_frames)
        if record is not None:
            capture(alive)
        finished |= done
        if not bool(finished.all()):
            reset_ids = (terminated | truncated).nonzero(as_tuple=False).flatten()
            if len(reset_ids):
                obs, _ = native.reset(env_ids=reset_ids)
                if hasattr(runner, "reset"):
                    runner.reset(reset_ids)

    averages = sums / steps.clamp_min(1)[:, None]
    ref_peak = float(motion.door_angle[start:end + 1].max())
    if initialization is not None:
        ref_peak = torch.stack([motion.door_angle[int(frame):end + 1].max() for frame in initial_frames])
    metrics = dict(door_angle_mae_rad=averages[:, 0], door_angle_rmse_rad=averages[:, 1].sqrt(),
                   door_angle_max_error_rad=max_error, door_peak_rad=peak,
                   door_peak_error_rad=peak - ref_peak, door_peak_abs_error_rad=(peak - ref_peak).abs(),
                   root_position_rmse_m=averages[:, 2].sqrt(), root_rotation_rmse_rad=averages[:, 3].sqrt(),
                   joint_position_rmse_rad=averages[:, 4].sqrt(), body_mpjpe_m=averages[:, 5],
                   body_rotation_rmse_rad=averages[:, 6].sqrt(), reference_fraction=steps / remaining_transitions,
                   norm_return=returns / (remaining_transitions * command.task.max_step_reward))
    columns = {key: value.cpu().tolist() for key, value in dict(
        **metrics, reference_completed=completed, terminated=failed, truncated_early=early,
        root_crossed=root_crossed, passed_door=passed, passed_door_at_end=passed_at_end,
        completed_and_passed=completed & passed_at_end, observed_transitions=steps,
        first_pass_time_s=first_pass, termination_frame=frozen_frames).items()}
    term_values, reason_values = term_flags.cpu().tolist(), reasons.cpu().tolist()
    trials = [dict(scenario, **{key: values[i] for key, values in columns.items()},
                   ref_peak_rad=float(ref_peak[i]) if initialization is not None else ref_peak,
                   termination_terms=[name for name, value in zip(term_names, term_values[i]) if value],
                   failure_reasons=[name for name, value in zip(reason_names, reason_values[i]) if value])
              for i, scenario in enumerate(scenarios)]
    for row in trials:
        if row["first_pass_time_s"] < 0:
            row["first_pass_time_s"] = None
    if initialization is not None:
        contact_report = contacts.report()
        for i, row in enumerate(trials):
            valid = bool(initial_valid[i])
            row.update(initial_valid=valid,
                       initial_invalid_reason=";".join(initial_reasons[i]) or None,
                       initial_invalid_reasons=initial_reasons[i],
                       evaluation_status="evaluated" if valid else "invalid_initialization",
                       initial_door_contact=bool(initial_door_contact[i]),
                       initial_wall_contact=bool(initial_wall_contact[i]),
                       initial_min_detected_contact_distance_m=float(initial_min_distance[i])
                           if bool(torch.isfinite(initial_min_distance[i])) else None,
                       initial_root_position_m=initial_root[i].cpu().tolist(),
                       reference_start_frame=int(initial_frames[i]),
                       reference_start_time_s=float((initial_frames[i] - start) * native.step_dt),
                       remaining_reference_transitions=int(remaining_transitions[i]),
                       remaining_reference_duration_s=float(remaining_transitions[i] * native.step_dt),
                       started_at_reference_beginning=bool(initial_frames[i] == start),
                       first_door_contact_time_s=float(first_contact[i]) if first_contact[i] >= 0 else None,
                       reference_first_door_contact_time_s=float((initial_frames[i] - start) * native.step_dt + first_contact[i])
                           if first_contact[i] >= 0 else None,
                       action_rate_rms_per_s=float((action_rate_sum[i] / action_rate_steps[i]).sqrt())
                           if int(action_rate_steps[i]) else None,
                       **contact_report["per_env"][i],
                       allowed_contact_substep_rate=contact_report["per_env"][i][contacts.allowed_rate_key])
            if initial_yaw_offsets is not None:
                row.update(initial_root_rotation_matrix=initial_rotation[i].cpu().tolist(),
                           initial_root_world_linear_velocity=initial_linear_velocity[i].cpu().tolist(),
                           initial_root_world_angular_velocity=initial_angular_velocity[i].cpu().tolist())
            if not valid:
                for key in (*metrics, "reference_completed", "terminated", "truncated_early", "root_crossed",
                            "passed_door", "passed_door_at_end", "completed_and_passed",
                            "allowed_contact_substep_rate", contacts.allowed_rate_key,
                            "forbidden_door_substep_rate", "ever_forbidden_contact"):
                    row[key] = None
    if experiment is not None:
        contact_report = contacts.report()
        contact_rates = contacts.window_contact_steps / contacts.window_samples.clamp_min(1)[:, None]
        for i, row in enumerate(trials):
            count = int(window_steps[i])
            eligible = bool(planned_perturbation[i])
            row.update(
                contact_window_observed_steps=count,
                contact_window_planned_steps=planned_window_steps,
                contact_window_coverage=count / planned_window_steps,
                contact_window_complete=count == planned_window_steps,
                contact_window_door_angle_rmse_rad=float((window_error_sum[i] / count).sqrt()) if count else None,
                contact_window_door_angle_max_error_rad=float(window_max_error[i]) if count else None,
                contact_window_door_peak_rad=float(window_peak[i]) if count else None,
                contact_window_door_peak_abs_error_rad=abs(float(window_peak[i]) - window_ref_peak) if count else None,
                action_rate_rms_per_s=float((action_rate_sum[i] / action_rate_steps[i]).sqrt())
                    if int(action_rate_steps[i]) else None,
                contact_window_action_rate_rms_per_s=float((window_action_rate_sum[i] / window_action_rate_steps[i]).sqrt())
                    if int(window_action_rate_steps[i]) else None,
                **contact_report["per_env"][i],
                allowed_contact_substep_rate=contact_report["per_env"][i][contacts.allowed_rate_key],
                contact_window_observed_substeps=int(contacts.window_samples[i]),
                contact_window_allowed_substep_rate=float(contact_rates[i, 0]) if int(contacts.window_samples[i]) else None,
                contact_window_forbidden_substep_rate=float(contact_rates[i, 1]) if int(contacts.window_samples[i]) else None,
                perturbation_applied=bool(perturbation_applied[i]),
                perturbation_applied_time_s=perturbation_step * native.step_dt if bool(perturbation_applied[i]) else None,
                recovery_eligible=eligible,
                recovered=bool(recovered[i]) if eligible else None,
                recovery_time_s=float(recovery_time[i]) if bool(recovered[i]) else None,
                recovery_error_exceeded_tolerance=bool(recovery_deviation[i]) if eligible else None,
                recovered_and_passed=bool(recovered[i] & completed[i] & passed_at_end[i]) if eligible else None,
            )
    protocol = dict(reference=motion.names[0], reference_transitions=end - start,
                    reference_duration_s=(end - start) * native.step_dt,
                    error_scope="executed transitions including terminal state; fixed reference phase; world coordinates",
                    peak_scope="observed prefix including initial state versus full-reference maximum",
                    pose_bodies=[kin.body_names[i] for i in kin.tracked_idx],
                    passage="pelvis crossed inside wall aperture, then all interaction-geom bounding spheres cleared walls",
                    passage_clearance="conservative collision bounding spheres",
                    clearance_margin_m=clearance_margin_m, door_plane_x_m=plane_x,
                    aperture_y_m=[aperture_low, aperture_high], wall_depth_m=wall_depth,
                    completion="reached final reference frame without termination; final motion_complete truncation allowed",
                    aggregation="equal weight per scenario; completed_only errors accompany all executed-prefix errors")
    if experiment is not None:
        protocol.update(
            experiment=dict(experiment),
            contact_window_scope="reference time, transition end inside inclusive window; observed-prefix errors require coverage",
            contact_force_source=contact_report["source"], contact_normal_force_threshold_n=1.0,
            action_rate="RMS over consecutive executed action differences / control_dt and all 29 action dimensions; first action excluded",
            perturbation="one signed hinge angular-velocity increment at first control instant >= configured time; not constant impulse across masses; newest policy history frame refreshed without shifting history",
            recovery="all planned perturbation trials eligible including failures before injection; after injection absolute reference door-angle error stays within tolerance for hold_s by deadline_s; latency is confirmation time; non-perturbed trials null",
            recovery_deadline_origin_s=perturbation_step * native.step_dt,
            recorded_action="action causing the transition into the recorded frame; initial record is zero",
        )
    if initialization is not None:
        protocol.update(initialization=dict(initialization),
                        completion="reached final reference frame without termination from the selected start frame; not a full-reference-from-zero trial",
                        error_scope="executed remaining-reference transitions including terminal state; fixed reference phase; world coordinates",
                        peak_scope="observed executed prefix versus each trial's remaining-reference peak",
                        initialization_history="native RSI reset: repeat actual offset post-reset frame; previous action zero; no history from unshifted trajectory",
                        initialization_screen="actual narrow-phase robot-door/wall candidate distance <= 0; floor contacts allowed; null minimum means no candidate contact",
                        invalid_initialization="excluded from policy outcome summaries; retained as planned invalid cases with reasons; sanitized before batched stepping",
                        reference_fraction="executed transitions divided by remaining transitions from initial_frame",
                        contact_force_source=contact_report["source"], contact_normal_force_threshold_n=1.,
                        first_contact="first control transition containing a measured door-contact substep (>1N/category); time relative to initialization, resolution control_dt",
                        action_rate="RMS over consecutive executed action differences / control_dt and all 29 action dimensions; first action excluded")
        if initial_yaw_offsets is not None:
            protocol.update(initialization_yaw="R_initial = Rz(initial_yaw_offset_rad) @ R_reference; world-z rotation about the robot root; world XY offset unchanged",
                            initialization_yaw_velocity="reference world linear and angular velocities preserved; orientation-only perturbation",
                            initialization_yaw_reference="reference motion, joint positions, and joint velocities unchanged")
    if record is not None:
        Path(record).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(record, **{key: torch.stack(values).numpy() for key, values in trajectory.items()},
                            scenarios_json=json.dumps(scenarios), protocol_json=json.dumps(protocol),
                            control_dt=native.step_dt,
                            ref_peak_rad=ref_peak.cpu().numpy() if initialization is not None else ref_peak)
    return dict(protocol=protocol, per_trial=trials, summaries=summarize_door_trials(trials))


def back_contact_region(local_points, back_geom):
    """Only torso/logo contacts inside the rear torso patch are legal."""
    x, y, z = local_points.unbind(-1)
    return back_geom & (x < -.025) & (y.abs() < .13) & (z > .05) & (z < .38)


class DoorContactMetrics:
    """Sample solved contact forces before observation-time forward replaces them.

    A category is active when its summed normal force exceeds 1 N in a world.
    This establishes measured contact, not which contact caused opening torque.
    """

    allowed_rate_key = "allowed_back_substep_rate"

    def region_metadata(self):
        return {"back_region_torso_m": dict(x_max=-.025, abs_y_max=.13, z_min=.05, z_max=.38)}

    def classify_contacts(self, local, robot_geom):
        return back_contact_region(local, self.back_geom[robot_geom])

    def __init__(self, native):
        self.sim = native.sim
        model, device = self.sim.mj_model, native.device
        self.torso = model.body("robot/torso_link").id
        self.door_geom = model.geom("door/door_panel").id
        bodies = torch.as_tensor(model.geom_bodyid.copy(), device=device)
        self.back_geom = (bodies == self.torso) | (bodies == model.body("robot/logo_link").id)
        self.robot_geom = torch.zeros(model.ngeom, dtype=torch.bool, device=device)
        self.robot_geom[native.scene["robot"].indexing.geom_ids] = True
        self.alive = torch.zeros(native.num_envs, dtype=torch.bool, device=device)
        self.samples = torch.zeros(native.num_envs, dtype=torch.long, device=device)
        self.contact_steps = torch.zeros(native.num_envs, 2, dtype=torch.long, device=device)
        self.window_alive = torch.zeros_like(self.alive)
        self.window_samples = torch.zeros_like(self.samples)
        self.window_contact_steps = torch.zeros_like(self.contact_steps)
        self.ever_forbidden = torch.zeros_like(self.alive)
        self._original_step, self._closed = self.sim.step, False

        def measured_step():
            self._original_step()
            if bool(self.alive.any()):
                self._capture_physics()

        self._measured_step = measured_step
        self.sim.step = measured_step

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.sim.step is self._measured_step:
            self.sim.step = self._original_step
        self.alive.zero_()
        self._closed = True

    def begin_step(self, alive, window=None):
        if self._closed:
            raise RuntimeError("Door contact metrics are closed")
        self.alive.copy_(alive)
        self.window_alive.copy_(alive & window if window is not None else torch.zeros_like(alive))

    @torch.no_grad()
    def _capture_physics(self):
        import mujoco_warp as mjwarp
        import warp as wp

        data = self.sim.data
        if bool(data.overflow.any()):
            raise RuntimeError("Physics buffer overflow invalidates door contact evaluation")
        totals = torch.zeros_like(self.contact_steps, dtype=torch.float32)
        count = int(data.nacon.item())
        contact = data.contact
        geom = contact.geom[:count].long()
        worlds = contact.worldid[:count].long()
        robot = torch.where(geom[:, 0] == self.door_geom, geom[:, 1], geom[:, 0]).clamp_min(0)
        valid = ((geom >= 0).all(-1) & (contact.efc_address[:count, 0] >= 0)
                 & (geom == self.door_geom).any(-1) & self.robot_geom[robot] & self.alive[worlds])
        ids = valid.nonzero(as_tuple=False).flatten()
        if ids.numel():
            forces = torch.zeros(len(ids), 6, device=self.alive.device)
            with wp.ScopedDevice(self.sim.wp_device):
                mjwarp.contact_force(self.sim.wp_model, self.sim.wp_data,
                                     wp.from_torch(ids.to(torch.int32)), False,
                                     wp.from_torch(forces, dtype=wp.spatial_vector))
            worlds = worlds[ids]
            rotation = data.xmat[worlds, self.torso].reshape(-1, 3, 3)
            local = (rotation.transpose(-1, -2) @
                     (contact.pos[ids] - data.xpos[worlds, self.torso]).unsqueeze(-1)).squeeze(-1)
            if not bool(torch.isfinite(forces).all() & torch.isfinite(local).all()):
                raise FloatingPointError("Nonfinite door contact force or position")
            allowed = self.classify_contacts(local, robot[ids])
            normal = forces[:, 0].clamp_min(0)
            totals[:, 0].scatter_add_(0, worlds, normal * allowed)
            totals[:, 1].scatter_add_(0, worlds, normal * ~allowed)
        active = (totals > 1.) & self.alive[:, None]
        self.samples += self.alive
        self.contact_steps += active
        self.window_samples += self.window_alive
        self.window_contact_steps += active & self.window_alive[:, None]
        self.ever_forbidden |= active[:, 1]

    def report(self):
        rates = self.contact_steps / self.samples.clamp_min(1)[:, None]
        totals = self.contact_steps.sum(0) / self.samples.sum().clamp_min(1)
        return dict(
            source="mujoco_warp.contact_force immediately after each physics step",
            scope="executed_prefix_only; normal force summed per category and world",
            normal_force_threshold_n=1.,
            **self.region_metadata(),
            **{self.allowed_rate_key: float(totals[0])}, forbidden_door_substep_rate=float(totals[1]),
            n_episodes_with_forbidden_contact=int(self.ever_forbidden.sum()),
            per_env=[dict(observed_substeps=int(self.samples[i]),
                          **{self.allowed_rate_key: float(rates[i, 0])},
                          forbidden_door_substep_rate=float(rates[i, 1]),
                          ever_forbidden_contact=bool(self.ever_forbidden[i]))
                     for i in range(len(self.samples))])
