"""Fit recorded G1 references to a high ledge with two wide landings.

python -m tools.prepare_ledge_scene --source /path/to/video9_g1.npz
python tools/replay_motion.py data/motions/ledge_video9/video9_g1_ledge.npz \
    --scene-xml data/motions/ledge_video9/video9_g1_ledge.xml
python -m tools.prepare_ledge_scene --video11

The default video9 fit changes only world yaw/translation and root height.
The video11 fit preserves timing, waist and arms, while refining root/legs for
back contact and heel/forefoot support. Neither mode simulates a robot policy.
"""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from motion_data import load_motion, save_motion
from supermimic.assets.g1.g1_constants import G1_JOINT_NAMES, make_g1_spec


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/motions/ledge_video9/source/video9_g1.npz"
OUTPUT = ROOT / "data/motions/ledge_video9/video9_g1_ledge.npz"
# Reviewed in the rotated video9 frame; both turns remain on wide landings.
START, ENTRY, EXIT, END = -.45, .65, 1.34, 2.10
REAR, FRONT = -.20, 1.10


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scene_xml(height, width):
    wall_top = height + 1.5
    return f'''<mujoco model="video9_high_ledge">
  <compiler angle="radian" />
  <asset>
    <texture name="lower_floor_grid" type="2d" builtin="checker" rgb1="0.23 0.27 0.31" rgb2="0.28 0.32 0.36" width="512" height="512" />
    <material name="lower_floor_material" texture="lower_floor_grid" texrepeat="3 3" reflectance="0" />
  </asset>
  <worldbody>
    <!-- +X: travel, +Y: away from wall, +Z: up. Central wall face Y=0. -->
    <!-- Ground category: sole spheres and body; wall category: full foot/body. -->
    <geom name="lower_floor" type="plane" size="0 0 0.05" material="lower_floor_material" contype="1" conaffinity="0" friction="1 0.005 0.0001" />
    <!-- Recess the landing walls by 20 cm to accommodate the recorded turns. -->
    <body name="wall">
      <geom name="entry_wall" type="box" pos="{(START + ENTRY) / 2} -0.275 {wall_top / 2}" size="{(ENTRY - START) / 2} 0.075 {wall_top / 2}" rgba="0.55 0.63 0.67 1" contype="2" conaffinity="0" priority="1" friction="0.7 0.005 0.0001" />
      <geom name="central_wall" type="box" pos="{(ENTRY + EXIT) / 2} -0.175 {wall_top / 2}" size="{(EXIT - ENTRY) / 2} 0.175 {wall_top / 2}" rgba="0.62 0.69 0.72 1" contype="2" conaffinity="0" priority="1" friction="0.7 0.005 0.0001" />
      <geom name="exit_wall" type="box" pos="{(EXIT + END) / 2} -0.275 {wall_top / 2}" size="{(END - EXIT) / 2} 0.075 {wall_top / 2}" rgba="0.55 0.63 0.67 1" contype="2" conaffinity="0" priority="1" friction="0.7 0.005 0.0001" />
    </body>
    <!-- Solid blocks: equal top heights and exact, gap-free junctions. -->
    <body name="platforms">
      <geom name="start_platform" type="box" pos="{(START + ENTRY) / 2} {(REAR + FRONT) / 2} {height / 2}" size="{(ENTRY - START) / 2} {(FRONT - REAR) / 2} {height / 2}" rgba="0.42 0.50 0.57 1" contype="1" conaffinity="0" friction="1 0.005 0.0001" />
      <geom name="narrow_ledge" type="box" pos="{(ENTRY + EXIT) / 2} {width / 2} {height / 2}" size="{(EXIT - ENTRY) / 2} {width / 2} {height / 2}" rgba="0.72 0.58 0.38 1" contype="1" conaffinity="0" friction="1 0.005 0.0001" />
      <geom name="goal_platform" type="box" pos="{(EXIT + END) / 2} {(REAR + FRONT) / 2} {height / 2}" size="{(END - EXIT) / 2} {(FRONT - REAR) / 2} {height / 2}" rgba="0.42 0.50 0.57 1" contype="1" conaffinity="0" friction="1 0.005 0.0001" />
    </body>
    <!-- Paint only: no guardrail or hidden support outside the narrow edge. -->
    <geom name="ledge_edge_mark" type="box" pos="{(ENTRY + EXIT) / 2} {width - .01} {height + .0005}" size="{(EXIT - ENTRY) / 2} 0.01 0.0005" rgba="0.98 0.66 0.16 1" contype="0" conaffinity="0" />
  </worldbody>
</mujoco>
'''


def prepare(source, output, height=1.2, width=.32, overwrite=False):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.suffix != ".npz":
        raise ValueError("Output must have the .npz suffix")
    if not np.isfinite([height, width]).all() or height <= 0 or not 0 < width < FRONT:
        raise ValueError("Height must be positive; width must be between 0 and 1.10 m")
    destinations = [output, output.with_suffix(".xml"), output.with_suffix(".json")]
    if source in destinations:
        raise ValueError("Output must not overwrite the source reference")
    if not overwrite and any(path.exists() for path in destinations):
        raise FileExistsError("Output already exists; use --overwrite to replace the derived asset")
    clip = load_motion(source)
    if set(clip["joint_names"]) != set(G1_JOINT_NAMES):
        raise ValueError("Expected all 29 named G1 joints")
    if len(clip["root_pos"]) != 767 or float(clip["fps"]) != 30:
        raise ValueError("This fit expects the 767-frame, 30 Hz video9 export")
    if "object_pos" in clip or "door_angle" in clip:
        raise ValueError("Expected a robot-only reference")

    # Use the recorded sideways segment to align travel with +X. No scaling,
    # time warping, joint editing, or per-frame horizontal projection is used.
    xy = clip["root_pos"][225:630, :2]
    _, _, axes = np.linalg.svd(xy - xy.mean(axis=0), full_matrices=False)
    tangent = axes[0]
    if tangent @ (xy[-1] - xy[0]) < 0:
        tangent = -tangent
    yaw = -np.arctan2(tangent[1], tangent[0])
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    clip["root_pos"] = clip["root_pos"].copy()
    clip["root_pos"][:, :2] = clip["root_pos"][:, :2] @ rotation.T + [0., .15]
    yaw_quat = np.array([np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)])
    quaternions = np.empty_like(clip["root_quat"])
    for original, target in zip(clip["root_quat"], quaternions):
        mujoco.mju_mulQuat(target, yaw_quat, original)
    clip["root_quat"] = quaternions

    xml = scene_xml(height, width)
    scene = mujoco.MjSpec.from_string(xml)
    scene.compile()
    spec = make_g1_spec(interaction_collisions=True)
    spec.attach(scene, prefix="ledge/", frame=spec.worldbody.add_frame())
    model = spec.compile()
    data = mujoco.MjData(model)
    joints = [model.joint(str(name)).qposadr[0] for name in clip["joint_names"]]
    feet = np.array([g for g in range(model.ngeom)
                     if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE
                     and model.body(model.geom_bodyid[g]).name in
                     ("left_ankle_roll_link", "right_ankle_roll_link")])
    if len(feet) != 8:
        raise ValueError("Expected the G1's eight sole support spheres")
    radius = model.geom_size[feet, 0]
    wall_ids = {model.geom("ledge/" + name).id for name in ("entry_wall", "central_wall", "exit_wall")}
    offsets = []
    wall_contacts = 0
    min_wall_distance = np.inf
    for frame in range(len(clip["root_pos"])):
        data.qpos[:3] = clip["root_pos"][frame]
        data.qpos[3:7] = clip["root_quat"][frame]
        data.qpos[joints] = clip["joint_pos"][frame]
        mujoco.mj_forward(model, data)
        dz = height - np.min(data.geom_xpos[feet, 2] - radius)
        offsets.append(float(dz))
        clip["root_pos"][frame, 2] += dz
        data.qpos[2] += dz
        mujoco.mj_forward(model, data)

        # Conservatively require each sole sphere's XY bounding square to lie
        # on the union of the three top surfaces, including during swings.
        centers = data.geom_xpos[feet, :2]
        for signs in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            points = centers + radius[:, None] * signs
            x, y = points.T
            on_start = (START <= x) & (x <= ENTRY) & (REAR <= y) & (y <= FRONT)
            on_ledge = (ENTRY <= x) & (x <= EXIT) & (0 <= y) & (y <= width)
            on_goal = (EXIT <= x) & (x <= END) & (REAR <= y) & (y <= FRONT)
            if not np.all(on_start | on_ledge | on_goal):
                raise ValueError(f"Frame {frame}: foot support extends outside the platforms")
        for contact in data.contact:
            if any(int(g) in wall_ids for g in contact.geom):
                wall_contacts += 1
                min_wall_distance = min(min_wall_distance, float(contact.dist))
                if contact.dist < -1e-6:
                    raise ValueError(f"Frame {frame}: wall penetration {contact.dist:g} m")

    metadata = {
        "source": str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source),
        "source_sha256": digest(source),
        "generator_sha256": digest(__file__),
        "robot_xml_sha256": digest(ROOT / "data/g1_description/g1_29dof.xml"),
        "scene_xml_sha256": hashlib.sha256(xml.encode()).hexdigest(),
        "frames": len(offsets), "fps": float(clip["fps"]),
        "duration_s": (len(offsets) - 1) / float(clip["fps"]),
        "coordinate_frame": "+X along traversal, +Y away from wall, +Z up; wxyz",
        "alignment": {"yaw_degrees": float(np.rad2deg(yaw)), "fit_frames_half_open": [225, 630],
                      "translation_xy_m": [0., .15], "root_z_offset_range_m": [min(offsets), max(offsets)],
                      "height_rule": "per-frame lowest sole sphere placed on platform top",
                      "joint_trajectories_preserved": True, "timing_preserved": True},
        "geometry": {"platform_top_m": height, "lower_floor_z_m": 0.,
                     "narrow_width_m": width, "narrow_length_m": EXIT - ENTRY,
                     "start_x_m": [START, ENTRY], "narrow_x_m": [ENTRY, EXIT],
                     "goal_x_m": [EXIT, END], "landing_y_m": [REAR, FRONT],
                     "wall_face_y_m": 0., "landing_wall_face_y_m": REAR,
                     "wall_top_m": height + 1.5},
        "geometry_checks": {"all_sole_sphere_projections_supported": True,
                            "wall_contact_pairs_over_clip": wall_contacts,
                            "min_wall_contact_distance_m": float(min_wall_distance) if wall_contacts else None},
        "kinematic_only": True, "closed_loop_dynamics_validated": False,
        "continuous_back_contact_validated": False,
    }
    clip.update(kinematic_only=np.array(True), scene_root_z_offset=np.array(offsets),
                scene_xml_sha256=np.array(metadata["scene_xml_sha256"]),
                provenance=np.array(json.dumps(metadata, ensure_ascii=False)))
    output.parent.mkdir(parents=True, exist_ok=True)
    save_motion(output, clip)
    output.with_suffix(".xml").write_text(xml)
    metadata["reference_sha256"] = digest(output)
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print(f"Saved {output} and paired XML/JSON; yaw={np.rad2deg(yaw):.6f} deg, height={height:g} m, width={width:g} m")


def _make_ledge_solver(height, repeat_blocks=0):
    """Share the existing G1 IK for small reference repairs."""
    from scipy.optimize import least_squares
    from scipy.spatial import ConvexHull
    from scipy.spatial.transform import Rotation
    from supermimic.tasks.open_door.geometry import _surface_candidates, _forbidden_back_points

    class Solver:
        def __init__(self):
            self.model = make_g1_spec(interaction_collisions=True).compile()
            self.data = mujoco.MjData(self.model)
            self.addresses = np.array([self.model.joint(name).qposadr[0] for name in G1_JOINT_NAMES])
            self.feet = [self.model.body(side + "_ankle_roll_link").id for side in ("left", "right")]
            self.torso = self.model.body("torso_link").id
            self.spheres = np.array([[g for g in range(self.model.ngeom)
                                     if self.model.geom_bodyid[g] == body
                                     and self.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
                                    for body in self.feet])
            if self.spheres.shape != (2, 4):
                raise ValueError("Expected four G1 sole spheres per foot")
            self.data.qpos[3] = 1
            mujoco.mj_forward(self.model, self.data)
            groups, legal, ids = [], [], []
            for geom in range(self.model.ngeom):
                if not self.model.geom_conaffinity[geom] & 2:
                    continue
                points = _surface_candidates(self.model, geom)
                name = self.model.body(self.model.geom_bodyid[geom]).name
                if name in ("torso_link", "logo_link"):
                    world = points @ self.data.geom_xmat[geom].reshape(3, 3).T + self.data.geom_xpos[geom]
                    local = (world - self.data.xpos[self.torso]) @ self.data.xmat[self.torso].reshape(3, 3)
                    mask = ~_forbidden_back_points(name, "torso_link", local)
                    for allowed in (False, True):
                        selected = points[mask == allowed]
                        if not len(selected):
                            continue
                        if len(selected) > 4:
                            selected = selected[ConvexHull(selected, qhull_options="QJ").vertices]
                        groups.append(selected)
                        legal.append(allowed)
                        ids.append(geom)
                else:
                    groups.append(points[ConvexHull(points).vertices])
                    legal.append(False)
                    ids.append(geom)
            self.local = np.zeros((len(groups), max(map(len, groups)), 3))
            for index, points in enumerate(groups):
                self.local[index] = points[0]
                self.local[index, :len(points)] = points
            self.geom_ids, self.legal = np.array(ids), np.array(legal)
            self.fixed = np.zeros(17)
            limits = self.model.jnt_range[[self.model.joint(name).id for name in G1_JOINT_NAMES[:12]]]
            center, half = limits.mean(1), np.diff(limits).ravel() * .45
            self.low = np.r_[-1.5, -.3, height + .65, -.35, -.35, -.8, center - half + 1e-7]
            self.high = np.r_[2.5 + repeat_blocks * .25, 1.8, height + .90, .35, .35, 2.5, center + half - 1e-7]
            self.low[[9, 15]] = np.maximum(self.low[[9, 15]], np.deg2rad(15.))

        def forward(self, pose):
            self.data.qpos[:3] = pose[:3]
            self.data.qpos[3:7] = Rotation.from_euler("xyz", pose[3:6]).as_quat()[[3, 0, 1, 2]]
            self.data.qpos[self.addresses] = np.r_[pose[6:], self.fixed]
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)

        def gaps(self):
            # All three wall sections share Y=0. Convex support extrema suffice
            # for this plane constraint; final checks use actual finite geoms.
            values = (np.einsum("gj,gkj->gk", self.data.geom_xmat[self.geom_ids, 3:6], self.local)
                      + self.data.geom_xpos[self.geom_ids, 1, None])
            return values.min(1)

        def solve(self, reference, feet, yaws, back_weight, support_weights, previous, before_previous,
                  endpoint_weight=0.):
            rotations = Rotation.from_euler("z", yaws[:, None]).as_matrix()
            self.forward(reference)
            torso_rotation = self.data.xmat[self.torso].reshape(3, 3).copy()
            back_target = self.gaps()[self.legal].min()

            def residual(pose):
                self.forward(pose)
                gaps = self.gaps()
                position = (self.data.xpos[self.feet] - feet).ravel()
                orientation = np.concatenate([
                    Rotation.from_matrix(rotations[k].T @ self.data.xmat[body].reshape(3, 3)).as_rotvec()
                    for k, body in enumerate(self.feet)])
                torso = Rotation.from_matrix(torso_rotation.T @ self.data.xmat[self.torso].reshape(3, 3)).as_rotvec()
                values = [10000 * position, 800 * orientation,
                          8000 * np.minimum(gaps - np.where(self.legal, -.00015, .003), 0),
                          [20000 * (.02 + .98 * back_weight) * (gaps[self.legal].min() - back_target)],
                          35 * (pose[:3] - reference[:3]), np.array([60, 60, 60]) * torso,
                          1.5 * (pose[6:] - reference[6:])]
                if previous is not None:
                    values.extend([1.5 * (pose[6:] - previous[6:]), 1.5 * (pose[3:6] - previous[3:6])])
                if before_previous is not None:
                    expected = previous + .5 * (previous - before_previous)
                    values.extend([150 * (pose[:3] - expected[:3]),
                                   20 * (pose[3:6] - expected[3:6]), 3 * (pose[6:] - expected[6:])])
                if endpoint_weight:
                    values.append(endpoint_weight * (pose - reference))
                # A soft posture preference, not a proof of static balance:
                # back contact permits some COM excursion beyond foot support.
                feet_xy = self.data.geom_xpos[self.spheres, :2]
                lower = np.array([feet_xy.reshape(-1, 2).min(0),
                                  feet_xy[0].min(0), feet_xy[1].min(0)])
                upper = np.array([feet_xy.reshape(-1, 2).max(0),
                                  feet_xy[0].max(0), feet_xy[1].max(0)])
                com = self.data.subtree_com[1, :2]
                allowance = np.array([.015 * back_weight, 0.])
                values.append(120 * back_weight * np.r_[np.maximum(support_weights @ lower + .006 - allowance - com, 0),
                                          np.maximum(com - support_weights @ upper + .006 - allowance, 0)])
                return np.concatenate(values)

            seed = reference if previous is None else previous
            result = least_squares(residual, np.clip(seed, self.low + 1e-7, self.high - 1e-7),
                                   bounds=(self.low, self.high), max_nfev=100,
                                   ftol=1e-8, xtol=1e-8, gtol=2e-6)
            self.forward(result.x)
            error = float(np.max(np.linalg.norm(self.data.xpos[self.feet] - feet, axis=1)))
            if not np.isfinite(result.x).all() or error > .001:
                raise ValueError(f"video11 IK failed: maximum ankle error {error:g} m")
            return result.x, error

    return Solver()


def prepare_video11(source, output, height=1.2, width=.22, overwrite=False, repeat_blocks=4):
    """Refine the recorded video11 timing with fixed stance feet and rear contact."""
    from scipy.optimize import least_squares
    from scipy.spatial import ConvexHull
    from scipy.spatial.transform import Rotation
    from supermimic.tasks.open_door.geometry import _surface_candidates, _forbidden_back_points

    source, output = Path(source).resolve(), Path(output).resolve()
    destinations = [output, output.with_suffix(".xml"), output.with_suffix(".json")]
    inputs = [source, source.with_suffix(".xml"), source.with_suffix(".json"),
              Path(str(source) + ".json")]
    if output.suffix != ".npz" or {path.resolve() for path in inputs}.intersection(path.resolve() for path in destinations):
        raise ValueError("Use a separate .npz output; source files cannot be overwritten")
    if not np.isfinite([height, width]).all() or height <= 0 or not .22 <= width <= .28:
        raise ValueError("video11 requires positive height and a width between 0.22 and 0.28 m")
    if not isinstance(repeat_blocks, int) or not 0 <= repeat_blocks <= 10:
        raise ValueError("repeat_blocks must be an integer from 0 to 10")
    if not overwrite and any(path.exists() for path in destinations):
        raise FileExistsError("Output already exists; use --overwrite to replace the derived asset")
    clip = load_motion(source)
    if (clip["joint_names"].tolist() != G1_JOINT_NAMES or len(clip["root_pos"]) != 840
            or float(clip["fps"]) != 30 or "object_pos" in clip or "door_angle" in clip):
        raise ValueError("Expected the robot-only 840-frame, 30 Hz video11 G1 export")
    source_hash = digest(source)
    generator_hash = digest(__file__)
    count = len(clip["root_pos"])
    ankle_y = min(.12, width - .133)
    original_count = count

    def smooth(value):
        value = np.clip(value, 0., 1.)
        return value ** 3 * (10 + value * (-15 + 6 * value))

    solver = _make_ledge_solver(height, repeat_blocks)
    xy = clip["root_pos"][420:700, :2]
    _, _, axes = np.linalg.svd(xy - xy.mean(0), full_matrices=False)
    tangent = axes[0] if axes[0] @ (xy[-1] - xy[0]) > 0 else -axes[0]
    yaw = -np.arctan2(tangent[1], tangent[0])
    rotation = Rotation.from_euler("z", yaw)
    matrix = rotation.as_matrix()
    foot_positions = np.empty((count, 2, 3))
    foot_rotations = np.empty((count, 2, 3, 3))
    lowest = np.empty(count)
    for frame in range(count):
        solver.data.qpos[:3] = clip["root_pos"][frame]
        solver.data.qpos[3:7] = clip["root_quat"][frame]
        solver.data.qpos[solver.addresses] = clip["joint_pos"][frame]
        mujoco.mj_forward(solver.model, solver.data)
        foot_positions[frame] = solver.data.xpos[solver.feet] @ matrix.T
        foot_rotations[frame] = matrix @ solver.data.xmat[solver.feet].reshape(2, 3, 3)
        lowest[frame] = np.min(solver.data.geom_xpos[solver.spheres, 2]
                               - solver.model.geom_size[solver.spheres, 0])
    foot_yaw = np.unwrap(Rotation.from_matrix(foot_rotations.reshape(-1, 3, 3)).as_euler("xyz")
                         .reshape(count, 2, 3)[:, :, 2], axis=0)
    # Reviewed FK step intervals from this recording. They are planned phases,
    # not sensor-derived contact labels; every frame retains at least one stance.
    swings = [
        [(56, 72), (138, 156), (177, 195), (350, 366), (394, 411), (445, 463),
         (498, 515), (544, 562), (592, 608), (641, 657), (748, 767), (790, 807)],
        [(118, 137), (157, 174), (198, 213), (367, 384), (414, 430), (467, 483),
         (516, 532), (564, 579), (610, 626), (659, 669), (770, 787), (810, 824)],
    ]
    targets, angles = np.empty_like(foot_positions), np.empty((count, 2))
    stance = np.ones((count, 2), bool)
    for side, intervals in enumerate(swings):
        starts = [0] + [end for start, end in intervals]
        ends = [start for start, end in intervals] + [count - 1]
        anchors, directions = [], []
        for start, end in zip(starts, ends):
            anchor = np.median(foot_positions[start:end + 1, side], axis=0)
            anchor[2] = height + .035
            direction = float(np.median(foot_yaw[start:end + 1, side]))
            if start < 138:
                anchor[1] += .4
            elif start < 177:
                anchor[1] = .25 if side == 0 else .15
            elif start < 748:
                anchor[1] = ankle_y
                anchor[0] += .05 if side == 0 else -.05
            else:
                anchor[0] += .18 if side == 0 else .08
                anchor[1] = .14 if start == 767 else anchor[1] + .12
            anchors.append(anchor)
            directions.append(direction)
            targets[start:end + 1, side] = anchor
            angles[start:end + 1, side] = direction
        for index, (start, end) in enumerate(intervals):
            t = np.linspace(0., 1., end - start + 1)
            weight = smooth(t)
            targets[start:end + 1, side] = anchors[index] + weight[:, None] * (anchors[index + 1] - anchors[index])
            targets[start:end + 1, side, 2] += .025 * 64 * t ** 3 * (1 - t) ** 3
            delta = (directions[index + 1] - directions[index] + np.pi) % (2 * np.pi) - np.pi
            angles[start:end + 1, side] = directions[index] + weight * delta
            stance[start + 1:end, side] = False
    if not stance.any(1).all():
        raise ValueError("video11 plan has no supporting foot")

    # Blend the posture constraint before a foot lifts and after touchdown;
    # switching its bounds with a boolean contact mask creates root jumps.
    from scipy.ndimage import gaussian_filter1d
    support_modes = np.column_stack((stance.all(1), stance[:, 0] & ~stance[:, 1],
                                     stance[:, 1] & ~stance[:, 0])).astype(float)
    support_weights = gaussian_filter1d(support_modes, 3., axis=0, mode="nearest")

    frames = np.arange(count)
    root = clip["root_pos"] @ matrix.T
    root[:, 2] += height - lowest
    root[:, 2] -= .025
    orientation = (rotation * Rotation.from_quat(clip["root_quat"][:, [1, 2, 3, 0]])).as_euler("xyz")
    references = np.c_[root, orientation, clip["joint_pos"][:, :12]]
    back_weight = smooth((frames - 177) / 36) * (1 - smooth((frames - 762) / 35))
    back_required = (frames >= 213) & (frames <= 762)
    for frame in range(count):
        solver.fixed = clip["joint_pos"][frame, 12:]
        solver.forward(references[frame])
        back_y = references[frame, 1] - solver.gaps()[solver.legal].min() - .00015
        baseline = references[frame, 1] + .4
        blend, leave = smooth((frame - 138) / 75), smooth((frame - 762) / 50)
        references[frame, 1] = (1 - blend) * baseline + blend * back_y
        references[frame, 1] = ((1 - leave) * references[frame, 1]
                                + leave * (targets[frame, :, 1].mean() - .045))
        references[frame, 0] += .13 * leave

    # Repeat two recorded step pairs, closing their small endpoint differences.
    # Foot correction follows progress along the path, so planted feet stay fixed.
    source_frames = np.arange(count)
    blend_weight = np.zeros(count)
    extension = 0.
    extension_info = None
    if repeat_blocks:
        start, end = 435, 535
        period = end - start
        stride = float(np.mean(targets[end, :, 0] - targets[start, :, 0]))
        extension = repeat_blocks * stride
        indices = np.r_[np.arange(start), np.tile(np.arange(start, end), repeat_blocks),
                        np.arange(start, count)]
        source_joints = clip["joint_pos"].copy()
        corrected_targets, corrected_angles = targets.copy(), angles.copy()
        corrected_refs, corrected_joints = references.copy(), source_joints.copy()
        reference_delta = references[start] - references[end]
        reference_delta[0] += stride
        joint_delta = source_joints[start] - source_joints[end]
        weight = smooth(np.linspace(0., 1., period + 1))
        corrected_refs[start:end + 1] += weight[:, None] * reference_delta
        corrected_joints[start:end + 1] += weight[:, None] * joint_delta
        for side in range(2):
            foot_delta = targets[start, side] - targets[end, side]
            foot_delta[0] += stride
            yaw_delta = angles[start, side] - angles[end, side]
            progress = ((targets[start:end + 1, side, 0] - targets[start, side, 0])
                        / (targets[end, side, 0] - targets[start, side, 0]))
            corrected_targets[start:end + 1, side] += progress[:, None] * foot_delta
            corrected_angles[start:end + 1, side] += progress * yaw_delta
        # Insert only the closed copies; the original suffix then resumes at
        # the same source pose, translated by the added travel distance.
        def insert(values, corrected):
            return np.concatenate((values[:start], *[corrected[start:end] for _ in range(repeat_blocks)],
                                   values[start:]))
        offsets = np.r_[np.zeros(start), np.repeat(np.arange(repeat_blocks) * stride, period),
                        np.full(count - start, extension)]
        references = insert(references, corrected_refs)
        references[:, 0] += offsets
        targets = insert(targets, corrected_targets)
        targets[:, :, 0] += offsets[:, None]
        angles = insert(angles, corrected_angles)
        stance, back_weight, back_required = stance[indices], back_weight[indices], back_required[indices]
        source_frames = indices
        blend_weight = np.r_[np.zeros(start), np.tile(weight[:-1], repeat_blocks), np.zeros(count - start)]
        clip["joint_pos"] = insert(source_joints, corrected_joints)
        count = len(indices)
        support_modes = np.column_stack((stance.all(1), stance[:, 0] & ~stance[:, 1],
                                         stance[:, 1] & ~stance[:, 0])).astype(float)
        support_weights = gaussian_filter1d(support_modes, 3., axis=0, mode="nearest")
        extension_info = {"source_frames_half_open": [start, end], "added_copies": repeat_blocks,
                          "stride_m": stride, "added_travel_m": extension,
                          "added_frames": repeat_blocks * period, "insertion_before_source_frame": start,
                          "waist_arm_closure_max_rad": float(abs(joint_delta[12:]).max()),
                          "foot_correction_rule": "path progress, constant during stance"}
        # Joint/attitude seam blending changes the back's exact support point.
        for frame in np.flatnonzero(back_required):
            solver.fixed = clip["joint_pos"][frame, 12:]
            solver.forward(references[frame])
            references[frame, 1] -= solver.gaps()[solver.legal].min() + .00015

    scene = mujoco.MjSpec.from_string(scene_xml(height, width).replace("video9_high_ledge", "video11_back_contact_ledge"))
    exit_x, end_x = .72 + extension, 1.5 + extension
    starts, ends = [-.65, .30, exit_x], [.30, exit_x, end_x]
    for name, start, end in zip(("start_platform", "narrow_ledge", "goal_platform"), starts, ends):
        geom = scene.geom(name)
        geom.pos[0], geom.size[0] = (start + end) / 2, (end - start) / 2
    for name, start, end in zip(("entry_wall", "central_wall", "exit_wall"), starts, ends):
        geom = scene.geom(name)
        geom.pos[:] = [(start + end) / 2, -.175, (height + 1.5) / 2]
        geom.size[:] = [(end - start) / 2, .175, (height + 1.5) / 2]
    scene.geom("ledge_edge_mark").pos[0], scene.geom("ledge_edge_mark").size[0] = (.30 + exit_x) / 2, (exit_x - .30) / 2
    scene.compile()
    xml = scene.to_xml()
    poses, errors, previous, before_previous = [], [], None, None
    for frame in range(count):
        solver.fixed = clip["joint_pos"][frame, 12:]
        pose, error = solver.solve(references[frame], targets[frame], angles[frame],
                                   back_weight[frame], support_weights[frame], previous, before_previous)
        poses.append(pose)
        errors.append(error)
        before_previous, previous = previous, pose
        if frame % 60 == 0:
            print(f"video11 IK {frame}/{count}: ankle error {error:.6g} m", flush=True)
    poses = np.array(poses)
    refined = {**clip, "root_pos": poses[:, :3],
               "root_quat": Rotation.from_euler("xyz", poses[:, 3:6]).as_quat()[:, [3, 0, 1, 2]],
               "joint_pos": np.c_[poses[:, 6:], clip["joint_pos"][:, 12:]],
               "planned_stance": stance, "planned_foot_positions": targets,
               "planned_foot_quat": Rotation.from_euler("z", angles.reshape(-1, 1)).as_quat()[:, [3, 0, 1, 2]].reshape(count, 2, 4),
               "back_required": back_required, "back_alignment_weight": back_weight,
               "source_frame_index": source_frames, "cycle_blend_weight": blend_weight,
               "kinematic_only": np.array(True)}

    # Verify the actual finite colliders before publishing the pair. The mesh
    # tip may overhang; heel/forefoot support spheres must stay on the top.
    spec = make_g1_spec(interaction_collisions=True)
    spec.attach(scene, prefix="ledge/", frame=spec.worldbody.add_frame())
    model = spec.compile()
    data = mujoco.MjData(model)
    addresses = [model.joint(name).qposadr[0] for name in G1_JOINT_NAMES]
    torso = model.body("torso_link").id
    feet = [model.body(side + "_ankle_roll_link").id for side in ("left", "right")]
    spheres = np.array([[g for g in range(model.ngeom) if model.geom_bodyid[g] == body
                        and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE] for body in feet])
    walls = {model.geom("ledge/" + name).id for name in ("entry_wall", "central_wall", "exit_wall")}
    platforms = {model.geom("ledge/" + name).id for name in ("start_platform", "narrow_ledge", "goal_platform")}
    back_frames, deepest, stance_gap = 0, 0., 0.
    for frame in range(count):
        data.qpos[:3], data.qpos[3:7] = refined["root_pos"][frame], refined["root_quat"][frame]
        data.qpos[addresses] = refined["joint_pos"][frame]
        mujoco.mj_forward(model, data)
        legal_contacts = 0
        for contact in data.contact:
            first, second = map(int, contact.geom)
            if first in walls or second in walls:
                robot_geom = second if first in walls else first
                body = model.body(model.geom_bodyid[robot_geom]).name
                local = (contact.pos - data.xpos[torso]) @ data.xmat[torso].reshape(3, 3)
                if _forbidden_back_points(body, "torso_link", local[None])[0] or contact.dist < -.0005:
                    raise ValueError(f"Frame {frame}: forbidden or excessive wall contact")
                legal_contacts += 1
            if first in platforms or second in platforms:
                robot_geom = second if first in platforms else first
                if model.geom_bodyid[robot_geom] not in feet or contact.dist < -.0005:
                    raise ValueError(f"Frame {frame}: invalid platform contact")
            deepest = min(deepest, float(contact.dist))
        if back_required[frame] and not legal_contacts:
            raise ValueError(f"Frame {frame}: missing required back contact")
        back_frames += bool(legal_contacts and back_required[frame])
        for side in np.flatnonzero(stance[frame]):
            ids = spheres[side]
            centers, radii = data.geom_xpos[ids], model.geom_size[ids, 0]
            gap = np.abs(centers[:, 2] - radii - height).max()
            stance_gap = max(stance_gap, float(gap))
            if gap > .001:
                raise ValueError(f"Frame {frame}: heel/forefoot is not on the platform")
            for signs in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                points = centers[:, :2] + radii[:, None] * signs
                x, y = points.T
                support = ((x >= -.65) & (x <= .30) & (y >= REAR) & (y <= FRONT)
                           | (x >= .30) & (x <= exit_x) & (y >= 0) & (y <= width)
                           | (x >= exit_x) & (x <= end_x) & (y >= REAR) & (y <= FRONT))
                if not support.all():
                    raise ValueError(f"Frame {frame}: heel/forefoot extends outside the platform")
    if digest(source) != source_hash or digest(__file__) != generator_hash:
        raise ValueError("Source or generator changed during optimization")
    metadata = {
        "method": "source-timed bounded root/leg IK with locked stance feet and rear-wall contact",
        "source": str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source),
        "source_sha256": source_hash, "generator_sha256": generator_hash,
        "robot_xml_sha256": digest(ROOT / "data/g1_description/g1_29dof.xml"),
        "scene_xml_sha256": hashlib.sha256(xml.encode()).hexdigest(),
        "frames": count, "fps": 30., "duration_s": (count - 1) / 30,
        "coordinate_frame": "+X along traversal, +Y away from wall, +Z up; wxyz",
        "alignment": {"yaw_degrees": float(np.rad2deg(yaw)), "fit_frames_half_open": [420, 700]},
        "preserved": {"source_frames": original_count, "step_timing": True,
                      "waist_and_arm_joints": "source-mapped, with documented cycle seam blending",
                      "source_file": True, "modified": "root/legs and cycle seam blending"},
        "extension": extension_info,
        "geometry": {"platform_top_m": height, "lower_floor_z_m": 0., "narrow_width_m": width,
                     "narrow_length_m": exit_x - .30, "start_x_m": [-.65, .30], "narrow_x_m": [.30, exit_x],
                     "goal_x_m": [exit_x, end_x], "landing_y_m": [REAR, FRONT],
                     "wall_face_y_m": 0., "landing_wall_face_y_m": 0., "wall_top_m": height + 1.5},
        "planned_contact": {"source_swings_frames_closed": swings,
                            "back_required_frames_closed": [int(np.flatnonzero(back_required)[0]), int(np.flatnonzero(back_required)[-1])],
                            "back_target_gap_m": -.00015, "other_wall_clearance_m": .003,
                            "swing_height_m": .025, "stance_ankle_y_m": ankle_y,
                            "heel_and_forefoot_support_required": True, "toe_mesh_overhang_allowed": True,
                            "support_posture_smoothing_frames": 3., "com_wall_allowance_m": .015,
                            "temporal_velocity_retention": .5, "back_target_minimum_weight": .02,
                            "core_ankle_x_adjustment_m": [.05, -.05],
                            "root_height_target_adjustment_m": -.025, "minimum_knee_angle_degrees": 15.,
                            "force_labels": False, "phases_are_inferred_from_source_fk": True},
        "ik_max_ankle_error_m": max(errors), "kinematic_only": True,
        "geometry_checks": {"required_back_frames": int(back_required.sum()),
                            "frames_with_required_back_contact": int(back_frames),
                            "max_stance_sphere_height_error_m": stance_gap,
                            "max_contact_penetration_m": -deepest},
        "closed_loop_dynamics_validated": False,
    }
    source_metadata = Path(str(source) + ".json")
    if source_metadata.is_file():
        metadata["source_metadata_sha256"] = digest(source_metadata)
    refined.update(scene_xml_sha256=np.array(metadata["scene_xml_sha256"]),
                   provenance=np.array(json.dumps(metadata, ensure_ascii=False)))
    output.parent.mkdir(parents=True, exist_ok=True)
    save_motion(output, refined)
    output.with_suffix(".xml").write_text(xml)
    metadata["reference_sha256"] = digest(output)
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print(f"Saved {output} and paired XML/JSON; height={height:g} m, width={width:g} m")


def repair_video11_local(source, output, overwrite=False):
    """Filter noisy arm samples, shorten waits, and adjust one exit landing."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import savgol_filter
    from scipy.spatial.transform import Rotation, Slerp
    from supermimic.tasks.open_door.geometry import _forbidden_back_points

    source, output = Path(source).resolve(), Path(output).resolve()
    inputs = [source, source.with_suffix(".xml"), source.with_suffix(".json")]
    outputs = [output, output.with_suffix(".xml"), output.with_suffix(".json")]
    if output.suffix != ".npz" or set(inputs).intersection(outputs):
        raise ValueError("Use a separate .npz output; the original reference must be preserved")
    if not overwrite and any(path.exists() for path in outputs):
        raise FileExistsError("Output exists; use --overwrite to replace it")
    signatures = {str(path): digest(path) for path in [*inputs, Path(__file__)]}
    base = load_motion(source)
    if (len(base["root_pos"]) != 1240 or float(base["fps"]) != 30
            or base["joint_names"].tolist() != G1_JOINT_NAMES):
        raise ValueError("Local repair expects the original 1240-frame long video11 reference")
    clip = {key: value.copy() for key, value in base.items()}

    def smooth(t):
        t = np.clip(t, 0., 1.)
        return t ** 3 * (10 + t * (-15 + 6 * t))

    # Preserve the original root, legs, turn and arm poses; remove only the
    # small frame-to-frame arm noise, fading the filter at the window edges.
    frames = np.arange(1240)
    arm_frames = np.arange(55, 145)
    arm_weight = smooth((arm_frames - 55) / 10) * smooth((144 - arm_frames) / 10)
    filtered = savgol_filter(base["joint_pos"][:, 15:], 11, 3, axis=0)
    clip["joint_pos"][55:145, 15:] += (filtered[55:145] - base["joint_pos"][55:145, 15:]) * arm_weight[:, None]
    # Only the first left exit landing changes. The following original left
    # swing gradually absorbs the offset and returns to its original target.
    offset = .14 * smooth((frames - 1148) / 19) * (1 - smooth((frames - 1190) / 17))
    clip["planned_foot_positions"][:, 0, 1] += offset
    solver = _make_ledge_solver(1.2, 4)
    references = np.c_[base["root_pos"], Rotation.from_quat(base["root_quat"][:, [1, 2, 3, 0]])
                       .as_euler("xyz"), base["joint_pos"][:, :12]]
    angles = Rotation.from_quat(base["planned_foot_quat"].reshape(-1, 4)[:, [1, 2, 3, 0]])
    angles = angles.as_euler("xyz")[:, 2].reshape(-1, 2)
    stance = base["planned_stance"]
    modes = np.column_stack((stance.all(1), stance[:, 0] & ~stance[:, 1],
                             stance[:, 1] & ~stance[:, 0])).astype(float)
    weights = gaussian_filter1d(modes, 3., axis=0, mode="nearest")
    previous, before = references[1147].copy(), references[1146].copy()
    for frame in range(1148, 1208):
        solver.fixed = base["joint_pos"][frame, 12:]
        pose, _ = solver.solve(references[frame], clip["planned_foot_positions"][frame], angles[frame],
                               float(base["back_alignment_weight"][frame]), weights[frame], previous, before)
        before, previous = previous, pose
        clip["root_pos"][frame] = pose[:3]
        clip["root_quat"][frame] = Rotation.from_euler("xyz", pose[3:6]).as_quat()[[3, 0, 1, 2]]
        clip["joint_pos"][frame, :12] = pose[6:]

    # Keep the start of each weight transfer at its original speed. Shorten
    # only the subsequent double-support pause; no replacement gait is used.
    source_time = np.r_[np.arange(238), np.linspace(238, 350, 29)[:-1],
                        np.arange(350, 1089), np.linspace(1089, 1148, 16)[:-1], np.arange(1148, 1240)]
    lower = np.floor(source_time).astype(int)
    upper = np.minimum(lower + 1, 1239)
    fraction = source_time - lower
    exact = fraction == 0
    refined = {}
    for key, value in clip.items():
        if value.shape and value.shape[0] == 1240:
            if key == "root_quat":
                refined[key] = Slerp(frames, Rotation.from_quat(value[:, [1, 2, 3, 0]]))(
                    source_time).as_quat()[:, [3, 0, 1, 2]]
            elif key == "planned_foot_quat":
                refined[key] = np.stack([Slerp(frames, Rotation.from_quat(value[:, side][:, [1, 2, 3, 0]]))(
                    source_time).as_quat()[:, [3, 0, 1, 2]] for side in range(2)], axis=1)
            elif value.dtype.kind == "b":
                refined[key] = value[lower] & value[upper]
            elif value.dtype.kind in "fiu":
                w = fraction.reshape((-1,) + (1,) * (value.ndim - 1))
                refined[key] = (1 - w) * value[lower] + w * value[upper]
            else:
                refined[key] = value[lower]
            refined[key][exact] = value[lower[exact]]
        else:
            refined[key] = value
    refined["base_frame_coordinate"] = source_time
    refined["base_frame_index"] = np.where(exact, lower, -1)
    # Reject any accidental whole-segment rewrite outside the approved edits.
    untouched = exact & ~((source_time >= 55) & (source_time < 145)) & ~((source_time >= 1148) & (source_time < 1208))
    for key in ("root_pos", "root_quat", "joint_pos"):
        if not np.array_equal(refined[key][untouched], base[key][lower[untouched]]):
            raise ValueError(f"Local repair changed an unrelated {key} sample")
    if not np.array_equal(clip["root_pos"][:1148], base["root_pos"][:1148]):
        raise ValueError("Local arm filtering must not change the original entry root trajectory")

    scene = mujoco.MjSpec.from_file(str(inputs[1]))
    for name in ("start_mark", "goal_mark"):
        marker = scene.geom(name)
        if marker is not None:
            scene.delete(marker)
    scene.compile()
    xml = scene.to_xml()
    spec = make_g1_spec(interaction_collisions=True)
    foot_names = [side + "_ankle_roll_link_object_collision" for side in ("left", "right")]
    spec.add_pair(name="local_repair_foot_pair", geomname1=foot_names[0], geomname2=foot_names[1])
    spec.attach(mujoco.MjSpec.from_string(xml), prefix="ledge/", frame=spec.worldbody.add_frame())
    model = spec.compile()
    data = mujoco.MjData(model)
    addresses = [model.joint(name).qposadr[0] for name in G1_JOINT_NAMES]
    torso = model.body("torso_link").id
    foot_ids = {model.geom(name).id for name in foot_names}
    foot_bodies = [model.body(side + "_ankle_roll_link").id for side in ("left", "right")]
    spheres = [[g for g in range(model.ngeom) if model.geom_bodyid[g] == body
                and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE] for body in foot_bodies]
    walls = {model.geom("ledge/" + name).id for name in ("entry_wall", "central_wall", "exit_wall")}
    tops = {model.geom("ledge/" + name).id for name in ("start_platform", "narrow_ledge", "goal_platform")}
    ground = tops | {model.geom("ledge/lower_floor").id}
    mujoco.mj_forward(model, data)
    rectangles = [(data.geom_xpos[g, :2] - model.geom_size[g, :2],
                   data.geom_xpos[g, :2] + model.geom_size[g, :2]) for g in tops]
    for frame in range(len(source_time)):
        data.qpos[:3], data.qpos[3:7] = refined["root_pos"][frame], refined["root_quat"][frame]
        data.qpos[addresses] = refined["joint_pos"][frame]
        mujoco.mj_forward(model, data)
        back_contact = False
        for contact in data.contact:
            a, b = map(int, contact.geom)
            if {a, b} == foot_ids:
                raise ValueError(f"Frame {frame}: foot meshes overlap")
            if a in walls or b in walls:
                robot = b if a in walls else a
                point = (contact.pos - data.xpos[torso]) @ data.xmat[torso].reshape(3, 3)
                if (_forbidden_back_points(model.body(model.geom_bodyid[robot]).name, "torso_link", point[None])[0]
                        or contact.dist < -.0005):
                    raise ValueError(f"Frame {frame}: forbidden or excessive wall contact")
                back_contact = True
            if a in ground or b in ground:
                robot = b if a in ground else a
                if model.geom_bodyid[robot] not in foot_bodies or contact.dist < -.001:
                    raise ValueError(f"Frame {frame}: invalid ground contact")
        if refined["back_required"][frame] and not back_contact:
            raise ValueError(f"Frame {frame}: missing back contact")
        for side in np.flatnonzero(refined["planned_stance"][frame]):
            ids = spheres[side]
            centers, radius = data.geom_xpos[ids], model.geom_size[ids, 0]
            if abs(centers[:, 2] - radius - 1.2).max() > .001:
                raise ValueError(f"Frame {frame}: supporting foot leaves the top")
            for signs in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                points = centers[:, :2] + radius[:, None] * signs
                supported = np.zeros(len(ids), bool)
                for low, high in rectangles:
                    supported |= ((points >= low) & (points <= high)).all(1)
                if not supported.all():
                    raise ValueError(f"Frame {frame}: supporting heel/forefoot leaves the platform")
    if any(digest(path) != signature for path, signature in signatures.items()):
        raise ValueError("Local repair input or generator changed during processing")
    metadata = dict(method="bounded local filtering, pause retiming and one left exit landing adjustment",
                    source=str(source), source_sha256=digest(source), input_sha256=signatures,
                    generator_sha256=digest(__file__), scene_xml_sha256=hashlib.sha256(xml.encode()).hexdigest(),
                    robot_xml_sha256=digest(ROOT / "data/g1_description/g1_29dof.xml"),
                    geometry=json.loads(inputs[2].read_text())["geometry"],
                    frames=len(source_time), fps=30., duration_s=(len(source_time) - 1) / 30,
                    arm_filter=dict(source_frames_half_open=[55, 145], window=11, order=3,
                                    max_joint_change_degrees=float(np.rad2deg(abs(clip["joint_pos"][:, 15:] - base["joint_pos"][:, 15:])).max())),
                    pause_retiming=[dict(source_frames_closed=[238, 350], output_intervals=28),
                                    dict(source_frames_closed=[1089, 1148], output_intervals=15)],
                    exit_local_repair=dict(source_frames_half_open=[1148, 1208], left_landing_y_offset_m=.14),
                    unchanged_samples=int(untouched.sum()), donor_segments_used=False,
                    kinematic_only=True, closed_loop_dynamics_validated=False)
    refined.update(provenance=np.array(json.dumps(metadata, ensure_ascii=False)),
                   scene_xml_sha256=np.array(metadata["scene_xml_sha256"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    save_motion(output, refined)
    output.with_suffix(".xml").write_text(xml)
    metadata["reference_sha256"] = digest(output)
    output.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(f"Saved local repair: {output} ({len(source_time)} frames)")



def extend_video11_exit(source, output, overwrite=False, paced=False):
    """Reuse local sideways steps; paced mode outputs the crossing before departure."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation, Slerp
    from supermimic.tasks.open_door.geometry import _forbidden_back_points

    source, output = Path(source).resolve(), Path(output).resolve()
    inputs = [source, source.with_suffix(".xml"), source.with_suffix(".json")]
    outputs = [output, output.with_suffix(".xml"), output.with_suffix(".json")]
    if output.suffix != ".npz" or set(inputs).intersection(outputs):
        raise ValueError("Use a separate .npz output; preserve the accepted source")
    if not overwrite and any(path.exists() for path in outputs):
        raise FileExistsError("Output exists; use --overwrite to replace it")
    signatures = {str(path): digest(path) for path in [*inputs, Path(__file__)]}
    # Keep the original floating-point samples, including quaternion rounding.
    with np.load(source, allow_pickle=False) as archive:
        base = dict(archive)
    source_count = 1292 if paced else 1112
    if (len(base["root_pos"]) != source_count or float(base["fps"]) != 30
            or base["joint_names"].tolist() != G1_JOINT_NAMES):
        raise ValueError(f"Exit extension expects the accepted {source_count}-frame, 30 Hz video11 reference")
    geometry = json.loads(inputs[2].read_text())["geometry"]
    height = geometry["platform_top_m"]
    solver = _make_ledge_solver(height, 4)
    per_frame = [key for key, value in base.items() if value.shape and value.shape[0] == source_count]

    def smooth(t):
        t = np.clip(t, 0., 1.)
        return t ** 3 * (10 + t * (-15 + 6 * t))

    def sample(times, values=base):
        source_frames = np.arange(len(values["root_pos"]))
        lower = np.floor(times).astype(int)
        upper = np.minimum(lower + 1, len(source_frames) - 1)
        fraction = times - lower
        result = {}
        for key in per_frame:
            value = values[key]
            if key in ("root_quat", "planned_foot_quat"):
                if value.ndim == 2:
                    result[key] = Slerp(source_frames, Rotation.from_quat(value[:, [1, 2, 3, 0]]))(
                        times).as_quat()[:, [3, 0, 1, 2]]
                else:
                    result[key] = np.stack([Slerp(source_frames, Rotation.from_quat(
                        value[:, side][:, [1, 2, 3, 0]]))(times).as_quat()[:, [3, 0, 1, 2]]
                        for side in range(2)], axis=1)
            elif value.dtype.kind == "b":
                result[key] = value[lower] & value[upper]
            else:
                weight = fraction.reshape((-1,) + (1,) * (value.ndim - 1))
                result[key] = (1 - weight) * value[lower] + weight * value[upper]
            if paced:
                exact = fraction == 0
                if value.dtype.kind in "iu":
                    result[key] = np.full((len(times),) + value.shape[1:], -1, dtype=value.dtype)
                # SLERP normalizes quaternions. Restore every original sample
                # exactly when shortening pauses without editing its pose.
                result[key][exact] = value[lower[exact]]
        return result

    def cycle(anchor, start, end, displacement, back_contact, intervals, output_intervals=None):
        times = np.linspace(start, end, intervals + 1)
        part = sample(times)
        u = np.linspace(0., 1., intervals + 1)
        closure = smooth(u)
        envelope = smooth(u / .12) * smooth((1 - u) / .12)
        displacement = np.asarray(displacement)
        axis = int(np.argmax(abs(displacement)))
        feet = np.repeat(anchor["planned_foot_positions"][None], intervals + 1, axis=0)
        for side in range(2):
            donor = part["planned_foot_positions"][:, side]
            progress = (donor[:, axis] - donor[0, axis]) / (donor[-1, axis] - donor[0, axis])
            feet[:, side] += np.clip(progress, 0., 1.)[:, None] * displacement
            feet[:, side, 2] += donor[:, 2] - donor[0, 2]
        root_delta = part["root_pos"] - part["root_pos"][0]
        root_delta -= closure[:, None] * root_delta[-1]
        part["root_pos"] = (anchor["root_pos"] + envelope[:, None] * root_delta
                            + closure[:, None] * displacement)
        if paced:
            # Recover the recorded knee clearance between the seam poses.
            part["root_pos"][:, 2] -= envelope * (anchor["root_pos"][2] - base["root_pos"][start, 2])
        rotations = Rotation.from_quat(part["root_quat"][:, [1, 2, 3, 0]])
        delta_angles = (rotations[0].inv() * rotations).as_rotvec()
        delta_angles -= closure[:, None] * delta_angles[-1]
        anchor_rotation = Rotation.from_quat(anchor["root_quat"][[1, 2, 3, 0]])
        if paced:
            delta_angles += (anchor_rotation.inv() * rotations[0]).as_rotvec()
        part["root_quat"] = (anchor_rotation * Rotation.from_rotvec(
            envelope[:, None] * delta_angles)).as_quat()[:, [3, 0, 1, 2]]
        delta_joints = part["joint_pos"] - part["joint_pos"][0]
        delta_joints -= closure[:, None] * delta_joints[-1]
        part["joint_pos"] = anchor["joint_pos"] + envelope[:, None] * delta_joints
        if paced:
            part["joint_pos"][:, 12:] = anchor["joint_pos"][12:]
        part["planned_foot_positions"] = feet
        part["planned_foot_quat"] = np.repeat(anchor["planned_foot_quat"][None], intervals + 1, axis=0)
        part["back_required"] = np.full(intervals + 1, back_contact, dtype=bool)
        part["back_alignment_weight"] = np.full(intervals + 1, float(back_contact))
        references = np.c_[part["root_pos"], Rotation.from_quat(
            part["root_quat"][:, [1, 2, 3, 0]]).as_euler("xyz"), part["joint_pos"][:, :12]]
        yaws = Rotation.from_quat(anchor["planned_foot_quat"][:, [1, 2, 3, 0]]).as_euler("xyz")[:, 2]
        stance = part["planned_stance"]
        modes = np.column_stack((stance.all(1), stance[:, 0] & ~stance[:, 1],
                                 stance[:, 1] & ~stance[:, 0])).astype(float)
        weights = gaussian_filter1d(modes, 3., axis=0, mode="nearest")
        previous = before = references[0].copy()
        for frame in range(1, intervals):
            solver.fixed = part["joint_pos"][frame, 12:]
            reference = references[frame].copy()
            if back_contact:
                solver.forward(reference)
                reference[1] += -.00015 - solver.gaps()[solver.legal].min()
            if paced:
                # Retain the recorded root progress; only solve legs against
                # fixed stance anchors instead of shifting the root for COM.
                pose = reference.copy()
                original_angles = pose[3:6].copy()

                def orientation_residual(angles):
                    pose[3:6] = angles
                    solver.forward(pose)
                    pose[1] += -.00015 - solver.gaps()[solver.legal].min()
                    solver.forward(pose)
                    return np.r_[1000 * np.minimum(solver.gaps()[~solver.legal] - .003, 0),
                                 10 * (angles - original_angles)]

                correction = least_squares(orientation_residual, original_angles, max_nfev=50,
                                            ftol=1e-10, xtol=1e-10, gtol=1e-9)
                orientation_residual(correction.x)
                if not correction.success:
                    raise ValueError(f"Paced sideways back alignment failed at frame {frame}")
                foot_rotations = Rotation.from_euler("z", yaws[:, None]).as_matrix()
                for side in range(2):
                    ids = slice(6 + 6 * side, 12 + 6 * side)
                    initial = pose[ids].copy()

                    def residual(q):
                        pose[ids] = q
                        solver.forward(pose)
                        body = solver.feet[side]
                        actual = solver.data.xmat[body].reshape(3, 3)
                        return np.r_[1000 * (solver.data.xpos[body] - feet[frame, side]),
                                     100 * Rotation.from_matrix(foot_rotations[side].T @ actual).as_rotvec()]

                    solved = least_squares(residual, np.clip(initial, solver.low[ids] + 1e-7, solver.high[ids] - 1e-7),
                                           bounds=(solver.low[ids], solver.high[ids]), max_nfev=100,
                                           ftol=1e-10, xtol=1e-10, gtol=1e-9)
                    if not solved.success or np.linalg.norm(residual(solved.x)[:3]) > .5:
                        raise ValueError(f"Paced sideways leg IK failed at frame {frame}, side {side}")
                    pose[ids] = solved.x
            else:
                endpoint_weight = 300 * (1 - smooth(min(u[frame], 1 - u[frame]) / .15))
                pose, _ = solver.solve(reference, feet[frame], yaws, float(back_contact),
                                       weights[frame], previous, before, endpoint_weight)
            before, previous = previous, pose
            part["root_pos"][frame] = pose[:3]
            part["root_quat"][frame] = Rotation.from_euler("xyz", pose[3:6]).as_quat()[[3, 0, 1, 2]]
            part["joint_pos"][frame, :12] = pose[6:]
            if frame % 15 == 0:
                print(f"Exit extension {'sideways' if back_contact else 'forward'} IK {frame}/{intervals}", flush=True)
        # The source endpoint is already feasible; retain its exact pose so the
        # translated original exit and final hold have no posture discontinuity.
        for frame, shift in ((0, np.zeros(3)), (-1, displacement)):
            for key in ("root_pos", "root_quat", "joint_pos", "planned_foot_positions", "planned_foot_quat"):
                part[key][frame] = anchor[key]
            part["root_pos"][frame] += shift
            part["planned_foot_positions"][frame] += shift
            part["planned_stance"][frame] = True
        if output_intervals is not None and output_intervals != intervals:
            # Slow the validated IK path without changing its geometry or
            # asking the frame-dependent continuity penalty for a new path.
            retimed = sample(np.linspace(0, intervals, output_intervals + 1), part)
            for key in per_frame:
                retimed[key][[0, -1]] = part[key][[0, -1]]
            part = retimed
            times = np.linspace(start, end, output_intervals + 1)
        return {key: value[1:] for key, value in part.items()}, times[1:]

    splice = 1020
    sideways = np.array([1.95 - base["root_pos"][splice, 0] if paced else .18, 0., 0.])
    hold_frames = 15
    anchor = {key: base[key][splice].copy() for key in per_frame}
    side_ik_intervals = 152 if paced else 60
    cycle_start, cycle_end = (479, 631) if paced else (431, 479)
    extra_sideways, side_times = cycle(anchor, cycle_start, cycle_end, sideways, True,
                                       side_ik_intervals, None if paced else 105)
    refined = {key: value.copy() for key, value in base.items() if key not in per_frame}
    if paced:
        u = np.linspace(0., 1., 21)
        # Keep endpoint timing at the first weight transfer; the second has
        # nearly stationary endpoints and tolerates a uniform shorter transfer.
        prefix_times = np.r_[np.arange(45, 72), 72 + 20 * u + 26 * smooth(u),
                             np.arange(119, 985), np.linspace(985, splice, 21)]
        prefix = sample(prefix_times)
        side_start, exit_start = len(prefix_times), len(prefix_times) + len(side_times)
        refined.update({key: np.concatenate((prefix[key], extra_sideways[key])) for key in per_frame})
        coordinates = np.r_[prefix_times, np.full(len(side_times), -1.)]
        refined["reuse_source_frame_coordinate"] = np.r_[prefix_times, side_times]
        refined["pacing_source_frame_coordinate"] = coordinates.copy()
        refined["pacing_source_frame_index"] = np.where(coordinates == np.floor(coordinates), coordinates, -1).astype(int)
        exact = np.flatnonzero(refined["pacing_source_frame_index"] >= 0)
        for key in per_frame:
            if not np.array_equal(refined[key][exact], base[key][refined["pacing_source_frame_index"][exact]]):
                raise ValueError(f"Pacing changed an untouched {key} sample")
        # Remove the stand-up/crouch at the join without changing step timing,
        # root XY/orientation, upper body, or planned foot poses.
        begin, end = 925, 956
        heights = refined["root_pos"][:, 2].copy()
        length = end - begin
        d0 = (3 * heights[begin] - 4 * heights[begin - 1] + heights[begin - 2]) / 2
        dd0 = heights[begin] - 2 * heights[begin - 1] + heights[begin - 2]
        d1 = (-3 * heights[end] + 4 * heights[end + 1] - heights[end + 2]) / 2
        dd1 = heights[end] - 2 * heights[end + 1] + heights[end + 2]
        coefficients = np.array([heights[begin], length * d0, length ** 2 * dd0 / 2, 0., 0., 0.])
        coefficients[3:] = np.linalg.solve([[1, 1, 1], [3, 4, 5], [6, 12, 20]],
            [heights[end] - coefficients.sum(), length * d1 - coefficients[1] - 2 * coefficients[2],
             length ** 2 * dd1 - 2 * coefficients[2]])
        u = np.arange(length + 1) / length
        bridge = sum(coefficients[k] * u ** k for k in range(6))
        bridge[[0, -1]] = heights[[begin, end]]
        if np.diff(bridge).max() > 1e-12 or bridge.min() < heights[end] - 1e-12:
            raise ValueError("Sideways transition height must decrease smoothly without a new bump")
        refined["root_pos"][begin + 1:end, 2] = bridge[1:-1]
        leg_limits = solver.model.jnt_range[[solver.model.joint(name).id for name in G1_JOINT_NAMES[:12]]]
        for frame in range(begin + 1, end):
            solver.data.qpos[:3] = refined["root_pos"][frame]
            solver.data.qpos[3:7] = refined["root_quat"][frame]
            solver.data.qpos[solver.addresses] = refined["joint_pos"][frame]
            for side in (0, 1):
                ids = np.arange(6 * side, 6 * side + 6)
                reference = refined["joint_pos"][frame, ids].copy()
                target = refined["planned_foot_positions"][frame, side]
                rotation = Rotation.from_quat(refined["planned_foot_quat"][frame, side][[1, 2, 3, 0]]).as_matrix()
                low, high = leg_limits[ids].T

                def residual(q):
                    solver.data.qpos[solver.addresses[ids]] = q
                    mujoco.mj_kinematics(solver.model, solver.data)
                    body = solver.feet[side]
                    actual = solver.data.xmat[body].reshape(3, 3)
                    return np.r_[1000 * (solver.data.xpos[body] - target),
                                 100 * Rotation.from_matrix(rotation.T @ actual).as_rotvec(), .1 * (q - reference)]

                initial = np.clip(refined["joint_pos"][frame - 1, ids], low + 1e-8, high - 1e-8)
                solved = least_squares(residual, initial, bounds=(low + 1e-8, high - 1e-8), max_nfev=100,
                                       ftol=1e-11, xtol=1e-11, gtol=1e-9)
                if not solved.success or np.linalg.norm(residual(solved.x)[:3]) > .5:
                    raise ValueError(f"Sideways height repair leg IK failed at frame {frame}, side {side}")
                refined["joint_pos"][frame, ids] = solved.x
        coordinates[begin + 1:end] = -1
        refined["pacing_source_frame_coordinate"][begin + 1:end] = -1
        refined["pacing_source_frame_index"][begin + 1:end] = -1
        height_bridge = dict(boundary_frames_closed=[begin, end], changed_frames_half_open=[begin + 1, end],
                             method="monotone quintic root Z with outside first/second derivatives; stance-foot leg IK",
                             quintic_coefficients_normalized_time=coefficients.tolist(),
                             max_root_lowering_m=float((heights[begin:end + 1] - bridge).max()))
    else:
        suffix = {key: base[key][splice + 1:].copy() for key in per_frame}
        suffix["root_pos"] += sideways
        suffix["planned_foot_positions"] += sideways
        anchor = {key: suffix[key][-1].copy() for key in per_frame}
        extra_forward, forward_times = cycle(anchor, 1062, 1097, [0., .20, 0.], False, 60)
        hold = {key: np.repeat(value[-1:], hold_frames, axis=0) for key, value in extra_forward.items()}
        side_start = splice + 1
        exit_start = side_start + len(side_times)
        forward_start = exit_start + len(suffix["root_pos"])
        hold_start = forward_start + len(forward_times)
        refined.update({key: np.concatenate((base[key][:splice + 1], extra_sideways[key], suffix[key],
                                            extra_forward[key], hold[key])) for key in per_frame})
        coordinates = np.r_[np.arange(side_start), np.full(len(side_times), -1), np.arange(side_start, 1112),
                            np.full(len(forward_times) + hold_frames, -1)]
        refined["reuse_source_frame_coordinate"] = np.r_[np.arange(splice + 1), side_times,
                                                        np.arange(splice + 1, 1112), forward_times,
                                                        np.full(hold_frames, forward_times[-1])]
        for key in ("root_pos", "root_quat", "joint_pos", "planned_stance", "planned_foot_positions", "planned_foot_quat"):
            if not np.array_equal(refined[key][:splice + 1], base[key][:splice + 1]):
                raise ValueError(f"Exit extension modified an unrelated {key} prefix sample")
    refined["base_frame_coordinate"] = coordinates.astype(float)
    refined["base_frame_index"] = np.where(coordinates == np.floor(coordinates), coordinates, -1).astype(int)
    xml = inputs[1].read_bytes()
    spec = make_g1_spec(interaction_collisions=True)
    foot_names = [side + "_ankle_roll_link_object_collision" for side in ("left", "right")]
    spec.add_pair(name="exit_extension_foot_pair", geomname1=foot_names[0], geomname2=foot_names[1])
    spec.attach(mujoco.MjSpec.from_string(xml.decode()), prefix="ledge/", frame=spec.worldbody.add_frame())
    model = spec.compile()
    data = mujoco.MjData(model)
    addresses = [model.joint(name).qposadr[0] for name in G1_JOINT_NAMES]
    torso = model.body("torso_link").id
    foot_ids = {model.geom(name).id for name in foot_names}
    foot_bodies = [model.body(side + "_ankle_roll_link").id for side in ("left", "right")]
    spheres = [[g for g in range(model.ngeom) if model.geom_bodyid[g] == body
                and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE] for body in foot_bodies]
    walls = {model.geom("ledge/" + name).id for name in ("entry_wall", "central_wall", "exit_wall")}
    tops = {model.geom("ledge/" + name).id for name in ("start_platform", "narrow_ledge", "goal_platform")}
    ground = tops | {model.geom("ledge/lower_floor").id}
    mujoco.mj_forward(model, data)
    rectangles = [(data.geom_xpos[g, :2] - model.geom_size[g, :2],
                   data.geom_xpos[g, :2] + model.geom_size[g, :2]) for g in tops]
    max_penetration, max_stance_height_error = 0., 0.
    for frame in range(len(coordinates)):
        data.qpos[:3], data.qpos[3:7] = refined["root_pos"][frame], refined["root_quat"][frame]
        data.qpos[addresses] = refined["joint_pos"][frame]
        mujoco.mj_forward(model, data)
        back_contact = False
        for contact in data.contact:
            a, b = map(int, contact.geom)
            if {a, b} == foot_ids:
                raise ValueError(f"Frame {frame}: foot meshes overlap ({contact.dist:g} m)")
            if a in walls or b in walls:
                robot = b if a in walls else a
                point = (contact.pos - data.xpos[torso]) @ data.xmat[torso].reshape(3, 3)
                if (_forbidden_back_points(model.body(model.geom_bodyid[robot]).name, "torso_link", point[None])[0]
                        or contact.dist < -.0005):
                    raise ValueError(f"Frame {frame}: forbidden or excessive wall contact ({contact.dist:g} m)")
                back_contact = True
            if a in ground or b in ground:
                robot = b if a in ground else a
                max_penetration = max(max_penetration, -float(contact.dist))
                if model.geom_bodyid[robot] not in foot_bodies or contact.dist < -.001:
                    raise ValueError(f"Frame {frame}: invalid ground contact ({contact.dist:g} m)")
        if refined["back_required"][frame] and not back_contact:
            raise ValueError(f"Frame {frame}: missing back contact")
        for side in np.flatnonzero(refined["planned_stance"][frame]):
            ids = spheres[side]
            centers, radius = data.geom_xpos[ids], model.geom_size[ids, 0]
            error = float(abs(centers[:, 2] - radius - height).max())
            max_stance_height_error = max(max_stance_height_error, error)
            if error > .001:
                raise ValueError(f"Frame {frame}: supporting foot leaves the top ({error:g} m)")
            for signs in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                points = centers[:, :2] + radius[:, None] * signs
                supported = np.zeros(len(ids), bool)
                for low, high in rectangles:
                    supported |= ((points >= low) & (points <= high)).all(1)
                if not supported.all():
                    raise ValueError(f"Frame {frame}: supporting heel/forefoot leaves the platform")
    if any(digest(path) != signature for path, signature in signatures.items()):
        raise ValueError("Exit extension input or generator changed during processing")
    metadata = dict(method="local reuse of accepted sideways and forward steps to extend the exit",
                    source=str(source), source_sha256=digest(source), input_sha256=signatures,
                    generator_sha256=digest(__file__), scene_xml_sha256=hashlib.sha256(xml).hexdigest(),
                    robot_xml_sha256=digest(ROOT / "data/g1_description/g1_29dof.xml"), geometry=geometry,
                    frames=len(coordinates), fps=30., duration_s=(len(coordinates) - 1) / 30,
                    unchanged_prefix_frames=0 if paced else splice + 1, donor_segments_used=False,
                    reused_cycles=[dict(source_frames_closed=[cycle_start, cycle_end],
                                        output_frames_closed=[side_start, exit_start - 1],
                                        displacement_m=sideways.tolist(), output_intervals=len(side_times),
                                        ik_intervals=side_ik_intervals,
                                        retiming="native source cadence" if paced else
                                                 "uniform linear poses and foot targets, quaternion SLERP, adjacent-AND stance"),
                                   *([] if paced else [dict(source_frames_closed=[1062, 1097],
                                        output_frames_closed=[forward_start, hold_start - 1],
                                        displacement_m=[0., .20, 0.], output_intervals=len(forward_times))])],
                    translated_original_exit=None if paced else dict(source_frames_half_open=[side_start, 1112],
                                                  output_frames_half_open=[exit_start, forward_start],
                                                  translation_m=sideways.tolist()),
                    final_hold_frames=0 if paced else hold_frames,
                    transition_plan=dict(convention="first_output_frame_of_new_segment",
                                         seams=[dict(frame=frame) for frame in
                                                ((side_start,) if paced else (side_start, exit_start, forward_start, hold_start))]),
                    geometry_checks=dict(sample_rate_hz=30, all_sole_sphere_projections_supported=True,
                                         required_back_contact_validated=True, foot_mesh_collisions=False,
                                         max_ground_penetration_m=max_penetration,
                                         max_stance_height_error_m=max_stance_height_error),
                    kinematic_only=True, closed_loop_dynamics_validated=False)
    if paced:
        metadata["method"] = "shorten initial pauses and reuse three native-cadence sideways pairs before straight departure"
        metadata["pacing"] = dict(source=str(source), source_sha256=digest(source),
                                  trimmed_initial_frames_half_open=[0, 45],
                                  pause_retiming=[dict(source_frames_closed=[72, 118], output_intervals=20,
                                                      method="endpoint-speed-matched smooth time warp"),
                                                  dict(source_frames_closed=[985, 1020], output_intervals=20,
                                                       method="uniform time warp")],
                                  unchanged_core_source_frames_closed=[119, 985],
                                  unchanged_core_output_frames_closed=[48, 914],
                                  sideways_source_frames_closed=[cycle_start, cycle_end],
                                  sideways_output_frames_half_open=[side_start, exit_start],
                                  sideways_pairs=3, sideways_periods_frames=[52, 48, 52],
                                  sideways_displacement_m=sideways.tolist(),
                                  sideways_adaptation="recorded root X/Z progress, local rear-contact orientation/Y correction, fixed waist/arms, stance-foot leg IK",
                                  height_bridge=height_bridge,
                                  departure_start_frame=exit_start)
    refined.update(provenance=np.array(json.dumps(metadata, ensure_ascii=False)),
                   scene_xml_sha256=np.array(metadata["scene_xml_sha256"]), kinematic_only=np.array(True))
    output.parent.mkdir(parents=True, exist_ok=True)
    # save_motion normalizes all quaternions; direct numeric serialization is
    # required here to preserve the accepted prefix bit for bit.
    with output.open("wb") as archive:
        np.savez_compressed(archive, **refined)
    load_motion(output)
    output.with_suffix(".xml").write_bytes(xml)
    metadata["reference_sha256"] = digest(output)
    output.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(f"Saved extended exit: {output} ({len(coordinates)} frames)", flush=True)


def connect_video11_sideways(source, output, overwrite=False):
    """Merge the small closing right step and the next right step into one swing."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    source, output = Path(source).resolve(), Path(output).resolve()
    inputs = [source, source.with_suffix(".xml"), source.with_suffix(".json")]
    outputs = [output, output.with_suffix(".xml"), output.with_suffix(".json")]
    if output.suffix != ".npz" or set(inputs).intersection(outputs):
        raise ValueError("Use a separate crossing .npz output; preserve the accepted reference")
    if not overwrite and any(path.exists() for path in outputs):
        raise FileExistsError("Output exists; use --overwrite to replace it")
    signatures = {str(path): digest(path) for path in [*inputs, Path(__file__)]}
    with np.load(source, allow_pickle=False) as archive:
        base = dict(archive)
    if (len(base["root_pos"]) != 1253 or float(base["fps"]) != 30
            or base["joint_names"].tolist() != G1_JOINT_NAMES):
        raise ValueError("Continuous join expects the accepted 1253-frame, 30 Hz video11 reference")
    source_metadata = json.loads(inputs[2].read_text())
    geometry = source_metadata["geometry"]
    begin, end, intervals, crossing_end = 904, 954, 20, 1087
    per_frame = [key for key, value in base.items() if value.shape and value.shape[0] == 1253]
    u = np.linspace(0., 1., intervals + 1)
    weight = u ** 3 * (10 + u * (-15 + 6 * u))

    def bridge(values):
        d0 = (3 * values[begin] - 4 * values[begin - 1] + values[begin - 2]) / 2
        dd0 = values[begin] - 2 * values[begin - 1] + values[begin - 2]
        d1 = (-3 * values[end] + 4 * values[end + 1] - values[end + 2]) / 2
        dd1 = values[end] - 2 * values[end + 1] + values[end + 2]
        zero = np.zeros_like(values[begin])
        coefficients = np.array([values[begin], intervals * d0, intervals ** 2 * dd0 / 2, zero, zero, zero])
        coefficients[3:] = np.linalg.solve([[1, 1, 1], [3, 4, 5], [6, 12, 20]],
            [values[end] - coefficients[:3].sum(0), intervals * d1 - coefficients[1] - 2 * coefficients[2],
             intervals ** 2 * dd1 - 2 * coefficients[2]])
        times = u.reshape((-1,) + (1,) * (values.ndim - 1))
        result = sum(coefficients[k] * times ** k for k in range(6))
        result[[0, -1]] = values[[begin, end]]
        return result

    part = {key: np.full((intervals + 1,) + base[key].shape[1:], -1 if "frame" in key else 0,
                         dtype=base[key].dtype) for key in per_frame}
    part["root_pos"] = bridge(base["root_pos"])
    angles = bridge(np.unwrap(Rotation.from_quat(base["root_quat"][:, [1, 2, 3, 0]]).as_euler("xyz"), axis=0))
    part["root_quat"] = Rotation.from_euler("xyz", angles).as_quat()[:, [3, 0, 1, 2]]
    part["joint_pos"] = bridge(base["joint_pos"])
    part["planned_foot_positions"] = np.repeat(base["planned_foot_positions"][begin][None], intervals + 1, axis=0)
    part["planned_foot_positions"][:, 1] += weight[:, None] * (
        base["planned_foot_positions"][end, 1] - base["planned_foot_positions"][begin, 1])
    part["planned_foot_positions"][:, 1, 2] += .03 * 64 * u ** 3 * (1 - u) ** 3
    foot_angles = Rotation.from_quat(base["planned_foot_quat"][[begin, end]][:, :, [1, 2, 3, 0]]
                                    .reshape(-1, 4)).as_euler("xyz").reshape(2, 2, 3)
    yaws = foot_angles[0, :, 2] + weight[:, None] * (foot_angles[1, :, 2] - foot_angles[0, :, 2])
    part["planned_foot_quat"] = Rotation.from_euler("z", yaws.reshape(-1, 1)).as_quat()[:, [3, 0, 1, 2]].reshape(-1, 2, 4)
    part["planned_stance"] = np.ones((intervals + 1, 2), bool)
    part["planned_stance"][1:-1, 1] = False
    part["back_required"] = np.ones(intervals + 1, bool)
    part["back_alignment_weight"] = np.ones(intervals + 1)
    solver = _make_ledge_solver(geometry["platform_top_m"], 4)
    max_error = 0.
    for frame in range(1, intervals):
        solver.fixed = part["joint_pos"][frame, 12:]
        pose = np.r_[part["root_pos"][frame], angles[frame], part["joint_pos"][frame, :12]]
        reference_angles = pose[3:6].copy()

        def orient(q):
            pose[3:6] = q
            solver.forward(pose)
            pose[1] += -.00015 - solver.gaps()[solver.legal].min()
            solver.forward(pose)
            return np.r_[1000 * np.minimum(solver.gaps()[~solver.legal] - .003, 0), 10 * (q - reference_angles)]

        solved = least_squares(orient, reference_angles, max_nfev=80, ftol=1e-11, xtol=1e-11, gtol=1e-9)
        orient(solved.x)
        if not solved.success:
            raise ValueError(f"Continuous join back alignment failed at frame {frame}")
        for side in (0, 1):
            ids, joint_ids = slice(6 + 6 * side, 12 + 6 * side), slice(6 * side, 6 * side + 6)
            reference = pose[ids].copy()
            target = part["planned_foot_positions"][frame, side]
            rotation = Rotation.from_quat(part["planned_foot_quat"][frame, side][[1, 2, 3, 0]]).as_matrix()

            def residual(q):
                pose[ids] = q
                solver.forward(pose)
                body = solver.feet[side]
                actual = solver.data.xmat[body].reshape(3, 3)
                return np.r_[1000 * (solver.data.xpos[body] - target),
                             100 * Rotation.from_matrix(rotation.T @ actual).as_rotvec(), .1 * (q - reference)]

            initial = base["joint_pos"][begin, joint_ids] if frame == 1 else part["joint_pos"][frame - 1, joint_ids]
            solved = least_squares(residual, np.clip(initial, solver.low[ids] + 1e-8, solver.high[ids] - 1e-8),
                                   bounds=(solver.low[ids], solver.high[ids]), max_nfev=100,
                                   ftol=1e-11, xtol=1e-11, gtol=1e-9)
            error = float(np.linalg.norm(residual(solved.x)[:3]) / 1000)
            if not solved.success or error > .0005:
                raise ValueError(f"Continuous join leg IK failed at frame {frame}, side {side}: {error:g}")
            max_error = max(max_error, error)
            pose[ids] = solved.x
        part["root_pos"][frame] = pose[:3]
        part["root_quat"][frame] = Rotation.from_euler("xyz", pose[3:6]).as_quat()[[3, 0, 1, 2]]
        part["joint_pos"][frame, :12] = pose[6:]
    refined = {key: value.copy() for key, value in base.items() if key not in per_frame}
    refined.update({key: np.concatenate((base[key][:begin + 1], part[key][1:-1], base[key][end:crossing_end]))
                    for key in per_frame})
    mapping = np.r_[np.arange(begin + 1), np.full(intervals - 1, -1), np.arange(end, crossing_end)]
    refined["join_source_frame_index"] = mapping
    refined["base_frame_index"], refined["base_frame_coordinate"] = mapping.copy(), mapping.astype(float)
    for key in per_frame:
        if (not np.array_equal(refined[key][:begin + 1], base[key][:begin + 1])
                or not np.array_equal(refined[key][begin + intervals:], base[key][end:crossing_end])) and key not in (
                    "base_frame_index", "base_frame_coordinate"):
            raise ValueError(f"Continuous join changed an unrelated {key} sample")
    pacing = dict(source_metadata["pacing"])
    pacing.update(pause_retiming=pacing["pause_retiming"][:1],
                  unchanged_core_source_frames_closed=[119, 975], unchanged_core_output_frames_closed=[48, begin],
                  sideways_output_frames_half_open=[begin + 1, len(mapping)],
                  sideways_displacement_m=(refined["root_pos"][-1] - refined["root_pos"][begin]).tolist(),
                  departure_start_frame=len(mapping))
    for key in ("height_bridge", "sideways_periods_frames"):
        pacing.pop(key, None)
    xml = inputs[1].read_bytes()
    metadata = dict(method="continuous sideways join, merging repeated right swings before straight departure",
                    source=str(source), source_sha256=digest(source), input_sha256=signatures,
                    generator_sha256=digest(__file__), scene_xml_sha256=hashlib.sha256(xml).hexdigest(),
                    robot_xml_sha256=digest(ROOT / "data/g1_description/g1_29dof.xml"), geometry=geometry,
                    frames=len(mapping), fps=30., duration_s=(len(mapping) - 1) / 30, pacing=pacing,
                    continuous_join=dict(source=str(source), source_sha256=digest(source),
                                         original_boundary_frames_closed=[begin, end],
                                         output_boundary_frames_closed=[begin, begin + intervals],
                                         removed_frames=end - begin - intervals, swing_side="right",
                                         swing_height_m=.03, max_leg_ik_error_m=max_error),
                    transition_plan=dict(seams=[dict(frame=begin + 1), dict(frame=begin + intervals)]),
                    kinematic_only=True, closed_loop_dynamics_validated=False)
    if any(digest(path) != signature for path, signature in signatures.items()):
        raise ValueError("An input or generator changed during continuous sideways joining")
    refined["provenance"] = np.array(json.dumps(metadata, ensure_ascii=False))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as archive:
        np.savez_compressed(archive, **refined)
    load_motion(output)
    output.with_suffix(".xml").write_bytes(xml)
    metadata["reference_sha256"] = digest(output)
    output.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(f"Saved continuous sideways crossing: {output} ({len(mapping)} frames)", flush=True)


def replace_video11_exit_with_door(source, donor_path, output, overwrite=False, straight=False):
    """Graft the existing OpenDoor walk onto the exact accepted crossing."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    from supermimic.assets.g1.g1_constants import G1_VELOCITY_LIMITS
    from supermimic.tasks.open_door.geometry import _surface_candidates, _forbidden_back_points

    source, donor_path, output = [Path(p).resolve() for p in (source, donor_path, output)]
    inputs = [source, source.with_suffix(".xml"), source.with_suffix(".json"), donor_path]
    outputs = [output, output.with_suffix(".xml"), output.with_suffix(".json")]
    if output.suffix != ".npz" or set(inputs).intersection(outputs):
        raise ValueError("Use a separate .npz output; preserve both source references")
    if not overwrite and any(p.exists() for p in outputs):
        raise FileExistsError("Output exists; use --overwrite to replace it")
    signatures = {str(p): digest(p) for p in [*inputs, Path(__file__)]}
    with np.load(source, allow_pickle=False) as archive:
        base = dict(archive)
    with np.load(donor_path, allow_pickle=False) as archive:
        donor = dict(archive)
    if ((not straight and len(base["root_pos"]) != 1292) or len(base["root_pos"]) < 2
            or len(donor["root_pos"]) != 819
            or float(base["fps"]) != 30 or float(donor["fps"]) != 30
            or base["joint_names"].tolist() != G1_JOINT_NAMES
            or donor["joint_names"].tolist() != G1_JOINT_NAMES):
        raise ValueError("Expected a 30 Hz video11 crossing and the 819-frame OpenDoor cycle")
    source_metadata = json.loads(inputs[2].read_text())
    geometry = source_metadata["geometry"]
    height, hold_frames = geometry["platform_top_m"], 15
    prefix = len(base["root_pos"]) if straight else 1126
    indices = np.arange(668, 819)
    count = len(indices)
    anchor = {key: base[key][prefix - 1].copy() for key in
              ("root_pos", "root_quat", "joint_pos", "planned_foot_positions", "planned_foot_quat")}

    def smooth(value):
        t = np.clip(value, 0., 1.)
        return t ** 3 * (10 + t * (-15 + 6 * t))

    model = make_g1_spec(interaction_collisions=True).compile()
    data = mujoco.MjData(model)
    addresses = np.array([model.joint(name).qposadr[0] for name in G1_JOINT_NAMES])
    bodies = [model.body(side + "_ankle_roll_link").id for side in ("left", "right")]
    torso = model.body("torso_link").id
    limits = model.jnt_range[[model.joint(name).id for name in G1_JOINT_NAMES]]

    def forward(root, quat, joints):
        data.qpos[:3], data.qpos[3:7], data.qpos[addresses] = root, quat, joints
        mujoco.mj_kinematics(model, data)

    source_feet = np.empty((count, 2, 3))
    for frame, index in enumerate(indices):
        forward(donor["root_pos"][index], donor["root_quat"][index], donor["joint_pos"][index])
        source_feet[frame] = data.xpos[bodies]
    # A single heading change and forward-only stride scaling retain the donor's
    # start/stop progress. Each foot starts at its own accepted stance anchor.
    displacement = np.array([0., .6]) if straight else np.array([1.9916, .6704]) - anchor["root_pos"][:2]
    heading = np.arctan2(displacement[1], displacement[0])
    rotation = Rotation.from_euler("z", heading - np.pi)
    stride_scale = np.linalg.norm(displacement) / (donor["root_pos"][668, 0] - donor["root_pos"][818, 0])

    def transform(delta):
        result = np.asarray(delta).copy()
        result[..., 0] *= stride_scale
        return rotation.apply(result.reshape(-1, 3)).reshape(result.shape)

    root = anchor["root_pos"] + transform(donor["root_pos"][indices] - donor["root_pos"][668])
    blend = smooth(np.arange(count) / 27.)
    alignment = np.zeros(2)
    if straight:
        root[:, 0] = anchor["root_pos"][0]
    else:
        aligned_root = (anchor["planned_foot_positions"].mean(0)
                        + transform(donor["root_pos"][668] - source_feet[0].mean(0)))
        alignment = (aligned_root - anchor["root_pos"])[:2]
        root[:, :2] += blend[:, None] * alignment
    # The narrower accepted stance needs a small height reduction to retain
    # knee flexion while the compressed steps pass the supporting foot.
    root[:, 2] += blend * (donor["root_pos"][668, 2] + height - .015 - anchor["root_pos"][2])
    donor_rotation = rotation * Rotation.from_quat(donor["root_quat"][indices][:, [1, 2, 3, 0]])
    anchor_rotation = Rotation.from_quat(anchor["root_quat"][[1, 2, 3, 0]])
    seam_rotation = (anchor_rotation.inv() * donor_rotation).as_rotvec()
    quats = (anchor_rotation * Rotation.from_rotvec(blend[:, None] * seam_rotation)).as_quat()[:, [3, 0, 1, 2]]
    joints = donor["joint_pos"][indices].copy()
    joints[:, :12] = (1 - blend[:, None]) * anchor["joint_pos"][:12] + blend[:, None] * joints[:, :12]
    joints[:, 12:] = anchor["joint_pos"][12:]
    targets = np.repeat(anchor["planned_foot_positions"][None], count, axis=0)
    yaws = np.repeat(Rotation.from_quat(anchor["planned_foot_quat"][:, [1, 2, 3, 0]])
                     .as_euler("xyz")[None, :, 2], count, axis=0)
    stance = np.ones((count, 2), bool)
    swings = [(1, 695, 713), (0, 714, 736), (1, 737, 758), (0, 759, 779), (1, 780, 795)]
    for side, source_start, source_end in swings:
        start, end = source_start - indices[0], source_end - indices[0]
        first = targets[start, side].copy()
        last = (anchor["planned_foot_positions"][side]
                + transform(source_feet[end, side] - source_feet[0, side]))
        last[2] = height + .035
        u = np.linspace(0, 1, end - start + 1)
        weight = smooth(u)
        targets[start:end + 1, side] = first + weight[:, None] * (last - first)
        targets[start:end + 1, side, 2] += .03 * np.sin(np.pi * u) ** 2
        targets[end + 1:, side] = last
        start_yaw = yaws[start, side]
        delta = np.arctan2(np.sin(heading - start_yaw), np.cos(heading - start_yaw))
        yaws[start:end + 1, side] = start_yaw + weight * delta
        yaws[end + 1:, side] = start_yaw + delta
        stance[start + 1:end, side] = False
    foot_rotations = Rotation.from_euler("z", yaws.reshape(-1, 1)).as_matrix().reshape(count, 2, 3, 3)

    # The accepted upper-body pose is retained. Clearance correction only moves
    # the root outward; it does not ask a wall-contact IK to rewrite the gait.
    forward(anchor["root_pos"], anchor["root_quat"], anchor["joint_pos"])
    surfaces = []
    for geom in range(model.ngeom):
        if not model.geom_conaffinity[geom] & 2 or model.geom_bodyid[geom] in bodies:
            continue
        points = _surface_candidates(model, geom)
        name = model.body(model.geom_bodyid[geom]).name
        if any(part in name for part in ("hip_", "knee_", "ankle_")):
            continue
        allowed = np.zeros(len(points), bool)
        if name in ("torso_link", "logo_link"):
            world = points @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
            local = (world - data.xpos[torso]) @ data.xmat[torso].reshape(3, 3)
            allowed = ~_forbidden_back_points(name, "torso_link", local)
        surfaces.append((geom, points, allowed))
    clearance_shifts = np.zeros(count)
    for frame in range(count):
        forward(root[frame], quats[frame], joints[frame])
        correction = 0.
        for geom, points, allowed in surfaces:
            world_y = (points @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom])[:, 1]
            clearance = np.where(allowed, -.00015, .003)
            correction = max(correction, float(np.max(clearance - world_y)))
        clearance_shifts[frame] = correction
    # A smooth onset also covers the small change of rear support extrema while
    # the torso turns away from the wall. The correction ends once clear.
    amplitude = max((clearance_shifts[1:] / np.maximum(smooth(np.arange(1, count) / 12.), 1e-8)).max(), 0.)
    outward = amplitude * smooth(np.arange(count) / 12.) * (1 - smooth((np.arange(count) - 27.) / 27.))
    outward = np.maximum(outward, clearance_shifts)
    root[:, 1] += outward
    print(f"OpenDoor root clearance adjustment {outward.max():.6f} m", flush=True)

    errors = np.zeros((count, 2))
    reference_joints = joints[:, :12].copy()
    for frame in range(count):
        forward(root[frame], quats[frame], joints[frame])
        for side in (0, 1):
            ids = np.arange(6 * side, 6 * side + 6)
            reference = joints[frame, ids].copy()
            low, high = limits[ids].T

            def residual(q):
                data.qpos[addresses[ids]] = q
                mujoco.mj_kinematics(model, data)
                actual = data.xmat[bodies[side]].reshape(3, 3)
                return np.r_[1000 * (data.xpos[bodies[side]] - targets[frame, side]),
                             100 * Rotation.from_matrix(foot_rotations[frame, side].T @ actual).as_rotvec(),
                             .1 * (q - reference)]

            # Continuation keeps the straight gait on the feasible bent-knee
            # branch; independent donor seeds can lock at the knee lower bound.
            initial = joints[frame - 1, ids] if straight and frame else reference
            solved = least_squares(residual, np.clip(initial, low + 1e-8, high - 1e-8),
                                   bounds=(low + 1e-8, high - 1e-8), max_nfev=80,
                                   ftol=1e-10, xtol=1e-10, gtol=1e-8)
            errors[frame, side] = np.linalg.norm(residual(solved.x)[:3]) / 1000
            if not solved.success or errors[frame, side] > .0005:
                raise ValueError(f"OpenDoor exit leg IK failed at donor {indices[frame]}, side {side}: {errors[frame, side]:g}")
            joints[frame, ids] = solved.x
        if frame % 30 == 0:
            print(f"OpenDoor exit IK {frame}/{count}", flush=True)
    part = dict(root_pos=root, root_quat=quats, joint_pos=joints,
                planned_foot_positions=targets,
                planned_foot_quat=Rotation.from_matrix(foot_rotations.reshape(-1, 3, 3)).as_quat()[:, [3, 0, 1, 2]].reshape(count, 2, 4),
                planned_stance=stance, back_required=np.zeros(count, bool),
                back_alignment_weight=np.zeros(count))
    for key, value in anchor.items():
        part[key][0] = value
    per_frame = [key for key, value in base.items() if value.shape and value.shape[0] == len(base["root_pos"])]
    refined = {key: value.copy() for key, value in base.items() if key not in per_frame}
    for key in per_frame:
        tail = part.get(key)
        if tail is None:
            tail = np.full((count,) + base[key].shape[1:], -1 if "frame" in key else 0, dtype=base[key].dtype)
        refined[key] = np.concatenate((base[key][:prefix], tail, np.repeat(tail[-1:], hold_frames, axis=0)))
        if not np.array_equal(refined[key][:prefix], base[key][:prefix]):
            raise ValueError(f"OpenDoor graft altered accepted {key} prefix")
    total = prefix + count + hold_frames
    refined["base_frame_index"] = np.r_[np.arange(prefix), np.full(count + hold_frames, -1)]
    refined["base_frame_coordinate"] = refined["base_frame_index"].astype(float)
    refined["donor_frame_coordinate"] = np.r_[np.full(prefix, -1.), indices, np.full(hold_frames, indices[-1])]
    xml = inputs[1].read_bytes()
    spec = make_g1_spec(interaction_collisions=True)
    foot_names = [side + "_ankle_roll_link_object_collision" for side in ("left", "right")]
    spec.add_pair(name="door_exit_foot_pair", geomname1=foot_names[0], geomname2=foot_names[1])
    spec.attach(mujoco.MjSpec.from_string(xml.decode()), prefix="ledge/", frame=spec.worldbody.add_frame())
    model = spec.compile()
    data = mujoco.MjData(model)
    addresses = [model.joint(name).qposadr[0] for name in G1_JOINT_NAMES]
    bodies = [model.body(side + "_ankle_roll_link").id for side in ("left", "right")]
    foot_ids = {model.geom(name).id for name in foot_names}
    torso = model.body("torso_link").id
    spheres = [[g for g in range(model.ngeom) if model.geom_bodyid[g] == body
                and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE] for body in bodies]
    walls = {model.geom("ledge/" + name).id for name in ("entry_wall", "central_wall", "exit_wall")}
    tops = {model.geom("ledge/" + name).id for name in ("start_platform", "narrow_ledge", "goal_platform")}
    ground = tops | {model.geom("ledge/lower_floor").id}
    mujoco.mj_forward(model, data)
    rectangles = [(data.geom_xpos[g, :2] - model.geom_size[g, :2],
                   data.geom_xpos[g, :2] + model.geom_size[g, :2]) for g in tops]
    max_penetration, max_stance_error, final_margin = 0., 0., np.inf
    for frame in range(total):
        data.qpos[:3], data.qpos[3:7] = refined["root_pos"][frame], refined["root_quat"][frame]
        data.qpos[addresses] = refined["joint_pos"][frame]
        mujoco.mj_forward(model, data)
        legal_back = False
        for contact in data.contact:
            a, b = map(int, contact.geom)
            if a in foot_ids and b in foot_ids and contact.dist < -1e-6:
                raise ValueError(f"OpenDoor graft frame {frame}: feet intersect")
            if a in walls or b in walls:
                robot = b if a in walls else a
                point = (contact.pos - data.xpos[torso]) @ data.xmat[torso].reshape(3, 3)
                if (_forbidden_back_points(model.body(model.geom_bodyid[robot]).name, "torso_link", point[None])[0]
                        or contact.dist < -.0005):
                    raise ValueError(f"OpenDoor graft frame {frame}: invalid wall contact ({contact.dist:g} m)")
                legal_back = True
            if a in ground or b in ground:
                robot = b if a in ground else a
                max_penetration = max(max_penetration, -float(contact.dist))
                if model.geom_bodyid[robot] not in bodies or contact.dist < -.001:
                    raise ValueError(f"OpenDoor graft frame {frame}: invalid platform contact ({contact.dist:g} m)")
        if refined["back_required"][frame] and not legal_back:
            raise ValueError(f"OpenDoor graft frame {frame}: missing required back contact")
        for side in (0, 1):
            ids = spheres[side]
            centers, radii = data.geom_xpos[ids], model.geom_size[ids, 0]
            if refined["planned_stance"][frame, side]:
                error = float(abs(centers[:, 2] - radii - height).max())
                max_stance_error = max(max_stance_error, error)
                if error > .001:
                    raise ValueError(f"OpenDoor graft frame {frame}: supporting foot height error {error:g}")
            for signs in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                points = centers[:, :2] + radii[:, None] * signs
                supported = np.zeros(len(ids), bool)
                for low, high in rectangles:
                    supported |= ((points >= low) & (points <= high)).all(1)
                if not supported.all():
                    raise ValueError(f"OpenDoor graft frame {frame}: foot support leaves platform")
                if frame == total - 1:
                    low = np.array([geometry["goal_x_m"][0], geometry["landing_y_m"][0]])
                    high = np.array([geometry["goal_x_m"][1], geometry["landing_y_m"][1]])
                    final_margin = min(final_margin, float(np.minimum(points - low, high - points).min()))
    if final_margin < .10:
        raise ValueError(f"OpenDoor graft final platform margin too small: {final_margin:g}")
    velocity = np.diff(refined["joint_pos"], axis=0) * 30
    ranges = model.jnt_range[[model.joint(name).id for name in G1_JOINT_NAMES]]
    if ((refined["joint_pos"] < ranges[:, 0] - 1e-8)
            | (refined["joint_pos"] > ranges[:, 1] + 1e-8)).any():
        raise ValueError("OpenDoor graft exceeds a joint position limit")
    limits = np.array([G1_VELOCITY_LIMITS[name] for name in G1_JOINT_NAMES])
    if (abs(velocity) > limits).any():
        raise ValueError("OpenDoor graft exceeds a joint velocity limit")
    tail_root = refined["root_pos"][prefix - 1:]
    tail_joints = refined["joint_pos"][prefix - 1:]
    metadata = dict(method="local OpenDoor departure graft with fixed upper body and stance-foot leg IK",
                    source=str(source), source_sha256=digest(source), input_sha256=signatures,
                    donor_reference=str(donor_path), donor_sha256=digest(donor_path),
                    donor_source_frames_half_open=[668, 819], donor_segments_used=True,
                    generator_sha256=digest(__file__), scene_xml_sha256=hashlib.sha256(xml).hexdigest(),
                    robot_xml_sha256=digest(ROOT / "data/g1_description/g1_29dof.xml"), geometry=geometry,
                    frames=total, fps=30., duration_s=(total - 1) / 30,
                    frozen_prefix_frames=prefix, unchanged_prefix_frames=prefix,
                    final_hold_frames=hold_frames,
                    transition_plan=dict(convention="first_output_frame_of_new_segment",
                                         seams=[dict(frame=prefix), dict(frame=prefix + count)]),
                    adaptation=dict(forward_stride_scale=float(stride_scale), heading_degrees=float(np.rad2deg(heading)),
                                    seam_blend_frames=27, upper_body="accepted seam pose held",
                                    root_height_adjustment_from_donor_m=-.015,
                                    root_alignment_xy_m=alignment.tolist(), straight_forward=straight,
                                    donor_swing_frames_closed=swings, swing_height_m=.03,
                                    root_outward_correction_max_m=float(outward.max()),
                                    leg_ik_error_max_m=float(errors.max()),
                                    leg_reference_change_rms_rad=float(np.sqrt(np.mean((joints[:, :12] - reference_joints) ** 2))),
                                    leg_reference_change_max_rad=float(abs(joints[:, :12] - reference_joints).max())),
                    geometry_checks=dict(sample_rate_hz=30, all_sole_sphere_projections_supported=True,
                                         required_back_contact_validated=True, foot_mesh_collisions=False,
                                         max_ground_penetration_m=max_penetration,
                                         max_stance_height_error_m=max_stance_error, final_support_margin_m=final_margin),
                    temporal_checks=dict(max_exit_root_speed_m_s=float(np.linalg.norm(np.diff(tail_root, axis=0) * 30, axis=1).max()),
                                         max_exit_root_acceleration_m_s2=float(np.linalg.norm(np.diff(tail_root, n=2, axis=0) * 900, axis=1).max()),
                                         max_exit_joint_speed_rad_s=float(abs(np.diff(tail_joints, axis=0) * 30).max()),
                                         max_exit_joint_acceleration_rad_s2=float(abs(np.diff(tail_joints, n=2, axis=0) * 900).max())),
                    kinematic_only=True, closed_loop_dynamics_validated=False)
    if "pacing" in source_metadata:
        metadata["pacing"] = source_metadata["pacing"]
    if "continuous_join" in source_metadata:
        metadata["continuous_join"] = source_metadata["continuous_join"]
    if any(digest(path) != signature for path, signature in signatures.items()):
        raise ValueError("An input or generator changed during OpenDoor graft")
    refined.update(provenance=np.array(json.dumps(metadata, ensure_ascii=False)),
                   scene_xml_sha256=np.array(metadata["scene_xml_sha256"]), kinematic_only=np.array(True))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as archive:
        np.savez_compressed(archive, **refined)
    load_motion(output)
    output.with_suffix(".xml").write_bytes(xml)
    metadata["reference_sha256"] = digest(output)
    output.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(f"Saved OpenDoor exit graft: {output} ({total} frames)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--video11", action="store_true", help="Refine video11 root/legs for continuous rear-wall contact")
    parser.add_argument("--extend-exit", action="store_true", help="Locally repeat sideways and forward steps after the accepted crossing")
    parser.add_argument("--pace-exit", action="store_true", help="Shorten pauses and output a crossing with three native-cadence exit sidestep pairs")
    parser.add_argument("--connect-sideways", action="store_true", help="Merge the repeated right step into a continuous sideways crossing before departure")
    parser.add_argument("--door-exit", action="store_true", help="Locally replace the departure with the existing OpenDoor walk")
    parser.add_argument("--straight-exit", action="store_true", help="Append a straight +Y OpenDoor departure after the entire source crossing")
    parser.add_argument("--donor-reference", type=Path, default=ROOT / "data/motions/kimodo_back_door_cycle/kimodo_back_door_cycle.npz")
    parser.add_argument("--local-repair", action="store_true", help="Locally smooth arm noise, shorten waits and adjust one exit landing")
    parser.add_argument("--height", type=float, default=1.2, help="Top surface height above lower floor, in metres")
    parser.add_argument("--width", type=float, help="Central wall-to-edge width, in metres (video9: 0.32, video11: 0.22)")
    parser.add_argument("--repeat-blocks", type=int, default=4, help="Additional two-step-pair blocks for video11 (default: 4)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.connect_sideways:
        if args.output is None:
            parser.error("--connect-sideways requires --output for the crossing before departure")
        source = args.source or ROOT / "data/motions/ledge_video11/archive/before_continuous_join_20261130/video11_g1_ledge.npz"
        connect_video11_sideways(source, args.output, args.overwrite)
    elif args.door_exit or args.straight_exit:
        if args.straight_exit and args.source is None:
            parser.error("--straight-exit requires --source containing only the crossing")
        source = args.source or ROOT / "data/motions/ledge_video11/archive/before_opendoor_exit_20261129/video11_g1_ledge.npz"
        output = args.output or ROOT / "data/motions/ledge_video11/video11_g1_ledge.npz"
        replace_video11_exit_with_door(source, args.donor_reference, output, args.overwrite, args.straight_exit)
    elif args.extend_exit or args.pace_exit:
        if args.pace_exit and args.output is None:
            parser.error("--pace-exit requires --output for the crossing before departure")
        archive = "before_pacing_straight_20261130" if args.pace_exit else "pre_exit_extension_20261129"
        source = args.source or ROOT / "data/motions/ledge_video11/archive" / archive / "video11_g1_ledge.npz"
        output = args.output or ROOT / "data/motions/ledge_video11/video11_g1_ledge.npz"
        extend_video11_exit(source, output, args.overwrite, args.pace_exit)
    elif args.local_repair:
        source = args.source or ROOT / "data/motions/ledge_video11/archive/long_22cm/video11_g1_ledge.npz"
        output = args.output or ROOT / "data/motions/ledge_video11/video11_g1_ledge.npz"
        repair_video11_local(source, output, args.overwrite)
    elif args.video11:
        source = args.source or ROOT / "data/motions/ledge_video11/source/video11_g1.npz"
        output = args.output or ROOT / "data/motions/ledge_video11/video11_g1_ledge.npz"
        prepare_video11(source, output, args.height, .22 if args.width is None else args.width,
                        args.overwrite, args.repeat_blocks)
    else:
        prepare(args.source or SOURCE, args.output or OUTPUT, args.height,
                .32 if args.width is None else args.width, args.overwrite)


if __name__ == "__main__":
    main()
