"""Fifteen-group contact labels and differentiable chair collision distances.

Labels use exact MuJoCo convex-geom distances on MotionLib's 50 Hz clock.
Runtime distances use bounded robot surface samples and a voxel SDF of the
union of the same physical chair hulls; they are a shaping approximation.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import itertools
import json
import os
from pathlib import Path
import tempfile

import mujoco
import numpy as np
import torch

from motion_data import load_motion
from motion_data.collision import DEFAULT_CACHE_DIR, add_object_geoms, collision_key, load_collision_parts
from ...assets.g1.g1_constants import make_g1_spec
from ...motion import CONTROL_DT
from ..open_door.geometry import _surface_samples
from .assets import geometry_key

GROUP_NAMES = ("pelvis", "torso", "head", "left_thigh", "right_thigh",
               "left_shin", "right_shin", "left_foot", "right_foot",
               "left_upper_arm", "right_upper_arm", "left_forearm", "right_forearm",
               "left_wrist", "right_wrist")
CACHE_VERSION = 1


@dataclass(frozen=True)
class ContactConfig:
    enabled: bool = False
    cache_dir: str = "data/contacts/sitting"
    collision_cache_dir: str = str(DEFAULT_CACHE_DIR)
    force_threshold: float = 1.
    reference_distance: float = .01
    match_weight: float = 4.
    distance_weight: float = 3.
    distance_std: float = .2
    clearance: float = .05
    wm_contact_weight: float = 1.
    mode_probabilities: tuple[float, float, float] = (.5, .25, .25)
    sdf_resolution: float = .01
    sdf_padding: float = .10
    samples_per_geom: int = 32

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise ValueError("ContactConfig.enabled must be a boolean")
        positive = (self.force_threshold, self.distance_std, self.clearance,
                    self.sdf_resolution, self.sdf_padding)
        nonnegative = (self.reference_distance, self.match_weight,
                       self.distance_weight, self.wm_contact_weight)
        p = np.asarray(self.mode_probabilities)
        if (not np.isfinite((*positive, *nonnegative)).all() or min(positive) <= 0
                or min(nonnegative) < 0 or p.shape != (3,) or not np.isfinite(p).all()
                or (p < 0).any() or not np.isclose(p.sum(), 1.)
                or not isinstance(self.samples_per_geom, int) or not 6 <= self.samples_per_geom <= 32):
            raise ValueError("Invalid contact thresholds, weights, SDF settings, or mode probabilities")
        object.__setattr__(self, "mode_probabilities", tuple(float(value) for value in p))


def body_group_index(source_name):
    """Group the physical source body, including fixed visual/collision children."""
    name = source_name.rsplit("/", 1)[-1]
    if name in ("pelvis", "pelvis_contour_link"):
        return 0
    if name in ("torso_link", "logo_link", "waist_yaw_link", "waist_roll_link"):
        return 1
    if name == "head_link":
        return 2
    for side in ("left", "right"):
        if not name.startswith(side + "_"):
            continue
        part = name[len(side) + 1:]
        if part in ("hip_pitch_link", "hip_roll_link", "hip_yaw_link"):
            group = "thigh"
        elif part == "knee_link":
            group = "shin"
        elif part in ("ankle_pitch_link", "ankle_roll_link"):
            group = "foot"
        elif part in ("shoulder_pitch_link", "shoulder_roll_link", "shoulder_yaw_link"):
            group = "upper_arm"
        elif part == "elbow_link":
            group = "forearm"
        elif part in ("wrist_roll_link", "wrist_pitch_link", "wrist_yaw_link", "rubber_hand"):
            group = "wrist"
        else:
            break
        return GROUP_NAMES.index(f"{side}_{group}")
    raise ValueError(f"Unmapped robot contact body {source_name!r}")


def group_geoms(model):
    groups = [[] for _ in GROUP_NAMES]
    for geom in range(model.ngeom):
        if model.geom_conaffinity[geom] & 2:
            groups[body_group_index(model.body(int(model.geom_bodyid[geom])).name)].append(geom)
    if any(not group for group in groups) or sum(map(len, groups)) != 30:
        raise ValueError("Contact schema requires all 30 G1 object-collidable geoms in 15 groups")
    return tuple(np.asarray(group, dtype=np.int32) for group in groups)


def _all_points(source, owner, points):
    # Explicitly override the door helper's forbidden-back-patch filter.
    return np.ones(len(points), dtype=bool)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def _robot_signature():
    model = make_g1_spec(interaction_collisions=True).compile()
    digest = hashlib.sha256()
    for name in ("geom_type", "geom_bodyid", "geom_dataid", "geom_pos", "geom_quat", "geom_size",
                 "geom_conaffinity", "mesh_vert", "mesh_face", "body_parentid", "body_pos", "body_quat",
                 "jnt_pos", "jnt_axis", "qpos0"):
        array = np.asarray(getattr(model, name))
        digest.update(name.encode())
        digest.update(array.tobytes())
    mapping = [[model.body(int(model.geom_bodyid[g])).name for g in group] for group in group_geoms(model)]
    digest.update(json.dumps(mapping).encode())
    return digest.hexdigest()


def _geometry_metadata(clip, cfg, collision_profile):
    collision_path = Path(cfg.collision_cache_dir) / f"{collision_key(clip, collision_profile)}.npz"
    return dict(version=CACHE_VERSION, geometry_key=geometry_key(clip, collision_profile),
                collision_profile=collision_profile, collision_sha256=_sha(collision_path),
                group_names=list(GROUP_NAMES), robot_sha256=_robot_signature())


def _reference_metadata(path, clip, cfg, collision_profile):
    count = int(np.floor((len(clip["root_pos"]) - 1) / float(clip["fps"]) / CONTROL_DT + 1e-9)) + 1
    return _geometry_metadata(clip, cfg, collision_profile) | dict(
        source_sha256=_sha(path), reference_distance=cfg.reference_distance,
        control_dt=CONTROL_DT, source_fps=float(clip["fps"]), frames=count,
        label_method="mujoco.mj_geomDistance:convex_surface_min:no_smoothing",
        distance_solver="libccd:zero_margin_penetration:near_distance_bisection1e-7",
        distance_censoring="positive_distances_above_reference_distance",
        mujoco_version=mujoco.__version__)


def reference_cache_path(path, cfg, collision_profile="default"):
    # A source hash in the filename prevents same-name clips from colliding.
    identity = hashlib.sha256((_sha(path) + ":" + collision_profile).encode()).hexdigest()[:20]
    return Path(cfg.cache_dir) / "references" / f"{Path(path).stem}-{identity}.npz"


def _sdf_path(clip, cfg, collision_profile):
    identity = hashlib.sha256(geometry_key(clip, collision_profile).encode()).hexdigest()
    return Path(cfg.cache_dir) / "geometry" / f"{identity}.npz"


def _sdf_metadata(clip, cfg, collision_profile):
    return _geometry_metadata(clip, cfg, collision_profile) | dict(
        resolution=cfg.sdf_resolution, padding=cfg.sdf_padding,
        sdf_method="convex_union_occupancy:edt_half_voxel:v1")


def _read_cache(path, expected):
    if not path.is_file():
        raise FileNotFoundError(f"Missing sitting contact cache {path}; run tools/prepare_sitting_contacts.py")
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    metadata = json.loads(str(arrays.pop("metadata").item()))
    if metadata != expected:
        changed = sorted(key for key in expected.keys() | metadata.keys() if metadata.get(key) != expected.get(key))
        raise ValueError(f"Stale sitting contact cache {path}: {', '.join(changed)}; regenerate with --overwrite")
    return arrays, metadata


def _save_cache(path, metadata, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(stream, metadata=np.asarray(json.dumps(metadata, sort_keys=True)), **arrays)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_reference_contacts(path, cfg, collision_profile="default"):
    """Return [F,15] float labels and diagnostics, rejecting incompatible caches."""
    clip = load_motion(path)
    target = reference_cache_path(path, cfg, collision_profile)
    arrays, metadata = _read_cache(target, _reference_metadata(path, clip, cfg, collision_profile))
    contacts, distances = arrays["contacts"], arrays["signed_distances"]
    shape = (metadata["frames"], len(GROUP_NAMES))
    if (contacts.shape != shape or distances.shape != shape or not np.isfinite(distances).all()
            or not np.isin(contacts, (0, 1)).all()
            or not np.array_equal(contacts.astype(bool), distances <= cfg.reference_distance)):
        raise ValueError(f"Invalid reference contact arrays in {target}")
    return contacts.astype(np.float32), metadata | arrays | dict(
        active_groups=contacts.astype(bool).any(0), cache_path=str(target), provenance=metadata)


def preflight_contacts(files, cfg, collision_profile="default"):
    """Validate references and each unique SDF before creating a training scene."""
    seen = set()
    for path in files:
        load_reference_contacts(path, cfg, collision_profile)
        clip = load_motion(path)
        key = geometry_key(clip, collision_profile)
        if key not in seen:
            _load_sdf(clip, cfg, collision_profile)
            seen.add(key)


def resample_reference(path):
    """Materialize exactly SittingMotionLib's robot/object 50 Hz reference poses."""
    from ...assets.g1.kinematics import G1Kinematics
    from ...rotations import mat_to_quat
    from .motion import SittingMotionLib

    clip = load_motion(path)
    motion = SittingMotionLib([path], G1Kinematics("cpu"), "cpu")
    clip.update(root_pos=motion.root_p.numpy(), root_quat=mat_to_quat(motion.root_R).numpy(),
                joint_pos=motion.q.numpy(), object_pos=motion.object_p.numpy(),
                object_quat=mat_to_quat(motion.object_R).numpy(), fps=np.asarray(1 / CONTROL_DT))
    from ...assets.g1.g1_constants import G1_JOINT_NAMES
    clip["joint_names"] = np.asarray(G1_JOINT_NAMES)
    return clip


def make_contact_scene(clip, parts):
    spec = make_g1_spec(interaction_collisions=True)
    body = spec.worldbody.add_body(name="chair", mocap=True)
    add_object_geoms(spec, body, clip, parts)
    model = spec.compile()
    # MuJoCo 3.11 native CCD can return zero with separated witness points for
    # some convex mesh pairs. libccd gives the physical signed distance; pin
    # it for offline labels without changing the training collision settings.
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_NATIVECCD
    model.opt.ccd_iterations = 1000
    model.opt.ccd_tolerance = 1e-8
    return model, mujoco.MjData(model)


def _exact_distances(clip, parts, threshold):
    model, data = make_contact_scene(clip, parts)
    groups = group_geoms(model)
    chair = np.flatnonzero(model.geom_contype & 2)
    root = int(model.joint("floating_base_joint").qposadr[0])
    joints = np.asarray([int(model.joint(str(name)).qposadr[0]) for name in clip["joint_names"]])
    mocap = int(model.body("chair").mocapid[0])
    count = len(clip["root_pos"])
    cutoff = threshold + 1e-6
    distances = np.full((count, len(groups)), cutoff, dtype=np.float64)
    censored = np.ones_like(distances, dtype=bool)
    closest = np.zeros((count, len(groups), 2, 3), dtype=np.float32)
    segment = np.empty(6, dtype=np.float64)
    centers, half = model.geom_aabb[:, :3], model.geom_aabb[:, 3:]
    for frame in range(count):
        data.qpos[root:root + 3] = clip["root_pos"][frame]
        data.qpos[root + 3:root + 7] = clip["root_quat"][frame]
        data.qpos[joints] = clip["joint_pos"][frame]
        data.mocap_pos[mocap] = clip["object_pos"][frame]
        data.mocap_quat[mocap] = clip["object_quat"][frame]
        mujoco.mj_kinematics(model, data)
        rotation = data.geom_xmat.reshape(-1, 3, 3)
        center = data.geom_xpos + np.einsum("gij,gj->gi", rotation, centers)
        extent = np.einsum("gij,gj->gi", abs(rotation), half)
        for group_id, robot in enumerate(groups):
            separation = abs(center[robot, None] - center[chair]) - extent[robot, None] - extent[chair]
            lower = np.linalg.norm(np.maximum(separation, 0), axis=-1)
            best = cutoff
            for pair in np.argsort(lower, axis=None):
                r, c = np.unravel_index(pair, lower.shape)
                bound = lower[r, c]
                if bound > 0 and bound >= best:
                    break
                geom1, geom2 = int(robot[r]), int(chair[c])
                # Penetration must be queried with zero artificial margin.
                value = mujoco.mj_geomDistance(model, data, geom1, geom2, 0., segment)
                if value >= 0:
                    if best <= 0:
                        continue
                    lo, hi = bound, best
                    if mujoco.mj_geomDistance(model, data, geom1, geom2, hi, segment) >= hi:
                        continue
                    # libccd's returned positive distance can depend on a large
                    # margin. Bisect the smallest margin producing a witness;
                    # this measures surface separation without that bias.
                    while hi - lo > 1e-7:
                        middle = (lo + hi) / 2
                        if mujoco.mj_geomDistance(model, data, geom1, geom2, middle, None) < middle:
                            hi = middle
                        else:
                            lo = middle
                    value = hi
                    mujoco.mj_geomDistance(model, data, geom1, geom2, hi, segment)
                if value < best:
                    best = value
                    closest[frame, group_id] = segment.reshape(2, 3)
            distances[frame, group_id] = best
            censored[frame, group_id] = best >= cutoff
    return distances.astype(np.float32), closest, censored


def _build_sdf(parts, scale, resolution, padding):
    from scipy.ndimage import distance_transform_edt
    from scipy.spatial import ConvexHull

    scaled = [vertices * scale for vertices, _ in parts]
    vertices = np.concatenate(scaled)
    origin = np.floor((vertices.min(0) - padding) / resolution) * resolution
    upper = np.ceil((vertices.max(0) + padding) / resolution) * resolution
    shape = np.rint((upper - origin) / resolution).astype(int) + 1
    occupied = np.zeros(tuple(shape), dtype=bool)
    for vertices in scaled:
        hull = ConvexHull(vertices)
        lo = np.maximum(np.floor((vertices.min(0) - origin) / resolution).astype(int), 0)
        hi = np.minimum(np.ceil((vertices.max(0) - origin) / resolution).astype(int) + 1, shape)
        axes = [np.arange(a, b) for a, b in zip(lo, hi)]
        indices = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        inside = np.empty(len(indices), dtype=bool)
        # Bounded temporary arrays even for broad table/chair panels.
        for start in range(0, len(indices), 8192):
            points = origin + indices[start:start + 8192] * resolution
            inside[start:start + 8192] = (points @ hull.equations[:, :3].T + hull.equations[:, 3] <= 1e-9).all(-1)
        ids = indices[inside]
        occupied[tuple(ids.T)] = True
    if not occupied.any():
        raise ValueError("SDF resolution missed every collision hull; reduce sdf_resolution")
    outside = distance_transform_edt(~occupied, sampling=resolution)
    inside = distance_transform_edt(occupied, sampling=resolution)
    # Zero lies halfway between occupied and unoccupied voxel centers.
    grid = np.where(occupied, -(inside - resolution / 2), outside - resolution / 2).astype(np.float32)
    return grid, origin.astype(np.float32)


def _load_sdf(clip, cfg, collision_profile):
    target = _sdf_path(clip, cfg, collision_profile)
    arrays, _ = _read_cache(target, _sdf_metadata(clip, cfg, collision_profile))
    grid, origin = arrays["sdf"], arrays["origin"]
    if grid.ndim != 3 or min(grid.shape) < 2 or not np.isfinite(grid).all() or origin.shape != (3,):
        raise ValueError(f"Invalid SDF in {target}")
    return grid, origin


def prepare_reference_contacts(path, cfg, collision_profile="default", *, overwrite=False):
    """Offline-only builder for labels, signed diagnostics and the chair SDF."""
    clip = load_motion(path)
    parts = load_collision_parts(clip, cfg.collision_cache_dir, profile=collision_profile)
    target = reference_cache_path(path, cfg, collision_profile)
    if target.exists() and not overwrite:
        load_reference_contacts(path, cfg, collision_profile)
    else:
        distances, closest, censored = _exact_distances(resample_reference(path), parts, cfg.reference_distance)
        _save_cache(target, _reference_metadata(path, clip, cfg, collision_profile),
                    contacts=(distances <= cfg.reference_distance).astype(np.uint8), signed_distances=distances,
                    distance_censored=censored,
                    closest_robot_points=closest[:, :, 0], closest_object_points=closest[:, :, 1])
    sdf_target = _sdf_path(clip, cfg, collision_profile)
    if sdf_target.exists() and not overwrite:
        _load_sdf(clip, cfg, collision_profile)
    else:
        grid, origin = _build_sdf(parts, clip["object_scale"], cfg.sdf_resolution, cfg.sdf_padding)
        _save_cache(sdf_target, _sdf_metadata(clip, cfg, collision_profile), sdf=grid, origin=origin)
    return target, sdf_target


class ContactGeometry:
    """Differentiable sampled signed distances without per-batch grid copies.

    ``geometry_keys`` can pin GeometryBank's ID order; otherwise IDs follow the
    first occurrence of each geometry in ``files``. Object state is S[6:10].
    """
    def __init__(self, kin, files, cache_dir, collision_profile, device, *, geometry_keys=None, config=None):
        self.kin = kin
        cfg = config or ContactConfig(cache_dir=str(cache_dir))
        if str(Path(cfg.cache_dir)) != str(Path(cache_dir)):
            raise ValueError("ContactGeometry cache_dir and config.cache_dir differ")
        clips = {}
        for path in files:
            clip = load_motion(path)
            clips.setdefault(geometry_key(clip, collision_profile), clip)
        self.geometry_keys = tuple(clips if geometry_keys is None else geometry_keys)
        if set(self.geometry_keys) != set(clips) or len(self.geometry_keys) != len(clips):
            raise ValueError("ContactGeometry keys must exactly match its motion geometry bank")
        grids, origins, shapes, offsets = [], [], [], []
        size = 0
        for key in self.geometry_keys:
            grid, origin = _load_sdf(clips[key], cfg, collision_profile)
            grids.append(grid.ravel())
            origins.append(origin)
            shapes.append(grid.shape)
            offsets.append(size)
            size += grid.size
        self.grid = torch.tensor(np.concatenate(grids), device=device)
        self.origins = torch.tensor(np.asarray(origins), device=device)
        self.shapes = torch.tensor(np.asarray(shapes), dtype=torch.long, device=device)
        self.offsets = torch.tensor(offsets, dtype=torch.long, device=device)
        self.resolution = cfg.sdf_resolution
        self.corners = torch.tensor(list(itertools.product((0, 1), repeat=3)), dtype=torch.long, device=device)
        self.samples = _surface_samples(tuple(kin.body_names), cfg.samples_per_geom, _all_points)
        self.body_ids = torch.tensor([kin.body_names.index(name) for name in self.samples.body_names], device=device)
        self.points = torch.tensor(self.samples.points, device=device)
        self.valid = torch.tensor(self.samples.valid, device=device)
        groups = np.asarray([body_group_index(name) for name in self.samples.source_bodies])
        self.group_masks = torch.tensor(groups[None, :] == np.arange(len(GROUP_NAMES))[:, None], device=device)

    def surface_world_points(self, positions, rotations):
        return (torch.einsum("...gij,gsj->...gsi", rotations[..., self.body_ids, :, :], self.points)
                + positions[..., self.body_ids, :].unsqueeze(-2))

    def query_sdf(self, points, geometry_ids):
        """Object-local [...,N,3] points and [...] asset IDs -> [...,N]."""
        ids = geometry_ids.long()
        origin = self.origins[ids].unsqueeze(-2)
        shape = self.shapes[ids].unsqueeze(-2)
        coordinates = (points - origin) / self.resolution
        clipped = coordinates.clamp_min(0).minimum((shape - 1).to(points.dtype))
        base = clipped.floor().long().minimum(shape - 2)
        fraction = clipped - base.to(points.dtype)
        indices = base.unsqueeze(-2) + self.corners
        flat = ((indices[..., 0] * shape[..., 1:2] + indices[..., 1]) * shape[..., 2:3]
                + indices[..., 2] + self.offsets[ids][..., None, None])
        weights = torch.where(self.corners.bool(), fraction.unsqueeze(-2), 1 - fraction.unsqueeze(-2)).prod(-1)
        interpolated = (self.grid[flat] * weights).sum(-1)
        # Norm's zero subgradient is finite, including points inside the grid.
        outside = torch.linalg.vector_norm(coordinates - clipped, dim=-1) * self.resolution
        return interpolated + outside

    def distances(self, S, geometry_ids):
        positions, rotations, _, _ = self.kin.forward(*S[:6], all_bodies=True)
        world = self.surface_world_points(positions, rotations)
        local = torch.einsum("...ij,...gsj->...gsi", S[7].transpose(-1, -2), world - S[6][..., None, None, :])
        point_distance = self.query_sdf(local.flatten(-3, -2), geometry_ids).reshape(local.shape[:-1])
        geom_distance = point_distance.masked_fill(~self.valid, torch.inf).amin(-1)
        return geom_distance.unsqueeze(-2).masked_fill(~self.group_masks, torch.inf).amin(-1)
