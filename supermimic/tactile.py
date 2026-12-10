"""G1 geometric proximity and distributed solver-contact tactile sensing.

The frozen WBT point/channel order is independent of MuJoCo's body order.
Distances are in metres. The configurable 0-255 response is synthetic and
uncalibrated. Separate force fields record solver loads and provisional force counts.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import torch
import trimesh
import warp as wp
from mjlab.sensor import Sensor, SensorCfg

from .assets.g1.tactile import load_tactile_layout


@wp.struct
class _PointData:
    positions: wp.array2d(dtype=wp.vec3)
    normals: wp.array2d(dtype=wp.vec3)
    distance: wp.array2d(dtype=float)
    signed_distance: wp.array2d(dtype=float)
    signed_valid: wp.array2d(dtype=bool)
    inside: wp.array2d(dtype=bool)
    near: wp.array2d(dtype=bool)
    contact: wp.array2d(dtype=bool)
    valid: wp.array2d(dtype=bool)
    nearest: wp.array2d(dtype=wp.vec3)
    normal: wp.array2d(dtype=wp.vec3)
    face: wp.array2d(dtype=int)
    target_geom: wp.array2d(dtype=int)


@wp.func
def _positive_sign(value: float):
    return wp.where(value < 0.0, -1.0, 1.0)


@wp.func
def _primitive_surface(kind: int, point: wp.vec3, size: wp.vec3):
    """Exact closest surface point and outward normal for MuJoCo primitives."""
    closest = wp.vec3(0.0)
    normal = wp.vec3(0.0, 0.0, 1.0)
    inside = False
    if kind == 0:  # plane: unsigned, as for an open triangle surface
        closest = wp.vec3(point[0], point[1], 0.0)
    elif kind == 6:  # box: size contains half extents
        closest = wp.vec3(wp.clamp(point[0], -size[0], size[0]),
                          wp.clamp(point[1], -size[1], size[1]),
                          wp.clamp(point[2], -size[2], size[2]))
        delta = point - closest
        if wp.length_sq(delta) > 0.0:
            normal = wp.normalize(delta)
        else:
            margin = size - wp.vec3(wp.abs(point[0]), wp.abs(point[1]), wp.abs(point[2]))
            axis = int(0)
            if margin[1] < margin[axis]:
                axis = 1
            if margin[2] < margin[axis]:
                axis = 2
            normal = wp.vec3(0.0)
            normal[axis] = _positive_sign(point[axis])
            closest[axis] = normal[axis] * size[axis]
            inside = margin[axis] > 0.0
    elif kind == 2 or kind == 3:  # sphere / capsule (local Z axis)
        center = wp.vec3(0.0)
        if kind == 3:
            center[2] = wp.clamp(point[2], -size[1], size[1])
        delta = point - center
        length = wp.length(delta)
        normal = wp.vec3(1.0, 0.0, 0.0)
        if length > 0.0:
            normal = delta / length
        closest = center + size[0] * normal
        inside = length < size[0]
    elif kind == 5:  # cylinder (radius, half height)
        radial = wp.sqrt(point[0] * point[0] + point[1] * point[1])
        radial_normal = wp.vec3(1.0, 0.0, 0.0)
        if radial > 0.0:
            radial_normal = wp.vec3(point[0] / radial, point[1] / radial, 0.0)
        closest = wp.min(radial, size[0]) * radial_normal
        closest[2] = wp.clamp(point[2], -size[1], size[1])
        delta = point - closest
        if radial > size[0] or wp.abs(point[2]) > size[1]:
            normal = wp.normalize(delta)
        elif size[0] - radial < size[1] - wp.abs(point[2]):
            closest = size[0] * radial_normal
            closest[2] = point[2]
            normal = radial_normal
            inside = radial < size[0]
        else:
            normal = wp.vec3(0.0, 0.0, _positive_sign(point[2]))
            closest[2] = normal[2] * size[1]
            inside = wp.abs(point[2]) < size[1]
    return closest, normal, inside


@wp.kernel
def _query_surface(
    body_ids: wp.array(dtype=int),
    local_points: wp.array(dtype=wp.vec3),
    local_normals: wp.array(dtype=wp.vec3),
    body_pos: wp.array2d(dtype=wp.vec3),
    body_mat: wp.array2d(dtype=wp.mat33),
    geom_pos: wp.array2d(dtype=wp.vec3),
    geom_mat: wp.array2d(dtype=wp.mat33),
    geom_dataid: wp.array2d(dtype=int),
    geom_size: wp.array2d(dtype=wp.vec3),
    mesh_ids: wp.array(dtype=wp.uint64),
    mesh_signed: wp.array(dtype=bool),
    mesh_radius: wp.array(dtype=float),
    geom_ids: wp.array(dtype=int),
    geom_types: wp.array(dtype=int),
    threshold: float,
    out: _PointData,
):
    world, index = wp.tid()
    body = body_ids[index]
    point_w = body_pos[world, body] + body_mat[world, body] * local_points[index]
    out.positions[world, index] = point_w
    out.normals[world, index] = body_mat[world, body] * local_normals[index]
    best_distance = float(wp.inf)
    for target in range(geom_ids.shape[0]):
        geom_id = geom_ids[target]
        geom_type = geom_types[target]
        rotation = geom_mat[world, geom_id]
        origin = geom_pos[world, geom_id]
        point = wp.transpose(rotation) * (point_w - origin)
        closest = point
        normal = wp.vec3(0.0)
        face = int(-1)
        valid = False
        signed_valid = False
        inside = False
        finite = wp.isfinite(point[0]) and wp.isfinite(point[1]) and wp.isfinite(point[2])
        if finite and geom_type == 7:  # mesh: per-world ids include disabled variant slots (-1)
            mesh_index = geom_dataid[world % geom_dataid.shape[0], geom_id]
            if mesh_index >= 0:
                mesh = mesh_ids[mesh_index]
                # A conservative radius enclosing every triangle; no distance clipping.
                radius = wp.length(point) + mesh_radius[mesh_index] + 1.0
                signed_valid = mesh_signed[mesh_index]
                if signed_valid:
                    query = wp.mesh_query_point_sign_parity(mesh, point, radius, 3)
                else:
                    query = wp.mesh_query_point_no_sign(mesh, point, radius)
                if query.result:
                    valid = True
                    face = query.face
                    closest = wp.mesh_eval_position(mesh, face, query.u, query.v)
                    v0 = wp.mesh_get_point(mesh, wp.mesh_get_index(mesh, face * 3))
                    v1 = wp.mesh_get_point(mesh, wp.mesh_get_index(mesh, face * 3 + 1))
                    v2 = wp.mesh_get_point(mesh, wp.mesh_get_index(mesh, face * 3 + 2))
                    normal = wp.normalize(wp.cross(v1 - v0, v2 - v0))
                    # Match the original near-zero surface convention.
                    inside = signed_valid and query.sign < 0.0 and wp.length(point - closest) > 1.0e-8
        elif finite:
            closest, normal, inside = _primitive_surface(
                geom_type, point, geom_size[world % geom_size.shape[0], geom_id])
            valid = True
            signed_valid = geom_type != 0
            inside = inside and wp.length(point - closest) > 1.0e-8
        gap = wp.length(point - closest)
        signed_gap = wp.where(inside, -gap, gap)
        effective_distance = wp.where(valid, signed_gap, wp.inf)
        # Select once per skin point, before the original channel pooling.
        # Keep the first target on ties and preserve single-target invalid values.
        if target == 0 or (valid and effective_distance < best_distance):
            best_distance = effective_distance
            near = valid and gap <= threshold
            out.distance[world, index] = wp.where(valid, gap, wp.inf)
            out.signed_distance[world, index] = wp.where(valid and signed_valid, signed_gap, wp.nan)
            out.signed_valid[world, index] = valid and signed_valid
            out.inside[world, index] = inside
            out.near[world, index] = near
            out.contact[world, index] = inside or near
            out.valid[world, index] = valid
            out.nearest[world, index] = wp.where(valid, origin + rotation * closest, wp.vec3(wp.nan))
            out.normal[world, index] = rotation * normal
            out.face[world, index] = face
            out.target_geom[world, index] = wp.where(valid, geom_id, -1)


@dataclass
class G1TactileData:
    point_positions_w: torch.Tensor
    point_normals_w: torch.Tensor
    surface_distance_m: torch.Tensor
    signed_distance_m: torch.Tensor
    signed_distance_valid: torch.Tensor
    inside_object: torch.Tensor
    near_surface: torch.Tensor
    geometric_contact: torch.Tensor
    valid: torch.Tensor
    nearest_point_w: torch.Tensor
    nearest_normal_w: torch.Tensor
    nearest_face: torch.Tensor
    channel_surface_distance_m: torch.Tensor
    channel_signed_distance_m: torch.Tensor
    channel_signed_distance_valid: torch.Tensor
    channel_geometric_contact: torch.Tensor
    channel_contact_point_count: torch.Tensor
    channel_valid: torch.Tensor
    compression_depth_m: torch.Tensor
    point_counts: torch.Tensor
    channel_counts: torch.Tensor
    point_force_w: torch.Tensor
    point_normal_force_N: torch.Tensor
    point_tangential_force_w: torch.Tensor
    point_force_counts: torch.Tensor
    channel_force_w: torch.Tensor
    channel_normal_force_N: torch.Tensor
    channel_tangential_force_w: torch.Tensor
    channel_force_counts: torch.Tensor
    force_sample_valid: torch.Tensor
    force_sample_time_s: torch.Tensor
    force_point_positions_w: torch.Tensor
    force_point_normals_w: torch.Tensor
    unassigned_force_w: torch.Tensor
    unassigned_normal_force_N: torch.Tensor
    point_target_geom_id: torch.Tensor | None = None


@dataclass
class G1TactileSensorCfg(SensorCfg):
    target_entity: str = "chair"
    robot_entity: str = "robot"
    layout: str = "original_outer"
    contact_distance_m: float = 0.004
    geom_name: str | None = None
    counts_full_scale_depth_m: float = 0.010
    counts_exponent: float = 1.0
    geom_names: tuple[str, ...] = ()
    force_assignment_sigma_m: float = 0.020
    force_assignment_radius_m: float = 0.050
    calibration_ground_friction: float = 1.0

    def __post_init__(self):
        if self.geom_name is not None and self.geom_names:
            raise ValueError("geom_name and geom_names are mutually exclusive")
        if not isinstance(self.geom_names, (tuple, list)) or any(
                not isinstance(name, str) or not name.strip() for name in self.geom_names):
            raise ValueError("geom_names must contain non-empty relative geom names")
        if len(set(self.geom_names)) != len(self.geom_names):
            raise ValueError("geom_names must not contain duplicate names")
        if not math.isfinite(self.contact_distance_m) or self.contact_distance_m < 0:
            raise ValueError("contact_distance_m must be finite and non-negative")
        if self.robot_entity == self.target_entity:
            raise ValueError("Tactile queries must target an object, not the robot itself")
        for name in ("force_assignment_sigma_m", "force_assignment_radius_m",
                     "calibration_ground_friction"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        self.validate_counts_response()

    def validate_counts_response(self):
        limits = np.finfo(np.float32)
        for name in ("counts_full_scale_depth_m", "counts_exponent"):
            value = getattr(self, name)
            if not math.isfinite(value) or not limits.tiny <= value <= limits.max:
                raise ValueError(f"{name} must be positive and representable as a normal float32 value")

    def build(self):
        self.__post_init__()  # Also validate configs edited after construction.
        return G1TactileSensor(self)


class G1TactileSensor(Sensor[G1TactileData]):
    """Lazy, batched surface queries using the native Sensor update/reset cache."""

    def __init__(self, cfg: G1TactileSensorCfg):
        super().__init__()
        self.cfg = cfg
        self.layout = load_tactile_layout(cfg.layout)

    def edit_spec(self, scene_spec, entities):
        del scene_spec
        for name in (self.cfg.robot_entity, self.cfg.target_entity):
            if name not in entities:
                raise ValueError(f"Tactile entity {name!r} is missing from the scene")

    def initialize(self, mj_model, model, data, device):
        self._model, self._data, self._device = model.struct, data.struct, device
        prefix = self.cfg.target_entity + "/"
        if self.cfg.geom_names:
            candidates = []
            for relative_name in self.cfg.geom_names:
                name = prefix + relative_name
                index = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, name)
                if index < 0:
                    raise ValueError(f"Missing tactile target geom {name!r}")
                candidates.append(index)
        elif self.cfg.geom_name is not None:
            name = prefix + self.cfg.geom_name
            candidates = [i for i in range(mj_model.ngeom) if mj_model.geom(i).name == name]
        else:
            geoms = [i for i in range(mj_model.ngeom) if mj_model.geom(i).name.startswith(prefix)]
            visual = [i for i in geoms if mj_model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH
                      and not (mj_model.geom_contype[i] or mj_model.geom_conaffinity[i])]
            candidates = visual or [i for i in geoms if mj_model.geom_contype[i] or mj_model.geom_conaffinity[i]]
        if not self.cfg.geom_names and len(candidates) != 1:
            names = [mj_model.geom(i).name for i in candidates]
            raise ValueError(f"Tactile needs one object surface; select geom_name explicitly: {names}")
        self._geom_id = candidates[0]
        geom_types = [int(mj_model.geom_type[index]) for index in candidates]
        self._geom_ids = wp.array(candidates, dtype=int, device=device)
        self._geom_types = wp.array(geom_types, dtype=int, device=device)
        self._multiple_targets = len(candidates) > 1
        if any(kind not in (0, 2, 3, 5, 6, 7) for kind in geom_types):
            raise ValueError("Tactile supports original meshes, planes, spheres, capsules, cylinders and boxes")
        body_ids = []
        for link in self.layout.link_names:
            name = f"{self.cfg.robot_entity}/{link}"
            index = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, name)
            if index < 0:
                raise ValueError(f"Missing tactile body {name}; retain the source link frames")
            body_ids.append(index)
        self._body_ids = wp.array(body_ids, dtype=int, device=device)
        body_names = [mj_model.body(i).name for i in range(mj_model.nbody)]
        robot_prefix = self.cfg.robot_entity + "/"
        robot_body_ids = [i for i, name in enumerate(body_names)
                          if name == self.cfg.robot_entity or name.startswith(robot_prefix)]
        if not robot_body_ids:
            raise ValueError(f"No bodies found for tactile robot entity {self.cfg.robot_entity!r}")
        geom_bodyid = np.asarray(mj_model.geom_bodyid, dtype=np.int64)
        robot_body_mask = np.zeros(mj_model.nbody, dtype=bool)
        robot_body_mask[robot_body_ids] = True
        robot_geom_ids = np.flatnonzero(robot_body_mask[geom_bodyid]).astype(np.int64)
        self._robot_geom_mask = torch.zeros(mj_model.ngeom, dtype=torch.bool, device=device)
        self._robot_geom_mask[torch.as_tensor(robot_geom_ids, device=device)] = True
        # Fixed child frames (e.g. logo_link) belong to the same physical rigid link.
        weld_ids = np.asarray(mj_model.body_weldid)
        self._geom_weldid = torch.as_tensor(weld_ids[geom_bodyid], device=device)
        self._probe_groups = [
            (int(body), torch.as_tensor(np.flatnonzero(weld_ids[body_ids] == body), device=device))
            for body in np.unique(weld_ids[body_ids])
        ]
        # A visual mesh is queried for geometry, but its collision hulls carry forces.
        target_geoms = [i for i in range(mj_model.ngeom) if mj_model.geom(i).name.startswith(prefix)]
        collision_targets = set()
        for index in candidates:
            if mj_model.geom_contype[index] or mj_model.geom_conaffinity[index]:
                collision_targets.add(index)
            else:
                collision_targets.update(i for i in target_geoms
                    if weld_ids[geom_bodyid[i]] == weld_ids[geom_bodyid[index]]
                    and (mj_model.geom_contype[i] or mj_model.geom_conaffinity[i]))
        self._target_geom_mask = torch.zeros(mj_model.ngeom, dtype=torch.bool, device=device)
        self._target_geom_mask[list(sorted(collision_targets))] = True
        mass = float(np.asarray(mj_model.body_mass, dtype=np.float64)[robot_body_ids].sum())
        gravity = float(np.linalg.norm(mj_model.opt.gravity))
        self._force_full_scale_N = mass * gravity * self.cfg.calibration_ground_friction
        if not math.isfinite(self._force_full_scale_N) or self._force_full_scale_N <= 0:
            raise ValueError("Force calibration requires positive robot mass, gravity and ground friction")
        shape = (self._data.nworld, len(body_ids))
        self._force_values = {
            "point_force_w": torch.zeros((*shape, 3), device=device),
            "force_point_positions_w": torch.zeros((*shape, 3), device=device),
            "force_point_normals_w": torch.zeros((*shape, 3), device=device),
            "point_normal_force_N": torch.zeros(shape, device=device),
            "point_tangential_force_w": torch.zeros((*shape, 3), device=device),
            "unassigned_force_w": torch.zeros((shape[0], 3), device=device),
            "unassigned_normal_force_N": torch.zeros(shape[0], device=device),
            "force_sample_valid": torch.zeros(shape[0], dtype=torch.bool, device=device),
            "force_sample_time_s": torch.zeros(shape[0], device=device),
        }
        self._local_points = wp.array(self.layout.positions, dtype=wp.vec3, device=device)
        self._local_normals = wp.array(self.layout.normals, dtype=wp.vec3, device=device)
        mesh_ids = np.zeros(mj_model.nmesh, dtype=np.uint64)
        signed = np.zeros(mj_model.nmesh, dtype=bool)
        radii = np.zeros(mj_model.nmesh, dtype=np.float32)
        self._meshes = []
        mesh_geoms = [index for index, kind in zip(candidates, geom_types)
                      if kind == mujoco.mjtGeom.mjGEOM_MESH]
        if mesh_geoms:
            selected = np.unique(self._model.geom_dataid.numpy()[:, mesh_geoms])
            for mesh_index in selected[selected >= 0]:
                start = mj_model.mesh_vertadr[mesh_index]
                vertices = mj_model.mesh_vert[start:start + mj_model.mesh_vertnum[mesh_index]]
                start = mj_model.mesh_faceadr[mesh_index]
                faces = mj_model.mesh_face[start:start + mj_model.mesh_facenum[mesh_index]]
                surface = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
                if not len(faces) or np.any(surface.area_faces <= 1e-16):
                    raise ValueError("Tactile object surface has empty or degenerate triangles")
                triangles = vertices[faces]
                e0, e1, e2 = (triangles[:, 1] - triangles[:, 0],
                              triangles[:, 2] - triangles[:, 0], triangles[:, 2] - triangles[:, 1])
                aspect = np.linalg.norm(np.cross(e0, e1), axis=1) / (
                    (e0 * e0).sum(1) + (e1 * e1).sum(1) + (e2 * e2).sum(1))
                # Warp skips these nonzero-area slivers; never silently omit source faces.
                if np.any(aspect < 1e-6):
                    raise ValueError("Tactile mesh contains thin triangles that Warp would skip; "
                                     "refusing an incomplete surface-distance query")
                signed[mesh_index] = surface.is_watertight and surface.is_winding_consistent
                mesh = wp.Mesh(points=wp.array(vertices, dtype=wp.vec3, device=device),
                               indices=wp.array(faces.reshape(-1), dtype=int, device=device))
                self._meshes.append(mesh)
                mesh_ids[mesh_index] = mesh.id
                radii[mesh_index] = np.linalg.norm(vertices, axis=1).max()
        self._mesh_ids = wp.array(mesh_ids, dtype=wp.uint64, device=device)
        self._mesh_signed = wp.array(signed, dtype=bool, device=device)
        self._mesh_radius = wp.array(radii, dtype=float, device=device)
        self._shape = (self._data.nworld, len(body_ids))
        self._point_data = _PointData()
        self._views = {}
        fields = {
            "positions": ("point_positions_w", wp.vec3), "normals": ("point_normals_w", wp.vec3),
            "distance": ("surface_distance_m", float), "signed_distance": ("signed_distance_m", float),
            "signed_valid": ("signed_distance_valid", bool), "inside": ("inside_object", bool),
            "near": ("near_surface", bool), "contact": ("geometric_contact", bool), "valid": ("valid", bool),
            "nearest": ("nearest_point_w", wp.vec3), "normal": ("nearest_normal_w", wp.vec3),
            "face": ("nearest_face", int), "target_geom": ("point_target_geom_id", int),
        }
        for field, (name, dtype) in fields.items():
            array = wp.zeros(self._shape, dtype=dtype, device=device)
            setattr(self._point_data, field, array)
            self._views[name] = wp.to_torch(array)
        width = max(map(len, self.layout.channel_members))
        members = np.zeros((len(self.layout.channel_members), width), dtype=np.int64)
        mask = np.zeros_like(members, dtype=bool)
        for i, indices in enumerate(self.layout.channel_members):
            members[i, :len(indices)], mask[i, :len(indices)] = indices, True
        self._members = torch.as_tensor(members, device=device)
        self._member_mask = torch.as_tensor(mask, device=device)
        self.metadata = {
            "backend": "warp_original_surface_bvh_and_ray_parity",
            "layout": self.cfg.layout,
            "geometry_sha256": self.layout.geometry_sha256,
            "channel_abi_sha256": self.layout.channel_abi_sha256,
            "target_geom": mj_model.geom(self._geom_id).name,
            "query_scope": "selected object only; excludes floor and robot self-contact",
            "contact_distance_m": self.cfg.contact_distance_m,
            "signed_distance_convention": "negative inside; NaN for open or inconsistently wound meshes",
            "force_N": None, "hardware_counts": None,  # Legacy geometry-count contract.
            "force_response": {
                "schema": "solver_probe_force_v1",
                "source": "mujoco_warp.contact_force immediately after each physics substep",
                "sampling": "last completed physics substep; update(0) does not resample; reset invalidates",
                "decomposition": "probe outward normal; positive scalar is compression; tangent is orthogonal",
                "force_frame": "world; force acting on robot",
                "assignment": "same welded robot link; radius-limited Gaussian times outward-normal alignment",
                "sigma_m": self.cfg.force_assignment_sigma_m,
                "radius_m": self.cfg.force_assignment_radius_m,
                "uncovered": "retain in unassigned_force_w and unassigned_normal_force_N; never nearest fallback",
                "collision_target_geoms": [mj_model.geom(i).name for i in sorted(collision_targets)],
                "channel_pooling": "sum member probe forces before quantization; no division by point count",
                "robot_mass_kg": mass, "gravity_mps2": gravity,
                "ground_friction": self.cfg.calibration_ground_friction,
                "full_scale_N": self._force_full_scale_N,
                "formula": "round_even(255 * clip(max(normal_force_N,0) / (mu*m*g),0,1))",
                "calibration_status": "provisional fixed traction scale, not a hardware calibration or force limit",
            },
            "counts_response": self._counts_metadata(),
        }
        if self._multiple_targets:
            self.metadata.update({
                "target_geom": None,
                "target_geoms": [mj_model.geom(index).name for index in candidates],
                "query_scope": "selected target geoms only; excludes unselected scene geoms and robot self-contact",
                "surface_selection": "per point, minimum effective distance; signed for closed surfaces, "
                                     "unsigned otherwise; first selected geom wins ties",
                "nearest_surface_fields": "distance, sign validity, inside/contact, nearest point/normal/face "
                                          "and point_target_geom_id describe the winning surface",
                "point_target_geom_id_convention": "global MuJoCo geom id of the winning surface; "
                                                   "-1 when all selected targets are invalid",
                "signed_distance_convention": "negative inside the winning closed surface; NaN when the "
                                              "winning surface is open or inconsistently wound; "
                                              "not a signed distance to the union",
            })

    def _counts_metadata(self):
        metadata = {
            "units": "synthetic_counts", "calibration_status": "uncalibrated",
            "contact_distance_m": self.cfg.contact_distance_m,
            "full_scale_depth_m": self.cfg.counts_full_scale_depth_m,
            "exponent": self.cfg.counts_exponent,
            "distance": "signed when valid; unsigned surface proximity otherwise",
            "formula": "round_even(255 * clip(max(0, contact_distance - distance) / full_scale_depth, 0, 1) ** exponent)",
            "channel_pooling": "max before rounding",
            "invalid_counts": "zero placeholder; consult valid/channel_valid",
        }
        if self._multiple_targets:
            metadata.update({
                "distance": "winning minimum effective distance across valid selected surfaces; "
                            "signed when valid, unsigned otherwise",
                "point_pooling": "max continuous response across valid selected surfaces, before rounding; never sum",
                "channel_pooling": "max continuous response across original channel members "
                                   "after per-point surface selection, before rounding",
            })
        return metadata

    def _compute_data(self):
        self.cfg.validate_counts_response()
        m, d = self._model, self._data
        if wp.get_device(self._device).is_cuda:
            # Simulation uses Warp's stream; observations may use another Torch stream.
            wp.get_stream(self._device).wait_stream(wp.stream_from_torch(torch.cuda.current_stream(self._device)))
        wp.launch(_query_surface, dim=self._shape, inputs=[
            self._body_ids, self._local_points, self._local_normals, d.xpos, d.xmat,
            d.geom_xpos, d.geom_xmat, m.geom_dataid, m.geom_size,
            self._mesh_ids, self._mesh_signed, self._mesh_radius,
            self._geom_ids, self._geom_types, self.cfg.contact_distance_m, self._point_data,
        ], device=self._device)
        if wp.get_device(self._device).is_cuda:
            torch.cuda.current_stream(self._device).wait_stream(wp.stream_to_torch(wp.get_stream(self._device)))
        values = self._views
        ids, mask = self._members, self._member_mask
        valid = (values["valid"][:, ids] | ~mask).all(-1)
        signed_valid = (values["signed_distance_valid"][:, ids] | ~mask).all(-1)
        distance = values["surface_distance_m"][:, ids].masked_fill(~mask, torch.inf).amin(-1)
        signed_distance = values["signed_distance_m"][:, ids].masked_fill(~mask, torch.inf).amin(-1)
        contacts = values["geometric_contact"][:, ids] & mask
        # Use the sign only when topology supports it: deep interior points must
        # not lose signal as their unsigned distance from the surface increases.
        effective_distance = torch.where(values["signed_distance_valid"],
                                         values["signed_distance_m"], values["surface_distance_m"])
        depth = (self.cfg.contact_distance_m - effective_distance).clamp_min(0)
        depth = depth.masked_fill(~values["valid"], 0)
        continuous = 255. * (depth / self.cfg.counts_full_scale_depth_m).clamp(0, 1).pow(self.cfg.counts_exponent)
        point_counts = continuous.round().to(torch.uint8)
        channel_counts = continuous[:, ids].masked_fill(~mask, 0).amax(-1).round().to(torch.uint8)
        channel_counts = channel_counts.masked_fill(~valid, 0)
        force = self._force_values
        point_force_w = force["point_force_w"]
        point_normal_force = force["point_normal_force_N"]
        point_tangential_force = force["point_tangential_force_w"]
        point_force_counts = self._force_counts(point_normal_force)
        channel_force_w = point_force_w[:, ids].masked_fill(~mask[..., None], 0).sum(-2)
        channel_normal_force = point_normal_force[:, ids].masked_fill(~mask, 0).sum(-1)
        channel_tangential_force = point_tangential_force[:, ids].masked_fill(~mask[..., None], 0).sum(-2)
        channel_force_counts = self._force_counts(channel_normal_force)
        self.metadata["counts_response"] = self._counts_metadata()
        return G1TactileData(**values, channel_surface_distance_m=distance,
            channel_signed_distance_m=signed_distance.masked_fill(~signed_valid, torch.nan),
            channel_signed_distance_valid=signed_valid, channel_geometric_contact=contacts.any(-1),
            channel_contact_point_count=contacts.sum(-1), channel_valid=valid,
            compression_depth_m=depth, point_counts=point_counts, channel_counts=channel_counts,
            **force, point_force_counts=point_force_counts,
            channel_force_w=channel_force_w, channel_normal_force_N=channel_normal_force,
            channel_tangential_force_w=channel_tangential_force, channel_force_counts=channel_force_counts)

    def _force_counts(self, normal_force: torch.Tensor) -> torch.Tensor:
        """Pressure-like byte output; shear remains a separate diagnostic field."""
        return (255. * (normal_force / self._force_full_scale_N).clamp(0., 1.)).round().to(torch.uint8)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        for value in self._force_values.values():
            value[ids] = 0

    @torch.no_grad()
    def update(self, dt):
        super().update(dt)
        if dt <= 0:
            return
        # mjlab calls scene.update immediately after mj_step, before any forward
        # refresh. These poses, contact positions and constraint forces agree.
        if wp.get_device(self._device).is_cuda:
            torch.cuda.current_stream(self._device).wait_stream(wp.stream_to_torch(wp.get_stream(self._device)))
        for value in self._force_values.values():
            value.zero_()
        data = self._data
        count = int(wp.to_torch(data.nacon)[0])
        if count < 0 or count > data.naconmax or bool(wp.to_torch(data.overflow).any()):
            raise RuntimeError("Physics buffer overflow invalidates tactile force sampling")
        try:
            body_ids = wp.to_torch(self._body_ids).long()
            rotations = wp.to_torch(data.xmat)[:, body_ids]
            positions = wp.to_torch(data.xpos)[:, body_ids] + (
                rotations @ wp.to_torch(self._local_points)[..., None]).squeeze(-1)
            normals = (rotations @ wp.to_torch(self._local_normals)[..., None]).squeeze(-1)
            if not bool(torch.isfinite(positions).all() & torch.isfinite(normals).all()):
                raise FloatingPointError("Nonfinite tactile probe geometry")
            self._force_values["force_point_positions_w"].copy_(positions)
            self._force_values["force_point_normals_w"].copy_(normals)
            self._capture_contact_forces(count)
        except Exception:
            for value in self._force_values.values():
                value.zero_()
            raise
        self._force_values["force_sample_time_s"].copy_(wp.to_torch(data.time))
        self._force_values["force_sample_valid"].fill_(True)
        if wp.get_device(self._device).is_cuda:
            # Finish reading shared solver buffers before the next Warp step/forward.
            wp.get_stream(self._device).wait_stream(wp.stream_from_torch(torch.cuda.current_stream(self._device)))

    def _capture_contact_forces(self, count):
        if not count:
            return
        data, contact = self._data, self._data.contact
        # Only active slots: unused capacity can contain arbitrary/stale geom ids.
        geom = wp.to_torch(contact.geom)[:count].long()
        worlds = wp.to_torch(contact.worldid)[:count].long()
        efc = wp.to_torch(contact.efc_address)[:count, 0]
        n_geom = self._robot_geom_mask.numel()
        valid_geom = ((geom >= 0) & (geom < n_geom)).all(-1)
        safe = geom.clamp(0, n_geom - 1)
        robot_on_1 = self._target_geom_mask[safe[:, 0]] & self._robot_geom_mask[safe[:, 1]]
        robot_on_0 = self._target_geom_mask[safe[:, 1]] & self._robot_geom_mask[safe[:, 0]]
        selected = valid_geom & (robot_on_1 | robot_on_0) & (efc >= 0)
        ids = selected.nonzero(as_tuple=False).flatten()
        if not ids.numel():
            return
        world = worlds[ids]
        if bool(((world < 0) | (world >= data.nworld)).any()):
            raise RuntimeError("Invalid tactile contact world id")
        body = self._geom_weldid[torch.where(robot_on_1[ids], geom[ids, 1], geom[ids, 0])]
        position = wp.to_torch(contact.pos)[ids]
        frame = wp.to_torch(contact.frame)[ids]
        forces = torch.zeros((len(ids), 6), device=self._device)
        ids32 = ids.to(torch.int32).contiguous()
        # Run the Warp extraction on the current Torch stream to avoid races.
        if wp.get_device(self._device).is_cuda:
            with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self._device))):
                mjwarp.contact_force(self._model, data, wp.from_torch(ids32), False,
                                     wp.from_torch(forces, dtype=wp.spatial_vector))
        else:
            with wp.ScopedDevice(self._device):
                mjwarp.contact_force(self._model, data, wp.from_torch(ids32), False,
                                     wp.from_torch(forces, dtype=wp.spatial_vector))
        if not bool(torch.isfinite(forces).all() & torch.isfinite(position).all() & torch.isfinite(frame).all()):
            raise FloatingPointError("Nonfinite tactile contact force or geometry")
        sign = torch.where(robot_on_1[ids], 1., -1.)
        force = (frame.transpose(-1, -2) @ forces[:, :3, None]).squeeze(-1) * sign[:, None]
        # Contact normal points 0 -> 1. Robot outward points against its reaction.
        outward = -sign[:, None] * frame[:, 0]
        normal_load = forces[:, 0].clamp_min(0.)
        assigned = torch.zeros(len(ids), dtype=torch.bool, device=self._device)
        probe_force = self._force_values["point_force_w"]
        probe_normal = self._force_values["point_normal_force_N"]
        probe_tangent = self._force_values["point_tangential_force_w"]
        n_points = self._shape[1]
        positions = self._force_values["force_point_positions_w"]
        normals = self._force_values["force_point_normals_w"]
        for weld_id, probes in self._probe_groups:
            hits = (body == weld_id).nonzero(as_tuple=False).flatten()
            if not hits.numel():
                continue
            # Bound temporary contact x probe matrices in large batches.
            for chunk in hits.split(2048):
                env = world[chunk]
                delta = position[chunk, None] - positions[env[:, None], probes]
                dist2 = delta.square().sum(-1)
                alignment = (normals[env[:, None], probes] * outward[chunk, None]).sum(-1).clamp(0., 1.)
                weights = torch.exp(-dist2 / (2. * self.cfg.force_assignment_sigma_m**2)) * alignment
                weights.masked_fill_(dist2 > self.cfg.force_assignment_radius_m**2, 0.)
                total = weights.sum(-1, keepdim=True)
                covered = total[:, 0] > 1e-12
                assigned[chunk] = covered
                weights = torch.where(covered[:, None], weights / total.clamp_min(1e-12), 0.)
                index = (env[:, None] * n_points + probes[None]).flatten()
                probe_force.view(-1, 3).index_add_(0, index, (weights[..., None] * force[chunk, None]).reshape(-1, 3))
        # Decompose once in each probe's own frame. Positive normal = compression;
        # retaining signed projection ensures F = -Fn*n + Ft and Ft dot n = 0.
        probe_normal.copy_(-(probe_force * normals).sum(-1))
        probe_tangent.copy_(probe_force + probe_normal[..., None] * normals)
        self._force_values["unassigned_force_w"].index_add_(0, world[~assigned], force[~assigned])
        self._force_values["unassigned_normal_force_N"].index_add_(0, world[~assigned], normal_load[~assigned])
