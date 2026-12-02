"""Inspect sitting reference contacts on the training clock; no physics rollout.

uv run python -m tools.review_sitting_contacts --port 8087
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import replace
import json
from pathlib import Path
import queue
import time

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import trimesh
import viser

from motion_data.chair_split import file_digest, load_split
from motion_data.collision import load_collision_parts
from supermimic.tasks.sitting.contacts import (
    ContactConfig, GROUP_NAMES, body_group_index, group_geoms,
    load_reference_contacts, make_contact_scene, resample_reference,
)


ROOT = Path(__file__).resolve().parents[1]
MODES = ("original", "single-group-off", "all-off")
GREEN, RED, AMBER = (52, 211, 153), (248, 91, 103), (251, 185, 72)
NEUTRAL = (132, 153, 178)
GROUP_LABELS = ("骨盆", "躯干", "头部", "左大腿", "右大腿", "左小腿", "右小腿", "左脚", "右脚",
                "左上臂", "右上臂", "左前臂", "右前臂", "左腕", "右腕")


def command_contacts(contacts, mode, group):
    """Preview targets are copies; geometry labels never change."""
    command = contacts.copy()
    if mode == "single-group-off":
        command[:, group] = 0
    elif mode == "all-off":
        command[:] = 0
    return command


def timeline_image(contacts, distances, command, frame):
    """Fifteen original-label rows; thin amber bands mark masked targets."""
    width, left, row, top = 320, 105, 23, 28
    image = Image.new("RGB", (width, top + row * len(GROUP_NAMES) + 26), (22, 30, 42))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=13)
    small = ImageFont.load_default(size=12)
    draw.text((8, 7), "Geometry / command mask", font=small, fill=(213, 222, 235))
    span = width - left - 12
    indices = np.minimum(np.arange(span) * len(contacts) // span, len(contacts) - 1)
    for group, name in enumerate(GROUP_NAMES):
        y = top + group * row
        label = name.replace("left_", "L ").replace("right_", "R ").replace("_", " ")
        draw.text((8, y + 3), label, font=font, fill=(210, 220, 235))
        for x, index in enumerate(indices):
            color = RED if distances[index, group] < 0 else GREEN if contacts[index, group] else (62, 76, 94)
            draw.line((left + x, y + 2, left + x, y + row - 4), fill=color)
            if contacts[index, group] and not command[index, group]:
                draw.line((left + x, y + row - 7, left + x, y + row - 4), fill=AMBER)
    cursor = left + min(span - 1, int((frame + .5) * span / len(contacts)))
    draw.line((cursor, top, cursor, top + row * len(GROUP_NAMES) - 2), fill="white", width=2)
    draw.text((left, image.height - 20), "0.00 s", font=small, fill=(181, 195, 214))
    end = f"{(len(contacts) - 1) / 50:.2f} s"
    draw.text((width - 64, image.height - 20), end, font=small, fill=(181, 195, 214))
    return np.asarray(image)


def geom_mesh(model, gid, *, collision=False):
    """Render mesh colliders as the same convex hull used by MuJoCo."""
    kind, size = model.geom_type[gid], model.geom_size[gid]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mid = int(model.geom_dataid[gid])
        va, vn = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
        fa, fn = int(model.mesh_faceadr[mid]), int(model.mesh_facenum[mid])
        mesh = trimesh.Trimesh(model.mesh_vert[va:va + vn], model.mesh_face[fa:fa + fn], process=False)
        return mesh.convex_hull if collision else mesh
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return trimesh.creation.cylinder(radius=size[0], height=2 * size[1], sections=24)
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return trimesh.creation.icosphere(subdivisions=2, radius=size[0])
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        return trimesh.creation.box(extents=2 * size)
    raise ValueError(f"Unsupported contact display geom {gid}: {kind}")


class ContactReviewer:
    """Callbacks enqueue actions; one loop owns the reference and scene state."""

    def __init__(self, args, cfg):
        self.args, self.cfg = args, cfg
        manifest, self.source = load_split(args.split, args.motion_dir)
        self.records = {item["path"]: dict(item, partition=partition)
                        for partition in ("train", "test") for group in manifest[partition]
                        for item in group["clips"]}
        if args.file and (args.file not in self.records or
                         args.partition not in ("all", self.records[args.file]["partition"])):
            raise ValueError("--file must name a reference in the selected split/partition")
        self.events = queue.SimpleQueue()
        self.cache = OrderedDict()
        self.current = self.clip = None
        self.frame, self.playhead = 0, 0.
        self.last_time, self.last_info_time = time.monotonic(), 0.
        self.scene_handles, self.body_handles = [], {}
        self.visuals, self.colliders, self.chair_colliders = [], [], []
        self.filtered, self.labels = [], {}
        self.server = viser.ViserServer(host=args.host, port=args.port, label="Sitting · 接触检查")
        self.server.gui.configure_theme(control_width="medium", dark_mode=True,
            show_logo=False, show_share_button=False, brand_color=(52, 211, 153))
        self.server.gui.main_panel.dock_right()
        self.server.gui.main_panel.set_width(320)
        self.server.scene.set_up_direction("+z")
        self.server.scene.add_grid("/floor", width=12, height=12, cell_size=.25, section_size=1,
            cell_color=(52, 66, 83), section_color=(76, 94, 115), plane_color=(23, 32, 44), plane_opacity=.95)
        self._build_gui()
        async def connected(client):
            self.events.put(("camera", client))
        self.server.on_client_connect(connected)
        self.refresh_list(args.file)
        if self.current is None:
            raise ValueError("The selected split/filter contains no reference clips")
        if args.frame:
            self.frame = min(args.frame, len(self.contacts) - 1)
            self.playhead = float(self.frame)
            self.render_frame(force=True)

    def _input(self, handle, action):
        async def updated(event):
            if event.client_id is not None:
                self.events.put((action, (self.current, event.target.value)))
        handle.on_update(updated)
        return handle

    def _buttons(self, label, options, action):
        handle = self.server.gui.add_button_group(label, options)
        async def clicked(event):
            self.events.put((action, (self.current, event.target.value)))
        handle.on_click(clicked)
        return handle

    def _build_gui(self):
        gui = self.server.gui
        gui.add_markdown("# Sitting / 接触检查\n参考动作 × 15 个身体区域 · **50 Hz**")
        counts = {key: sum(item["partition"] == key for item in self.records.values()) for key in ("train", "test")}
        gui.add_markdown(f"**{len(self.records)} references** · train {counts['train']} · test {counts['test']}\n\n"
                         "几何回放用于检查标签；命令预览只改变接触目标。")
        with gui.add_folder("01 · Reference / 文件"):
            self.partition = self._input(gui.add_dropdown("数据划分", ("all", "train", "test"),
                initial_value=self.args.partition), "filter")
            self.search = self._input(gui.add_text("搜索椅子 / 文件名", ""), "filter")
            self.picker = self._input(gui.add_dropdown("选择文件", ("加载中",)), "choose")
            self._buttons("切换", ("上一段", "下一段"), "navigate")
            self.file_info = gui.add_markdown("")
        with gui.add_folder("02 · 播放 / 视角"):
            self.playing = self._input(gui.add_checkbox("播放", not self.args.paused), "play")
            self.speed = gui.add_dropdown("速度", ("0.1×", "0.25×", "0.5×", "1×", "2×"), initial_value="1×")
            self.slider = self._input(gui.add_slider("帧", 0, 248, 1, 0), "frame")
            self._buttons("定位", ("前一帧", "后一帧", "最深穿透", "重播"), "step")
            self._buttons("视角", ("斜后方", "侧面", "正面", "俯视"), "view")
            self.chair_opacity = self._input(gui.add_slider("椅子透明度", .05, 1., .05, .65), "appearance")
            self.robot_opacity = self._input(gui.add_slider("机器人透明度", .1, 1., .05, 1.), "appearance")
            self.show_collision = self._input(gui.add_checkbox("显示碰撞几何（凸包线框）", False), "appearance")
            self.show_distance = self._input(gui.add_checkbox("显示当前接触的最近点 / 距离线", True), "appearance")
        with gui.add_folder("03 · 接触命令预览"):
            self.mode = self._input(gui.add_dropdown("命令模式", MODES), "command")
            self.off_group = self._input(gui.add_dropdown("关闭区域", GROUP_NAMES,
                initial_value="torso", disabled=True), "command")
            self.focus = self._input(gui.add_dropdown("高亮区域", ("all", *GROUP_NAMES)), "appearance")
            self.command_info = gui.add_markdown("")
            gui.add_markdown("🟩 原始接触 · 🟥 几何穿透 · 🟨 接触目标被关闭\n\n"
                             "姿态始终来自 reference；此处不预测策略对新命令的响应。")
        with gui.add_folder("04 · 当前 15 维接触"):
            self.frame_info = gui.add_markdown("")
            self.bits = gui.add_markdown("")
            self.contact_table = gui.add_markdown("")
            gui.add_markdown("距离单位 **mm**：正值为间隙，负值为穿透。超出接触查询范围时显示下界，"
                             "不绘制最近点。几何标签沿用训练阈值。")
        with gui.add_folder("05 · 15 区域接触时间线"):
            self.timeline = gui.add_image(np.zeros((399, 760, 3), dtype=np.uint8),
                label="原始几何：绿=接触，红=穿透；底部黄带=命令关闭；白线=当前帧", format="png")
        with gui.add_folder("06 · 标签来源", expand_by_default=False):
            self.provenance = gui.add_markdown("")
            gui.add_markdown("碰撞高亮按 collider 来源分组，包含 head / pelvis 等固定连接部件。"
                             "本页只读检查，不提供手工修改标签。")
        self.message = gui.add_markdown("正在加载…")

    def refresh_list(self, preferred=None):
        needle = self.search.value.strip().lower().replace(" ", "_")
        self.filtered = [name for name, item in sorted(self.records.items())
            if needle in name.lower() and (self.partition.value == "all" or item["partition"] == self.partition.value)]
        self.labels = {f"{i + 1:03d} · {self.records[name]['partition']} · {name.removeprefix('sitting__').removesuffix('.npz')}": name
                       for i, name in enumerate(self.filtered)}
        self.picker.options = tuple(self.labels) or ("没有匹配文件",)
        self.picker.disabled = not self.filtered
        target = preferred if preferred in self.filtered else self.current if self.current in self.filtered else next(iter(self.filtered), None)
        if target:
            if target != self.current:
                self.load_clip(target)
            self._sync_picker()
        else:
            self.message.content = "当前筛选没有匹配；场景仍是上一个 reference。"

    def _sync_picker(self):
        if self.current in self.labels.values():
            self.picker.value = next(label for label, name in self.labels.items() if name == self.current)

    def load_clip(self, name):
        self.message.content = "正在加载 50 Hz 动作与接触缓存…"
        path = self.source / name
        try:
            if name in self.cache:
                clip, contacts, metadata, model = self.cache.pop(name)
            else:
                if file_digest(path) != self.records[name]["sha256"]:
                    raise ValueError(f"Reference content differs from split: {path}")
                contacts, metadata = load_reference_contacts(path, self.cfg, collision_profile=self.args.collision_profile)
                clip = resample_reference(path)
                parts = load_collision_parts(clip, self.cfg.collision_cache_dir, profile=self.args.collision_profile)
                model, _ = make_contact_scene(clip, parts)
                if contacts.shape != (len(clip["root_pos"]), len(GROUP_NAMES)):
                    raise ValueError("Contact cache and reference frames do not match")
                self.cache[name] = clip, contacts, metadata, model
                while len(self.cache) > 3:
                    self.cache.popitem(last=False)
        except Exception:
            self._sync_picker()
            raise
        self.cache[name] = clip, contacts, metadata, model
        self.current, self.clip, self.contacts, self.metadata, self.model = name, clip, contacts, metadata, model
        self.distances = np.asarray(metadata["signed_distances"])
        self.censored = np.asarray(metadata.get("distance_censored", np.zeros_like(contacts, dtype=bool)))
        self.data = mujoco.MjData(model)
        self.root_adr = int(model.joint("floating_base_joint").qposadr[0])
        self.addresses = [int(model.joint(str(joint)).qposadr[0]) for joint in clip["joint_names"]]
        self.chair_mocap = int(model.body("chair").mocapid[0])
        self.frame, self.playhead = 0, 0.
        self.slider.max, self.slider.value = len(contacts) - 1, 0
        self._build_clip_scene()
        self.update_command()
        self.file_info.content = (f"**{self.records[name]['partition']} · {len(contacts)} 帧 · 50 Hz · {(len(contacts) - 1) / 50:.2f} s**"
                                  f"\n\n`{name}`")
        provenance = json.dumps(metadata.get("provenance", {}), ensure_ascii=False, indent=2, default=str)
        self.provenance.content = f"Split：`{self.args.split}`\n\n缓存：`{metadata.get('cache_path', '—')}`\n\n```json\n{provenance}\n```"
        self._sync_picker()
        self.set_camera()
        self.render_frame(force=True)
        self.last_time = time.monotonic()
        self.message.content = "已加载。鼠标拖动旋转、滚轮缩放；逐帧检查几何接触与穿透。"

    def _build_clip_scene(self):
        for handle in reversed(self.scene_handles):
            handle.remove()
        self.scene_handles, self.body_handles = [], {}
        self.visuals, self.colliders, self.chair_colliders = [], [], []
        model, scene = self.model, self.server.scene
        groups = {int(gid): group for group, geoms in enumerate(group_geoms(model)) for gid in geoms}
        chair_id = model.body("chair").id
        for gid in range(model.ngeom):
            bid = int(model.geom_bodyid[gid])
            chair = bid == chair_id
            collision = gid in groups or (chair and bool(model.geom_contype[gid] or model.geom_conaffinity[gid]))
            visual = model.geom_group[gid] == 1
            if not (visual or collision):
                continue
            body_name = model.body(bid).name
            prefix = f"/clip/{body_name}"
            if bid not in self.body_handles:
                handle = scene.add_frame(prefix, show_axes=False)
                self.body_handles[bid] = handle
                self.scene_handles.append(handle)
            mesh = geom_mesh(model, gid, collision=collision)
            group = groups.get(gid, -1)
            if visual and not chair:
                group = body_group_index(body_name)
            handle = scene.add_mesh_simple(f"{prefix}/geom{gid}", mesh.vertices, mesh.faces,
                color=(198, 157, 109) if chair else NEUTRAL, wireframe=collision,
                opacity=.4 if collision else self.chair_opacity.value if chair else self.robot_opacity.value,
                visible=not collision or self.show_collision.value, side="double",
                position=model.geom_pos[gid], wxyz=model.geom_quat[gid])
            self.scene_handles.append(handle)
            if chair:
                if collision:
                    self.chair_colliders.append(handle)
                else:
                    self.chair = handle
            else:
                (self.colliders if collision else self.visuals).append((group, handle))
        self.distance_lines = scene.add_line_segments("/clip/distance_lines", np.zeros((1, 2, 3), dtype=np.float32),
            colors=GREEN, thickness=2., thickness_units="screen")
        self.distance_points = scene.add_point_cloud("/clip/distance_points", np.zeros((2, 3), dtype=np.float32),
            colors=GREEN, point_size=.012, point_shape="circle", precision="float32")
        self.scene_handles.extend((self.distance_lines, self.distance_points))

    def update_command(self):
        group = GROUP_NAMES.index(self.off_group.value)
        self.command = command_contacts(self.contacts, self.mode.value, group)
        self.off_group.disabled = self.mode.value != "single-group-off"
        if self.mode.value == "original":
            text = "**original**：命令目标等于原始几何标签。"
        elif self.mode.value == "all-off":
            text = "**all-off**：15 个区域的命令目标均为 0。"
        else:
            active = int(self.contacts[:, group].sum())
            text = f"**single-group-off**：关闭 `{GROUP_NAMES[group]}` 的命令目标。"
            text += f" 本段影响 **{active}/{len(self.contacts)} 帧**。" if active else " **本段原本无该组接触，预览无变化。**"
        self.command_info.content = text + "\n\n原始标签与 reference 姿态保持不变。"

    def render_frame(self, *, force=False):
        clip, frame, data = self.clip, self.frame, self.data
        adr = self.root_adr
        data.qpos[:] = self.model.qpos0
        data.qpos[adr:adr + 3] = clip["root_pos"][frame]
        data.qpos[adr + 3:adr + 7] = clip["root_quat"][frame]
        data.qpos[self.addresses] = clip["joint_pos"][frame]
        data.mocap_pos[self.chair_mocap] = clip["object_pos"][frame]
        data.mocap_quat[self.chair_mocap] = clip["object_quat"][frame]
        mujoco.mj_kinematics(self.model, data)
        focus = GROUP_NAMES.index(self.focus.value) if self.focus.value != "all" else -1
        labels, targets, distances = self.contacts[frame], self.command[frame], self.distances[frame]
        with self.server.atomic():
            for bid, handle in self.body_handles.items():
                handle.position, handle.wxyz = data.xpos[bid], data.xquat[bid]
            for collection, collision in ((self.visuals, False), (self.colliders, True)):
                for group, handle in collection:
                    active = group >= 0 and (focus < 0 or focus == group)
                    color = RED if active and distances[group] < 0 else AMBER if active and labels[group] and not targets[group] else GREEN if active and labels[group] else NEUTRAL
                    handle.color = color
                    handle.opacity = .65 if collision else self.robot_opacity.value * (1. if focus < 0 or focus == group else .25)
                    handle.visible = (self.show_collision.value and active) if collision else True
            self.chair.opacity = self.chair_opacity.value
            for handle in self.chair_colliders:
                handle.visible = self.show_collision.value
            self.slider.value = frame
            self._update_distance_lines(focus)
        if force or not self.playing.value or time.monotonic() - self.last_info_time >= .1:
            self.update_info()

    def _update_distance_lines(self, focus):
        pairs, colors = [], []
        robot = self.metadata.get("closest_robot_points")
        chair = self.metadata.get("closest_object_points")
        if self.show_distance.value and robot is not None and chair is not None:
            for group in range(len(GROUP_NAMES)):
                if self.censored[self.frame, group]:
                    continue
                if focus != group and (focus >= 0 or not self.contacts[self.frame, group]):
                    continue
                pair = np.asarray([robot[self.frame, group], chair[self.frame, group]], dtype=np.float32)
                if np.isfinite(pair).all():
                    pairs.append(pair)
                    colors.append(RED if self.distances[self.frame, group] < 0 else GREEN)
        visible = bool(pairs)
        self.distance_lines.visible = self.distance_points.visible = visible
        if visible:
            self.distance_lines.points = np.asarray(pairs, dtype=np.float32)
            self.distance_lines.colors = np.asarray(colors, dtype=np.uint8)[:, None, :].repeat(2, axis=1)
            self.distance_points.points = np.asarray(pairs, dtype=np.float32).reshape(-1, 3)
            self.distance_points.colors = np.asarray(colors, dtype=np.uint8).repeat(2, axis=0)

    def update_info(self):
        frame = self.frame
        labels, targets, distances = self.contacts[frame], self.command[frame], self.distances[frame]
        self.frame_info.content = (f"**帧 {frame}/{len(self.contacts) - 1} · {frame / 50:.2f} s**"
                                   f" · 原始接触 {int(labels.sum())}/15 · 命令目标 {int(targets.sum())}/15")
        raw = " ".join(str(int(value)) for value in labels)
        command = " ".join(str(int(value)) for value in targets)
        self.bits.content = f"原始几何 `[{raw}]`\n\n命令目标 `[{command}]`"
        rows = ["| 区域 | 原始 | 命令 | 距离 mm |", "|---|:---:|:---:|---:|"]
        for group, name in enumerate(GROUP_LABELS):
            distance = distances[group] * 1000
            marker = "🟥 " if distance < 0 else ""
            value = f">{self.cfg.reference_distance * 1000:g}" if self.censored[frame, group] else f"{marker}{distance:+.1f}"
            rows.append(f"| {group + 1:02d} {name} | {int(labels[group])} | {int(targets[group])} | {value} |")
        self.contact_table.content = "\n".join(rows)
        self.timeline.image = timeline_image(self.contacts, self.distances, self.command, frame)
        self.last_info_time = time.monotonic()

    def set_camera(self, client=None, view="斜后方"):
        if self.clip is None:
            return
        index = int(np.argmin(self.clip["root_pos"][:, 2]))
        center = self.clip["root_pos"][index].copy()
        center[2] += .2
        matrix = np.empty(9)
        mujoco.mju_quat2Mat(matrix, self.clip["root_quat"][index])
        direction = {"斜后方": [-2.4, -2.1, 1.0], "侧面": [0, -3., .45],
                     "正面": [3., 0., .65], "俯视": [.1, -.1, 3.]}[view]
        offset = matrix.reshape(3, 3) @ np.asarray(direction)
        offset[2] = direction[2]
        for target in ([client] if client else self.server.get_clients().values()):
            target.camera.fov = np.deg2rad(45)
            target.camera.up_direction = (0., 0., 1.)
            target.camera.position, target.camera.look_at = center + offset, center

    def process_event(self, action, payload):
        if action == "camera":
            self.set_camera(payload)
            return
        name, value = payload
        if action == "filter":
            self.refresh_list()
        elif action == "choose" and value in self.labels:
            self.load_clip(self.labels[value])
        elif action == "navigate" and self.filtered:
            index = self.filtered.index(self.current) if self.current in self.filtered else -1
            self.load_clip(self.filtered[(index + (-1 if value == "上一段" else 1)) % len(self.filtered)])
        elif action == "view":
            self.set_camera(view=value)
        elif action == "play":
            self.last_time = time.monotonic()
        elif action == "command":
            self.update_command()
            self.render_frame(force=True)
        elif action == "appearance":
            self.render_frame(force=True)
        elif action in ("frame", "step") and name == self.current:
            if action == "step" and value == "最深穿透" and not (self.distances < 0).any():
                self.message.content = "本段没有检测到负距离（穿透）。"
                return
            if action == "frame":
                self.frame = min(max(0, int(value)), len(self.contacts) - 1)
            else:
                self.frame = {"前一帧": max(0, self.frame - 1), "后一帧": min(len(self.contacts) - 1, self.frame + 1),
                              "最深穿透": int(np.argmin(self.distances.min(axis=1))), "重播": 0}[value]
            self.playhead = float(self.frame)
            self.playing.value = value == "重播"
            self.render_frame(force=True)

    def tick(self):
        for _ in range(20):
            try:
                action, payload = self.events.get_nowait()
            except queue.Empty:
                break
            try:
                self.process_event(action, payload)
            except Exception as exc:
                self.message.content = f"操作失败：{exc}"
                print(f"{action}: {exc}", flush=True)
        now = time.monotonic()
        elapsed, self.last_time = now - self.last_time, now
        if self.playing.value:
            self.playhead = (self.playhead + elapsed * 50 * float(self.speed.value.rstrip("×"))) % len(self.contacts)
            frame = int(self.playhead)
            if frame != self.frame:
                self.frame = frame
                self.render_frame()

    def run(self):
        print(f"Contact review: http://{self.args.host}:{self.server.get_port()}\nSplit: {self.args.split}\nCtrl+C to stop.", flush=True)
        try:
            while True:
                self.tick()
                time.sleep(.01)
        except KeyboardInterrupt:
            pass
        finally:
            self.server.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=ROOT / "data/splits/sitting_back_references_seed0.json")
    parser.add_argument("--motion-dir", type=Path, help="Override the split's relative data_root")
    parser.add_argument("--agent-json", type=Path, help="Sitting training JSON containing contact_cfg")
    parser.add_argument("--collision-profile", choices=("default", "compact"), default="default")
    parser.add_argument("--cache-dir", type=Path, help="Override the contact cache directory")
    parser.add_argument("--partition", choices=("all", "train", "test"), default="all")
    parser.add_argument("--file", help="Initial filename from the selected split")
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--paused", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8087)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.frame < 0:
        parser.error("--port must be 1..65535 and --frame must be nonnegative")
    try:
        options = {}
        if args.agent_json:
            values = json.loads(args.agent_json.read_text())
            task = values.get("task", values) if isinstance(values, dict) else None
            if not isinstance(task, dict) or not isinstance(task.get("contact_cfg"), dict):
                raise ValueError("agent-json must contain task.contact_cfg")
            options = task["contact_cfg"]
        cfg = ContactConfig(**options)
        if args.cache_dir:
            cfg = replace(cfg, cache_dir=str(args.cache_dir))
        app = ContactReviewer(args, cfg)
    except (OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"Cannot start contact review: {exc}\n")
    app.run()


if __name__ == "__main__":
    main()
