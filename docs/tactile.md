# G1 触觉传感器与部署查看器

Sitting、OpenDoor 和 OpenDoorSide 默认注册 `tactile` 传感器，查询 464 个机器人触点到
当前椅子或门的表面距离，再按原成员关系汇总为 112 通道。混合椅型场景按环境查询各自物体。
几何距离按需读取，力在每个物理子步结束后采样；默认任务的 Actor、WM、Critic 输入和 checkpoint 维度不变。
除几何 proximity/counts 外，传感器还从 MuJoCo-Warp 接触约束读取 robot-object
solver force，并按同一刚性 link（含焊接固定子 link）、距离和法向相似度分配到 464 个 probe。force 结果保留
为每个 probe 的法向/切向张量，并提供初版 0–255 `force_counts`；旧的几何
`channel_counts` 字段仍保留，便于对照和旧 checkpoint 回放。
新增背部开门 expert 实验可显式开启 Actor 触觉，见下文。
布局来源、区域覆盖、原文件哈希及腕部模型差异见[资产说明](../supermimic/assets/g1/tactile/README.md)。

OpenDoor 的历史模型只查询 `door_panel`，因此旧 DT15 的触觉输入**不包含墙面**。
传感器现支持显式多个表面；带两侧墙的开门回放默认显示门板与墙的合并触觉。
页面 `Touch display` 可在环境显示和 checkpoint 传感器之间切换，
`Policy tactile input` 单独显示模型实际读取的范围。旧策略仍读取其训练时的门板输入；
环境热图出现墙面响应不意味着旧策略已经能感知墙面。

## 部署与显示

在仓库根目录运行，浏览器打开终端打印的地址（默认 `http://127.0.0.1:8089`）：

```bash
.venv/bin/python tools/play_tactile.py --task sitting
.venv/bin/python tools/play_tactile.py --task open_door
.venv/bin/python tools/play_tactile.py --task open_door_side
```

开门回放可增加 `--door-physics-scale 2`，按
`(mass, stiffness, damping, hinge_friction) = lambda * (8, 20, 5, 0.5)` 设置门物性。
界面 **Door physics → Lambda** 可切换1、2、2.5、3，每次从同一参考起点重启。
显示的参数取自实际环境context；质量和惯量同比缩放，机器人—门摩擦、弹簧参考角、
policy权重和触觉counts量程保持固定。参数通过评测reset事件更新，保存的checkpoint
契约保持原样；不能与 `--door-protocol` 同用以覆盖已经冻结的评测场景。

每次运行一个任务，需具备对应模型、动作和碰撞资产。工具加载冻结 Actor，
在原物理场景中显示机器人、触点及通道热力图。

| 任务 | 默认 checkpoint |
| --- | --- |
| Sitting | `logs/cuhk_sitting_deployment/model_10000.pt` |
| OpenDoor | `logs/wm_transfer/back_model_10000.pt` |
| OpenDoorSide | `logs/side_policy_playback/2026-11-01_01-14-42_fresh_ac_model10000/model_10000_actor.pt` |

Sitting 默认读取模型旁的 `split.json`，选取 `partition=all` 排序后的第 0 条动作；
可用 `--partition train` / `test`、`--index N` 或 `--reference /path/to/clip.npz` 选择。
OpenDoor 和 OpenDoorSide 分别默认使用 `data/motions/open_door_prepared/` 下的
`video1_g1_door_video45_centered_asset.npz` 和 `video6_g1_door_video45_right_side_asset.npz`；
指定 `--reference` 时需有同名配套 XML。

`--checkpoint` 指定任务对应的模型。自定义 Sitting 模型还需匹配训练时的 `--split`；
`--data-root` 可重定位动作目录，加载时仍核验 reference 哈希和共享几何编码器。
`--layout inner_arms_v1` 切换历史内侧布局，默认是 `original_outer`；`--port` 更换端口。

```bash
.venv/bin/python tools/play_tactile.py --task sitting \
  --checkpoint /path/to/model.pt --split /path/to/split.json \
  --data-root /path/to/motions --index 0 --layout inner_arms_v1 --port 8090

.venv/bin/python tools/play_tactile.py --task open_door \
  --counts-full-scale-mm 10 --counts-exponent 1 --paused
```

页面的 `Play / Pause`、`Step`、`Reset` 分别控制播放、单步和从动作起点重置。
`Display → Loop policy` 默认开启，动作结束或回合终止后停留一秒再重播；关闭时停在终态。
`--paused` 暂停启动；终态下再次播放或单步会开启新回合。

`Display → Output` 提供以下模式，颜色从冷到暖表示响应增大或距离减小：

| 模式 | 格内数值 |
| --- | --- |
| `Force counts (0-255)`（默认） | 法向压缩力按固定初版量程映射，0–255 |
| `Counts (0-255)` | 原有几何 counts，固定 0–255 色标 |
| `Distance (mm)` | 通道成员的最小无符号表面距离 |
| `Contact` | 几何接触的 0 / 1 |

白框在力视图表示法向压缩力大于0，在几何视图表示几何接触；青框表示选中通道。
灰色及 `--` 表示查询无效，或 reset 后尚未取得物理力采样。力视图显示采样时间、
标定参考及未分配载荷；选择通道可查看该通道和成员 probe 的法向力、切向力模长与 counts。
`Channel inspection → Show raw channel IDs` 将格内标签改为原始帧编号，颜色仍显示所选输出；
`Highlight channel` 高亮机器人上对应的成员点。`Show 464 points` 控制全体点标记，
标记仅在显示时沿法向抬高 1 mm，测量位置不变。

`Counts full-scale depth (mm)` 默认 10 mm，越小越敏感；`Counts exponent` 默认 1，
小于 1 提高低响应，大于 1 压低低响应。两者换算为传感器单位后必须是 float32 正常范围内的有限正数。
暂停时修改也会刷新显示，无效输入恢复上次参数。
`Color range (mm)` 只控制距离模式颜色，不改变测量或 counts。

## 编号与空间方向

`state_index` 是稳定 112 维向量的 0 基索引；`raw_index_1based` 是 JQ 256 字节帧中的
1 基编号；热力图格子是显示位置。`load_tactile_layout().raw_indices` 提供 0 基 raw 索引。
显示变换不修改数据向量、触点或通道成员。

胸部按人体前视图显示。冻结背部 ABI 对应衣服展开图，背视图面板将其显示索引旋转 180°：

| 背部排列 | 左上 raw | 右上 raw | 左下 raw | 右下 raw |
| --- | ---: | ---: | ---: | ---: |
| 稳定 ABI／展开图 | 206 | 62 | 202 | 58 |
| 人体背视图面板 | 58 | 202 | 62 | 206 |

206/62 绑定下背，202/58 绑定上背；向量的 `state_index=48` 仍对应 raw 206，
背视图左上格对应 `state_index=87 → raw 58`。胸部四角为 195、51、200、56。
双臂列方向为肩到腕，两行表示两条皮肤带；网格不表示实际等距布点或皮肤尺寸。

来源为矩侨精密《织物电子皮肤（高频版）产品规格书》`260114-v1.0` 第 16–18 页，
并与冻结映射的 `construction.back` 一致。右臂采用第 17 页分区表：
`177,161,145,129 / 178,162,146,130`。第 18 页汇总表却为
`177,162,146,130 / 178,161,145,129`；保留已确认的第 17 页顺序及成员，不据此重排资产。

## 几何查询与有效性

每个传感器默认查询目标实体中的一个 geom：选唯一 visual mesh，否则选唯一 collision geom；
多个候选时需用 `geom_name` 指定单表面，或 `geom_names` 显式指定多个表面。
名称相对 `target_entity`，不加实体前缀；这两个配置互斥。查询不包含未选中的几何或机器人自身。

开门完整环境触觉可配置为：

```python
G1TactileSensorCfg(
    name="tactile", target_entity="door", geom_name=None,
    geom_names=("door_panel", "door_wall_latch", "door_wall_hinge"),
)
```

每个皮肤点在有效目标中选最小有效距离（闭合表面用有符号距离，开放表面用无符号距离），
等价于取最大的连续 counts 响应；再沿原成员关系聚合为112通道，**不把多个物体的counts相加**。
距离相同时按目标列表顺序选第一个。距离、符号、inside/contact、最近点/法向/face和
`point_target_geom_id` 描述这个获胜表面，而不是所有几何并集的精确SDF。
部分目标查询无效时可使用其它有效目标；全部无效时输出零counts、false validity和geom id −1。
多目标 metadata 使用 `target_geom=null`、显式 `target_geoms` 和新的查询/池化说明；
单目标原有 metadata 与数值保持兼容。

网格使用原三角面 BVH，而非采样点或凸分解碰撞壳；box、sphere、capsule、cylinder、plane
使用解析表面。空网格、退化面、Warp 会跳过的极细长面及不支持的 geom 类型会报错。
仅闭合且绕序一致的网格提供可靠符号，负值表示内部、正值表示外部；plane 仅提供无符号距离。
这些几何观测与 MuJoCo 求解器接触力不同。

## 接触力分配与初版标定

在 `scene.update(dt>0)` 中立即读取刚完成的 MuJoCo-Warp 求解结果，保存最后一个
物理子步的力，而非控制周期平均值。默认物理200 Hz、控制50 Hz，因此每个控制帧
看到最后一个5 ms区间的采样；短于控制周期的峰值可能不会出现在策略采样帧。
几何查询仍使用读取时的姿态，力另保存 `force_point_positions_w`、`force_point_normals_w`
和区间结束时刻 `force_sample_time_s`，避免将后续 `forward()` 的姿态与旧力混用。

每个活动接触约束读取6D wrench，本阶段只使用前三维力；先按 geom 顺序转为作用于G1的
世界系反作用力。仅选择指定的 robot–object 接触。若目标是 Sitting 的 visual mesh，
力来源改为该物体同一刚体上的 collision geoms；门板及墙面这种显式可碰撞目标只读取
选定 geom，实际列表记录在 `force_response.collision_target_geoms`。

对同一刚性 link（`body_weldid`，包含固定子 link）上的 probe，采用距离 Gaussian
乘外法向一致性，默认 sigma=20 mm、截止半径50 mm。每个 contact 的候选权重归一化后
分配反作用力；通道再对成员力求和，**不按成员数平均、不用max**。这样改变采样点数
不会复制或放大一个接触的合力。此分配是离散接触到皮肤的空间近似，不是连续真实压力场，
也不保证移到 probe 位置后的力矩守恒。

没有附近、朝向匹配的 probe 或接触部位未铺皮肤时，载荷留在 `unassigned_force_w` 和
`unassigned_normal_force_N`，不向远处或反面 probe 强行分配。
`sum(point_force_w) + unassigned_force_w` 应等于该环境所选接触作用于机器人的总力。
未分配法向标量按原接触法向求和，可发现合力互相抵消后仍存在的大载荷。

每个 probe 的世界系合力再按自身外法向 `n` 分解：

```text
Fn = -dot(F, n)       # 正值表示压缩；保留有符号投影用于诊断
Ft = F + Fn * n       # 切向向量，与 n 正交
F = -Fn * n + Ft
```

法向为负可能来自分配到倾斜 probe 的切向力投影，不能自动解释为真实皮肤在受拉。
通道法向值为各成员的标量和；曲面上成员法向不同，通道切向合力不代表一个统一切平面。

初版实机格式输出只映射法向压缩信号，切向力单独记录；不未经标定把剪切混入压力counts：

```text
F_ref = calibration_ground_friction * robot_mass_kg * norm(model.opt.gravity)
point_force_counts   = round_even(255 * clip(max(point_Fn, 0) / F_ref, 0, 1))
channel_force_counts = round_even(255 * clip(max(sum(member_Fn), 0) / F_ref, 0, 1))
```

质量由编译后的 G1 body mass 求和，重力从实际模型读取；`calibration_ground_friction`
默认为名义地面摩擦参考1.0。当前模型约33.341 kg，g=9.81，对应327.077 N满量程，
即每count约1.283 N。所有通道使用同一量程，不除以112、不根据当前活动通道数缩放。
这是静态水平推门时地面牵引力尺度的初始选择，不是每个probe的最大承载能力或硬件标定；
动态冲击和其它支撑条件可以超出该尺度。原始N值不截断，只有byte输出在255饱和。
标定在初始化后固定，不随每次物性随机化重标；修改参考摩擦需重建传感器。
公式、几何目标、空间核和参考量均保存在 `metadata["force_response"]`。

本阶段提供原生仿真的 probe/channel 力记录与查看器，**旧策略及DAgger仍读取几何
`channel_counts`**。新力输出为 `channel_force_counts`。`DoorTactile` 仍为门板几何可微模型；
本次没有将真实物理力与旧想象几何counts混成同一训练输入，也未启动重训。

默认感应范围 `contact_distance_m=0.004`。`near_surface` 为无符号距离不超过范围，
`inside_object` 为可靠判定的内部点，`geometric_contact` 为两者逻辑或。
因此深内部点在距离视图中可能为冷色，但仍带接触白框。
通道距离取成员最小值，接触取任意成员为真，`channel_contact_point_count` 为接触成员数。

`valid` 表示距离查询有效，`signed_distance_valid` 表示符号可靠；对应通道 mask 要求所有成员有效。
开放网格的符号无效不代表点位于物体外部。未命中或禁用网格输出无符号距离 `inf`、
有符号距离 `NaN`、`valid=False`、`nearest_face=-1`；符号无效的通道有符号距离也为 `NaN`。

## 原有几何 counts

符号有效时取 `d = signed_distance_m`，否则取无符号 `surface_distance_m`，距离单位为米：

```text
depth = max(0, contact_distance_m - d)
response = 255 × clamp(depth / counts_full_scale_depth_m, 0, 1) ^ counts_exponent
```

`point_counts` 对 response 作 round-to-even 舍入后存为 `uint8`。
`channel_counts` 对原成员的浮点 response 取最大值后作相同舍入。
默认感应范围 4 mm、满量程深度 10 mm、指数 1：

| 有效距离 d | 有效深度 | counts |
| ---: | ---: | ---: |
| 4 mm | 0 mm | 0 |
| 2 mm | 2 mm | 51 |
| 0 mm | 4 mm | 102 |
| −6 mm（可靠内部点） | 10 mm | 255 |

接触边界可以接触为真而 counts 为 0。开放网格仅表示表面接近程度，默认最高 102；
闭合网格负距离增加响应。有效深度不是测得的皮肤压缩量，counts 没有力、压力或硬件标定含义，
也不生成 256 字节硬件帧。无效点／通道填 0，使用时须同时读取 `valid`／`channel_valid`。

## 配置与读取 API

在环境创建前配置；OpenDoorSide 继承 OpenDoor 的传感器配置：

```python
from supermimic.tasks.sitting.env_cfgs import make_env_cfg

cfg = make_env_cfg(play=True)
tactile_cfg = next(sensor for sensor in cfg.scene.sensors if sensor.name == "tactile")
tactile_cfg.layout = "inner_arms_v1"
tactile_cfg.contact_distance_m = 0.004
tactile_cfg.counts_full_scale_depth_m = 0.010
tactile_cfg.counts_exponent = 1.0
```

直接构造时使用 `supermimic.tactile.G1TactileSensorCfg`，指定 `name`、`robot_entity`、
`target_entity`，可选 `geom_name`。读取结果在仿真设备上，保留环境维度：

```python
sensor = env.scene["tactile"]
data = sensor.data
valid_contact = data.channel_geometric_contact & data.channel_valid  # [num_envs, 112]
counts = data.channel_counts  # 原几何读数，供旧 checkpoint
force_counts = data.channel_force_counts  # [num_envs,112]，uint8，初版测力映射
force_valid = data.force_sample_valid      # [num_envs]，reset后下一物理步才有效
normal_N = data.point_normal_force_N       # [num_envs,464]，压缩为正
tangent_N = data.point_tangential_force_w   # [num_envs,464,3]，世界系
# 保存跨步记录需 clone；字段是复用缓冲。
record = {name: getattr(data, name).clone() for name in (
    "force_sample_time_s", "force_sample_valid", "force_point_positions_w", "force_point_normals_w",
    "point_force_w", "point_normal_force_N", "point_tangential_force_w", "point_force_counts",
    "channel_force_counts", "unassigned_force_w", "unassigned_normal_force_N")}
```

| 字段 | 每环境形状 | 含义 |
| --- | --- | --- |
| `point_positions_w`, `point_normals_w` | `[464, 3]` | 世界坐标触点及法向 |
| `surface_distance_m`, `signed_distance_m` | `[464]` | 无符号／有符号距离，米 |
| `signed_distance_valid`, `valid` | `[464]` | 符号／距离有效性 |
| `inside_object`, `near_surface`, `geometric_contact` | `[464]` | 内部、近表面、接触判定 |
| `nearest_point_w`, `nearest_normal_w` | `[464, 3]` | 最近表面点和面法向 |
| `nearest_face` | `[464]` | 编译后 mesh 局部面索引，非源 OBJ 编号；primitive 为 `-1` |
| `channel_surface_distance_m`, `channel_signed_distance_m` | `[112]` | 成员距离最小值 |
| `channel_signed_distance_valid`, `channel_valid` | `[112]` | 通道符号／距离有效性 |
| `channel_geometric_contact`, `channel_contact_point_count` | `[112]` | 接触判定／接触成员数 |
| `point_counts`, `channel_counts` | `[464]`, `[112]` | 0–255 合成响应，uint8；无效时填 0 |
| `compression_depth_m` | `[464]` | counts 映射的有效深度，米；无效时填 0 |
| `point_force_w` | `[464,3]` | 分配到每个 probe 的 solver force，世界系，N |
| `point_normal_force_N` | `[464]` | 按 probe 法向分解的 solver force，N |
| `point_tangential_force_w` | `[464,3]` | 每个 probe 的切向 solver force，世界系，N |
| `point_force_counts` | `[464]` | solver force 的初版 0–255 映射 |
| `channel_force_w` | `[112,3]` | 成员 probe force 求和，世界系，N |
| `channel_normal_force_N` | `[112]` | 成员 probe 法向力求和，N |
| `channel_tangential_force_w` | `[112,3]` | 成员 probe 切向力求和，世界系，N |
| `channel_force_counts` | `[112]` | channel force 的初版 0–255 映射 |
| `force_sample_valid`, `force_sample_time_s` | 标量 | 是否已采到物理步、该区间结束的仿真时间 |
| `force_point_positions_w`, `force_point_normals_w` | `[464,3]` | 与保存力同时刻的 probe 位置和外法向 |
| `unassigned_force_w`, `unassigned_normal_force_N` | `[3]`, 标量 | 未被皮肤覆盖的所选接触载荷；向量合力及原接触法向力总量 |
| `point_target_geom_id` | `[464]` | 获胜表面的全局 MuJoCo geom id；无有效目标为 −1 |

## 后续 DAgger 重训的传感器范围

在已有 OpenDoor DAgger JSON 中显式加入：

```json
"tactile_geom_names": ["door_panel", "door_wall_latch", "door_wall_hinge"]
```

默认省略或设 `null` 保持旧门板范围。采集、历史、dataset和112通道网络结构继续复用，
checkpoint会保存实际多表面metadata；新模型回放和评测从保存配置恢复目标列表并核对范围。
旧checkpoint缺少这个字段时按门板模型加载，不能仅修改旧checkpoint的标签冒充多表面训练。
这里扩展的是原生几何传感器与DAgger输入；旧触觉expert的可微 `DoorTactile` 想象模型仍是门板专用，
没有自动改成墙面可微模型。本次未启动任何重训。

向 observation manager 导出可在创建环境前添加独立组：

```python
import torch
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg

def tactile_contacts(env):
    data = env.scene["tactile"].data
    return (data.channel_geometric_contact & data.channel_valid).to(torch.float32)

cfg.observations["tactile"] = ObservationGroupCfg(
    terms={"contact": ObservationTermCfg(func=tactile_contacts)},
)
```

SuperMimic Runner 不会自动将新组拼入 Actor 或 WM。
已有的 [OpenDoor BC/DAgger 蒸馏](../supermimic/distillation/open_door/README.md) 单独读取
10帧 counts 和有效性 mask，编码为64维特征接入学生 Actor，当前配置使用触觉teacher7800。
新默认 `open_door_dagger_tactile_counts_only.json` 不将mask作为网络特征：无效及非有限读数
在预处理层填0，每帧只编码112维counts。触觉编码器随机初始化，由BC/DAgger动作监督训练。
mask仍保留在传感器、历史及Replay中作清洗和诊断；已有expert及schema1学生保留原输入结构。

## 背部开门 expert 的触觉输入

[`configs/open_door_tactile.json`](../configs/open_door_tactile.json) 显式开启
`task.use_tactile=true`，默认 `original_outer` 布局、4 mm接触阈值、10 mm满量程深度和指数1。
Actor每帧输入为原102维状态＋112维counts＋112维validity，共326维。
10帧触觉经与学生共用的六区空间／时间编码器得到64维latent，与1020维状态历史、
32维goal latent拼为1116维decoder输入。世界模型和Critic维度保持原样。

`DoorTactile` 在真实状态和想象状态上都执行Torch FK与有限门盒有符号距离查询，
复用原触点资产和通道成员，按通道最大响应聚合后舍入。输出是浮点张量，但前向值为
0–255整数；反向采用连续响应的直通估计，以保留想象动作到后续触觉的梯度。
有效性掩码随各帧一起进入历史。对应的Warp传感器仍提供可视化和同状态通道对照，
校验的是counts及有效性，不是MuJoCo接触力。该后端仅用于背部开门的门板box。

训练使用 `supermimic.scripts.train_open_door --config configs/open_door_tactile.json`，
回放使用现有 `tools/play_tactile.py --task open_door --checkpoint ...`。
实验配置与训练命令见[背部开门工作流](open-door-workflow.md#带触觉的背部-expert)。

## 更新与缓存

`scene.update(dt)` 和 `scene.reset(...)` 使几何缓存失效，下次读取 `.data` 才重新计算几何。
力采样独立在每个 `scene.update(dt>0)` 中完成；`.data` 和 `sensor.update(0)` 不重新解算力。
`scene.reset(env_ids)` 只清空指定环境的力并令 `force_sample_valid=False`；下一次物理步恢复有效。
直接调用 `sim.step()` 的脚本须紧跟 `scene.update(physics_dt)`，再调用任何 `sim.forward()`。
初始化仍会准备几何和 BVH。查询复用输出缓冲，保存跨步历史须对张量 `.clone()`。
直接修改机器人或物体 pose 后，先更新 FK，再使传感器缓存失效：

```python
env.sim.forward()
sensor.update(0.0)
data = sensor.data
```

上面的手动pose变更只刷新几何；力仍指向保存的旧时刻，若是瞬移应先 `sensor.reset(env_ids)`
清空旧力，再走下一物理步。仅修改几何 counts 参数时调用 `sensor.update(0.0)` 即可；
查看器已在主线程处理参数更新与缓存失效，力视图不使用几何满深度和指数控件。
