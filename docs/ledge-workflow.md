# Ledge：video11 高台贴背稳定通行

任务 ID：`Mjlab-SuperMimic-Ledge-Unitree-G1`，checkpoint 名称 `g1_ledge`。
沿用现有任务的注册、`env_cfgs`、`commands`、`task`、`mdp`、`rl_cfg` 和 JSON 编排，
直接使用 `SuperMimicRunner` 训练独立 Actor、WM 和 Critic。

## 数据与场景

默认读取 `data/motions/ledge_video11/video11_g1_ledge.npz` 和同名 XML/JSON。
当前连续横移版为1223帧、30Hz，训练重采样为2037帧、50Hz，末帧时刻40.72秒。
首次摆脚仍为0.4秒；进场和窄路主体保留。接缝的右脚小步与下一次右脚起步合并为
一次20间隔（0.667秒）摆步，删除中间30帧停步／重启，继续按左→右→左横移。
跨接缝同脚周期为53帧（1.767秒），接近主体节奏。只重建内部19帧，
原904帧及之前、原954帧及之后的动作逐元素保持，后段时间提前1秒。
离墙仍使用OpenDoor `kimodo_back_door_cycle.npz`的668–818帧，
固定根X=1.95m、沿+Y直行0.6m；末端站稳半秒，足底距平台外边界至少23.03cm。
`2026-11-30_12-50-01`训练模型使用的上一版reference在`archive/before_pacing_straight_20261130/`；
`2026-11-30_23-37-47`使用当前连续横移版（SHA256前缀`830391`）。评测应选择各自训练reference。
资产加载检查NPZ和XML哈希以及计划字段；不会重生成reference，也不读取archive中的候选动作。
动作修改和原始来源见 [reference说明](motion-and-assets.md#video11-加长贴背窄路仅局部修正)。

中央窄路长约1.263m、宽22cm、离地1.2m；+X沿通行方向、+Y离墙、墙面Y=0。
原XML作为固定几何挂载，移除Tracking默认平面以免重复地面。机器人使用完整交互碰撞，
并启用reference检查采用的左右脚显式碰撞对。脚底四球与地面碰撞，完整脚网格与墙碰撞；
脚尖网格悬空允许，后跟／前脚掌支撑由四球投影判断。

保留基础机器人摩擦、关节校准和躯干COM随机化。平台摩擦设置为训练摩擦范围下界，
使等优先级接触中实际采用的摩擦系数与机器人物理context一致；play使用标称摩擦。
墙面仍使用源资产固定摩擦0.7及其优先级。几何不随reset改变。
默认`configs/ledge.json`没有外力；向外力微调使用独立`configs/ledge_outward_force.json`。
任何网络输入均不含外力标签，reference、reward及网络结构沿用默认任务。

## 模型输入

| 网络 | 输入 | 输出 |
|---|---|---|
| Actor | 每帧105维×10历史＋未来机器人730维编码成32维；decoder1082维 | 29维关节位置动作 |
| WM | 机器人不变特征71＋场景XY／航向4＋动作29＋物理context33＝137维 | 70维机器人增量 |
| Critic | 当前特权特征204＋未来机器人730＝934维 | 状态价值 |

Actor新增12维按以下顺序拼到原93维本体观测：

1. 当前根位置X、Y、Z−台高，共3维。
2. 当前根航向的sin、cos，共2维。
3. 左右脚最小支撑余量、左右脚离台高度，共4维。
4. 当前根在场景坐标系中的线速度，共3维。

这些值按实际状态计算，减去并行环境origin；不使用当前reference姿态代替真实位置。
新增特权量默认无观测噪声，按既有RunningNorm归一化。未来reference保持原73维／帧。
Actor沿用已有MLP和10帧展平历史，没有新增PointNet、视觉、触觉或时序网络。

支撑余量使用三个台面并集的外边界，内部接缝不会产生假悬崖。
正值表示整块足底球投影在支撑区内；负值表示局部悬出，不单独作为跌落判据。
摆动脚与支撑脚由计划和实际几何高度共同约束，计划标签不是实测接触力。
WM补入场景XY和航向后，才可区分相同身体姿态在墙边、平台中央或台外的动力学。
这些几何量在 Actor 历史中仍可见，几何 reward、soft termination 和 Critic 仍使用
真实数值；为避免当前 CUDA 编译器在零／内部 signed-distance 分支产生 NaN，
Ledge 的几何量在 Actor 反向路径中停止梯度。基础 tracking reward 仍完整反传，
硬终止和物理接触边界不变。

## 奖励与终止

基础身体／根轨迹跟踪、动作变化和关节限位代价继续使用原实现。
新增各项为有界非正代价，按20ms乘一次dt，避免通过原地贴墙累积额外奖励：

- 仅在reference贴背阶段，约束合法背面到有限墙面的距离和朝向。
- 计划支撑脚约束支撑余量、参考足底高度和水平滑移；允许脚尖网格悬出。
- 相对当前reference的重力方向偏差约束摆动稳定性，不把正常转身误作失控。
- 非法身体墙面穿透受罚，所有实际碰撞表面超过3mm的深穿透另外受罚。

`task.ledge_reward_cfg` 中的初始失败边界：

| 判据 | 初值 |
|---|---:|
| 根高度低于当前reference | 19cm |
| 重力方向相对当前reference偏差 | 30° |
| 墙面或平台严重穿透 | 2cm |
| 额外跌落判据 | 双脚均低于台面6cm，且下降速度超过0.1m/s或根下降超过8cm |

小幅离墙、摆动脚抬起或单脚投影越界不立即终止，保留有限恢复机会。
真实仿真使用硬边界，想象使用相同边界的平滑终止概率；几何、奖励与失败均为同一套纯张量函数。
身体表面是有限采样近似，实际接触力与全程完成率仍应在物理评估中检查。

## 运行

```bash
# 查看有效配置，不启动仿真
./run_ledge.sh --check

# configs/ledge.json：每卡4096环境，WM batch1024、Actor batch512，前500轮仅训练WM
./run_ledge.sh

# 原生入口同样可用
.venv/bin/train Mjlab-SuperMimic-Ledge-Unitree-G1
.venv/bin/play Mjlab-SuperMimic-Ledge-Unitree-G1 --checkpoint-file /absolute/path/model.pt

# 从reference起点评估，并导出真实状态轨迹
.venv/bin/python -m supermimic.scripts.evaluate \
  --task Mjlab-SuperMimic-Ledge-Unitree-G1 \
  --checkpoint-file /absolute/path/model.pt --record /absolute/path/trajectory.npz
```

训练使用自适应reference初始化，但默认关闭姿态／位置reset噪声，避免开始时就穿墙或离台。
环境数和batch均为每卡数值：WM每批1024个8步窗口，Actor每批512条32步想象轨迹。
Replay保留256步，共1,048,576条转移；Critic每轮将16,384个想象状态拆成4个minibatch。
原生训练入口与JSON入口使用相同的环境数和batch默认值，play仍为1个环境。
原有本体观测噪声和机器人参数随机化仍开启。episode上限45秒，可容纳完整参考。
训练输出位于 `logs/rsl_rl/supermimic_ledge/`。checkpoint记录输入语义、物理参数、
奖励阈值和reference／场景哈希，拒绝不同场景或旧任务checkpoint直接加载。
定量评估会在创建场景前恢复checkpoint中的奖励、观测、物理和训练外力配置；
play/evaluation实际施力始终为零，保存的训练外力配置仅保持checkpoint身份与来源。
更换reference仍需显式指定。
使用此前1112帧reference训练的模型时，显式选择保留原哈希的归档：

```bash
.venv/bin/python -m supermimic.scripts.evaluate \
  --task Mjlab-SuperMimic-Ledge-Unitree-G1 \
  --checkpoint-file /absolute/path/previous_model.pt \
  --motion-dir data/motions/ledge_video11/archive/pre_exit_extension_20261129/video11_g1_ledge.npz
```

任务接入验证包括全参考几何／终止检查、GPU物理步进、真实与张量奖励一致性、
短程WM／Actor／Critic更新及checkpoint往返。短程检查不代表已训练出完整通行策略；
后续需要报告从起点到终点的成功率、掉落率和贴背保持情况，再加入短时推力测试恢复能力。

## 窄路向外力微调

`configs/ledge_outward_force.json`从`2026-11-30_23-37-47_video11_back_ledge/model_10000.pt`
复用Actor、WM和归一化统计；新建Critic、优化器和训练计数。新增10000轮，不是从旧iteration10000直接resume。

| 项目 | 设置 |
|---|---|
| 外力方向与幅值 | 世界+Y（离墙方向），满幅10N |
| 作用点 | torso_link局部`(-0.066643,0,0.212466)m`，位于合法背部区域 |
| 作用区间 | 实际rootX位于窄路范围约`[0.30,1.56316]m`；两端各0.10m五次平滑增减 |
| 力矩 | `(世界作用点−实际躯干COM)×力`，包含COM随机化 |
| 更新 | 每20ms控制步计算一次，力与力矩在4个5ms物理子步内保持 |
| 第1–500轮 | 仅WM更新 |
| 第501–1000轮 | WM与Critic更新，Actor固定 |
| 第1001–10000轮 | WM、Critic、Actor联合更新，共9000轮Actor更新 |
| 学习率 | WM/Critic为`2e-4`，Actor为`5e-5`，沿用原余弦调度 |
| Actor归一化 | 全程固定继承统计 |
| 规模 | 每卡4096环境；WM batch1024、Actor batch512；每200轮保存 |

力的开关只由当前实际位置决定，不依赖reference帧、随机计时器或训练轮数。
机器人离开窄路到宽平台后力为零，包含最终离墙直行。每次RSI reset后按新姿态初始化外力；
部分环境reset不会残留上一回合的力，也不覆盖其它环境。评测模式清零力和力矩。
训练时WM正常学习施力后的真实转移，未在想象中重复显式叠加同一外力。

```bash
./run_ledge.sh --config configs/ledge_outward_force.json --check
./run_ledge.sh --config configs/ledge_outward_force.json
```

配置中的初始化路径相对项目根目录：
`logs/rsl_rl/supermimic_ledge/2026-11-30_23-37-47_video11_back_ledge/model_10000.pt`。
如超算存放位置不同，使用现有覆盖参数：

```bash
./run_ledge.sh --config configs/ledge_outward_force.json \
  --agent.finetune-checkpoint /absolute/path/model_10000.pt
```

普通resume仍严格核对全部metadata；专用finetune校验仅允许外力契约变化。
旧零力模型继续使用`external_force=False`；新模型记录方向、位置门控、控制步保持方式和具体参数。
模型评测恢复训练契约后再以零力运行，不通过篡改metadata绕过兼容检查。

完整训练在超算执行，回传模型后按同一组标称／32个随机物理情景做零力评测。
成功目标是保持稳定通过，并使预定窄路阶段的合法背部接触占比均值达到80%；
同时报告逐轨迹接触占比、最长脱离时间、滑移和跟踪误差。接触率分母采用reference预定窄路阶段，
提前终止的未执行后缀计为未满足，避免通过不进入窄路获得虚高接触率。
10N是首轮试验幅度，局部功能测试不证明训练收益或该接触目标已经达到。

本地验证已覆盖旧10k权重严格迁移、67项配置／checkpoint契约检查、36项独立力学与reset检查，
以及45项原生GPU检查。编译训练短测以1＋1＋1轮缩短日程验证三个阶段，Actor更新记录为0/0/1，
梯度与损失有限；保存的新模型以play模式严格加载，在窄路RSI初态及步进中力／力矩均为零。
这些验证脚本和短测模型位于项目外的`~/.cache/supermimic-validation/ledge_outward_force/`，
没有启动完整10000轮训练；后续策略效果按回传模型单独评测。

## 从零训练：reference贴背阶段施力

`configs/ledge_outward_force_scratch.json`从随机权重初始化Actor、WM和Critic，训练20000轮。
`resume=false`，所有checkpoint初始化入口均为`null`；Actor归一化正常更新。
沿用从零训练的学习率`2e-4`和前500轮仅WM预热，之后19500轮联合更新，
不使用旧微调配置的500轮额外适应期或固定归一化。每卡4096环境、1024/512 batch保持不变。

`outward_force_cfg.gate="reference_back"`时，当前控制转移起始帧的`motion.back_required[f]`
为真就施加10N世界+Y外力，否则力与力矩为零；实际rootX不参与门控。
因此reference要求贴背时，即使策略停留在宽平台或偏离原轨迹，外力仍存在。
作用点、实际COM对应力矩和20ms保持方式与原配置一致；位置渐变参数`ramp_width_m`在此模式下不使用。
reset按新RSI帧初始化，step事件按下一帧准备，确保进入／退出贴背阶段时无一帧滞后。
本配置沿用`1e9`秒command重采样周期，回合内不另行重采样reference。

```bash
./run_ledge.sh --config configs/ledge_outward_force_scratch.json --check
./run_ledge.sh --config configs/ledge_outward_force_scratch.json
```

旧`configs/ledge_outward_force.json`默认仍为`gate="root_x"`，继续支持既有微调模型。
两种门控使用不同外力metadata，旧位置门控checkpoint身份不变；评测均自动关闭外力。
reference相位控制外力，但没有增加WM输入通道；完整训练效果由后续零力回放与指标评测验证。
