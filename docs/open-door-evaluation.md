# OpenDoor：depth 与 depth+tactile 配对评测

入口为 `python -m supermimic.scripts.evaluate_open_door`，默认配置
`configs/open_door_evaluation.json`。复用原 `evaluate_door_sweep` 的完整参考和全身过门判据，
支持 DAgger depth student、counts-only depth+tactile student 和 full-state teacher。
原 `supermimic.scripts.evaluate` 的用法保持兼容。

## 固定实验对象

主比较 D 与 DT 都读取 10×93 本体历史、**当前一帧** 1×120×160 米制 depth、
10×75 future reference goal。DT 额外读取 10×112 counts 历史，validity 仅用于预处理，
不作为网络输入。相机和 depth encoder 相同，触觉是未标定的几何合成 counts，不等于测力。

默认 reference 为 `data/motions/kimodo_back_door_cycle/kimodo_back_door_cycle.npz`；
teacher 为 `logs/Supercomputer/back_open_door/2026-11-24_14-19-37_back_door_cycle/model_10000.pt`。
路径相对仓库根目录解释，也接受绝对路径。teacher 使用 102 维 full-state、无触觉；
它是特权观测参考，不能保证数学意义上的性能上界。

默认清单有 seeds 0/1/2 × D/DT，共六条训练 run，每条候选 model_1 至 model_16。
D_s0 指向已有超算 depth run，其余目录是待训练产物的位置，工具不会把缺失模型伪装成结果。
`plan` 报告缺失数量；`development` 可以按 `--runs D_s0` 逐条运行。
同一 run 也可直接配置 `checkpoints` 数组，代替 `directory` 加全局 `rounds`。

新学生训练应复制**超算实际保存的 config.json**，保持预算不变，再改 seed、输出目录和
`use_tactile`。该基线的 `num_envs=4096`、`bc_train_epochs=8`、
`updates_per_round=128`；仓库历史 JSON 中的 3072/4/74 不是同一个训练预算。
两组均 `use_depth=true`，DT 设置 `tactile_include_valid=false`；expert 使用上述新 teacher。
相同 seed 和预算不保证 on-policy DAgger 两组访问完全相同的状态，teacher 在各自访问的状态上标注。

## 运行顺序

从仓库根目录执行。先查看默认清单，然后在副本中填写实际训练产物目录。
输出放到新目录；已有协议、选模结果或结果的身份不同会拒绝覆盖。

```bash
.venv/bin/python -m supermimic.scripts.evaluate_open_door plan \
  --output results/open_door_depth_touch

.venv/bin/python -m supermimic.scripts.evaluate_open_door development \
  --output results/open_door_depth_touch --batch-size 32

.venv/bin/python -m supermimic.scripts.evaluate_open_door select \
  --output results/open_door_depth_touch

.venv/bin/python -m supermimic.scripts.evaluate_open_door holdout \
  --output results/open_door_depth_touch --batch-size 32

.venv/bin/python -m supermimic.scripts.evaluate_open_door holdout \
  --output results/open_door_depth_touch --batch-size 32 --teacher

.venv/bin/python -m supermimic.scripts.evaluate_open_door report \
  --output results/open_door_depth_touch
```

所有命令接受 `--config /absolute/path/config.json`。
`--runs DT_s0` 只计算指定 run，`--conditions on delay` 可分批完成 DT 的 holdout；
正式 `report` 仍要求所有 planned runs 的 on/zero/delay/shuffle 齐全。
teacher 只运行 on，单独记录且不参与 DT−D 显著性比较。
`--record` 保存各批完整轨迹 NPZ；降低 `--batch-size` 可减少显存占用。
`--device cuda:0` 选择设备。已有匹配结果会跳过；中断的批次不写成完整结果。

产物包括冻结的 `protocol.json`、`selection.json`、每个模型/条件的 `*_eval.json`，
以及 `report.json`、`report.md`、`trials.csv`。协议保存场景表、参考/XML/teacher 哈希、
相机配置、关键代码哈希、运行时版本。新 DAgger checkpoint 另外保存 teacher/reference
来源哈希；旧 D_s0 只能通过保存的路径名和任务元数据核对，标记为 `legacy names/task only`，
不能追溯证明训练当时的文件字节。

## 选模与物性分布

train range 从实际 teacher checkpoint 恢复，不能用历史训练 JSON 猜测。
默认值和已确认 expanded bounds 如下：

| 参数 | train range | expanded bounds |
|---|---|---|
| mass | [5,15] | [4,20] |
| damping | [2.5,7.5] | [1,10] |
| hinge_friction | [0.25,0.75] | [0.1,1] |
| stiffness | [10,30] | [5,40] |
| robot_friction | [0.3,1.2] | [0.15,1.8] |

扩展矩形内仍有 ID 样本，故 `ood_random` 采用拒绝采样：**至少一项严格超出 train range**。
名义、ID/OOD 单因素边界和 corners 单独报告。随机部分 development 用 seed20261207、
每分布32例；holdout 用 seed20261208、每分布128例。ID/OOD 随机样本各复制一份受扰动版本。
默认分别为213/597场景，每个模型严格使用同一场景表。nominal 和边界是重复的诊断点，
不冒充未见随机 holdout；不把边界、随机、nominal 混成主统计均值。

选模**仅用 development/on/train_random 未扰动组**，按以下优先级排序：
完成且最终过门率、完整参考完成率、平均参考覆盖率、完整样本门角 RMSE、完整样本身体 MPJPE、
较早轮数。全部计划候选必须评完；全失败时完整样本误差是缺失值，不是零。
`select` 冻结 checkpoint 哈希并检查训练预算一致；`holdout` 只能加载选定模型。
修改协议、候选集或选模依据须使用新输出目录，不能继续声称原 holdout 未用于调参。

## 扰动、触觉和指标

所有试验从精确 reference 首帧执行完整27.26s；play 关闭重置、观测、动作噪声和机器人随机化。
门物性通过场景表显式设置，覆盖 play 的名义物性默认值。teacher、D、DT 统一 FP32，
关闭 AMP/TF32，运行时检查 policy 权重和归一化统计未变化。

DT 四种条件对**每个新 counts 帧先做处理，再写入历史**：

| 条件 | 行为 |
|---|---|
| on | 原始读数 |
| zero | 全零 |
| delay | 延迟5个控制步，即100ms；开始与reset时缺少历史填零 |
| shuffle | 固定seed的112通道置换，跨时间/环境保持同一映射，validity同步置换 |

这些条件不直接修改 depth、proprio 或 goal；动作改变后闭环状态和图像自然可能分叉。
它们测试触觉依赖性，**不能排除网络参数量差异**，D-large 仍是后续容量消融。

默认参考接触窗口8.47–16.30s。受扰动场景在11.60s的控制时刻给门一次 `Δω=+0.5 rad/s`，
保持门位置、机器人状态不变；这是相同角速度增量，并非不同质量下相同冲量。
只更新最新观测历史帧，不多推进一次历史。11.60s 是预设参考时刻，不是根据真实接触检测触发。
扰动幅度是待development校准的初始值，不预先保证足够困难；不能看holdout调大直到出现DT优势。
两组从相同初态全程执行，干预前轨迹可能已分叉，这不是“完全相同中间状态”的反事实快照实验。

第一主指标保留 `completed_and_passed`：无失败走完参考且末态全身越过门框；
单纯完整参考结束不等于成功过门。恢复定义为干预后3s内，门角相对reference误差≤5°
连续0.5s，`recovery_time_s` 是确认时刻的延迟。即使一直没越过5°也可达到该判据，
用 `recovery_error_exceeded_tolerance` 区分“保持稳定”和“偏离后恢复”。
计划受扰动但提前失败的场景仍在恢复率分母，记录 `perturbation_applied=false`、`recovered=false`。
恢复后又失败会体现为 `recovered_and_passed=false`。

每trial另记窗口覆盖率、窗口门角 RMSE/最大误差/峰值误差、全程身体 MPJPE、动作变化 RMS。
动作量为 `RMS((a[t]-a[t-1])/dt)`，不称为机械能耗或 jerk。
允许/非法接触率来自每个物理子步求解后的法向力，类别合力>1N视为接触；
触觉counts不作为测力真值。提前终止前缀的低误差不得当作完整成功证据。

## 统计与后续实验

报告按 goal mode、场景组分别计算 DT-on−D-on，以及 DT-zero/delay/shuffle−DT-on。
成功率用全部计划场景；连续误差使用双方都完成对应全程/窗口的配对样本，并报告覆盖率。
恢复耗时仅比较双方恢复的样本，未恢复不填0。
Bootstrap先重采训练seed，再对所有seed共享地重采随机场景列；边界组仅重采seed。
至少3个训练seed才给95% CI；不足3个明确标为探索性，不用上千帧冒充独立重复。
三seed仍不是统计功效保证。没有触觉增益是允许的结果。

goal ablation 需要重新训练：DAgger配置设 `mask_door_goal=true`，student在训练归一化、
forward和评测中统一把每75维goal最后2维置零；teacher继续读取完整goal。
checkpoint记录该契约，评测清单对应 `goal_mode="no_door"`。
不能把full-goal模型临时遮蔽后称为训练消融。机器人reference本身仍含相位信息。
可以在独立配置中放三seed×两模态的no_door runs，也可加入同一协议后分表报告。

side第二阶段改reference为 `data/motions/kimodo_side60_hug_elbow/side60_hug_elbow.npz`，
teacher为 `logs/Supercomputer/side_open_door/2026-11-25_21-25-14_right_side_hug_elbow_rsi/model_10000.pt`，
接触窗口按8.5–17.5s设置，填入相应side学生清单并使用独立输出目录。
这是在不同接触区域上**独立训练的复现**，不能称为同一策略的零样本transfer。

## 固定门物性、不同起点的 G1 初始化位置噪声

`configs/open_door_initialization_evaluation.json` 是独立的基础站位评测。它从上一实验
`selection_source` 固定 D15/DT15，校验 checkpoint、teacher、reference 的身份；不重新选模。
门质量8kg、阻尼5、铰链摩擦0.5、刚度20、机器人门摩擦0.7保持名义值，无门角速度干预。
只随机化机器人 root 的世界 XY，当前 centered door 的闭门法向为X、切向为Y；
门、reference、root姿态/速度、关节状态都保持对应参考帧的值。

ID 是 XY 各±5cm，OOD 是各±10cm且至少一轴超出±5cm。每个起点各64个ID/OOD样本，
另加零偏移基线；不同起点使用同一套偏移，D/DT/teacher使用同一整张场景表。
这些范围取当前 `ReferenceResetCfg.position`；目标超算checkpoint没有保存 reset_cfg，
因此不能声称目标训练run的历史范围已被独立哈希验证。

起点通过 `initialization.start_times_s` 指定，必须对齐50Hz控制帧；默认0/4/8/9s。
这四个起点的整个±10cm位移盒都通过门/墙净空检查；9s的保守最小余量约2.25cm。
9.5s及10s的部分OOD偏移会初始化穿门，故未用作默认接触前起点。
原生reset先设置该参考帧的机器人和门状态，然后施加XY偏移，再刷新FK、相机及历史。
本体与触觉历史按训练reset语义用当前观测重复填充，之后逐步更新；不是从另一条轨迹
复制历史，也不是有真实前导轨迹的反事实快照。真实depth允许随位置变化。

初始化若已接触门/墙、穿入门墙或不在入门侧，将记录无效原因，不把该状态的失败当作
策略失败。报告同时给计划数、有效数和有效状态上的成功率；不能只给筛选后的成功率。
法向合力>1N的实测首次门接触时间另行记录。非首帧起点的reference_fraction/return按
剩余参考长度归一化，“完成”只意味着完成剩余参考且最终过门，不代表从首帧成功。

```bash
.venv/bin/python -m supermimic.scripts.evaluate_open_door plan \
  --config configs/open_door_initialization_evaluation.json --output /absolute/path/init_eval
.venv/bin/python -m supermimic.scripts.evaluate_open_door initialization \
  --config configs/open_door_initialization_evaluation.json --output /absolute/path/init_eval --runs D_s0
.venv/bin/python -m supermimic.scripts.evaluate_open_door initialization \
  --config configs/open_door_initialization_evaluation.json --output /absolute/path/init_eval --runs DT_s0
.venv/bin/python -m supermimic.scripts.evaluate_open_door initialization \
  --config configs/open_door_initialization_evaluation.json --output /absolute/path/init_eval --teacher
.venv/bin/python -m supermimic.scripts.evaluate_open_door initialization-report \
  --config configs/open_door_initialization_evaluation.json --output /absolute/path/init_eval
```

支持 `--batch-size` 与 `--record`；建议各模型单独进程运行以释放仿真显存。
产物为 `initialization_report.md/json`、`initialization_trials.csv` 以及逐模型JSON。
按起点和偏移范围单列结果，起点不是独立训练seed。当前只有seed0，定位为探索性评测。

### 第二版：位置偏移与朝向扰动

`configs/open_door_initialization_evaluation_v2.json` 在同一批XY偏移上交叉测试三种yaw条件：
`zero`、`id`（±0.2rad，约±11.5°）、`ood`（绝对偏差大于0.2且不超过0.4rad，约11.5°–22.9°）。
位置ID/OOD与朝向ID/OOD单独分组。默认每起点385例：零位置零朝向1例，
2种位置范围×3种朝向条件×64例；四个起点共1540例/模型。
XY与第一版完全相同，yaw使用独立随机流 `SeedSequence([seed,1])`；
同序号yaw跨位置范围和起点复用，便于成对比较。未配置yaw参数时保留第一版行为。

初始化朝向为 `R_initial=Rz(delta_yaw) @ R_reference`，绕机器人root的世界Z轴旋转，
不旋转世界XY偏移向量；保持关节状态和参考世界线/角速度不变。
改姿态后重新写世界速度，以消除MuJoCo局部角速度存储所带来的意外世界角速度变化。
该实验只改变初始朝向，不施加运动过程中的转向外力。实际初始旋转矩阵和世界速度保存在每例结果中。

0.2rad来自当前训练reset旋转向量Z分量默认半宽；这是只扰动yaw的受控子实验，
不是同时复现训练的roll/pitch/速度/关节噪声。历史checkpoint未保存reset_cfg的来源限制仍适用。
旋转后的门/墙接触重新筛查；不能沿用第一版无yaw的安全性结论，也不按策略成败筛选样本。
报告增加朝向范围和每策略相对同位置`yaw_zero`的配对成功率变化，仅用双方有效初始化并报告覆盖率。

命令同上，替换 `--config configs/open_door_initialization_evaluation_v2.json`，使用新的输出目录。
朝向条件依旧是真实depth与counts，模型仍固定D15/DT15；不在第二版重新选模。

### 在浏览器中回放指定扰动案例

`tools/play_tactile.py` 可直接读取保存的初始化 `protocol.json`，自动选择冻结模型与参考，
每次播放/Reset都恢复同一案例的参考起点、XY与yaw，使用同一固定门物性。
例如回放第二版4s起点的位置OOD/yawOOD案例：

```bash
.venv/bin/python tools/play_tactile.py \
  --door-protocol /media/frank/Lexar/supermimic_vibed/results/open_door_initialization_v2_20261208/protocol.json \
  --door-scenario t0200_ood_yaw_ood/ood_0047 \
  --door-policy D --camera-view --paused
```

打开 `http://127.0.0.1:8089` 后点击 Play。`--door-policy DT` 切换为同场景触觉学生，
`--door-policy teacher` 使用教师；`--door-scenario t0200_id_yaw_id/id_0047` 查看ID示例。
场景编号来自保存的protocol，`t0200`表示50Hz参考帧200（4秒）；UI显示实际XY偏移与yaw。
`--port`可更换端口。回放是单环境在线仿真，使用真实传感器，不是录制轨迹。
