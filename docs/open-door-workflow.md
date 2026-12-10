# OpenDoor：背部开门轨迹跟踪

最新超算 teacher 的 depth / depth+tactile 配对评测、严格 OOD 场景、触觉消融和
development/holdout 选模见 [配对评测工具](open-door-evaluation.md)。

任务 ID 为 `Mjlab-SuperMimic-OpenDoor-Unitree-G1`。使用同一套 Tracking/Sitting
Runner、Replay、PD 控制和 reference clock；网络复用 Tracking 的 MLP，分别训练参数。
控制 50 Hz、物理 200 Hz、10 帧历史、10 帧未来目标。门是被动铰链，没有 actuator。

右侧躯干／肩／前臂开门是独立的OpenDoorSide任务，见[侧面工作流](open-door-side-workflow.md)。
无触觉背部JSON显式选择video7→video1→video8完整reference，触觉JSON仍选择video1，
侧面JSON选择video6，避免同目录自动混合不同实验。

### 近闭门高阻力模型

[`configs/open_door_kimodo_wide_dr.json`](../configs/open_door_kimodo_wide_dr.json) 通过
`task.closer_cfg.enabled=true` 选择近闭门模型，从头训练无触觉full-state teacher。
它沿用单铰链和原门几何，闭门力矩幅值为
`hold + (peak-hold)*exp(-ln(10)*(max(theta,0)/release_angle)^2)`。
`release_angle` 使用rad，表示额外力矩下降90%的角度；名义保持/峰值12/18 N·m、角度10°。
开门阻尼为5，关门阻尼为20 N·m·s/rad。Warp passive callback进入每个物理子步和forward，
方向阻尼由原生implicitfast处理；原线性弹簧关闭，不与新力矩叠加。

每次reset联合抽样，一段episode内保持参数不变：

| 参数 | 配置位置 | 训练范围 |
|---|---|---|
| 保持力矩 | `closer_cfg.hold_torque_range` | 6–14 N·m |
| 峰值/保持比 | `closer_cfg.peak_ratio_range` | 1.3–2.0 |
| 下降角 | `closer_cfg.release_angle_range` | 5–15°，JSON存rad |
| 关向阻尼/峰值比 | `closer_cfg.damping_ratio_range` | 0.9–1.6 s/rad |
| 门质量 | `door_randomization_cfg.mass` | 5–16 kg |
| 开向阻尼 | `door_randomization_cfg.damping` | 2–8 N·m·s/rad |
| 铰链摩擦 | `door_randomization_cfg.hinge_friction` | 0.25–1 N·m |
| 机器人—门摩擦 | `door_randomization_cfg.robot_friction` | 0.3–1.2 |

峰值=`hold*peak_ratio`。关向阻尼=`max(opening_damping, eta*peak)`，其中
`eta=max(sampled_ratio,sqrt(I/(2*energy_limit)))`。`energy_limit=1 J`约束从静止、无外部做功
自由回关的动能上界，是本实验的回关设计参数。脚地摩擦按已有startup机制采样0.5–1.2；
play为1.0。质量、惯量、全部实际闭门器参数均同步写入Replay context。

新模式保留state73、Actor102和goal750，context变为48、WM输入154、Critic输入957。
schema3记录`door_closer`及完整`training_reset`；旧线性模式仍用schema2和原有维度。
旧/新WM不能混用；普通恢复要求配置一致，同一动力学模式的WM初始化可改变物性范围。

新参考为`data/motions/kimodo_back_door_cycle/kimodo_back_door_cycle_near_closed.npz`及同名XML/JSON。
所有机器人轨迹和释放前门角保持原值，释放仍在16.787757 s；被动关门从旧17.299757 s改为
18.687757 s（约1.90秒）。NPZ的`door_dynamics_schema`防止新参考与线性模型误配。
XML中custom标记明确要求运行时闭门器回调，不能把单独加载XML解释成完整新动力学。
数据目录被Git忽略，部署时须同步这组文件，或重新生成：

```bash
.venv/bin/python -m tools.generate_kimodo_door update-closer \
  data/motions/kimodo_back_door_cycle/kimodo_back_door_cycle.npz \
  data/motions/kimodo_back_door_cycle/kimodo_back_door_cycle_near_closed.npz \
  --config configs/open_door_kimodo_wide_dr.json --overwrite
```

新配置默认`reset_noise=true`，仍使用adaptive RSI。扰动半宽扩为位置(0.10,0.10,0.02)m、
世界系旋转向量(0.15,0.15,0.35)rad、root线速度(0.75,0.75,0.30)m/s、
root角速度(0.78,0.78,1.20)rad/s、关节位置0.15rad。play即使恢复了该声明也不施加噪声。
near模式训练reset会筛查实际机器人—门/墙/地面接触；穿透超过`reset_max_penetration=0.01m`
时重新抽样，总共最多尝试`reset_attempts=8`次，仍无可用样本则回退干净参考。
`reset_resample_count`、`reset_clean_fallback`和`reset_penetration_m`记录这种条件采样；
训练CSV/TensorBoard按实际开始采集的reset数量加权汇总，并记录`reset_samples`。
不把接受后的分布声称为未筛选的独立均匀分布。

```bash
./run_open_door.sh --config configs/open_door_kimodo_wide_dr.json --check
./run_open_door.sh --config configs/open_door_kimodo_wide_dr.json
```

普通play/评测和DAgger配置恢复支持schema3，并需选择新参考。旧五轴`--door-sweep`和
`evaluate_open_door`协议只描述线性门，会明确拒绝新模式；联合闭门器场景可以使用底层
`evaluate_door_sweep`，其physics表另支持`hold_torque/peak_ratio/release_angle/damping_ratio`。
`tools/play_tactile.py`的线性门`--door-physics-scale`不适用于此模式。

## 数据适配

来源处理放在已有 `motion_data/converters/`，本次增加 `gmr.py`：

```bash
.venv/bin/python -m motion_data.converters.gmr \
  data/motions/open_door data/motions/open_door_prepared
```

原始数据保留不动。转换器校验 G1 29 关节、wxyz、资产坐标系，以及 NPZ 与同名 XML
的铰链位置/轴向/限位/尺寸/闭门姿态一致性。保留源 FPS 和诊断字段，不读取 reference/
中的单独视频角度文件作为机器人 motion。已存在且来源哈希相同的完整输出对默认跳过。
同名源数据/XML更新或旧输出缺少来源哈希时会明确报错，更新时用 `--overwrite`。
任务默认读取 `data/motions/open_door_prepared`，XML默认取第一条NPZ的同名文件。

当前无触觉expert使用 `video7_then_video1_then_video8_g1_door_cycle_asset.npz`：
805帧@30Hz，依次走近、背部开门、横移、转身离开。原video1的245帧保留，
前后分别插入1.2秒和0.8秒姿态过渡；video8侧步期间增加34cm横移净空。
第624帧（20.8秒）释放门，按同名XML的名义弹簧、阻尼和摩擦模拟无主动外力回关，
第639帧（21.3秒）关闭。机器人运动与拼接仍是运动学参考，可能滑脚。
`archive/` 为历史副本，loader不递归加载。

```bash
.venv/bin/python -m motion_data.converters.gmr \
  data/motions/open_door data/motions/open_door_prepared --overwrite
```

这版是一个固定门资产：宽0.55m、厚0.04m、高1.8m、−Z铰链，闭门 yaw=0。
多条reference必须有相同门几何和位置。物性默认8kg、阻尼5、铰链摩擦0.5、
机器人–门摩擦0.7、弹簧刚度20、参考角−0.1；可通过command配置调整。
完整reference的回关速度对应这组名义物性，因此 `open_door.json` 关闭门物性随机化。
机器人摩擦、关节标定和COM随机化仍复用Tracking。

`DoorMotionLib` 使用机器人loader的同一个采样时钟：805帧@30Hz成为1341帧@50Hz，
末控制时刻26.8s；episode上限为30秒。门角插值后重新求角速度，各clip独立差分。
机器人和门在同一参考帧初始化，包含root/joint/hinge的速度；其后门由真实物理推动，
不会在每一步强制写入reference角度。诊断contact mask不作为接触力标签或奖励真值。

现有纯运动学回放器也会加载同名门XML并同步门角；去掉 `--headless` 可打开回放窗口：

```bash
.venv/bin/python -m tools.replay_motion data/motions/open_door_prepared --headless
```

## 网络

| 接口 | OpenDoor | Sitting |
|---|---:|---:|
| Replay state | 73 = G1 71 + θ/ω 2 | 84 |
| Context | 46 = robot33 + hinge xyz3 + 尺寸/物性10 | 46 |
| Actor 单帧 | 102 = robot93 + door9 | 102 |
| 每帧future goal | 75 = robot73 + θ + 0.1ω | 73 |
| Goal encoder | 750→2048→1024→512→256→32 | 730→同隐藏层→32 |
| Actor decoder | 1052→2048→1024→512→256→29 | 1116→同隐藏层→29 |
| WM | 152→2048→2048→2048→72 | 224→同隐藏层→82 |
| Critic | 955→256→128→1 | 1101→同隐藏层→1 |

Door9为实际机器人heading下的铰链相对位置3、门法向3、sinθ/cosθ/ω。
WM输入为G1特征71+door9+动作29+robot物性33+door尺寸/物性10。
铰链xyz已通过相对位置进入模型，不重复输入全局坐标。θ始终是MuJoCo正关节角，
门板世界yaw=−θ；数据不会为了套用旧+Z门而翻转角度。

Critic当前205 = robot184 + door9 + θ/ω参考误差2 + door尺寸/物性10，再拼750维目标。
Actor没有特权物性；没有PointNet、learned geometry、额外task memory或固定最终角度命令。
参考和奖励不输入WM。不同任务不共享checkpoint参数。

### 带触觉的背部 expert

[`configs/open_door_tactile.json`](../configs/open_door_tactile.json) 是独立的背部开门实验。
它保留原video1参考、10秒episode和门物性随机化，环境数设为单卡2048，使用独立的
`training.run_name`，并增加
`task.use_tactile`、`tactile_layout`、`tactile_contact_distance_m`、
`tactile_counts_full_scale_depth_m`、`tactile_counts_exponent` 五个触觉选项。
原实验仍默认关闭 Actor 触觉，已有模型接口保持兼容。

新 expert 保留本体93维与当前门状态9维，每帧追加112维 counts 和112维 validity，
共326维。10帧触觉复用学生的六区空间／时间编码器，输出64维 latent：

```text
原状态历史 10×102 + goal latent32 + tactile latent64 = 1116 → Actor → 29
```

只有原102维状态使用 running normalization；counts 按0–255缩放并配合有效性掩码。
Goal encoder 仍为750→32，触觉编码器随 Actor 的想象奖励梯度共同训练。
WM 的 state73/context46及预测目标不变，Critic不增加触觉输入。

真实采集和世界模型想象都从各自状态通过同一个 Torch FK／门盒有符号距离实现生成触觉，
采用相同464触点、112通道成员关系及counts参数；前向舍入到整数读数，反向通过连续响应
使用直通估计（STE）。同状态下以现有 Warp 传感器的112通道 counts／validity作对照校验。
这让想象动作能通过后续触觉观测获得梯度，不要求世界模型额外预测触觉；STE是近似梯度，
counts仍未标定为真实力。实现说明见[触觉文档](tactile.md)。

沿用现有训练和回放入口：

```bash
.venv/bin/python -m supermimic.scripts.train_open_door --config configs/open_door_tactile.json --check
.venv/bin/python -m supermimic.scripts.train_open_door --config configs/open_door_tactile.json
.venv/bin/python tools/play_tactile.py --task open_door --checkpoint /absolute/path/model_10000.pt
```

CUHK上的训练须在Slurm分配内执行，保留其分配的GPU可见性。新配置默认从头训练，
不将原无触觉Actor作为续训模型。服务器上的动作路径可通过现有CLI覆盖：

```bash
cd /home/wangfeng/supermimic_vibed
mkdir -p logs/slurm
sbatch --account=interns --partition=gpu --nodes=1 --ntasks=1 --gres=gpu:a100:1 \
  --cpus-per-task=8 --mem=32G --time=24:00:00 \
  --job-name=door-tactile-expert --output=logs/slurm/%x-%j.out \
  --wrap='OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 .venv/bin/python -m supermimic.scripts.train_open_door --config configs/open_door_tactile.json --env.commands.motion.motion-dir /data/wangfeng/supermimic_open_door_tracking/data/motions/open_door_prepared/video1_g1_door_video45_centered_asset.npz'
```

短验收覆盖了通道与Warp读数对齐、Actor/WM/Critic更新、保存和恢复、回放以及新教师蒸馏。
CUHK作业285在单卡2048环境、WM/Actor batch各512、horizon32下完成两次更新，进程显存峰值
31244 MiB（该次关闭编译）；默认编译与bf16组合已在本地小规模RL更新中通过。
这些检查验证训练链路，尚不代表收敛或正式编译训练的显存峰值。
训练完成后可在BC/DAgger配置中指定新 `expert_checkpoint`，同时设
`expert_observation_dim=326`；学生本体仍只提取前93维，学生触觉开关独立控制。

### 蒸馏学生继续 SuperMimic MBRL

两份配置分别继续训练有触觉和无触觉的 DAgger 学生：

| 配置 | `training.student_checkpoint` 默认值 |
|---|---|
| [`open_door_student_mbrl_tactile.json`](../configs/open_door_student_mbrl_tactile.json) | `logs/open_door_dagger_tactile_teacher7800/model_16.pt` |
| [`open_door_student_mbrl_proprio.json`](../configs/open_door_student_mbrl_proprio.json) | `logs/open_door_dagger_proprio_teacher7800/model_16.pt` |

两者的 `training.teacher_checkpoint` 都是触觉教师
`logs/rsl_rl/supermimic_open_door/2026-11-12_11-21-19_back_tracking_dr_rsi_tactile/model_7800.pt`。
首次从蒸馏初始化时完整复制学生的 Actor、goal encoder、可选触觉编码器及归一化统计；
WM、Critic及各自归一化统计从教师复制。三个网络随后按原SuperMimic循环继续更新，
不重新用教师覆盖学生的goal encoder，也不冻结WM或Critic。优化器、迭代和采样计数从零开始，
Replay重新采集；这一步是建立新的RL实验，不是恢复教师的训练进度。

`task.actor_observation="proprio"` 限制真实采集和想象中的Actor每帧只读取前93维本体，
有触觉时追加counts112和validity112，组成317维；无触觉时为93维。
保留10帧历史及750维参考goal，decoder输入分别为1026和962维。
当前门状态9维不会进入Actor；WM仍使用完整state73/context46，Critic输入仍为955维，
奖励、终止和物性分布沿用背部expert。想象中的触觉由预测状态生成。

两份配置采用单卡2048环境、WM/Actor batch各512、horizon32、Replay256步、
每次10个WM batch和5轮Critic更新，保留MLP bf16及编译。
当前KL对照沿用 `training.lr=2e-4`（WM/Critic）、`training.pi_lr=2e-5`（Actor，含goal和触觉编码器）。
省略 `pi_lr` 或设为 `null` 时，Actor沿用 `lr`，旧配置行为保持兼容。
两者使用相同的cosine衰减比例，恢复训练后按当前配置和已恢复的iteration调度。
CSV的 `lr` 仍表示WM/Critic学习率；TensorBoard/W&B另外记录 `pi_lr`，终端打印两个实际值。
在低Actor学习率对照上，两份配置均开启 `pi_kl_coef=0.01`、`pi_kl_std=0.1`。
归一化更新、奖励和其它训练参数沿用上一组实验。
`warmup_steps=64` 用于填充新Replay；由于WM与Critic已有教师权重，`wm_only_iters=0`，
填充后即开始联合更新。两份配置的其余训练参数相同，使用独立实验名。

KL参考是各自蒸馏完成的学生 `model_16.pt`，在初始化时复制其完整Actor和归一化统计后冻结。
每次Actor更新，为KL独立抽取 `pi_batch` 个有效真实Replay样本，覆盖episode尾段，
不要求剩余完整的想象horizon。使用重建的同一份10帧观测历史、同一份观测噪声和goal，
分别计算当前Actor与固定参考的29维动作。KL分支输入detach，参考前向no_grad；
梯度只流向当前Actor，不进入WM/Critic，也不更新参考的归一化统计。

确定性Actor用相同固定方差的高斯代理定义KL（不是新增动作采样）：

```text
pi_kl = mean_batch(sum_action((action - reference_action)^2)) / (2 * pi_kl_std^2)
pi_kl_loss = pi_kl_coef * pi_kl
pi_loss = pi_mbrl_loss + pi_kl_loss
```

29维动作按维度求和、batch求均值，不额外除以想象horizon。取std=0.1、coef=0.01时，
附加loss等价于14.5倍的逐维动作MSE；该系数只是初始尺度，需要自主评测验证。
约束在这些真实Replay观测上计算一次，而非在每个预测状态上计算。
它是软惩罚，没有严格KL上限，仍允许策略改进和偏离；参考不会随每轮Actor更新而替换。
当前Actor归一化仍在线更新，参考使用保存的原始统计，因而该项也会度量统计漂移造成的动作变化。

CSV、TensorBoard/W&B分别记录总 `pi_loss`、纯MBRL项 `pi_mbrl_loss`、原始 `pi_kl` 和加权 `pi_kl_loss`。
旧CSV表头与新增字段不匹配时拒绝追加，恢复时使用新日志目录（标准mjlab入口会自动创建）。
完整checkpoint保存冻结参考及其DAgger来源；resume恢复原参考，推理只加载Actor。
旧无参考的MBRL checkpoint不能直接开启KL恢复，须从原DAgger学生新建实验。
`pi_kl_coef=0` 可关闭此项，默认值也是0；旧配置和旧checkpoint仍可在关闭KL时使用。

```bash
.venv/bin/python -m supermimic.scripts.train_open_door --config configs/open_door_student_mbrl_tactile.json --check
.venv/bin/python -m supermimic.scripts.train_open_door --config configs/open_door_student_mbrl_tactile.json
```

CUHK已有支持KL的代码；以下命令使用与本地同步的有触觉续训配置，从作业441的
`2026-11-14_15-07-40_back_student_mbrl_tactile_pi_lr2e-5_kl0.01/model_500.pt`
续训：`resume=true`、`iterations=1500`，总计到2000轮，每200轮保存（下一份为600轮）。
`iterations`在resume时表示追加轮数；命令直接采用配置，不再传旧的 `--agent.max-iterations 500`。
完整恢复Actor、WM、Critic、优化器、归一化和原始冻结DAgger参考，学习率按累计轮数继续；
Replay不在checkpoint中，恢复后重新采集64步填充，因此不等价于不中断训练的逐步复现。

```bash
cd /home/wangfeng/supermimic_vibed
mkdir -p logs/slurm
sbatch --account=interns --partition=gpu --nodes=1 --ntasks=1 --gres=gpu:a100:1 \
  --cpus-per-task=8 --mem=32G --time=24:00:00 \
  --job-name=door-mbrl-touch-kl001-2k --output=logs/slurm/%x-%j.out \
  --wrap='OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 srun --ntasks=1 .venv/bin/python -u -m supermimic.scripts.train_open_door --config configs/open_door_student_mbrl_tactile.json --env.commands.motion.motion-dir /data/wangfeng/supermimic_open_door_tracking/data/motions/open_door_prepared/video1_g1_door_video45_centered_asset.npz'
```

无触觉配置 `configs/open_door_student_mbrl_proprio.json` 仍为从原DAgger起点新建训练，
不加载有触觉组的checkpoint；不能通过切换配置直接复用上述续训设置。
`student_checkpoint` 和 `teacher_checkpoint` 必须同时指定，不能与 `wm_checkpoint` 或
`finetune_checkpoint` 混用；入口会校验学生输入、触觉映射与教师动力学/任务的一致性。

新产物使用完整RL checkpoint格式，Actor保存在 `pi`，同时保存WM、Critic、优化器和训练计数。
后续通过现有 `--agent.resume True`、`--agent.load-run`、`--agent.load-checkpoint` 恢复，
不再需要读取最初的两个来源文件。回放同样使用现有工具：

```bash
.venv/bin/python tools/play_tactile.py --task open_door \
  --checkpoint /absolute/path/student_mbrl/model_200.pt \
  --reference data/motions/open_door_prepared/video1_g1_door_video45_centered_asset.npz
```

回放从RL checkpoint恢复Actor观测模式；无触觉策略的触觉面板仅用于诊断。

### 持续 teacher-MSE 的学生 MBRL

[`open_door_student_mbrl_teacher.json`](../configs/open_door_student_mbrl_teacher.json) 是独立的新实验配置。
它从原有触觉 DAgger `logs/open_door_dagger_tactile_teacher7800/model_16.pt` 新建训练，
WM/Critic从同一 `teacher7800` 初始化并继续更新，同时额外加载并冻结教师的完整 `pi` 和归一化统计。
`resume=false`，优化器和计数从零开始。该配置不使用已发生MBRL更新的学生作为起点。
另一个 `r24` DAgger实验是从头重跑；它与旧run的 `model16` 属于跨run比较，不能作为
“同一次训练从16轮延长到24轮”的严格因果对照。

该设计借鉴 [SUGARv2 §3.3](https://arxiv.org/abs/2611.09266) 在RL期间持续保留教师动作MSE；
把论文的PPO替换为本项目的MBRL是工程适配，尚不能视为论文结果的复现。
新配置的任务奖励、终止和物性分布沿用原实验，教师不参与动作执行，也不进行teacher/student rollout混合。

| 配置 | 当前值与含义 |
|---|---|
| `iterations` | 10000：前300轮模型适配，之后9700轮联合更新 |
| `warmup_steps` / `wm_only_iters` | 128步真实Replay填充 / 0轮单独WM训练 |
| `model_adapt_iters` | 300：第1–300轮Actor不执行optimizer step，Actor统计不更新；WM和Critic更新 |
| `freeze_actor_normalizers` | `true`：第301–10000轮也冻结继承的Actor obs/goal统计 |
| `teacher_mse_coef` / `pi_kl_coef` | 固定5.0 / 0.0 |
| `teacher_grad_steps` | 前10次联合更新分别计算原始MBRL loss和未加权teacher-MSE的梯度诊断 |
| `pi_lr` / `lr` | Actor初始2e-5 / WM、Critic初始2e-4，沿现有累计迭代调度衰减 |
| 环境 / batch / 想象长度 | 单卡2048环境，WM/Actor batch512，horizon32，WM window8 |
| Replay / 保存 | 256步，每100轮保存；日志每10轮汇总 |

第301轮才开始Actor联合优化，loss为：

```text
pi_teacher_mse = mean_batch_and_action((student_action - teacher_action)^2)
pi_teacher_loss = teacher_mse_coef * pi_teacher_mse
pi_loss = pi_mbrl_loss + pi_teacher_loss
```

每个真实控制步在执行动作前标注：教师使用学生实际收到的同一份带噪本体、原生触觉帧及其历史，
仅插入当前状态的9维门特征，形成326维教师帧；学生帧保持317维，二者共享goal。
历史中的previous action是实际执行的学生动作。teacher参数与统计冻结，标注不建立梯度；
执行动作仍来自student及原有 `action_noise=0.1`，不会切换为teacher动作。
首版要求teacher和student的触觉开关、布局与响应契约一致，支持326维触觉teacher→317维触觉student；
不支持326维触觉teacher→93维无触觉student的跨触觉监督。

Replay保留原完整物理state/context，并额外存储每条transition的实际学生观测帧317维和教师动作29维，
均为float32。256×2048容量下新增约692 MiB显存；10帧历史从相邻记录恢复，不逐条重复保存10帧。
teacher-MSE每次从真实Replay独立、均匀采样 `pi_batch` 个有效起点，包含不足32步剩余长度的episode尾段；
有效terminal transition仍可监督。数值无效transition及无法恢复完整历史的起点会被过滤，
不把跨episode历史或buffer覆盖后的缺失历史混入监督。该分支不使用imagined states，也不按失败/接触分层采样。

日志增加 `pi_teacher_mse`、`pi_teacher_loss`、`actor_updated`。前10次联合更新（301–310）还记录
`pi_mbrl_gradnorm`、`pi_teacher_gradnorm`、`pi_teacher_gradcos` 和 `pi_grad_diagnostic`。
两个范数来自分别对原始loss求导、加权与裁剪之前的梯度；实际teacher项的梯度尺度是
`5 × pi_teacher_gradnorm`。cosine用于观察两项方向是否冲突；未执行诊断时用
`pi_grad_diagnostic=0` 区分占位值。诊断沿每10轮日志窗口汇总，不自动改变MSE系数、学习率或训练阶段。

完整checkpoint内嵌冻结teacher的权重、任务/策略metadata及来源hash，正常resume不需要原teacher或student文件。
恢复必须保留 `model_adapt_iters`、`wm_only_iters` 和 `freeze_actor_normalizers`，阶段按累计iteration继续。
Replay和环境状态不在checkpoint内；恢复会重置环境并重新填充128步，所以不等价于不中断训练的逐步复现。
`iterations` 在resume时仍表示追加轮数。

本地从仓库根目录检查或启动：

```bash
.venv/bin/python -m supermimic.scripts.train_open_door --config configs/open_door_student_mbrl_teacher.json --check
.venv/bin/python -m supermimic.scripts.train_open_door --config configs/open_door_student_mbrl_teacher.json
```

`--check`只检查配置解析，不启动训练，也不验证checkpoint、动作文件或显存容量。
先将新配置及对应代码同步到CUHK，并确认两个来源checkpoint可用，才可使用以下命令。
本次仅提供命令，没有提交服务器作业。

```bash
cd /home/wangfeng/supermimic_vibed
mkdir -p logs/slurm
sbatch --account=interns --partition=gpu --nodes=1 --ntasks=1 --gres=gpu:a100:1 \
  --cpus-per-task=8 --mem=32G --time=24:00:00 \
  --job-name=door-mbrl-teacher-mse5 --output=logs/slurm/%x-%j.out \
  --wrap='OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 srun --ntasks=1 .venv/bin/python -u -m supermimic.scripts.train_open_door --config configs/open_door_student_mbrl_teacher.json --env.commands.motion.motion-dir /data/wangfeng/supermimic_open_door_tracking/data/motions/open_door_prepared/video1_g1_door_video45_centered_asset.npz'
```

评测沿用现有本地FP32流程，不自动接入训练。每100轮checkpoint可在development集
（32个配对随机场景，seed20261111）评测，并与teacher7800和原DAgger model16比较。
主要指标为“完成参考且末角40–50°”，同时报告末角MAE、轨迹RMSE、完成率、归一化回报和非背部接触子步率。
建议预留四组独立holdout：seeds20261115、20261116、20261117、20261118，每组32场；
仅在development集选定最终候选后验证，不用holdout逐checkpoint选模或调参。

## 门物性随机化

训练时每个环境在每次reset独立、均匀采样以下参数；一个episode内保持不变。
门几何、铰链位置/轴和弹簧零位保持固定，不改变参考轨迹。

| 参数 | 训练采样范围 | 播放/评估名义值 |
|---|---:|---:|
| 门质量 | 5–15 kg | 8 kg |
| 铰链阻尼 | 2.5–7.5 N·m·s/rad | 5 N·m·s/rad |
| 铰链干摩擦 | 0.25–0.75 N·m | 0.5 N·m |
| 回位弹簧刚度 | 10–30 N·m/rad | 20 N·m/rad |
| 机器人—门滑动摩擦系数 | 0.3–1.2 | 0.7 |

门质量变化时，惯量按相同质量比例缩放。采样同时更新仿真物性和command的context，
由现有Replay交给WM/Critic；Actor不直接读取这些物性。各GPU使用独立随机种子。
弹簧零位仍为−0.1 rad，门尺寸仍为0.55×1.8×0.04 m。机器人原有随机化保持不变。

范围配置在 `configs/open_door.json` 的 `task.door_randomization_cfg`；设置其中的 `enabled=false`
可禁用门随机化，使用已有的 `door_mass`、`door_damping` 等名义参数。
`play=True`始终使用名义参数，保留训练分布配置供checkpoint校验。
例如只修改质量范围或关闭门随机化：

```bash
./run_open_door.sh --env.commands.motion.door-randomization-cfg.mass '(6, 12)'
./run_open_door.sh --env.commands.motion.door-randomization-cfg.enabled False
```

OpenDoor checkpoint schema升为2，保存采样范围及开关。续训严格要求分布一致；
评估恢复checkpoint中的范围和名义参数，但实际使用固定名义物性。
旧schema1固定物性checkpoint会明确拒绝加载，不自动变成新的随机化实验。
网络、state/context/goal维度及奖励公式没有变化。

加入随机化后的验证：全仓296项测试通过，其中19项专门检查范围、部分reset、
惯量与context同步、终止前Replay以及真实CUDA求解器中的力矩/加速度/接触摩擦。
本地4环境、完整网络完成2轮WM/Actor/Critic短训并保存schema2 checkpoint；
这验证随机化接入学习链路，不代表策略收敛。

## 同一状态奖励

真实仿真和想象均调用 `DoorMDP.reward(S, frame, action, previous_action)`；没有contacts参数。
`S`来自MuJoCo或WM，FK、门几何和奖励函数相同，dt只乘一次。

- 机器人：原Tracking的六个跟踪项、action-rate和joint-limit，完整复用、不重复扣除。
- 门角：`dt × 1.0 × exp(−(θ−θ_ref)² / 0.12²)`。
- 门速度：`dt × 0.25 × exp(−(ω−ω_ref)² / 1.0²)`。
- 背部：`dt × 0.25 × phase × exp(−d_face² / 0.05²) × alignment_gate`。
- 非法穿透：`−dt × 2.0 × max_i[d_i² / (d_i² + 0.01²)]`，
  `d_i=max(−clearance_i,0)`。深穿透仍保留梯度，没有1cm后的平坦饱和区。

`phase=smoothstep(θ_ref/0.05)`，`alignment_gate=smoothstep((cos_alignment−0.5)/0.5)`。
门角约2.86°后phase为1；这只是参考条件，不是假定视频contact mask是实测接触。
背部点是torso局部(−0.06861,0.00763,0.213)，距离到门+X的有限矩形面计算。
门法向与torso+X应同向（与背部外法向相反）。

非法几何使用同一G1碰撞资产的表面样本，每geom最多32点，包含固定child的变换。
只排除torso/logo上的合法背部区域；其余身体、头、手臂、脚的door碰撞几何参与。
这是几何近似，有限采样会漏掉样本间的小接触；它没有接触力或开门力矩的语义。

默认终止继承机器人tracking失败并增加铰链越界；真实hard与想象soft使用相同边界。
数据报告明确保留了参考穿模，因此默认 `penetration_limit=None`，穿透只产生有界惩罚。
若要启用穿透终止，可设 `door_reward_cfg.penetration_limit`；阈值须小于门盒最小半尺寸
（本门为0.02m），真实和想象都使用该状态边界。MuJoCo接触不会单独改变训练reward/done。

### 仿真数值失败

大规模运行可能遇到个别world速度/加速度爆炸。NaN与高度、角度阈值比较会返回false，
不能依赖普通任务终止识别它；异常transition进入跨卡归一化会使后续WM梯度报Nonfinite。
Replay采集现在单独检查后继状态、加速度及奖励：非有限值，或状态/加速度超过MuJoCo的
`mjMAXVAL=1e10` 数值界限时，仅重置该world。这里不新增穿模筛选或速度任务终止阈值。

异常transition标记 `valid=False`，不进入WM归一化、WM监督或Actor起点；多步监督在该步
截断。缓冲中的有限占位值没有训练权重；正常摔倒、参考结束等terminal仍保留真实后继状态。
单卡无有效样本时仍参与跨卡统计，避免另一张卡等待。CSV/TensorBoard的 `sim_invalid`
和终端 `invalid` 记录异常transition比例，便于区分数值恢复和策略表现。
若初态或策略动作本身已非有限则明确报错，不跳过坏梯度或继续使用已污染的网络。

本次修复验证：全仓324项测试通过。CUHK GPU1、2，每卡2048环境、WM/Actor batch各512、
BF16与torch.compile开启，完成520轮（含500轮WM预热和20轮Actor/Critic），成功退出。
5,586,944条transition中隔离6条数值失败，WM统计样本数恰为5,586,938；所有日志指标、
三个网络的权重/统计及优化器张量均有限。诊断模型和验证JSON位于服务器
`logs/diagnostics/wm_fix_validation/runs/supermimic_open_door/2026-10-31_16-52-54_wm_finite_validation/`。
这验证数值隔离和完整学习链路，不代表长期训练已收敛。

## 训练、播放、评估

### 配置文件

日常修改入口为 [`configs/open_door.json`](../configs/open_door.json)，与独立 `open_door`
项目一样按 `training` / `task` 分组。JSON覆盖Python默认值，仍调用原生mjlab的
`launch_training` 和现有SuperMimicRunner，不增加训练循环。

| 想修改的内容 | JSON位置 |
|---|---|
| 每卡环境数、WM/Actor batch | `training.num_envs`、`wm_batch`、`pi_batch` |
| 迭代数、预热、Replay、想象长度 | `training.iterations`、`wm_only_iters`、`buffer_steps`、`horizon` |
| 学习率、折扣、保存频率 | `training.lr`、可选 `pi_lr`、`gamma`、`save_interval` |
| 固定DAgger参考KL强度和尺度 | `training.pi_kl_coef`、`pi_kl_std` |
| 日志和模型位置、实验名 | `training.log_root`、`run_name` |
| 轨迹目录、episode时限 | `task.motion_dir`、`episode_length_s` |
| RSI采样方式及混合权重 | `task.sampling_mode`、`uniform_weight`、`current_weight`、`history_weight` |
| 初始化扰动、观测噪声 | `task.reset_noise`、`reset_cfg`、`observation_cfg` |
| 机器人跟踪奖励、门奖励 | `task.reward_cfg`、`door_reward_cfg` |
| 机器人终止、可选穿透终止 | `task.termination_cfg`、`door_reward_cfg.penetration_limit` |
| 门质量、阻尼、摩擦、弹簧随机化 | `task.door_randomization_cfg` |
| 机器人摩擦、COM及关节标定随机化 | `task.physical_cfg` |

例如将 `training.num_envs` 改为1536、保持 `wm_batch=512`、`pi_batch=512`，
两卡合计3072环境；训练batch不会随环境数自动增加。
`training.gpu_ids="all"` 使用所有可见GPU；物理卡号由 `CUDA_VISIBLE_DEVICES` 选择。
列表形式的 `gpu_ids` 使用可见卡内的编号，例如物理卡1、2对应 `[0, 1]`。

```bash
./run_open_door.sh --config configs/open_door.json --check
CUDA_VISIBLE_DEVICES=1,2 ./run_open_door.sh --config configs/open_door.json
```

`--check` 检查配置解析并打印最终值，不启动仿真，也不验证数据文件或显存容量。
可以复制JSON保存不同实验；相对数据/日志路径始终相对于项目根目录
（启动脚本会切换目录），而不是JSON所在目录。最终生效值由原生启动器保存到
每次运行的 `params/env.yaml` 和 `params/agent.yaml`。

优先级为 **命令行 > 显式设置的兼容环境变量 > JSON > Python默认值**。
例如终端之前 `export NUM_ENVS=1024` 后会覆盖JSON，需先 `unset NUM_ENVS` 才以JSON为准。
不传 `--config` 时默认读取 `configs/open_door.json`。

配置入口验证：12项测试通过，覆盖JSON/CLI覆盖、嵌套数组类型、最终资产绑定和
配置导出后回载；另通过新入口完成本地4环境、完整网络的2轮WM/Actor/Critic短训，
保存模型、CSV、TensorBoard和生效配置。该短训不验证CUHK大规模显存容量。

### RSI 与多卡启动

训练已经使用与Sitting相同的Reference State Initialization（RSI），默认
`sampling_mode=adaptive`。每个环境reset选择一个reference帧，同时写入G1的root
位姿/速度、关节位置/速度，以及该帧的门角和角速度。机器人初态可以叠加训练扰动，
门仍从对应参考铰链状态开始，之后由物理推动。部署/完整reference评估默认从首帧开始。

采样按1秒的reference bins进行：50%均匀bin分布、40%当前低回报bin的softmax、
10%历史分布；在选中bin内随机选帧。最后一个短bin也参与，因而并非严格逐帧均匀。
各卡seed不同，分别采样RSI和物理环境；梯度、模型参数及归一化统计跨卡同步。

`run_open_door.sh` 读取上述JSON并封装原生mjlab入口：

```bash
CUDA_VISIBLE_DEVICES=1,2 ./run_open_door.sh
```

GPU编号在 `CUDA_VISIBLE_DEVICES` 中明确指定，JSON默认 `gpu_ids="all"`。
不要在这个脚本外再套torchrun；mjlab会用torchrunx启动一卡一进程。
环境数与WM/Actor batch均为每卡数值，上例全局2048环境、每次WM/Actor更新全局batch1024。
保留完整网络、8步WM窗口、32步想象、10次WM更新、5轮Critic更新、BF16和torch.compile。
默认前500轮只训练WM，Replay每卡256步、每200轮保存，学习率保持2e-4且不按卡数自动放大。
首次运行和续训均重新填充Replay；checkpoint恢复模型/优化器，不恢复RSI采样统计或仿真状态。

脚本也兼容已有的 `NUM_ENVS`、`WM_BATCH`、`PI_BATCH`、`ITERATIONS`、`WM_ONLY_ITERS`、
`SAVE_INTERVAL`、`LOG_EVERY`、`BUFFER_STEPS`、`LOG_ROOT`、`RUN_NAME` 环境变量覆盖规模；
后续CLI参数直接传递给mjlab。续训应明确旧目录名与checkpoint，避免匹配到新建空目录：

```bash
CUDA_VISIBLE_DEVICES=1,2 ITERATIONS=10000 ./run_open_door.sh \
  --agent.resume True --agent.load-run '<旧目录名>' --agent.load-checkpoint model_1000.pt
```

续训的 `ITERATIONS` 是额外迭代数。需按服务器空闲显存验证规模后再长期运行。

### CUHK 同步代码后的新训练

仓库 `/home/wangfeng/supermimic_vibed` 的 `logs` 已是软链接，指向
`/data/wangfeng/supermimic_vibed/logs`。下面的命令使用该软链接保存终端日志、
TensorBoard、CSV和checkpoint，数据则读取服务器上已同步的新版prepared目录。
`data/motions/open_door_prepared` 链接到 `/data/wangfeng/supermimic_vibed/data/motions/open_door_prepared`，
新reference的NPZ、同名XML和元数据已成套同步；本地与CUHK使用相同JSON相对路径。
配套XML包含两侧静态碰撞墙，每侧长3m、高2.4m、厚0.12m，门两端各留22mm转动间隙。
当前reference有141/805帧与墙重叠，自适应RSI可能抽到重叠初态。
在Slurm分配内训练，并保留Slurm设置的GPU可见性：

```bash
cd /home/wangfeng/supermimic_vibed
mkdir -p logs/slurm
sbatch --account=interns --partition=gpu --nodes=1 --ntasks=1 --gres=gpu:a100:1 \
  --cpus-per-task=8 --mem=32G --time=24:00:00 \
  --job-name=door-walls-expert --output=logs/slurm/%x-%j.out \
  --wrap='OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 srun --ntasks=1 .venv/bin/python -u -m supermimic.scripts.train_open_door --config configs/open_door.json'
```

模型与训练曲线目录为 `logs/rsl_rl/supermimic_open_door/<时间戳>_back_door_cycle_walls_rsi/`，
实际位于 `/data/wangfeng/supermimic_vibed/logs/rsl_rl/supermimic_open_door/`。
默认JSON从头训练，关闭触觉，使用名义门物性和自适应RSI；每卡1024环境，batch各512，10000轮。
环境数、batch、总迭代等直接改JSON，无需修改这条启动命令。

旧运行的显存快照（每卡1024环境、WM/Actor batch各512、Replay256步、horizon32）：
初始化约10.6–10.9 GiB，编译阶段约14.3–14.4 GiB；WM-only第70轮时两卡分别
16921 MiB（16.5 GiB）与11223 MiB（11.0 GiB）。这些是采样时刻的占用，
**不是全程峰值**；没有记录Actor训练阶段的显存峰值，而且测量早于门随机化。
建议先改为每卡1536环境、batch各512；2048环境/卡需验证完整WM/Actor/Critic阶段。
仅Replay数据在1024/1536/2048环境时约254/381/509 MiB，仿真碰撞和求解器缓冲
还会随环境数增长，不能只按Replay估计显存。

CUHK 旧prior运行已按用户要求停止（2026-10-31）：最后日志2080轮，最新完整checkpoint
为 `model_2000.pt`。原运行使用物理GPU 1、2，两张A100 40GB，每卡1024环境、
WM/Actor batch各512。独立代码目录为 `/data/wangfeng/supermimic_open_door_tracking`，
复用原 `supermimic_vibed/.venv`，通过PYTHONPATH明确加载本次源码。
历史日志位于该目录的 `logs/launch/train.log`，训练进程和 `open_door_tracking` session已退出。
旧运行目录为 `logs/rsl_rl/supermimic_open_door/2026-10-31_15-16-31_back_tracking_rsi_2gpu/`。
该目录的 `reference_snapshot/` 保留停止时所用旧数据，`stopped_by_user.json` 记录停止状态。
`logs/launch/source_sha256.json` 为旧部署哈希，`source_sha256_current.json` 记录本次新prior适配。
默认数据目录已同步新版；之后由用户手动启动，不自动重启。

```bash
ssh CUHK 'tail -n 20 /data/wangfeng/supermimic_open_door_tracking/logs/launch/train.log'
ssh CUHK
cd /data/wangfeng/supermimic_open_door_tracking
CUDA_VISIBLE_DEVICES=1,2 RUN_NAME=back_tracking_rsi_aligned ./run_open_door.sh
```

上述命令默认新建运行，从头开始、目标10000轮、WM-only500轮、每200轮保存。
prior对齐本身不改变模型shape；后续加入门随机化后schema已升为2，旧固定物性checkpoint
不再直接兼容。上述启动命令不带 `--agent.resume`，从头建立新基线。旧checkpoint及其日志保留。
独立容量检查已在相同环境/batch/网络/想象长度下完成两轮完整WM/Actor/Critic更新，
并保存checkpoint；第2轮约0.8轮/秒，首轮包含约4分钟的编译和初始化。
该容量检查没有替代正式训练的WM预热，也不证明长训收敛。

使用现有mjlab入口，无独立OpenDoor Runner或重复训练循环：

```bash
OMP_NUM_THREADS=4 .venv/bin/train Mjlab-SuperMimic-OpenDoor-Unitree-G1 \
  --gpu-ids '[0]' --env.scene.num-envs 128 --agent.run-name back_tracking
```

输出在 `logs/rsl_rl/supermimic_open_door/`。通过
`--env.commands.motion.motion-dir` 指定其他转换目录或单个NPZ；单个XML可用
`--env.commands.motion.door-xml`指定。按GPU显存调小环境/WM/Actor batch。

```bash
.venv/bin/play Mjlab-SuperMimic-OpenDoor-Unitree-G1 \
  --checkpoint-file /absolute/path/model_200.pt --num-envs 1 --viewer native

.venv/bin/python -m supermimic.scripts.evaluate \
  --task Mjlab-SuperMimic-OpenDoor-Unitree-G1 \
  --checkpoint-file /absolute/path/model_200.pt \
  --record /absolute/path/door_rollout.npz
```

评估从每条reference首帧开始，统计失败与完整参考完成率，并输出门角/角速度RMSE。
RMSE只覆盖实际执行前缀，需结合完成率阅读；完成reference本身也不等于力验证的背推成功。
轨迹包含初态和终止末态的theta/omega，以及完整ref_theta/ref_omega。
评估同时在每个物理子步读取真实MuJoCo接触力，报告合法背部/非法门接触率及曾发生
非法接触的回合数（各类别法向力和>1N）。这些数据只用于诊断，不改变训练reward/done，
也不证明全部开门力矩由背部产生。评估会从checkpoint恢复奖励及门物性参数。

### 多checkpoint门物性评测

使用同一组物性样本对比checkpoint，并显式指定训练reference。checkpoint的`door_asset`
只校验几何，不能区分几何相同的不同reference。背部Kimodo cycle与旧GMR cycle不可混用。

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m supermimic.scripts.evaluate \
  --task Mjlab-SuperMimic-OpenDoor-Unitree-G1 --door-sweep \
  --run-dir logs/Supercomputer/back_open_door/2026-11-24_14-19-37_back_door_cycle \
  --motion-dir data/motions/kimodo_back_door_cycle/kimodo_back_door_cycle.npz \
  --physics-config configs/open_door_kimodo_cycle.json --random-samples 128 --seed 0 \
  --output-dir results/supercomputer_door_eval_20261124/back

OMP_NUM_THREADS=4 .venv/bin/python -m supermimic.scripts.evaluate \
  --task Mjlab-SuperMimic-OpenDoorSide-Unitree-G1 --door-sweep \
  --run-dir logs/Supercomputer/side_open_door/2026-11-24_16-35-11_right_side_repaired_rsi \
  --motion-dir data/motions/kimodo_side60_crossed_repaired/side60_crossed.npz \
  --physics-config configs/open_door_right_side.json --random-samples 128 --seed 0 \
  --output-dir results/supercomputer_door_eval_20261124/side
```

每个checkpoint运行1组标称物性、10组单参数上下界、32组五参数组合边界及128组独立均匀
随机物性，共171个world。各checkpoint复用相同样本；随机组与边界组分别汇总，不混成一个
成功概率。`--physics-config`只读取`task.door_randomization_cfg`的范围，忽略其中enabled；
不传则使用checkpoint的范围。名义物性、奖励、终止条件从checkpoint恢复。
首帧与机器人物性固定，关闭reset、观测及动作噪声，仅改变门的五种物性，springref固定。

- 完整完成：从reference首帧到末帧，期间没有tracking failure；末帧发生失败也不算完成。
- 门角度：逐时刻MAE/RMSE、最大瞬时绝对误差，以及实际最大开门角与完整reference峰值之差。
  失败试验只统计首次终止前的真实轨迹（含终止帧），不填充或外推；同时输出完整完成子集误差。
- 过门：骨盆从起始侧在实际墙体门洞内越过门平面，随后所有与门碰撞的机器人geom的包围球
  都越过墙背面并留20mm余量。这是保守的全身通过判定；另记骨盆过门、曾全身通过、
  末态仍通过及完整完成且通过。后续退回门平面会清除当前有效穿越状态。
- 位姿：世界坐标根部位置RMSE、根部旋转测地角RMSE、29关节角RMSE、tracked bodies平均
  位置误差及旋转RMSE；与reference按控制时刻对齐，不做时间扭曲或根部对齐。

输出`protocol.json`（物性表、reference/XML/评测代码哈希）、每个checkpoint的`*_eval.json`
与`*_trajectories.npz`及所有checkpoint的`trials.csv`、`summary.csv`。相同命令会验证身份并跳过已完成模型；
更改reference、样本或评测代码需使用新输出目录。失败world捕获末态后仅为仿真生命周期重置，
其后状态不再计分。此批量模式不额外采集接触力，不把通过门解释为合法部位推门的力学证明。

## 定时归档与策略视频

本地配置 [`configs/open_door_monitor.json`](../configs/open_door_monitor.json) 指定SSH主机、
固定训练run、远端prepared reference目录、Lexar挂载点及输出目录。
Codex heartbeat每10分钟运行一次以下命令；也可手动执行：

```bash
.venv/bin/python -m tools.monitor_open_door --config configs/open_door_monitor.json
```

脚本只读CUHK，下载所有尚未处理的正式 `model_N.pt`（忽略临时文件），核对大小和SHA-256，
随后在本机GPU执行现有evaluate入口，从参考首帧以固定名义物性评测，记录实际策略轨迹。
`tools.render` 将实际机器人与门角渲染为MP4，并叠加参考机器人和角度，保留episode终止帧。
录像需要本地ffmpeg及EGL。Lexar未挂载时拒绝写入；模型或录像失败会留待下次重试，
已完成结果不重复下载/评测；锁避免两个检查同时执行。

输出为 `<output_root>/<run>/checkpoints/`、`evaluations/model_N/`（MP4、rollout.npz、metrics.json）、
`evaluation_summary.csv`、`status.json`、`train_log.csv`，并保存reference哈希快照及训练参数。
更换训练run时需明确修改配置并更新heartbeat描述，不自动追踪其他实验。
保持本机、Codex应用运行及Lexar挂载；训练完成且最终模型/录像全部归档后heartbeat暂停。

## 验证范围

CPU测试覆盖数据转换/时间对齐、状态与增量、轴向/坐标、模型梯度、几何与MuJoCo碰撞对照、
统一奖励和schema。CUDA测试覆盖原生环境、非零origins、中段reference reset、context物性、
真实reward与tensor reward一致性、终止前Replay。短程训练仅检查工程链路，不代表收敛。

2026-10-31 初版旧prior验证：全仓270项测试通过。实际数据、4环境、完整网络完成2轮eager训练，
保存后从新进程恢复，并启用BF16/torch.compile训练到第3轮；冻结Actor评估和轨迹导出通过。
本次短训策略在第58个控制步失败，未完成参考，也尚未学会开门。
诊断输出保存在 `logs/rsl_rl/supermimic_open_door/*open_door_smoke/`、
`*open_door_resume_compile/` 与 `logs/open_door_smoke_rollout.npz`。

首帧heading对齐版适配验证：55项相关CPU测试通过，覆盖同名源数据变更检测、
转换、全部reference状态/goal、几何惩罚及纯运动学回放。CUHK加载检查确认407控制帧、
每帧75维goal，本地/远端NPZ与XML哈希一致。本次适配没有启动训练。
