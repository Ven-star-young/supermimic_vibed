# Sitting contact expert

在现有 Sitting MBRL 中加入身体级接触状态与独立接触命令。默认 Sitting 保持原有接口；
沿用原来的 `--agent-json` 入口（也可用 `--config`），单个 `configs/sitting_contact.json`
按已有任务配置分为 `training` 和 `task`。原Sitting学习参数以及tracking奖励、椅子奖励、
观测噪声、终止、RSI、物理随机化、历史和参考长度均显式列出；新增项为 `task.contact_cfg`。
`enabled` 控制接触实验，其他列出的字段配置接触奖励及WM接触损失。
标注阈值、缓存和几何参数沿用 `ContactConfig` 默认值，也可在同一 `contact_cfg` 内覆盖。
`--check` 会打印实际生效的配置；CLI的 `--seed`、`--num-envs`、`--iterations` 优先于JSON。
当前终止阈值以 `termination_cfg` 为准，`reward_cfg.term_height/term_tilt` 是保留的旧兼容字段。

`task.contact_sensor_maxmatch` 控制每个环境内单个接触传感器最多匹配多少接触点，
接触expert默认512。复杂椅子的多个凸块可能同时接触同一个身体link，原mjlab默认64可能溢出；
该容量与环境数、`nconmax` 和约束容量是不同设置。`--check`、启动日志和 `experiment.json`
记录实际生效值。出现 `CONTACT_MATCH` 时提高此项并重启作业，不要关闭overflow检查。
Warp警告打印的是从0开始的溢出索引，因此提示“increase ... to 64”实际要求容量大于64。

## 数据和接触定义

使用 `data/splits/sitting_back_references_seed0.json` 中的105条 reference，沿用83条训练、22条测试。
姿态按现有 MotionLib 重采样到50 Hz，每条249帧。源 NPZ 保持不变。

15维固定顺序：`pelvis, torso, head, left_thigh, right_thigh, left_shin, right_shin,
left_foot, right_foot, left_upper_arm, right_upper_arm, left_forearm, right_forearm,
left_wrist, right_wrist`。每个区域显式汇总实际碰撞体：骨盆轮廓归骨盆，logo归躯干，
髋部三个link归大腿，踝pitch/roll归足，肩部三个link归上臂，腕部三个link归腕。
躯干标签不区分胸和背，腕部不表示手掌；当前资产没有手掌碰撞几何。

- **参考标签**：机器人区域碰撞表面与椅子碰撞表面的最小间距不超过1 cm即为1；
  穿透也为1，并另存负距离供检查。使用训练对应的collision profile，无时间平滑。
- **实际标签**：每20 ms控制周期最后一个5 ms物理步，区域内任一link与椅子的净接触力
  模长大于1 N即为1。使用原生接触传感器的力历史，排除地面和自碰撞；reset清空力历史。
- **命令**：参考标签乘每回合固定的15维mask。重置时50%原始、25%随机关闭一个该片段
  确实接触过的区域、25%全部关闭。命令mask存入Replay，不依赖采样时环境的当前命令。

参考几何标签不是力真值，不用于监督WM的实际接触输出。原112通道几何触觉不参与此实验。

准备全部标签及椅子距离场：

```bash
.venv/bin/python tools/prepare_sitting_contacts.py \
  --split data/splits/sitting_back_references_seed0.json \
  --agent-json configs/sitting_contact.json --workers 2
```

输出位于 `data/contacts/sitting/`，包含逐帧标签、近距离/穿透诊断、距离场及 `summary.json`。
缓存绑定参考哈希、机器人碰撞几何、椅子碰撞文件、profile、分组、阈值和50 Hz时钟；
预检拒绝不匹配的缓存。修改标签参数后显式加 `--overwrite` 重建。

## Reference 查看器

```bash
.venv/bin/python tools/review_sitting_contacts.py \
  --split data/splits/sitting_back_references_seed0.json \
  --agent-json configs/sitting_contact.json --port 8087
```

打开 `http://127.0.0.1:8087`。界面支持文件/训练测试筛选、播放、逐帧、视角、透明度、
碰撞凸包线框、15区域颜色及时间线、近距离和穿透诊断。可以预览三类命令，原始几何标签
与命令目标分开显示。命令预览不改变reference姿态，也不代表已训练策略的响应。
远于标注阈值的距离按下界显示为 `>10 mm`，不冒充精确远距离；此类区域不绘制最近点。
离线标注固定使用libccd与小范围距离查询，避免大查询margin引入虚假零距离；
这不改变训练仿真的碰撞求解设置。

## 模型与梯度

| 接口 | 维度和含义 |
| --- | --- |
| 状态 | 99 = 原机器人/椅子84 + 实际接触15 |
| Replay context | 61 = 原物性45 + geometry ID 1 + 回合命令mask15 |
| Actor历史 | 10×117 = 10×(本体93 + 椅子位姿9 + 实际接触15) |
| 参考编码 | 10×(机器人73 + 未来接触15) = 880 → 原MLP → 32 |
| Actor输入 | 1170历史 + 32参考latent + 当前期望接触15 + geometry64 = 1281 |
| Actor输出 | 原29维关节动作 |
| WM输入 | 原224 + 当前实际/预测接触15 = 239；不读参考接触命令 |
| WM输出 | 82维物理增量 + 15维下一步接触logits = 97 |
| Critic输入 | 1281 = 原当前特征281 + 实际接触15 + 未来参考880 + 当前命令15 + 椅子未来参考90 |

Actor仍为2048/1024/512/256隐藏层，WM仍为2048/2048/2048，Critic仍为256/128。
接触信号绕过物理量RunningNorm，未来接触和当前接触命令也保持原单位。
WM物理增量沿用归一化MSE，接触用单独BCE，默认权重1。
真实Replay保存0/1，想象状态使用sigmoid概率；接触不作增量累加，也不在Actor梯度路径上
用0.5阈值离散化。阈值仅用于预测精度日志。

## 奖励

保留原六项机器人跟踪、椅子位姿跟踪、动作变化和关节限位项，新增：

$$
r_t=r_t^{\mathrm{original}}+0.02\,(4r_{\mathrm{match}}+3r_{\mathrm{distance}}).
$$

设当前目标为 $c_b$，实际0/1或想象概率为 $p_b$，则

$$
r_{\mathrm{match}}=\tfrac12\left[
\frac{\sum_b c_b p_b}{\sum_b c_b}
+\frac{\sum_b(1-c_b)(1-p_b)}{\sum_b(1-c_b)}\right].
$$

正或负集合为空时，对应得分按1处理。它是身体级二值适配，不保留ContactMimic的座面/椅背
语义部件匹配。距离项使用区域最小有符号距离 $d_b$：

$$
r_{\mathrm{distance}}=\frac1{15}\sum_b\left[
c_b\exp(-d_b^2/0.2^2)
-(1-c_b)\operatorname{clamp}\left(\frac{0.05-d_b}{0.05},0,1\right)\right].
$$

接触目标在表面附近得分最高，向内部继续穿透不会增加得分；OFF目标要求至少5 cm间隙。
距离来自当前预测姿态下的机器人碰撞表面采样和椅子距离场查询，不使用缓存的reference距离。
距离场由同一椅子CoACD凸块并集离线生成，默认体素1 cm，运行时三线性插值。
网格与机器人表面采样是近似，薄结构和采样间隙会产生误差；准确标签与运行时几何代理分开记录。
所有实际/想象奖励共用同一个张量函数，几何奖励梯度不使用detach回避错误。

## 训练、恢复与命令对比

先预检：

```bash
.venv/bin/python -m supermimic.scripts.train_sitting \
  --agent-json configs/sitting_contact.json --check
```

从头训练，使用现有完整网络和128环境/GPU设置：

```bash
.venv/bin/python -m supermimic.scripts.train_sitting \
  --agent-json configs/sitting_contact.json \
  --num-envs 128 --run-dir logs/sitting_contact_expert
```

配置默认10000次迭代，其中前500次只拟合WM；8步WM窗口、32步想象。运行目录记录split、
contact配置和训练参数。Contact checkpoint使用新schema，不隐式加载原84维状态的teacher。
续训必须保留相同接触定义和数据缓存：

```bash
.venv/bin/python -m supermimic.scripts.train_sitting \
  --agent-json configs/sitting_contact.json \
  --resume logs/sitting_contact_expert/model_10000.pt --iterations 1000
```

训练日志除原WM/Actor/Critic项外记录接触BCE、Brier误差、预测/目标阳性比例、precision、
recall与false-positive rate。应同时检查真实接触和预测，避免仅凭想象回报判断控制成功。

完成训练后，可以对同一reference、同一seed分别回放：

```bash
.venv/bin/python -m supermimic.scripts.play_policy \
  --checkpoint logs/sitting_contact_expert/model_10000.pt \
  --index 0 --contact-mode original

.venv/bin/python -m supermimic.scripts.play_policy \
  --checkpoint logs/sitting_contact_expert/model_10000.pt \
  --index 0 --contact-mode single_off --contact-off-group torso

.venv/bin/python -m supermimic.scripts.play_policy \
  --checkpoint logs/sitting_contact_expert/model_10000.pt \
  --index 0 --contact-mode all_off
```

原stable-contact success衡量承重坐姿，OFF命令可能有意不满足它，不能把该指标单独作为
接触可控性得分。需结合运动跟踪与对应命令下的实际接触进行比较。

## 本次验证范围（2026-12-02）

105条共26,145帧已生成并校验缓存；11条轨迹各抽5帧，标签与独立碰撞检测的1 cm判定一致。
其中81条至少出现一次超过2 cm的几何穿透，已在查看器标红，未自动修改reference。
原Sitting模型在关闭contact时与原参数/输出保持一致。接触目标隔离、四步WM反传、
CPU/CUDA距离查询及编译梯度检查通过。

在2把真实椅子、4个GPU环境、完整网络宽度下执行了3次训练迭代，覆盖WM、Actor和Critic更新，
并从checkpoint在新进程续训；另验证了torch.compile＋BF16更新和原生力历史。
冻结策略的all_off和single_off回放通过。验证使用缩小的batch/horizon，不代表128环境完整
训练的显存与吞吐已测，也不代表接触控制已收敛。临时脚本、日志和检查权重放在项目外的`/tmp/`。
