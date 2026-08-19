# MACURA / MBPO-DRPBS 会话交接摘要

更新时间：2026-07-26
项目根目录：`/root/data1/tzk/model_based/macura`

## 新会话使用说明

请先阅读本文件，再检查当前工作树和实际配置。不要假设工作树干净，不要使用
`git reset --hard`、`git checkout --` 等命令覆盖现有修改。`exp/` 中的实验数据和
未提交代码均可能属于用户。

用户经常粘贴“另一台服务器”的报错。除非用户明确要求，不要因为远端报错修改
当前服务器的系统、OpenGL、MuJoCo 或代理配置。

## 研究目标与当前算法

项目研究模型式强化学习中的模型 rollout 起点选择。基线是 MBPO，当前方法位于
`mbrl/algorithms/mbpo_drpbs.py`，支持三种起点策略：

- `uniform`：从完整真实 replay buffer 均匀选择，恢复原始 MBPO 逻辑。
- `recent`：从近期真实交互窗口选择 rollout 起点。
- `drpbs`：在近期窗口中依据 soft Bellman target / Bellman-shift 类评分进行优先选择，
  同时保留一部分 uniform seeds。

论文叙事的当前版本是：近期策略轨迹能够缓解模型 rollout 起点与当前策略之间的
分布失配，提升 sample efficiency；DRPBS 再利用 soft Bellman 信号从近期状态中选择
更有训练价值的起点，以提升效率与稳定性。这可以描述为向 off-policy MBPO 引入
on-policy-like recency bias，但不要直接声称算法已经变成 on-policy。

## Recent buffer 与 DRPBS 当前实现

配置文件：`mbrl/examples/conf/algorithm/mbpo_drpbs.yaml`

当前重要默认值：

```yaml
rollout_seed_selector: drpbs
drpbs:
  recent_buffer_capacity: 1000
  priority_ratio: 0.5
  score_warmup_model_updates: 5
  variance_floor: 1.0e-6
  priority_eps: 1.0e-3
  score_clip_quantile: 0.99
  use_next_obs_as_seed: true
  save_debug_npz: false
```

`recent_buffer_capacity` 已从旧的隐式 250-step 窗口改为可配置容量。实现使用同一个
`ReplayBuffer` 持续写入，容量满后自动覆盖最旧数据，因此是 FIFO。若配置为 `null`，
回退为 `freq_train_model`，通常是 250，以兼容旧实验。

近期 buffer 的 RNG 与 MBPO 主 replay buffer 分离，避免 DRPBS  bookkeeping 改变原始
MBPO 的随机数序列。相关测试位于：

- `tests/algorithms/test_mbpo_drpbs.py`
- `tests/algorithms/test_rollout_seed_selectors.py`

既有结论：Ant 上将窗口从 1000 增大到 5000 没有观察到明显改善，说明容量不是当前
主要瓶颈。扩大窗口不会改变 `priority_ratio=0.5`，也不会自动减弱排序偏置。如果
W5000 与 W1000 相同，应优先检查 score 区分度、priority ratio、rollout horizon 和
synthetic buffer retention，而不是继续扩大窗口。

## SAC 与环境探索方式

当前 override 配置使用：

```yaml
sac_policy: Gaussian
sac_automatic_entropy_tuning: true
```

因此 Actor 本身是高斯 SAC，更新中包含策略熵。`exploration_type_env=det` 不代表 Actor
变成 DeterministicPolicy，它只表示与真实环境交互时使用高斯策略的均值动作。

- `det`：真实环境使用策略均值动作。
- `white`：真实环境从当前高斯策略独立采样动作。
- `pink`：向高斯策略的重参数化采样传入时间相关的 pink-noise epsilon。

模型环境 rollout 由 `algorithm.sac_samples_action` 控制，当前通常为 `true`。

注意：多个 override 文件中的注释写着 target entropy “ignored”，但代码实际会在
`automatic_entropy_tuning=true` 且 target entropy 非 null 时采用配置值。该注释不正确。

## Humanoid 与 Ant 的实验结论

现有实验现象：

- Humanoid 中，recent/DRPBS 相比 MBPO 显示出明显 sample-efficiency 优势；DRPBS 曲线
  通常比纯 recent 更稳定。
- Humanoid 大约 140k 步后曾稳定在约 5300 左右。不能仅凭 plateau 判断算法失效，
  需要结合模型误差、策略熵、Q 值和 seed score 分布。
- Pink 条件下 Humanoid 的 MBPO 基线仍明显落后于当前方法。
- Ant 中 DRPBS 的领先不明显，W1000 与 W5000 接近。
- 曾出现 DRPBS 后期 reward 崩塌，但用户目前倾向将其视为偶然现象，论文主比较暂按
  约 250k 环境步处理。最终结论仍需至少 5 seeds 和显著性/置信区间支持。

Humanoid 与 Ant 并非只替换环境，它们的配置也不同：

| 项目 | Humanoid | Ant |
|---|---:|---:|
| observation dim | 45 | 27 |
| action dim（标准 XML） | 17 | 8 |
| dynamics hidden size | 400 | 200 |
| SAC hidden size | 2048 | 1024 |
| rollout schedule | `[20,300,1,25]` | `[20,100,1,25]` |
| synthetic buffer retention | 5 epochs | 1 epoch |
| configured target entropy | -10 | -1 |
| reset noise scale | 0.01 | 0.1 |
| alive/survival reward | 5 | 1 |

关键解释假设：

1. Ant 大约 100k 步就达到 rollout length 25，Humanoid 到 300k 才达到 25。Ant 可能在
   dynamics model 尚不可靠时过早承受长 rollout 的累积误差。
2. Humanoid 从频繁摔倒到稳定行走时会产生显著 policy-induced distribution shift，
   因此近期轨迹价值更大；Ant 的周期步态状态可能更同质，uniform seeds 已经足够。
3. Humanoid 保留 5 epochs 合成数据，Ant 只保留 1 epoch。Ant 的优先合成数据可能缺少
   时间多样性，50% priority bias 更容易过强。
4. Humanoid 的高维接触动力学会产生更明显的模型误差异质性，DRPBS 有更大的选择空间。
5. target entropy 实际生效。Ant 的 `-1` 相对 8 维动作非常低，真实策略轨迹可能更接近
   确定性并更同质；Humanoid 的 `-10` 保留了更多总熵。
6. 两个环境的 reset noise、reward scale、frame rate 和终止几何也不同，同样 1000 个
   recent steps 并不对应完全相同的行为时间尺度。

这些配置会影响“DRPBS 相对 MBPO 的提升幅度”，但如果同一环境内 MBPO 与 DRPBS 使用
相同 override，它们不构成直接的不公平对比。

## 建议的下一轮因果消融

每次只改一个因素，而且每个设置都同时跑 MBPO 和 DRPBS。比较 uplift：

```text
DRPBS reward - MBPO reward
```

推荐顺序：

1. Ant 使用慢 schedule：`[20,300,1,25]`。
2. Ant 设置 `num_epochs_to_retain_sac_buffer=5`。
3. Ant 设置 `priority_ratio=0.25`。
4. Ant 使用合理 target entropy，例如 `-8` 或 `null` 让代码按动作维度自动设置。
5. 成对测试较短 rollout horizon，判断长 rollout 累积误差。
6. Humanoid 反向使用 Ant 的 schedule 或 retention=1，观察 DRPBS uplift 是否缩小。
7. 记录 selected/uniform seed 的模型不确定度、模型终止率、score top-bottom gap 和
   score coefficient of variation，直接验证 DRPBS 是否真的有区分度。

筛选阶段可先 150k、单 seed；确定设置后应跑约 250k、至少 5 seeds。

相似环境推荐：

- `Walker2d-v4`：现有框架已经支持，任务包含直立、平衡、摔倒终止和向前运动，是最
  方便的结构验证。但当前 Walker override 的 rollout length 固定为 1，不能直接当作
  Humanoid-like 配置，建议额外建立慢 schedule / retain=5 版本。
- `Hopper-v4`：同样对平衡与终止敏感，但维度更低，可作为简单对照。
- `HumanoidStandup-v4`：相同身体结构、不同任务目标，适合区分“Humanoid 动力学”与
  “前进奖励”效应，需要新增或适配 override。
- DMControl humanoid stand/walk/run：适合验证跨实现泛化，当前项目有 DMC 入口，但运行前
  需要检查环境版本、reward/termination 配置兼容性。

## 实验目录和绘图

当前 Hydra 单次运行目录：

```text
exp/<algorithm>/<experiment_name>/<run_id>/<environment>/seed_<seed>/<date>/<time>
```

`run_id` 默认来自：

```yaml
run_id: ${oc.env:RUN_ID,local}
```

多服务器运行时为每台服务器设置不同 `RUN_ID`，例如 `A6000`、`V100`。服务器和 seed
目录用于唯一标识 run，但绘图发现函数不会把它们当作筛选条件。

绘图实现：

- `plot/training_curves.py`
- `plot/training_curves.ipynb`

`discover_result_files()` 按 algorithm、environment、experiment 搜索，experiment 层用于
区分 exploration/实验配置；更深层的 server/run-id 与 seed 会一起被发现。每个 CSV
作为独立 run。绘图支持 rolling/EMA smooth、跨 seed std 阴影，并且默认每个算法显示到
自己的最大 env step；只有显式 `common_horizon=True` 才截断到共同区间。

如果相同 seed 有失败重跑，递归发现可能把 retry 当成额外 seed。此时应显式传入文件列表
或先去重，避免伪造样本量。

## W&B 当前接入状态

W&B 已接在公共 Logger 层，不需要分别修改每个算法：

```text
algorithm -> Logger -> CSV -> log_metrics() -> W&B
```

相关文件：

- `mbrl/examples/main.py`：在算法启动外层创建/结束 `wandb_session`。
- `mbrl/util/wandb_support.py`：`wandb.init()`、active run、metric namespace 和 finish。
- `mbrl/util/logger.py`：每次 CSV dump 后把同一行镜像到 W&B。
- `mbrl/examples/conf/main.yaml`：W&B 命名和启用配置。
- `tests/test_wandb_support.py`：fake W&B 测试，不访问网络。

当前实际 `main.yaml` 是：

```yaml
wandb:
  enabled: True
  entity: null
  project: MBRL-${overrides.env}
  group: ${algorithm.name}_${experiment_name}
  name: ${algorithm.name}_seed_${seed}_${run_id}
  job_type: ${algorithm.name}
  mode: online
```

因此例如 Ant 项目名是 `MBRL-ant_truncated_obs`。当前 run name 仍带 algorithm 前缀；如果
严格要求“只使用 seed+server_name”，还需要改为类似：

```yaml
name: seed_${seed}_${run_id}
```

当前 `enabled: True` 意味着网络不可达时，`wandb.init()` 会在训练开始前超时并终止任务。
尚未实现自动 online-to-offline fallback。必要时命令行覆盖：

```bash
wandb.enabled=false
```

或：

```bash
wandb.mode=offline
```

W&B 指标轴被分开定义，避免不同频率的日志共用全局 step：

```text
results/*     -> results/env_step
drpbs/*       -> drpbs/env_step
train/*       -> train/step（SAC update）
model_train/* -> model_train/iteration
eval/*        -> eval/step
```

只有经过公共 Logger 的数据会上传。print、进度条、checkpoint、NPZ、视频和 replay buffer
不会自动上传为 W&B artifact。

### W&B 认证与代理

API key 绑定 W&B 用户，不绑定服务器、Conda 环境或 project。同一 Linux 用户的 Conda
环境通常共享 `~/.netrc`。无需执行持久化 `wandb login`，可以仅给训练进程传入：

```bash
WANDB_API_KEY="<secret>" python -m mbrl.examples.main ... wandb.enabled=true
```

不要把真实 key 写入本文件、Git 或输出日志。`entity` 不是必须项；省略时使用 API key
账号的默认 entity。API key 负责认证，entity 决定个人/团队空间，project 决定空间中的
项目。

另一台服务器曾通过本地代理和 VS Code Remote-SSH 建立反向隧道：

```sshconfig
RemoteForward 7890 127.0.0.1:7890
```

远端 `ss -lnt | grep 7890` 已显示监听。远端 shell/script 需要明确导出：

```bash
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export http_proxy=$HTTP_PROXY
export https_proxy=$HTTPS_PROXY
unset ALL_PROXY all_proxy
export NO_PROXY=localhost,127.0.0.1
export no_proxy=$NO_PROXY
```

`curl` 成功但 W&B core 超时时，应检查 shell 脚本内是否覆盖/清空代理，以及大小写代理
变量是否指向不同端口。SSH/VS Code Remote 连接断开后，RemoteForward 通常也会消失。

## 本会话涉及的代码文件

W&B 接入相关：

- `.gitignore`：忽略 `exp/**/wandb/` 本地缓存。
- `mbrl/examples/conf/main.yaml`
- `mbrl/examples/main.py`
- `mbrl/util/logger.py`
- `mbrl/util/wandb_support.py`（新增）
- `mbrl/third_party/pytorch_sac_pranz24/sac.py`：移除未使用的直接 `import wandb`。
- `tests/test_wandb_support.py`（新增）
- `mbrl/examples/conf/overrides/mbpo_ant.yaml`：修复首行缺少 `#` 导致的 YAML 解析错误。

Recent buffer / DRPBS 相关：

- `mbrl/algorithms/mbpo_drpbs.py`
- `mbrl/examples/conf/algorithm/mbpo_drpbs.yaml`
- `tests/algorithms/test_mbpo_drpbs.py`

绘图相关：

- `plot/training_curves.py`
- `plot/training_curves.ipynb`

环境文件也有用户修改或新增：

- `environment_pgr.yaml`
- `environment_v100.yaml`
- `README_ENVIRONMENT.md`

不要假设上述所有改动都已经提交，也不要把它们归因于单一 commit。

## 测试状态

W&B 专项测试和 training progress 测试曾干净通过：

```text
5 passed
```

实际 W&B 0.19 disabled-mode smoke test通过。完整测试曾显示：

```text
24 passed
```

但 Python 进程在测试结束后的 MuJoCo native teardown 阶段出现：

```text
free(): invalid pointer
```

并以 134 退出。测试断言本身通过，但不能把该次完整命令报告为干净的 exit code 0；这更像
本地 MuJoCo/mujoco-py native teardown 问题，与 W&B 专项逻辑无直接关系。

## Git 与工作树注意事项

当前工作树包含大量已修改、已删除和未跟踪的实验文件。它们是用户整理实验目录后的状态。
不要擅自恢复被删除的旧 `experiment_name` 目录，也不要删除新目录。

多服务器推荐方式是：各服务器使用独立实验分支或至少独立 `RUN_ID`，提交自己的实验数据，
再在汇总分支中 merge。Git 阻止切换分支并提示 “local changes would be overwritten” 并不表示
Git 检测到训练进程；它只表示工作树文件会被目标分支覆盖，需要先 commit 或 stash。

## 当前未完成或需确认的事项

1. 用成对 MBPO/DRPBS 消融确认 Humanoid 优势究竟来自任务特征还是 schedule/retention/entropy。
2. 为 Ant 检查 DRPBS score 区分度，而不是继续盲目增大 recent buffer。
3. Walker 实验虽已开始规划，但当前 horizon=1，不足以直接复现 Humanoid 条件。
4. W&B 默认目前为 enabled，网络不稳定时可能阻塞训练；是否改回默认关闭或加入自动 offline
   fallback 尚未决定。
5. W&B run name 当前是 `algorithm_seed_server`，与“严格只用 seed+server”仍有一个前缀差异。
6. Hydra 仍会警告未显式指定 `version_base`，override 文件仍使用旧的 `# @package _group_`。
   这些 warning 不是 W&B timeout 的原因，但后续可单独升级配置格式。
7. 论文结论仍需多 seed、AUC/最终性能、置信区间和显著性检验，不能只凭单条曲线宣称领先。
