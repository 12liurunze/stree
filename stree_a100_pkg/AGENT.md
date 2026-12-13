# AGENT.md — 8×A100 上测 ST-Tree（采样主干树）的吞吐与接受长度：Qwen3.5-35B-A3B（MTP 投机采样），并发 1–256

本文件写给在 A100 机器上执行实验的 AI 助手或工程师。请按顺序执行，每一步把要求记录的内容写进 `results/`，最后运行 `scripts/pack_results.sh` 打包。

## 0. 背景与要测什么

目标模型自带 MTP 头作为 drafter（SGLang 里叫 `NEXTN`）。每轮 drafter 向前走 n 步，目标模型一次前向验证 n 个草稿 token（加根节点共 n+1 个位置）。所有方法在同一个 n 下验证预算相同：`--speculative-num-steps n --speculative-num-draft-tokens n+1`，只有树宽 topk 因方法而异。所有方法都**无损**：输出分布与目标模型直接采样一致。

**要得到的数据：每个子集（SpecBench 的 7 个子集）、每个并发（1 到 256）、每个方法的吞吐（tok/s）和接受长度（每轮验证输出的 token 数）。** 温度取 1.0 和 0.6，每个格子 3 遍。

比较 6 个方法（代码里的代号 → 完整名称）：

| 代号 | 完整名称 | 草稿形状（topk） | 验证方式 |
|---|---|---|---|
| `ar` | 自回归解码（AR，不投机） | — | — |
| `chain` | 链式（Chain，贪心匹配） | 1 | 目标采样后逐 token 精确匹配 |
| `chainrs` | 链式 + 拒绝采样（ChainRS） | 1 | 标准投机采样（`--speculative-use-rejection-sampling`） |
| `tree` | EAGLE-2 树（K=2） | 2 | 目标采样后在树上查找；宽度与 RheoSampling、ST-Tree 相同 |
| `rheo` | RheoSampling（K=2，GTV 验证） | 2 | `--speculative-rheo-m 1 --speculative-rheo-verify traversal` |
| `sttree` | **ST-Tree（K=2，L=4，GTV 验证）**（本文方法） | 2 | `--speculative-rheo-m 0 --speculative-rheo-verify traversal`，环境变量 `HEDGE_L=4` |

可选方法（`--methods` 里手动加）：`tree_k4`（EAGLE-2 树 K=4，SGLang 默认宽度）、`sttree_tok`（K=2，逐 token 验证）、`sttree_k4`（K=4，逐 token 验证）。树类方法默认统一取 K=2，保证三者的 drafter 开销和宽度一致；如果还想和 SGLang 默认的 K=4 对比，加 `--methods ar,chain,chainrs,tree,tree_k4,rheo,sttree`。

ST-Tree 做法：在树的前 L 步里，一条从温度调节后的 drafter 分布采样得到的路径（主干）一定保留，不参与剪枝；其余预算按 EAGLE-2 的规则分给确定性节点。验证时主干节点先按投机采样规则检验采样子节点，被拒后从残差分布抽出的 token 若是确定性兄弟节点则继续。代码里这套逻辑叫 hedge / rheo（早期命名），论文里叫 ST-Tree。

所有方法都跑在同一个打过补丁的 sglang 1.0.0（`runtime/`）上；不加相关参数时走原生代码路径。

## 1. 目录

```
patches/sglang-1.0.0_stree.patch   对 sglang 1.0.0 的补丁（11 个文件，其中 rheo_utils.py 为新增，含 CUDA 内核，运行时 JIT 编译）
overlay/sglang/...                 打补丁后的完整文件（用于核对）
setup/install_env.sh               建 venv、装 sglang 1.0.0、生成 runtime/、写 setup/cuda_home.sh
scripts/env.sh                     统一路径配置（MODEL_4B、MODEL_35B、DATA、RUNTIME 等，可用环境变量覆盖）
scripts/run_job.sh                 单个任务：起服务 → 按并发、按子集压测 → 关服务
scripts/scheduler.py               按阶段把任务分配到空闲 GPU 组，失败自动重试，可断点续跑
scripts/bench_conc.py              压测客户端（每个子集单独测，见第 4 节）
scripts/summarize.py               汇总成 markdown（各子集吞吐、接受长度、ST-Tree 相对各基线）
scripts/budget_summary.py          跨 n 对比（只在跑了多个 n 时用）
scripts/collect_env.sh             记录硬件/软件环境
scripts/pack_results.sh            打包 results/ 和 runs/
tests/test_kernels.sh              内核级无损检验（卡方）
tests/lossless.sh                  端到端无损检验（卡方，对比不做投机的直接采样；含 ST-Tree）
data/specbench.jsonl               SpecBench 644 条，7 个子集（humaneval 164，其余各 80）
```

## 2. 环境

1. 要求：Linux x86_64，Python 3.11，NVIDIA 驱动 **≥ 580**（sglang 1.0.0 在 PyPI 上依赖 torch 2.14.1+cu130，需要 CUDA 13.0 驱动）。先运行 `nvidia-smi` 看驱动版本和显存（假定为 A100 80GB）。
2. 安装：
   ```bash
   bash setup/install_env.sh
   ```
   - 需要镜像时：`PIP_INDEX_URL=<镜像> TORCH_FIND_LINKS=<torch wheel 目录> bash setup/install_env.sh`。
   - 脚本会安装 `nvidia-cuda-nvcc/crt/nvvm==13.0.88` 作为 JIT 编译器，并把 `CUDA_HOME` 写进 `setup/cuda_home.sh`。不要使用 13.5 版本的 nvcc（会导致 flashinfer JIT 的 CCCL 头文件检查失败）。也不要用系统 12.x 的 nvcc 编译 cu130 的 torch 扩展（会报 `--compress-mode` 错误）。
   - 如果驱动低于 580：改装 torch 2.14.1 的 cu12x 版本，让 sglang 1.0.0 使用这个 torch（`pip install sglang==1.0.0 --no-deps` 后补齐依赖），并把 `setup/cuda_home.sh` 指向与 torch CUDA 版本相同的本地 toolkit。在 `results/notes.md` 里记录你做了哪些改动。
   - 脚本最后会把补丁打到 stock sglang 的副本上，并逐个文件和 `overlay/` 核对，失败会退出。**不要修改 `runtime/` 里的代码**；如果必须改，记录 diff。
3. 模型（自行下载，放到 `models/` 下，或用 `MODEL_4B=` / `MODEL_35B=` 指定路径）：
   - `Qwen/Qwen3.5-35B-A3B`（含 MTP 权重，约 67–72 GB）：主实验。
   - `Qwen/Qwen3.5-4B`（含 MTP 权重）：只用于环境自检和 4B 的无损检验。
4. 第一次启动服务时会 JIT 编译 flashinfer 和 CUDA 扩展：首个请求大约等 40 秒，扩展编译约 1–2 分钟。**不要让两个服务同时首次编译同一个算子**。调度器默认每隔 60 秒才启动下一个服务；`tests/test_kernels.sh` 会先把扩展编译好。
5. 记录环境：`bash scripts/collect_env.sh`，生成 `results/env.txt`。

## 3. 几张卡能跑到并发 256：4 张

35B-A3B 参数：40 层，其中 30 层是 GDN（Gated DeltaNet）、10 层是注意力；256 个专家，每次激活 8 个。显存主要由三部分构成：

- **权重**：bf16 约 67 GB（含 MTP 头约 72 GB）。
- **GDN 递推状态**：每个请求都要保存，并且包含 n+1 份验证中间状态。按配置推算，每层每份 2 MB，30 层 × 2 MB × (1 + 8 份中间状态) ≈ **0.57 GB/请求（fp32 状态）**，bf16 状态约 0.29 GB（`--mamba-ssm-dtype bfloat16`）。这是按模型配置得到的估算值，以冒烟测试的实际显存为准。
- **KV cache**：只有 10 层注意力，每 token 约 20 KB，并发 256 时约 6 GB，可以忽略。

| 阶段 | 每个任务用几张卡 | 部署 | 并发 | 8 卡同时跑几个任务 | 说明 |
|---|---|---|---|---|---|
| `35b_dp4` | 4 | TP4 + attention DP4 + EP4 + dp lm_head | 1,4,8,16,32,64,128,256 | 2 | **主实验。** 4 张够跑到 256 |
| `35b_tp4` | 4 | 纯 TP4 | 同上 | 2 | 备用。`35b_dp4` 起不来或 OOM 时改用 |
| `35b_dp8` | 8 | TP8 + attention DP8 + EP8 | 128,256,384,512 | 1 | 可选，只有要测 256 以上才需要 |
| `4b_tp1` | 1 | 单卡 | 4,16,32,48,64 | 8 | 环境自检，不是主实验 |

估算：`35b_dp4` 在并发 256 时每个 attention-DP rank 承担 64 个请求，状态约 64 × 0.57 ≈ 36 GB，加每卡权重约 20 GB（专家 4 路切分），共约 56 GB，低于 80 GB × 0.88 = 70 GB 的预算。2 张卡放不下：TP2/DP2 每 rank 128 个请求（约 73 GB 状态）加每卡约 36 GB 权重，超出预算；即使用 bf16 状态也只勉强到 128。因此 **8 张卡的用法是 2 组 4 卡并行跑两个任务**（调度器会自动把 8 张卡分成 2 组）。

## 4. 吞吐怎么测（每个子集单独实测，子集内重复题目）

对每个并发 C，`bench_conc.py` 依次进行：

1. 先发 C 个请求预热。
2. **每个子集单独跑一轮**：只把该子集自己的题目放进并发为 C 的请求池。题目数不足 `MINF × C`（默认 `MINF=4`）时，**只在该子集内部**重复题目，直到总请求数 ≥ 4C，使每个并发槽在整段测量里都满载。
3. 不测全部题目混在一起的总吞吐。

每个子集在各并发下的重复次数和请求数（HumanEval 164 题，其余 6 个子集各 80 题）：

| 并发 C | HumanEval 重复 × 请求数 | 其余子集 重复 × 请求数 |
|---|---|---|
| 1 / 4 / 8 / 16 | 1 × 164 | 1 × 80 |
| 32 | 1 × 164 | 2 × 160 |
| 64 | 2 × 328 | 4 × 320 |
| 128 | 4 × 656 | 7 × 560 |
| 256 | 7 × 1148 | 13 × 1040 |
| 384（`35b_dp8`） | 10 × 1640 | 20 × 1600 |
| 512（`35b_dp8`） | 13 × 2132 | 26 × 2080 |

每一轮输出一行：`CONC <C> SUB <子集> reqs .. tokens .. verify .. acc_len .. wall .. throughput .. steady .. steady_s .. mean_lat ..`。

- `acc_len` = 总 token 数 / 总验证轮数（AR 恒为 1）。
- `throughput` = 总 token 数 / 总耗时，末尾请求逐渐收尾的时间也算在内。
- `steady` = 队列还没发空（所有 C 个槽都满载）期间生成的 token 数 / 这段时长。**这是主指标**，`summarize.py` 默认用它；`METRIC=throughput` 可以换成墙钟吞吐。
- 如果想要更稳的高并发数字，可以把 `MINF` 调大（如 `MINF=8`），代价是时间翻倍。**所有方法、所有并发必须用同一个 `MINF`。**

逐条请求的数据（token 数、验证轮数、起止时间、生成文本）保存在 `runs/<目录>/<任务名>/conc_<C>_<子集>.jsonl`。

## 5. 实验步骤（按顺序；每一步通过后再做下一步）

下面所有命令都在仓库根目录执行。长任务请用 `nohup ... &` 或 tmux 后台运行，日志在 `runs/<阶段>_n<n>/scheduler.log`。中断后重新运行同一条命令即可续跑。

### 5.1 正确性

```bash
GPU=0 bash tests/test_kernels.sh 2>&1 | tee results/test_kernels.txt         # 约 5 分钟
GPU=0 bash tests/lossless.sh 2>&1 | tee results/lossless_4b.txt               # 4B，约 30–60 分钟
MODEL=$MODEL_35B TP=4 GPU=0,1,2,3 TAG=_35b EXTRA_ARGS="--attn-dp-size 4 --ep-size 4 --enable-dp-lm-head" \
  bash tests/lossless.sh 2>&1 | tee results/lossless_35b.txt                  # 35B，端到端
```

- 内核检验：p 值不应系统性地 < 0.01；如果出现 < 1e-4，**停下**并报告。该检验覆盖采样与验证内核；主干（`HEDGE_L`）的无损性由端到端检验覆盖。
- 端到端检验：`ref_b`（第二次直接采样）给出两次运行之间的噪声水平。`chainrs`、`rheo`、`sttree_tok`、`sttree`、`sttree_k4` 的 `#p<0.01` 个数和 Fisher 合并 p 值应与 `ref_b` 处于同一水平。

### 5.2 冒烟测试与多卡一致性（n=7）

```bash
python scripts/scheduler.py --phase 4b_tp1 --n 7 --smoke                      # 环境自检，对照第 7 节的 4B 参考接受长度
python scripts/scheduler.py --phase 35b_dp4 --n 7 --tpcheck                   # 多卡一致性
python scripts/scheduler.py --phase 35b_dp4 --n 7 --smoke                     # 并发 1 和 256 各跑一遍，检查能否放下
grep -a "mismatch_rounds" runs/35b_dp4_n7_tpcheck/*/server.log | tail -20
```

检查：

- **tpcheck**：所有 `[rheo-tp]` 行都必须是 `mismatch_rounds 0`。不为 0 就**不要跑这个阶段**，把 `by_part {...}` 记录下来并报告，改用 `35b_tp4` 再检查一次。
- **smoke**：每个任务的每个并发都要有 `CONC_DONE`。服务挂掉的话看 `runs/35b_dp4_n7_smoke/<任务名>/server.log` 末尾，通常是 OOM。
- **接受长度是否正常**：4B 各子集接受长度应与第 7 节相近（±0.1）。35B 在 A6000 冒烟测试中（T=1.0）的参考值：ChainRS 3.83、RheoSampling（K=2）4.18。差得多说明环境有问题，停下并报告。
- **OOM 处理顺序**：
  1. 先降 `MAXTOK`（默认 `MAXRUN×1200`）。
  2. 再调 `MEMF`（默认 0.88）。
  3. 还不行，改用 `--phase 35b_tp4`（GDN 状态按 TP 切分，每卡更省）。
  4. 仍不行，把最高并发去掉（`--conc` 少写一档）。
  5. 某个方法在某个并发下单独放不下（`chainrs` 在高并发最容易，因为它保存全词表草稿概率和 post-verify CUDA graph）时，只把这一格标为"显存不足"，**不要只给某个方法调参**。

  最终每个阶段实际用的 `--conc` / `MAXTOK` / `MEMF` 写进 notes。
- 记录最高并发下的显存峰值：`nvidia-smi --query-gpu=index,memory.used --format=csv -l 5`。

### 5.3 正式实验（主配置 n=7）

**先让每个方法都有 1 遍结果，再补齐到 3 遍。** 这样即使中途停下，每个格子也都有数据。已完成的任务会被自动跳过。

```bash
for reps in 1 3; do
  python scripts/scheduler.py --phase 35b_dp4 --n 7 --reps $reps
done
```

- 矩阵：6 个方法 × 2 个温度（1.0、0.6）× 3 遍 = 36 个任务；输出目录 `runs/35b_dp4_n7/`，任务名 `35b_dp4_n7_<方法>_T10|T06_r<遍>`。
- 8 张卡会自动分成 2 组 4 卡，同时跑 2 个任务。
- 想重跑某个方法或温度：`--methods sttree,rheo --temps 1.0`。
- 如果冒烟测试后调整了 `--conc` 或环境变量，所有后续命令都要带同样的设置。

### 5.4 补充实验（时间允许再做，按优先级）

1. **较小的验证预算 n=4**：论文在 bf16 状态、高并发下发现 n=3–4 的吞吐比 n=7 高。命令与 5.3 相同，只把 `--n 7` 改成 `--n 4`（目录 `runs/35b_dp4_n4/`）。完成后 `python scripts/budget_summary.py > results/n_compare.md` 汇总最优 n。
2. **ReplaySSM（实验性）**：给所有投机方法加 `--enable-linear-replayssm-spec`，AR 加 `--enable-linear-replayssm`，只保存被验证 token 的输入、提交时折叠进递推状态。命令加 `--rss`（目录 `runs/35b_dp4_n7_rss/`）。该功能在 4B 上验证过，在 35B/多卡上没有验证过；先做 `--smoke --rss`，起不来就记录现象，不用继续。
3. **GDN 状态用 bf16**：`EXTRA_ARGS="--mamba-ssm-dtype bfloat16"` 前缀运行同一命令，并把结果目录区分开（设 `RUNS=$PWD/runs_bf16`）。
4. **并发 384、512**：`35b_dp8` 阶段（占满 8 张卡，同一时间只能跑一个任务）。

### 5.5 汇总与打包

```bash
python scripts/summarize.py > results/summary.md                          # 每个子集的吞吐、接受长度，ST-Tree 相对各基线
METRIC=throughput python scripts/summarize.py > results/summary_wall.md
bash scripts/pack_results.sh
```

## 6. 必须记录的内容（写进 `results/notes.md`）

1. **环境**：`results/env.txt` 由脚本生成。另外手写：GPU 型号（40/80GB，SXM/PCIe）、NVLink 拓扑（`nvidia-smi topo -m` 的要点）、驱动版本、相对 `install_env.sh` 的任何偏离。
2. **正确性**：`results/test_kernels.txt`、`results/lossless_4b.txt`、`results/lossless_35b.txt`（含 `ref_b` 对照）、tpcheck 的 `mismatch_rounds` 行。
3. **吞吐与接受长度**：`results/summary.md`（稳态吞吐）和 `results/summary_wall.md`（墙钟吞吐）。每个温度 × 并发下 7 个子集的吞吐（3 遍均值±标准差）和接受长度。
4. **原始数据**：保留在 `runs/` 里，打包时一并带上。
5. **每个阶段的实际设置**：`--conc`、`MAXRUN`、`MAXTOK`、`MEMF`、`MINF`、跑了几遍，以及与默认值不同的原因。
6. **失败与偏离**：哪些格子 OOM，哪些任务重试过（`scheduler.log` 里的 `FAILED` 行），GPU 是否被其他任务占用过。
7. **显存**：最高并发下每张卡的显存峰值，以及与第 3 节估算（每请求 0.57 GB）的对比。
8. **结论**（对 T=1.0 和 T=0.6 分别写）：
   - 各并发下 ST-Tree 相对最快的 Chain/ChainRS/EAGLE-2 树（K=2）快或慢多少，7 个子集上是否一致；
   - ST-Tree 相对 RheoSampling 的差距；
   - ST-Tree 相对 AR 的差距，以及在哪个并发区间投机开始不如 AR（如果存在）；
   - 接受长度相对 EAGLE-2 树的提升（各子集）。

## 7. 4B 参考接受长度（A6000，单卡，并发 1，Qwen3.5-4B）

接受长度与硬件基本无关，可用来检查环境是否正确：A100 上 4B 的各子集接受长度应与下表相近（一般相差 ±0.1 以内，翻译子集波动更大）。表中为 EAGLE-2 树（K=4）和 ST-Tree（K=2，L=4，GTV）。

| 子集 | T=1.0 EAGLE-2 树 | T=1.0 ST-Tree | T=0.6 EAGLE-2 树 | T=0.6 ST-Tree |
|---|---|---|---|---|
| HumanEval | 4.50 | 4.62 | 4.97 | 5.02 |
| 数学推理 | 4.83 | 5.09 | 5.19 | 5.26 |
| MT-Bench | 3.25 | 3.58 | 3.61 | 3.64 |
| 问答 | 2.68 | 3.01 | 3.11 | 3.21 |
| 检索增强生成 | 3.45 | 3.69 | 3.89 | 4.03 |
| 摘要 | 3.04 | 3.26 | 3.41 | 3.45 |
| 翻译 | 3.33 | 3.48 | 3.67 | 3.55 |

4B 在 A6000 上的参考吞吐（tok/s，混合全部子集，fp32 状态，T=1.0，并发 4/16/32/48）：ST-Tree 381/971/1252/1341，ChainRS 356/892/1163/1268，Chain 332/851/1128/1214，EAGLE-2 树（K=4）341/836/1055/1100。本实验按子集单独测吞吐，口径不同，不能直接对比。

## 8. 时间估计

- 每个任务（一个方法、一个温度、一遍，并发 1–256 全部做完）约 0.7–1.5 小时：并发 1 要串行跑 644 个请求，高并发要跑 7 个子集 × 约 1000 个请求。
- 主配置 n=7：36 个任务，2 组 4 卡并行，每个任务约 1 小时，合计约 **18 小时**；只跑 1 遍约 6 小时。
- n=4、`--rss` 各再加一份同样的时间。这是估计值，以冒烟测试的实际耗时为准；`35b_dp4` 冒烟后用实际每个任务的耗时更新这里。

## 9. 注意事项

- 用 `pkill -f "<模式>"` 杀进程时要小心：如果命令本身在 ssh 的命令行里，可能把自己的 shell 也杀掉。建议用 `kill -- -<进程组>`，`run_job.sh` 里就是这么做的。
- sglang 1.0 已删除 `--disable-cuda-graph` 和 `--enable-dp-attention`，分别改用 `--disable-decode-cuda-graph --disable-prefill-cuda-graph` 和 `--attn-dp-size`。
- 不要使用 `--speculative-token-map`（截断词表）。它对所有方法有同样的加速效果，不属于本实验的比较范围。
- 所有方法必须在同一 runtime、同一参数（除方法相关参数外）下对比。
- 不要修改补丁里的算法代码。遇到问题记录现象和日志，回报即可。
- 草稿缓冲上限 `RHEO_MAX_ROWS=4096`（在 `env.sh` 里）要满足"每个 rank 上的并发 × topk ≤ 4096"；`35b_dp8` 的 512 并发（每 rank 64 × topk 4）不需要调整。
- 日志里出现 `[rheo]` 前缀的行是 ST-Tree / RheoSampling 内核的统计，不是错误。
