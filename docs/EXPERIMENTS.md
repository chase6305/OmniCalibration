# 实验入口与证据索引

所有实验均为合成数据。估计器不读取评分真值；源码快照和逐案例记录在 `outputs/`，紧凑统计与图在 `docs/`。主评估与开发调参分开保存，不把开发种子补入新种子统计。

| 目的 | 计划 | 规模 | 结果目录（相对仓库） |
|---|---|---:|---|
| [模型复用与重复标定](MODEL_REUSE.md) | 保存的八帧观测、三组可见表面案例 | 回放 78 对，整批计时 6 对 | `outputs/icp_gate_20261215/asset_study` |
| [提前查询图像缓存](MODEL_REUSE.md#image-cache-hits) | 三组八帧图像、五组双臂案例 | 全命中 12 对，无缓存 21 对，整批计时 6 对 | `outputs/icp_gate_20261215/pose_study` |
| [两种缓存联合回归](MODEL_REUSE.md#regression-checks) | `benchmark_throughput.json`、`benchmark_final.json`、`benchmark_budget_v032.json` | 原生 360 例，其中 56 例另用 R 树复核 | `outputs/icp_gate_20261215/pose_study/batch*` |
| [精确 ICP 双后端回归](ICP_SEARCH.md) | `configs/benchmark_throughput.json` | 每个后端 56 | `outputs/icp_gate_20261215/{candidate56,fallback56}` |
| [原生后端历史回归](ICP_SEARCH.md#additional-historical-comparisons) | `configs/benchmark_final.json`、`configs/benchmark_budget_v032.json` | 240 和 64 | `outputs/icp_gate_20261215/{candidate240,candidate64}` |
| [交替回放和无缓存渲染](results/icp_acceleration.json) | `scripts/benchmark_{replay,render}.py` | 回放 114 对，渲染 12 对 | `outputs/icp_gate_20261215` |
| [首轮 R 树版本交替回放计时](results/icp_search.json) | `scripts/benchmark_replay.py` | 18 对 | `outputs/replay_20261215` |
| v0.3.2 预算与异常后续验证 | `configs/benchmark_budget_v032.json` | 64 | `outputs/budget_v032_complete` |
| v0.3.1 续算独立验证 | `configs/benchmark_continuation_final_v031.json` | 28 | `outputs/continuation_final_complete` |
| v0.3.1 历史未稳定案例成对对照 | `configs/benchmark_continuation_paired_v031.json` | 4 | `outputs/continuation_paired_complete` |
| v0.2.3 历史评估 | `configs/benchmark_final_v023.json` | 220 | `outputs/final_v023` |
| v0.3.0 冻结新种子评估 | `configs/benchmark_final.json` | 400 | `outputs/final_v030` |
| 编码器缩步开发对照 | `configs/benchmark_round2_convergence.json` | 12 | `outputs/round2/convergence_ablation` |
| 深度尺度开发对照 | `configs/benchmark_round2_scale_development.json` | 40 | `outputs/round2/scale_development` |
| 光轴噪声开发对照 | `configs/benchmark_round2_noise_v2.json` | 24 | `outputs/round2/noise_development_v2` |
| 距离平方噪声参数开发 | `configs/benchmark_round2_quadratic_followup.json` | 24 | `outputs/round2/quadratic_development` |
| 距离平方噪声独立后续验证 | `configs/benchmark_round2_quadratic_holdout.json` | 60 | `outputs/round2/quadratic_holdout_complete` |
| 成对帧数预算对照 | `configs/benchmark_round2_selection.json` | 120 | `outputs/round2/selection_complete` |
| 点数预算与共享编码器协方差 | `configs/benchmark_round2_point_budget.json` | 48 | `outputs/round2/point_budget_complete` |
| 单/双臂无参考退化 | `configs/benchmark_round2_gauges.json` | 30 | `outputs/round2/gauges_complete` |
| 独立右臂、已知/未知相机 | `configs/benchmark_round2_standalone_right.json` | 40 | `outputs/round2/right_standalone_complete` |
| 较大相机初值压力开发 | `configs/benchmark_round2_initialization.json` | 12 条记录 | `outputs/round2/initialization_development` |

计时行列出成对测量次数，其余规模表示计划的唯一 `(场景, seed)` 数，含不接受结果和异常。大初值开发有 10 次返回估计、2 次在单例运行超过 20 分钟后停止；停止记录不是成功完成的估计。两个 30mm/3° 案例随后使用冻结 v0.3.0 单独重放，见 `outputs/round2/initial_v030_30mm`，不能将其替换到旧版开发统计中。

## 运行与审计

各版本的记录对应各自冻结源码，不能混合统计；当前代码重跑旧计划需要新目录。
v0.3.2 的 64 次结果见 [预算验证](BUDGET_v032.md)，v0.3.1 的续算对照见
[续算验证](CONTINUATION_v031.md)。v0.3.0 的主评估与补充记录仍保持独立。

```bash
# 从仓库根目录运行。资产路径改变时可加 --asset-root。
.venv/bin/python scripts/benchmark.py \
  --plan configs/benchmark_final.json --output outputs/recheck_v030 --resume

# 多进程可将同一计划的种子拆到不同输出目录，之后合并。
.venv/bin/python scripts/merge_benchmarks.py outputs/batch1 outputs/batch2 \
  --output outputs/merged --require-complete

.venv/bin/python scripts/audit_results.py outputs/merged
.venv/bin/python scripts/plot_benchmark.py outputs/merged
```

`--resume` 用于相同源码、搜索后端、计划、种子批次、环境和输入的中断续跑。续跑和合并都检查原生二进制的 SHA-256。重新编译后若摘要改变，请使用新输出目录。续跑保留已有失败记录，并在改写 manifest 前核对配置、URDF 和已有成功记录引用的网格。资产路径变化时也使用独立批次。审计旧记录时可加 `audit_results.py --asset-root /relocated/Marvin`，按原始相对路径核对外部资产哈希。

部分完成的合并批次也能续跑。使用原计划和合并后的种子集合，把 `--output` 指向合并目录。脚本核验记录时一次提取所需统计量，再按计划中的场景和种子顺序汇总。使用 `--case` 时仍检查整个批次，只统计选中的场景。普通检查点和合并后的短文件名都能识别。已有重复记录或缺失 manifest 时，脚本会在写入前停止，保留原始数据供检查。

同一进程反复渲染相同场景时，可向 `benchmark.py` 传入 `--render-cache-mib 128`。默认值为 0，关闭缓存。此预算包括保留的无噪声深度、标签、法向量和[稀疏像素索引](BATCHED_CALIBRATION.md#clean-depth-images)，网格、渲染器和求解器还需额外内存。各案例分别生成噪声、选择观测并拟合。缓存随进程退出而释放，续跑可调整容量。做渲染性能对照时请使用[独立测量脚本](../scripts/benchmark_render.py)，省略 `--warm-cache-mib` 即可测量无缓存渲染。

同一机器人连续拟合时还可开启 [`--reuse-model`](MODEL_REUSE.md)。它默认关闭，每个进程最多保留一套模型和三角形索引，所占内存单独计算。每次复用前会核对 URDF、连杆顺序、几何类型、网格实际路径和文件摘要。模型变化时重新加载。每个案例独立采样、生成噪声和求解。续跑和合并时，清单字段 `model_reuse_modes` 记录各次运行的开关取值。更换数值源码或三角形后端后，请另建输出目录。

多个场景共用姿态时，可以尝试[按模型和种子分组](BATCHED_CALIBRATION.md#scheduling-repeated-views)。默认的 `--order plan` 逐个场景跑完所有种子。`--order model-seed` 将配置和锚点设置相同的场景放在一起，按种子遍历，每个种子内按姿态模式排列。缓存仍会检查实际输入。续跑时可以更换顺序，检查点名称保持不变。清单字段 `run_orders` 汇总所有使用过的顺序，旧清单缺省为 `plan`。

```bash
.venv/bin/python scripts/benchmark.py \
  --plan configs/benchmark_throughput.json --output outputs/grouped_throughput \
  --order model-seed --reuse-model --render-cache-mib 1
```

测量重复渲染时，可给 `scripts/benchmark_render.py` 添加 `--warm-cache-mib 128`。两端版本都需支持图像缓存。脚本先填充缓存，再计时回放同一序列，要求每帧都命中且图像摘要一致。省略此参数即可单独测量无缓存渲染。两种测量的[逐次结果](results/model_reuse.json)分开记录。

合并器拒绝不同数值源码、运行环境、计划、配置或 URDF。合并后的清单只记录一套依赖版本，环境不同的分片请分别保留。合并时复用已校验的原始 JSON 字节，逐个原子替换检查点。含重复键或非有限数值的旧记录仍按原有规则重新序列化，重复键取最后一个值，非有限数值写为 `null`。

审计器核对严格 JSON、唯一键、冻结源码与配置、引用的资产、参数布局、物理单位协方差、残差汇总、终止状态与整组接受条件。审计通过表示记录内部一致，不证明实机精度。

只复跑一个版本时，可以用已发布的[结果摘要](BATCHED_CALIBRATION.md#verify-a-single-batch)核对完整批次。以下命令适用于上面的 `grouped_throughput` 示例，要求计划、种子、依赖版本、线程设置和资产内容与测量环境一致。摘要按精确数值计算，更换处理器或数学库可能改变浮点数的末位。

```bash
.venv/bin/python scripts/audit_results.py outputs/grouped_throughput \
  --expect-digest c28d8b4078ec63be0f1b3b878bca21f859c0e6072d6b7fd2673d438836651cea
```

为新计划生成摘要可用 `--digest`。审计报告会写入 `results_sha256`。两种选项都要求批次完整且没有异常记录，正常求解后遭拒绝的样本仍参与计算。摘要保留 URDF 和网格的相对路径及内容哈希，省略数值源码指纹和两项耗时。审计器单独核对源码快照和资产文件。摘要不一致时不会覆盖旧报告。

运行、合并和 `--summarize-only` 重算时，脚本逐条读取记录，只保留统计所需的计数和数值样本。场景 ID 和种子各自必须唯一。重算时按清单中的场景和种子顺序汇总，合并时使用合并清单中升序排列的种子并集，避免文件遍历顺序改变浮点累加结果。每次发布检查点只重新计算有新增记录的场景。中位数和 95 分位数仍使用完整的有效样本。每次求解的协方差、迭代历史和异常详情可在 `runs/` 查看。

对照两个版本时，先各自审计完整批次，再用 [`compare_benchmarks.py`](../scripts/compare_benchmarks.py) 按场景和种子逐对核对。脚本从 JSON 读取记录身份，遇到乱序记录只暂存路径，轮到该记录时重新核实身份和源码指纹。对照只排除源码指纹、求解耗时和渲染耗时。异常记录、重复记录或缺失样本都会阻止对照通过。

Git 归档只含源码。用 [`benchmark_replay.py`](../scripts/benchmark_replay.py) 比较两个原生版本时，需要用 `--baseline-extension` 指定从基线提交构建的可信扩展。脚本核对基线实际加载的二进制摘要，并在 `execution_policy` 中分别记录两端的搜索后端。[复现命令](ICP_SEARCH.md#reproduce-the-measurements) 包含独立构建和交替回放步骤。

## 统计解释

- 误差统计包含返回的全部估计，不仅统计通过接受门的估计。
- 退化场景不画成精度样本；任意规范解与真值之差没有唯一含义。
- 边际 ±1.96σ 覆盖率只作条件协方差诊断。关节相关、对应点选择和模型误差都限制其解释。
- 帧数对照在每个种子生成同一批 12 帧，再比较 first/random/information 选择的 4 或 6 帧。选帧不是动作规划，也不保证真实误差最小。
- 点数对照使用 320×240 渲染、500/2000/8000 点上限；实际可见点可能少于上限。不同点数配置共享相同的帧级编码器扰动，不能把增加像素数当作增加独立编码器测量。
- 后续距离平方噪声验证使用新的 13001–13020 种子，候选权重下限在原四个开发种子上确定。原 400 次评估保持不变。

![尺度开发对照](figures/scale_development.png)

![噪声开发对照](figures/noise_development.png)

成对开发统计见 [JSON](results/round2_development.json)。最终完整统计与失败记录见 [验证记录](VALIDATION.md)；方法与缺失的论文前端见 [复现边界](REPRODUCTION.md)。
