# VIKI-R 原生复现报告（3B L1/L2/L3）

**报告版本：** 2026-08-10 更新版<br>
**复现角色：** 并行相关工作复现工程师-2<br>
**工作空间：** `/root/projects/MARS-EAI`<br>
**VIKI-R 源码提交：** `48d9364873d079c76bd4012b48f7ff2fcc918ef0`<br>
**数据集 revision：** `0160418e37518a99cb3f67d9c04521e651f29834`<br>
**主模型规模：** Qwen2.5-VL-3B<br>
**复现状态：** 三个官方 benchmark 层级均已完成本地训练、模型导出和完整 split 推理；官方代码不包含端到端机器人执行闭环<br>
**上一版：** [2026-08-09 VIKI-R 复现报告](/root/projects/MARS-EAI/reports/viki_r_20260809/VIKI_R_REPRODUCTION_REPORT.md)

## 1. 摘要结论

本轮已经完成 VIKI-R 3B 的三个官方层级：

| 层级 | 完整评测规模 | 本地结果 | 直接含义 |
|---|---:|---:|---|
| L1 Agent Activation | 2,043 | Activation Accuracy **83.6025%** | 从场景和指令选择参与机器人 |
| L2 Task Planning | 1,800 | Planning Accuracy **97.8889%** | 生成通过仓库符号约束检查的语义动作计划 |
| L3 Trajectory Perception | 442 | RMSE **63.1528**；HD **83.6448**；DFD **89.1498** | 预测两条各五点的二维图像轨迹，三项越低越好 |

三个评测的请求错误均为 0，输出格式率均为 100%。L1、L2、L3 的 GRPO 训练分别在 step 155、420、12 正常退出并落盘，最终 checkpoint 均已转换成可由 Transformers/vLLM 读取的 Hugging Face 模型。

但是，“三个层级都能分别训练和评测”不等于“存在完整机器人任务执行流程”。官方发布将 L1、L2、L3 实现为三个独立 benchmark/模型任务：L2 样本已经给定机器人集合，L3 样本已经给定双方子任务；代码没有把 L1 预测自动送入 L2，也没有把 L2 计划自动送入 L3，更没有从 L3 二维点生成关节控制、执行环境任务或反馈重规划。

因此本报告的最终判定是：

- **VIKI-R 3B benchmark-level 原生复现：完成。**
- **VIKI-R 3B/7B 论文全部表格 parity：部分完成，7B 未复现。**
- **端到端具身多智能体任务执行：官方发布中不存在，本轮也未把外部执行器冒充为原生流程。**
- **untouched holdout 泛化：未建立。** 三个官方 test parquet 都在相应 GRPO 过程中作为 validation 使用。

补充核验（2026-08-10）：官方仓库的 `data-pipeline` 分支确实包含
VIKI-Bench 的 RoboFactory/ManiSkill 场景生成代码，但它当前用于实例化任务、
渲染图像和生成训练样本，不是语义计划的物理执行器。该分支不能改变上述
端到端执行判定。

## 2. “原生复现”的定义与边界

本报告中的“原生”只包含以下证据：

1. VIKI-R 官方仓库源码与 vendored `verl`；
2. 固定 revision 的官方 Hugging Face parquet；
3. 官方 SFT → GRPO/RFT 训练结构；
4. 官方 `viki_1`、`viki_2`、`viki_3_re` reward/metric；
5. 对训练后模型的本地、离线、完整 split 推理；
6. 直接由官方图像和模型预测生成的可视化。

以下内容不计入原生性能：

- RoboFactory/ManiSkill 专家规划器执行；
- 从仿真器读取 `actor.pose` 的 privileged grounding；
- TAMP、IK、motion planner 或 VLA executor；
- 人工拼接的 L1→L2→L3 接口；
- 真机或仿真器任务成功率；
- 高层失败反馈、计划修复和动态机器人重分配。

## 3. 官方架构事实：三层是评测层级，不是已串联运行时

官方 README 将 VIKI 描述为 VIKI-Bench 与两阶段学习框架 VIKI-R。VIKI-Bench 是由 Agent Activation、Task Planning、Trajectory Perception 构成的三层评测套件；VIKI-R 的学习流程是 SFT 后接 GRPO/RFT。对应说明见 [README 概览](/root/projects/MARS-EAI/VIKI-R/README.md:15) 和 [三个 benchmark 层级](/root/projects/MARS-EAI/VIKI-R/README.md:41)。

### 3.1 三层实际输入与输出

| 层级 | 模型输入 | 模型输出 | 官方评测 | 是否自动消费上一级输出 |
|---|---|---|---|---|
| L1 | 全局场景图、自然语言任务 | Python list 形式的机器人类型集合 | Activation Accuracy | 不适用 |
| L2 | 场景图、任务、**样本内已给定**机器人集合、各机器人 action primitives | 按 time step 排列的 `Move/Reach/Grasp/Place/Open/Push/Interact` 等语义计划 | 符号可行性、目标约束和计划长度 | **否**；不读取 L1 预测 |
| L3 | 第一视角图像、总任务、**样本内已给定**本机器人与伙伴子任务 | 两条各五点的二维像素轨迹 | RMSE、Hausdorff、Dynamic Fréchet | **否**；不读取 L2 预测 |

L2 官方评测代码直接从 ground truth 结构提取 `robots_set`，再把它写进 prompt，见 [L2 qwen.py](/root/projects/MARS-EAI/VIKI-R/eval/VIKI-L2/qwen.py:166)。L3 prompt 直接要求输入总任务与两个已分配子任务，见 [L3 qwen.py](/root/projects/MARS-EAI/VIKI-R/eval/VIKI-L3/qwen.py:87)。

实际发布结构更接近三个并行分支：

```text
场景 + 总任务
    └── L1 → 参与机器人列表

场景 + 总任务 + 已给定机器人/动作原语
    └── L2 → 高层语义动作时间表

第一视角图像 + 已给定双方子任务
    └── L3 → 两条二维五点轨迹
```

而不是下面这条尚未实现的系统链：

```text
L1 预测 → L2 自动接收 → L3 自动接收
→ 3D grounding → 机器人控制 → 环境反馈 → 失败重规划
```

### 3.2 官方 `data-pipeline` 分支能做什么、不能做什么

官方 `data-pipeline` 分支建立在 RoboFactory/ManiSkill3 上，提供：

- 23 个任务模板变体（13 个编号家族、17 个唯一 `task_name`）及其随机
  物体、机器人和 layout 实例化；
- `layout_0` 至 `layout_9` 及 RoboCasa 风格随机化；
- `VikiBenchTask-rf`、`VikiBenchPerception-rf` 场景环境；
- L1/L2 全局视角和 L3 ego 视角图像渲染；
- 基于 `goal_constraints`、`temporal_constraints` 的轻量符号检查器。

但源码中的执行边界同样明确：

1. `VikiBenchTaskEnv.evaluate()` 和 `VikiBenchPerceptionEnv.evaluate()`
   当前固定返回 `success=True`，没有根据真实物体状态判断任务完成；
2. 两个对应的 `planner/solutions/viki_bench_*.py` 只执行 `reset`、多次
   `render`、保存 PNG/metadata，随后 `exit(0)`；没有逐条消费 L2 动作，
   也没有 `env.step` 形成任务 rollout；
3. README 明确将 `utils/eval/` 描述为 **without physics simulation** 的
   lightweight state simulator，用于生成数据前的逻辑正确性检查。

因此官方资产关系应写成：

```text
任务模板 + layout + 机器人/物体随机化
  → ManiSkill 场景实例化与图像渲染
  → L1/L2/L3 离线样本
  → 符号或二维轨迹指标
```

而不能写成：

```text
L2 计划 → 官方 RoboFactory 物理技能 → 环境任务成功
```

这也解释了为什么不能把当前 RoboFactory 的 `PlaceFood-rf`、
`TwoRobotsStackCube-rf` 等独立任务直接等同于 VIKI-Bench 的任务模板。
VIKI-Bench 虽然以 RoboFactory 为场景生成基础，但使用的是另一套任务模板、
机器人集合、动作本体和约束结构。

## 4. 环境与资源

### 4.1 计算资源

- 机器：当前 MARS-EAI 本地工作站；
- GPU：4 × NVIDIA A100-SXM4-80GB；
- L1/L2/L3 正式 GRPO 均使用四卡；
- 正式评测结束后 vLLM 服务均已关闭，四卡显存回落到约 4 MiB/卡。

### 4.2 GRPO 环境

| 组件 | 版本 |
|---|---|
| Python | 3.10 |
| PyTorch | 2.6.0 + CUDA 12.4 |
| Transformers | 4.51.3 |
| verl | 0.2.0.dev0，本仓库 vendored 版本 |
| vLLM | 0.8.4 |
| FlashAttention | 2.7.4.post1 |
| Ray | 2.43.0 |

环境位于：

```text
/vepfs-mlp2/c20250510/250404002/_envs/conda/roboviki
```

基座模型位于：

```text
/vepfs-mlp2/c20250510/250404002/models/qwen/Qwen2.5-VL-3B-Instruct
```

本轮没有执行 7B 路线，也没有混用 RoboFactory、RoboMonster 或 CoEnv 环境。

## 5. 数据资产与统计身份

官方数据固定为 `henggg/VIKI-R` revision：

```text
0160418e37518a99cb3f67d9c04521e651f29834
```

本地根：

```text
/vepfs-mlp2/c20250510/250404002/_datasets/henggg-VIKI-R-grpo-repro2_20260807T150054Z
```

### 5.1 本轮消费的 parquet

| 层级 | Split | 行数 | SHA256 |
|---|---|---:|---|
| L1 | train | 8,171 | `0e3f7cb88d42b68310c588d8d02a2760eed564f6a7f357c9badd2422aa4062a7` |
| L1 | test | 2,043 | `7a659e4a37468631024dae82dcd0181c7c62b6ea9940f916a8aa455e89e45127` |
| L2 | train | 7,196 | `7bc46fc29a001eb83953631ba2cc710638a21d774f178cdba62177a3ce9091dd` |
| L2 | val | 1,218 | `7fd0d66143db216de7b908ffc424fdc454a341f03b1e50243542bc8505065686` |
| L2 | test | 1,800 | `6e98833a5233b884b2f0278335669d0cfa2f5c5c4f7d9969d7a5cf43f1f740cd` |
| L3 | train | 1,767 | `13693132b537113540fb362ec8a0f5ff71d434f900b07d5b4500ac01d07e70ed` |
| L3 | test | 442 | `4506e7be17d3aa7340d412b60d522aac82c291776a5f23a0ce18bbf5e78bdeaa` |

完整来源见 [DATASET_MANIFEST.json](</vepfs-mlp2/c20250510/250404002/_datasets/henggg-VIKI-R-grpo-repro2_20260807T150054Z/DATASET_MANIFEST.json>)。

### 5.2 重要 caveat

L1、L2、L3 的正式 GRPO 合同均把对应 `test.parquet` 配置成训练期间 validation 文件。因此本报告中的“完整 test split”表示完整覆盖官方文件，而不表示训练过程中从未观察过的 untouched holdout。

本地结果支持“训练与官方 reward/scorer 对齐”，但不能单独支持：

- 新场景泛化；
- 新语言模板泛化；
- 新任务结构泛化；
- 相对 base/SFT 的严格独立测试增益。

## 6. 训练与模型导出

### 6.1 正式 GRPO 运行

| 层级 | 正式运行 | train/test 行数 | epoch | 终态 step | 墙钟时间 | 退出码 |
|---|---|---:|---:|---:|---:|---:|
| L1 | P18 | 8,171 / 2,043 | 5 | 155 | 约 7 h 39 min | 0 |
| L2 | P12 | 7,196 / 1,800 | 15 | 420 | 约 34 h 44 min | 0 |
| L3 | P14 | 1,767 / 442 | 2 | 12 | 约 52 min | 0 |

三者共同采用的核心设置为：Qwen2.5-VL-3B、FSDP actor/reference、vLLM rollout、batch 256、PPO mini-batch 128、rollout `n=5`、learning rate `1e-6`、KL coefficient `0.01`、最大 prompt/response 4096/2048。层级特有设置以各自冻结合同为准：

- [P18 L1 合同](</vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/P18_grpo/viki_r_3b_l1_full5_successor_20260809T133819Z/P18_CONTRACT.md>)
- [P12 L2 合同](</vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/P12_grpo/viki_r_3b_l2_full15_20260807T154023Z/P12_CONTRACT.md>)
- [P14 L3 合同](</vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/P14_grpo/viki_r_3b_l3_full2_20260809T100254Z/P14_CONTRACT.md>)

### 6.2 可消费 Hugging Face 模型

| 层级 | 导出目录 |
|---|---|
| L1 | `/vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/P18_grpo/viki_r_3b_l1_full5_successor_20260809T133819Z/analysis/hf_step155` |
| L2 | `/vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/P12_grpo/viki_r_3b_l2_full15_20260807T154023Z/analysis/hf_step420` |
| L3 | `/vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/P14_grpo/viki_r_3b_l3_full2_20260809T100254Z/analysis/hf_step12` |

L1/L3 模型的 FSDP→HF 合并清单分别见：

- [L1 MERGED_MODEL_MANIFEST.json](</vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/P18_grpo/viki_r_3b_l1_full5_successor_20260809T133819Z/analysis/MERGED_MODEL_MANIFEST.json>)
- [L3 MERGED_MODEL_MANIFEST.json](</vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/P14_grpo/viki_r_3b_l3_full2_20260809T100254Z/analysis/MERGED_MODEL_MANIFEST.json>)

## 7. 完整 split 评测协议

官方 `eval/*/qwen.py` 含固定模型名、路径和样本截断，例如 L1 只取前 1,000、L3 只取前 200。为了评估本轮实际 checkpoint，本轮使用独立 evaluator：

- 保留 parquet 中实际 system/user prompt；
- 直接读取 parquet 内图像 bytes；
- 使用训练后 HF checkpoint 与本地 vLLM；
- generation temperature=0；
- 用仓库同一 `viki_1`、`viki_2`、`viki_3_re` 评分；
- 对完整 split 逐条保存 prediction、reward 与错误；
- 传输失败允许重试，但不会因业务分数低而重采样；
- 汇报格式率与错误数，避免把不可解析输出静默当成轨迹零误差。

评测脚本身份：

| 脚本 | SHA256 |
|---|---|
| `.analysis/eval_viki_l1.py` | `3cd96ef05a94b3ca47a2ce40ff8afd30bbd897cf36d9794f95c254dc1067478c` |
| `.analysis/eval_viki_l3.py` | `131f3988673ebbf46470fd0d76a65422d5424fe3d8a8e6cbaf6bd54ac93c961c` |
| `.analysis/analyze_viki_l2_strata.py` | `6e6d3568aa9c193fce7097ebab8f360b1af7854e168698b66d496d0e11e5917d` |

本轮没有运行多随机种子 checkpoint，也没有同协议评测 base/SFT checkpoint；因此不能从本表估计 seed 方差或 GRPO 的独立因果增益。

## 8. 原始结果表

### 8.1 L1 Agent Activation

| 指标 | 结果 |
|---|---:|
| 完成样本 | 2,043 / 2,043 |
| 推理错误 | 0 |
| 格式率 | 100.0000% |
| 正确数 | 1,708 |
| Activation Accuracy | **83.6025%** |
| Wilson 95% CI | [81.9342%, 85.1447%] |
| mean repository score | 0.852423 |
| 平均延迟 | 3.129 s/样本 |

证据：[L1 summary.json](</vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/P18_grpo/viki_r_3b_l1_full5_successor_20260809T133819Z/analysis/eval_full2043_20260810T062300Z/summary.json>)、[L1 predictions.jsonl](</vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/P18_grpo/viki_r_3b_l1_full5_successor_20260809T133819Z/analysis/eval_full2043_20260810T062300Z/predictions.jsonl>)。

### 8.2 L2 Task Planning

| 指标 | 结果 |
|---|---:|
| 完成样本 | 1,800 / 1,800 |
| 推理错误 | 0 |
| 格式率 | 100.0000% |
| 正确数 | 1,762 |
| Planning Accuracy | **97.8889%** |
| Wilson 95% CI | [97.1157%, 98.4581%] |
| mean repository score | 0.981000 |
| 平均延迟 | 4.289 s/样本 |

证据：[L2 summary.json](</vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/P12_grpo/viki_r_3b_l2_full15_20260807T154023Z/analysis/eval_full1800_20260809T120800Z/summary.json>)、[L2 predictions.jsonl](</vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/P12_grpo/viki_r_3b_l2_full15_20260807T154023Z/analysis/eval_full1800_20260809T120800Z/predictions.jsonl>)。

### 8.3 L3 Trajectory Perception

| 指标 | 均值 | 中位数 | P95 | 最小值 | 最大值 |
|---|---:|---:|---:|---:|---:|
| RMSE ↓ | **63.1528** | 64.1817 | 84.9954 | 19.1415 | 96.8094 |
| Hausdorff ↓ | **83.6448** | 86.6015 | 116.1388 | 19.2984 | 131.5190 |
| Dynamic Fréchet ↓ | **89.1498** | 92.0411 | 120.2248 | 25.1591 | 135.5327 |

| 其他指标 | 结果 |
|---|---:|
| 完成样本 | 442 / 442 |
| 合法二维轨迹 | 442 / 442 |
| 格式率 | 100.0000% |
| 推理错误 | 0 |
| 平均延迟 | 3.126 s/样本 |

证据：[L3 summary.json](</vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/P14_grpo/viki_r_3b_l3_full2_20260809T100254Z/analysis/eval_full442_20260810T062300Z/summary.json>)、[L3 predictions.jsonl](</vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/P14_grpo/viki_r_3b_l3_full2_20260809T100254Z/analysis/eval_full442_20260810T062300Z/predictions.jsonl>)。

## 9. 分层结果：总体均值掩盖了什么

### 9.1 L1 按参与机器人数量

| Ground-truth 机器人数量 | n | 正确 | Accuracy |
|---:|---:|---:|---:|
| 1 | 1,103 | 933 | 84.5875% |
| 2 | 900 | 775 | 86.1111% |
| 3 | 40 | 0 | **0.0000%** |

40 个三机器人样本由两种集合组成：

- `['anymal_c', 'panda', 'panda']`：23 个，0 个正确；
- `['panda', 'panda', 'unitree_go2']`：17 个，0 个正确。

主要错误不是顺序差异。三机器人 ground truth 经常被模型压缩为单个 `unitree_h1`、`anymal_c` 或 `unitree_go2`：40 个三机器人样本中有 27 个预测为单独 `unitree_h1`。

### 9.2 L2 按参与机器人数量

| 机器人数量 | n | 正确 | Planning Accuracy |
|---:|---:|---:|---:|
| 1 | 876 | 868 | 99.0868% |
| 2 | 878 | 872 | 99.3166% |
| 3 | 46 | 22 | **47.8261%** |

三机器人样本全部来自 `dog_push_box_for_two_panda_transport`：一台四足机器人推箱、两台 Panda 在不同位置完成接力。它同时构成 L2 最弱任务族。

### 9.3 L2 全部 14 个任务族

| 任务族 | n | 正确 | Accuracy |
|---|---:|---:|---:|
| clear_table_with_two_robots_and_put_in_cabinet | 220 | 220 | 100.00% |
| cut_fruit_on_board | 189 | 189 | 100.00% |
| cut_two_fruits_on_board | 108 | 102 | 94.44% |
| dog_check_environment | 50 | 50 | 100.00% |
| dog_push_box_for_two_panda_transport | 46 | 22 | **47.83%** |
| ensure_all_fruits_on_table | 280 | 273 | 97.50% |
| parallel_human_dual_asset_to_plate_or_bowl | 86 | 86 | 100.00% |
| sequential_pick_two_and_place | 98 | 97 | 98.98% |
| serve_bread_after_checking_cabinet | 81 | 81 | 100.00% |
| serve_bread_from_counter | 82 | 82 | 100.00% |
| set_plate_and_fork_on_table | 85 | 85 | 100.00% |
| single_move_asset_to_target | 207 | 207 | 100.00% |
| toast_bread_and_set_plate | 108 | 108 | 100.00% |
| wash_fruit_and_serve | 160 | 160 | 100.00% |

### 9.4 L2 按 layout

| Layout | n | 正确 | Accuracy |
|---:|---:|---:|---:|
| 0 | 15 | 15 | 100.00% |
| 1 | 253 | 250 | 98.81% |
| 2 | 106 | 105 | 99.06% |
| 3 | 234 | 231 | 98.72% |
| 4 | 178 | 178 | 100.00% |
| 5 | 187 | 187 | 100.00% |
| 6 | 325 | 297 | **91.38%** |
| 7 | 168 | 167 | 99.40% |
| 8 | 165 | 164 | 99.39% |
| 9 | 169 | 168 | 99.41% |

完整分组统计及 Wilson 区间见 [STRATIFIED_SUMMARY.json](</vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/P12_grpo/viki_r_3b_l2_full15_20260807T154023Z/analysis/stratified_metrics_v2_20260810T070000Z/STRATIFIED_SUMMARY.json>)。

## 10. 关键发现

### 10.1 三机器人协作是跨层一致的首要失败模式

**Observation：** L1 三机器人激活为 0/40；L2 三机器人规划为 22/46。单、双机器人 L2 均超过 99%。

**Interpretation：** 当前模型更容易把场景映射为单机器人或常见双机器人模板，而难以保留“移动机器人搬运中介物 + 两台固定臂接力”的角色结构。L1 的错误先丢失机器人，L2 即使获得正确机器人集合也仍会在交接顺序和角色绑定上失败。

**Implication：** 如果未来真正串联 L1→L2，三机器人任务会发生级联错误；总体 83.6%/97.9% 的均值不能代表复杂协作能力。

**Next step：** 对三机器人集合做 paired base/SFT/GRPO 评测，按“机器人集合正确、角色绑定正确、交接顺序正确、目标状态正确”拆分误差，而不是只看最终二值 reward。

### 10.2 L2 高均值主要来自常规模板，不代表长程协调已解决

**Observation：** 14 个任务族中 10 个达到 100%，但最复杂接力任务只有 47.83%；layout 6 也显著最低。

**Interpretation：** 数据集内大量单步搬运、双资产并行或固定技能序列与训练模板高度相似，而三机器人接力引入了更强的空间与角色依赖。

**Implication：** “L2 97.89%”应表述为 same-split repository planning accuracy，不能扩写为普遍的多机器人长程规划成功率。

**Next step：** 构造 unseen-template、unseen-layout 与 counterfactual robot-set holdout，特别保留多机器人交接结构。

### 10.3 输出格式已经稳定，但格式稳定不等于物理可执行

**Observation：** 三层格式率均为 100%。

**Interpretation：** SFT+GRPO 已有效教会模型遵守 `<think>/<answer>` 与结构化 list/dict 输出合同。

**Implication：** 后续研究不应继续把主要贡献放在“能否输出 JSON/list”，而应转向角色一致性、可行性、grounding 与闭环恢复。

**Next step：** 在保持格式 reward 的同时增加 plan-action fidelity、可达性、资源冲突和执行反馈指标。

### 10.4 L3 是二维视觉轨迹预测，不是运动规划

**Observation：** 442/442 均生成合法两组五点轨迹，RMSE 均值 63.15；但输出只包含二维像素坐标。

**Interpretation：** 模型能够从 ego 图像和预先提供的双方子任务预测粗粒度视觉运动趋势，但没有机器人关节、深度、相机标定、碰撞或动力学信息。

**Implication：** L3 距离下降不能解释成抓取成功率、碰撞率或环境 task success 提升。

**Next step：** 若要形成执行系统，需要单独定义 2D→3D/技能目标接口，并用运动可行性和环境结果评测。

### 10.5 VIKI-R 原生发布更接近层级推理 benchmark，而非闭环控制系统

**Observation：** L2 和 L3 的关键上游信息已经由各自数据样本提供；没有 runtime orchestrator 串联三层。

**Interpretation：** 论文中的 hierarchy 描述的是能力层级和评测分解，不代表开源代码已经实现完整的在线系统图。

**Implication：** 将三个 checkpoint 独立通过称为“完整任务执行复现”是不准确的。

**Next step：** 如需继续，程序化串联和执行桥必须进入独立的系统扩展分支；不得并入本原生复现分支或复用本报告的 benchmark claim。

### 10.6 现有 split 不能支持严格泛化 claim

**Observation：** 对应 test parquet 被 GRPO 反复作为 validation；L2 还存在明显模板复用。

**Interpretation：** 当前结果同时包含训练后能力与 validation exposure 的影响。

**Implication：** 本地数值可以证明 checkpoint 与官方 scorer 管线有效，但不能证明对完全未见任务结构的泛化。

**Next step：** 冻结训练期间从不评估的 scene/template-disjoint holdout，并在 base/SFT/GRPO 间做 paired evaluation。

## 11. 多场景可视化

### 11.1 三层组合视频

[VIKI-R L1→L2→L3 组合演示，1080p，133.1 秒](</vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/VIKI_R_MULTI_SCENE/viki_r_l1_l2_l3_combined_showcase_20260810T072000Z.mp4>)

SHA256：`4d83753977822c6f76c0548ac2f12b0fa5d080902f35052595f3b15ef909c903`

组合视频按以下顺序展示：

1. 12 个 L1 机器人激活样本；
2. 14 个 L2 官方任务族；
3. 12 个 L3 轨迹预测样本。

它是三个层级结果的顺序汇编，不是程序化 L1→L2→L3 在线调用证据。

### 11.2 分层视频

| 视频 | 选择规则 | SHA256 |
|---|---|---|
| [L1 12 场景激活视频](</vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/VIKI_R_MULTI_SCENE/viki_l1_12scene_activation_showcase_20260810T071000Z/viki_r_l1_activation_showcase.mp4>) | 6 个正确 + 6 个错误；覆盖六类机器人 | `25231fb0a3256aa15098bc01ffdd54997dde29f1f1f916e209fe67b075d3c094` |
| [L2 全 14 任务族视频](</vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/VIKI_R_MULTI_SCENE/viki_l2_all14_task_families_20260810T064000Z/viki_r_l2_multiscene_showcase.mp4>) | 14/14 任务族、layout 0–9、六类机器人；所选样本均为正确案例 | `66f9db77cb4d12d9b71d69687b74bdb43cca0575e08542bbfb66731d358153a2` |
| [L3 12 场景轨迹视频](</vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/VIKI_R_MULTI_SCENE/viki_l3_12scene_trajectory_showcase_20260810T065000Z/viki_r_l3_trajectory_showcase.mp4>) | 按完整 split RMSE 分位取样，包含好、中、差案例 | `d96bb7e42eb95c2fdfdf7d748c30ba1f5adaee887d124b758c43bb0b92688f5d` |

L2 视频是覆盖性展示而不是无偏准确率抽样；其总体性能必须以 1,800 条分层统计为准。L1 视频主动包含错误，L3 视频按误差分位取样，避免只展示最好结果。

所有视频都显式标注：它们使用官方 VIKI-Bench 图像和模型输出，展示的是 activation/planning/trajectory reasoning，不是低层机器人执行录像。

## 12. 为什么没有完整任务执行流程

从模型输出到机器人完成任务仍缺少以下接口：

| 缺失层 | 需要解决的问题 |
|---|---|
| L1→L2 adapter | 将预测的机器人类型映射到具体实例 `R1/R2/R3`，处理重复本体与不可用机器人 |
| L2→skill grounding | 将 `Reach apple` 等语义动作绑定到具体对象、目标区域、技能与前置条件 |
| L3→3D grounding | 把二维点结合深度与相机内外参转换为三维目标或约束 |
| motion/skill execution | 生成末端或关节 action，处理可达性、碰撞、同步和控制频率 |
| execution monitor | 判定每个技能成功/失败并更新 world/team state |
| repair/reallocation | 失败后修改计划、换机器人或恢复任务 |

此外，公开 parquet 足以做离线评测，但不包含重建原始每张测试图像所需的
全部 simulator 随机状态：其中有 `layout_id`、语义初始区域、机器人和任务
约束，但没有完整冻结 simulator `style_idx`、相机选择、所有精确物体位姿
和生成时全部 RNG 状态；其中 `reward_model.style="rule"` 不是场景风格。
因此从一条公共测试样本精确回放其原物理场景通常是欠定的。

如果需要物理执行，正确做法不是用另一个同名任务替换它，而是从官方
`data-pipeline` **重新生成一个新实例**，在生成时封存完整 config、seed、
相机内外参和初始状态，并在同一个 live simulator 实例中推理和执行。
这应命名为 VIKI-Bench-generated execution extension，而不是公共 test
物理回放。

一个完整系统应当是：

```text
观测 + 总任务
→ L1 候选机器人
→ L2 短时域任务分配与语义计划
→ grounding/TAMP/VLA skill executor
→ 环境执行
→ 技能成功、失败原因、状态变化
→ 计划修复或重新分配
```

这一闭环是合理的新系统方向，但不是当前官方 VIKI-R 开源运行时。

## 13. 最早 PlaceFood 演示的重新归类

上一版报告中最早生成的双 Panda PlaceFood 视频属于
**VIKI-R-conditioned external integration demo**：

- VIKI-R 生成了一份语义计划；
- RoboFactory 专家 solver 独立完成了环境执行；
- solver 接口没有消费 `viki_plan`；
- grounding 直接使用仿真真值与固定标注；
- 环境 success 不能归因于 VIKI-R 计划。

因此本版不再把该早期视频的 PlaceFood success 写入原生复现结果。它只
证明 VIKI-R 模型、RoboFactory 仿真与视频工具可以在同一工作空间分别
运行。后续真正消费 L2 role evidence、L3 image-space intent 和 typed plan
的因果桥接属于独立系统扩展；该实现及其证据不在本分支，也不计入原生
benchmark 指标。

## 14. Claim 审计

### 14.1 当前证据直接支持

- 本机存在可工作的 VIKI-R/verl/vLLM 环境；
- 3B L1/L2/L3 SFT→GRPO 路线均完成正式训练并保存 checkpoint；
- 三个训练终态分别为 step 155/420/12，进程 exit code 均为 0；
- 三个 checkpoint 均完成完整对应 split 推理，推理错误均为 0；
- L1/L2/L3 输出格式率均为 100%；
- L1 Activation Accuracy 为 83.6025%；
- L2 same-split Planning Accuracy 为 97.8889%；
- L3 same-split RMSE/HD/DFD 均值为 63.1528/83.6448/89.1498；
- L1/L2 对三机器人任务存在显著且一致的失败模式；
- 官方数据与代码支持六种机器人本体的视觉推理任务。

### 14.2 只能限定表述

- “完整复现”：只适用于 3B 三层 benchmark 训练与评测，不适用于端到端执行；
- “训练有效”：表示 checkpoint 能在当前 reward/scorer 下产生高质量结构化输出，不等于物理成功率提高；
- “跨本体”：表示语义层覆盖六类本体，不等于统一低层动作空间或跨本体控制迁移；
- “trajectory”：表示二维像素轨迹，不是 joint trajectory；
- “test”：表示官方文件名与完整覆盖，不是 untouched holdout。

### 14.3 当前证据不支持

- L1→L2→L3 已形成自动串联系统；
- VIKI-R 可以直接控制机器人；
- VIKI-R 提高了仿真或真机 task success；
- VIKI-R 已具备高层执行反馈、动态重规划或机器人重分配；
- L3 轨迹具备碰撞无关、运动学可达或物理可执行保证；
- 3B/7B 全论文表格 parity；
- unseen scene/template 泛化；
- sim-to-real 或真机 readiness。

## 15. 复现完成度判定

| 目标口径 | 判定 | 说明 |
|---|---|---|
| VIKI-R 3B 三层训练链 | **完成** | L1/L2/L3 正式 GRPO 均 exit 0 并导出模型 |
| VIKI-R 3B 三层完整 split 推理 | **完成** | 2,043/1,800/442 全部完成 |
| 官方 benchmark 功能复现 | **完成但带 split caveat** | scorer 与格式对齐；test 被用作 validation |
| 论文全部数字 parity | **部分完成** | 未执行 7B，也没有重建严格独立测试协议 |
| 原生 L1→L2→L3 pipeline | **不存在/未复现** | 官方发布未提供串联 orchestrator |
| 端到端具身执行 | **未完成** | 缺少 grounding、控制、反馈与重规划 |
| 新论文工程起点 | **可用** | 有真实模型、全量输出、明确失败模式和可重复证据路径 |

## 16. 建议的下一轮实验

### 16.1 原生基线补强

1. 冻结训练期间绝不用于 validation 的 scene/template-disjoint holdout；
2. 在相同 prompt、解码和 scorer 下评测 base、SFT、GRPO，做 paired 差异和 bootstrap/Wilson 区间；
3. 对 L1/L2 三机器人样本做结构化错误分类；
4. 至少运行多个训练 seed，报告均值与方差；
5. 补 7B only if 论文 parity 是明确目标。

### 16.2 分支外的未来执行系统方向

以下只是由原生复现暴露出的接口需求，不是本分支交付物，也不属于上述
benchmark 指标：

1. 以官方 `data-pipeline` 为任务和场景来源，避免拿现有 RoboFactory 任务
   替换 VIKI-Bench 任务；
2. 生成新实例时冻结完整 config、RNG、精确位姿与相机标定；
3. 建立 typed L1→L2 adapter；
4. 为 VIKI 的 `Move/Reach/Grasp/Place/Open/Close/Push/Interact/Handover`
   建立本体特定 skill/grounder；
5. 把 `goal_constraints` 和 `temporal_constraints` 转成真实 simulator
   成功判定；
6. 一次只提交短 action chunk，按技能结果触发 TAMP 可行性检查和修复；
7. 设计 oracle-plan、VIKI-plan、shuffled-plan、wrong-plan 对照，验证
   VIKI 计划的因果价值；
8. 报告 task success、skill success、plan-action fidelity、collision、
   recovery rate、makespan 和 reallocation count。

具体工程阶段、执行代码、视频覆盖和系统指标必须在独立的 VIKI-Exec
分支中定义和验证。本原生复现分支不索引、导入或执行这些实现。

## 17. 关键证据索引

| 证据 | 路径 |
|---|---|
| 官方 README | `/root/projects/MARS-EAI/VIKI-R/README.md` |
| 官方 data-pipeline 基线 | `VIKI-R` git branch `data-pipeline`，commit `448a525...` |
| 数据 manifest | `/vepfs-mlp2/c20250510/250404002/_datasets/henggg-VIKI-R-grpo-repro2_20260807T150054Z/DATASET_MANIFEST.json` |
| L1 P18 根 | `/vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/P18_grpo/viki_r_3b_l1_full5_successor_20260809T133819Z` |
| L1 完整评测 | `/vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/P18_grpo/viki_r_3b_l1_full5_successor_20260809T133819Z/analysis/eval_full2043_20260810T062300Z` |
| L2 P12 根 | `/vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/P12_grpo/viki_r_3b_l2_full15_20260807T154023Z` |
| L2 完整评测 | `/vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/P12_grpo/viki_r_3b_l2_full15_20260807T154023Z/analysis/eval_full1800_20260809T120800Z` |
| L2 分层统计 | `/vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/P12_grpo/viki_r_3b_l2_full15_20260807T154023Z/analysis/stratified_metrics_v2_20260810T070000Z` |
| L3 P14 根 | `/vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/P14_grpo/viki_r_3b_l3_full2_20260809T100254Z` |
| L3 完整评测 | `/vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/P14_grpo/viki_r_3b_l3_full2_20260809T100254Z/analysis/eval_full442_20260810T062300Z` |
| 多场景视频根 | `/vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/VIKI_R_MULTI_SCENE` |
| 组合视频 | `/vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/VIKI_R_MULTI_SCENE/viki_r_l1_l2_l3_combined_showcase_20260810T072000Z.mp4` |

## 18. 最终结论

本轮已经把 VIKI-R 从“只有 L2 训练与一个外部执行演示”推进到“3B L1/L2/L3 三个官方 benchmark 层级均有训练后 checkpoint、完整 split 输出、可量化指标和多场景可视化”。这是可用于新论文前置工作的强工程基线。

同时，复现澄清了一个比数值更重要的事实：官方 VIKI-R hierarchy 是能力与评测层级，不是已经实现的闭环机器人系统。当前最显著的模型弱点是三机器人激活与接力规划，而当前最显著的系统缺口是三层之间没有自动接口、语义计划没有被物理执行器因果消费，也没有反馈重规划。

官方 `data-pipeline` 能生成相应 RoboFactory/ManiSkill 场景和图像，但其
VIKI task planner 当前仍是 render-only，不能被用作“其实已经存在的物理
执行后端”。这使后续边界更清楚：忠实系统扩展应保留官方任务身份，补
skill executor 与真实 success；现有 PlaceFood/StackCube 只能作为外部
执行工程样例。

后续若继续原生路线，应优先建立干净 holdout 与多 seed parity；若继续
系统路线，则应把 L1→L2 adapter、grounding/TAMP/skill executor 和执行
反馈明确作为新扩展，而不能写成官方原生功能。VLA 可以后置，第一阶段
先用可审计的非学习技能闭合任务与成功判定。
