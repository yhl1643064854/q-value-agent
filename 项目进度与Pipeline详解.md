# 项目进度与 Pipeline 详解

> 配套文档：`复现方案_Q-Value_LLM_Agent.md`
> 论文：Enhancing Decision-Making for LLM Agents via Step-Level Q-Value Models (AAAI-2025)

---

## 一、整体数据流（全局视角）

这篇论文的本质是：**环境只给最终对错（稀疏奖励），如何让 Agent 知道"中间每一步"走得好不好？**

```
训练阶段:
  ReAct Agent  ──(与环境交互)──>  MCTS 搜索树
       │                              │
       │                       backpropagation 把终端 reward
       │                       分解成每个节点的 V 值(=Q值)
       ↓                              ↓
  每一步采样5个动作            构造 step-level 偏好对
                              (同一状态下: 高Q动作 vs 低Q动作)
                                       ↓
                              Step-DPO 训练 1.5B 小模型
                                       ↓
                                Q-value Model
推理阶段:
  Agent 采样 n 个候选动作 ─> Q-value Model 打分 ─> 选最高分执行
```

核心洞察：**DPO 训练出来的模型，它的隐式奖励 `β·log(π_θ/π_ref)` 在数学上恰好等价于一个 Q 函数**。所以"训练一个偏好模型"和"训练一个 Q-value 模型"是同一件事。这是论文最巧妙的地方。

---

## 二、进度总览

| Phase | 内容 | 状态 |
|-------|------|------|
| 1 | 环境 + ReAct Agent | 已完成 |
| 2 | MCTS 采集 + Q值标注 | 进行中（300样本） |
| 3 | Step-DPO 训练 Q-value 模型 | 下一步 |
| 4 | 推理集成 + 对比评估 | 未开始 |
| 5 | 创新扩展（简历亮点） | 未开始 |

---

## 三、Phase 2 现状解读（MCTS 采集）

`mcts/collector.py` 对每个问题做的事：

1. **Selection**：用 UCT 公式 `V(s) + η·√(ln N_parent / N)` 从根选到叶子（`tree.py:48`）
2. **Expansion**：让 Agent 一次采样 5 个候选动作（`collector.py:121`）
3. **Evaluation**：对每个新动作做 rollout 到终局，拿到 reward
4. **Backpropagation**：reward 沿路径回传，更新每个节点的 `V` 和 `N`（`tree.py:173`）

跑完后，对最优轨迹的每一步，取"同一状态下 Q 值最高的动作"作 `preferred`，"最低的"作 `dispreferred`，存进 `preference_data.jsonl`。

**产物**：`data/mcts_output/preference_data.jsonl`（每行一个偏好对）。

---

## 四、Phase 3：Step-DPO 训练 Q-value 模型

### 原理

标准 DPO 的 loss（`step_dpo.py:6`）：

\[
L = -\log\sigma\Big(\beta\log\frac{\pi_\theta(a_w|u,\tau_t)}{\pi_{ref}(a_w|u,\tau_t)} - \beta\log\frac{\pi_\theta(a_l|u,\tau_t)}{\pi_{ref}(a_l|u,\tau_t)}\Big)
\]

和普通 DPO 唯一的区别：这里的 `(a_w, a_l)` 是**同一个中间状态 τ_t 下的两个动作**（step-level），而不是两整条轨迹（trajectory-level）。这样模型学到的是**精细的逐步信用分配**。

训练完后，Q 值就是（`step_dpo.py:193` 的 `compute_q_value`）：

\[
Q(u,\tau_t,a) = \beta\big(\log\pi_\theta(a|u,\tau_t) - \log\pi_{ref}(a|u,\tau_t)\big)
\]

### 数据流

```
preference_data.jsonl
   ↓ PreferenceBuilder.load()        (data/preference_builder.py:34)
   ↓ build_dataset("dpo")            转成 {prompt, chosen, rejected}
   ↓ StepDPOTrainer.train()          (training/step_dpo.py:130)
   ↓
checkpoints/final_q_model/           ← Q-value 模型
```

### 关键配置（`config.yaml` 的 `q_model`）

- 基座：`Qwen2.5-1.5B-Instruct`（比 7B Agent 小，体现"轻量即插即用"）
- `beta=0.1`、`lr=5e-7`、LoRA(`r=16`)
- 32G 显存：1.5B + LoRA 非常轻松

### 命令（注意：训练入口脚本目前还没写）

现状是 `training/step_dpo.py` 只有类，`scripts/` 下没有入口。需要一个 `scripts/train_q_model.py` 把上面三步串起来，然后：

```bash
python scripts/train_q_model.py --pref_data data/mcts_output/preference_data.jsonl
```

### 前置条件检查

- 缺训练依赖：`trl`、`peft` 还没装
- 缺基座模型：本地只有 7B，1.5B 没下载
- 缺训练入口脚本：`scripts/train_q_model.py`

---

## 五、Phase 4：推理集成 + 对比评估

### 原理

`inference/q_guided_agent.py` 已实现核心逻辑：

1. Agent 采样 n 个候选动作
2. 每个动作用 Q-value 模型打分（`score_action`）
3. 选 Q 值最高的执行（`q_guided_agent.py:95`）

### 三组对比实验（论文核心结果）

| 方法 | 做法 | 预期 |
|------|------|------|
| **Vanilla** | n=1 贪心解码 | baseline |
| **Best-of-N** | n=5，用**环境 reward** 选最优 | 上界（但作弊，推理时拿不到 reward） |
| **+ Q-value（本文）** | n=5，用 **Q-value 模型** 选最优 | 接近 BoN，且不需要环境 reward |

**论文卖点**：Q-value 方法在不访问环境 reward 的情况下，逼近 BoN 的效果，相对 vanilla 提升 75%+。

### 命令（评估入口脚本也还没写）

需要 `scripts/evaluate.py` 调用 `evaluation/evaluator.py`，对三种方法各跑 100 个测试样本。

---

## 六、Phase 5：创新扩展（简历差异化）

从易到难：

- **C. 可解释性分析**（最容易出成果）：分析 Q 值分布、用低 Q 值做 early-stopping
- **A. 代码生成**（推荐）：把方法迁移到 HumanEval/MBPP，reward = 测试通过率
- **B. 多模态**（最难）：WebArena + Qwen-VL

---

## 七、当前最该注意的问题：数据质量

采集的数据几乎全是 `step=0` 的一步 `finish`，意味着：

- MCTS 树退化成只有 1 层，没有真正的"多步搜索"轨迹
- 训出的 Q-value 模型学的是"哪个最终答案对"，**不是论文要的"哪步策略好"**

原因：Qwen2.5-7B 太"自信"，倾向直接答而不 search。**这是 Phase 3 之前最该先解决的事**，否则后面 Phase 4 的对比实验做不出论文的效果。

改善方向：调整 prompt 引导先 search、或强制首步必须检索。

---

## 八、建议执行顺序

```
修数据质量 → 写训练脚本 + 下 1.5B 模型 → 训练 → 写评估脚本 → 跑对比实验 → 创新扩展
```
