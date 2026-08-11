# InternVL2-CAMoE-SE（CAMoE with Shared Expert）

基于 `InternVL2-main` 的持续学习框架，新增**共享专家（Shared Expert）**设计，用于修复"推理路由选错任务专家 → 输出全错"的脆弱性问题。

---

## 一、设计动机

原框架（`InternVL2-main`）的推理路由是**单选**：
- 根据图像全局特征检索最相似的专家原型，`argmax` 选一个任务专家激活。
- 一旦路由选错（例如 skvg 专家被路由到 caption 任务），**没有兜底**，输出完全依赖错误专家。

共享专家的思路（源自 **DeepSeek-MoE**）：**一个永远激活、满权重的共享专家** + 任务专家负责专门化。这样即使任务专家路由错，共享专家仍提供基础通用能力。

## 二、核心设计决策

### 1. 专家索引约定

```
索引 0  = 共享专家（永远激活，慢 LR + L2 锚定）
索引 1..T = 任务专家（每个任务一个，严格隔离）
```

- `expert_prototypes` 只存任务专家（1..T → 原型索引 0..T-1），共享专家无原型。
- 视觉端和 LLM 端各有一个共享专家槽位（继承双端 MoE 设计）。

### 2. 融合方式（DeepSeek-MoE 式加法融合）

```
LoRA 输出 = base(x) + scaling × [ Shared(x) + Σ_{i∈routed} g_i(x) · E_i(x) ]
```

- **共享专家**：永远激活，**满权重**，不被平均稀释。
- **任务专家**：单专家激活时权重恒为 1；多专家激活时由可学习 `router`（一个小 MLP）给出 **softmax 门控**权重。
- `router` 初始化为零权重/零偏置 → 初始 logits=0 → softmax 均匀。

### 3. 共享专家更新规则（防灾难性遗忘）

```
每次任务训练：
  共享专家   ← 更新，但学习率 = main_lr × 0.2（慢速）
  任务专家   ← 正常更新（main_lr）
  额外正则   ← λ/2 · ‖θ_shared − θ_shared_anchor‖² （L2 锚定）
```

- **task 1**：共享专家与 task-1 专家一起训练（此时定义了"通用知识"基线）。
- **task 1 结束后**：保存共享专家权重为 `shared_expert_anchor.safetensors`。
- **task ≥ 2**：加载 anchor，在 `compute_loss` 中加入 L2 锚定项，把共享专家拉回 task-1 状态（**EWC 思想**）。
- 实现位置：
  - 慢 LR：`CAMoETrainer.get_optimizer_grouped_parameters` 把共享专家分到低 LR 参数组。
  - L2 锚定：`CAMoETrainer.compute_loss` 对 `lora_A/B.default.0.*` 参数计算 L2。

### 4. 推理路由

`update_and_route_experts` 返回 `[0, best_old_expert_idx]` —— 共享专家恒在路由中。

## 三、关键代码改动

| 文件 | 改动 |
|------|------|
| `internvl_chat/internvl/dmole/layer.py` | `DMoLELinear`：分离共享/任务专家；多专家 softmax 门控；补 `use_dora` 初始化；移除旧 peft API |
| `internvl_chat/internvl/dmole/model.py` | `set_expert_masks` 恒含共享专家；`freeze_old_experts` 豁免共享专家；**修复 `_create_and_replace` 直接实例化 DMoLELinear** |
| `internvl_chat/internvl/model/internvl_chat/modeling_internvl_chat.py` | 路由显式含共享专家；原型池只存任务专家 |
| `internvl_chat/internvl/train/internvl_chat_finetune.py` | `expert_ids=[0]+range(1,task_id+1)`；共享专家慢 LR + L2 锚定；task-1 保存 anchor |
| `train.sh` / `val.sh` | 新 checkpoint 路径 `checkpoints/SE01camoe`；共享专家超参 |

## 四、⚠️ 重要：修复了原项目的隐藏 Bug

在开发中发现并修复了一个**原项目长期存在的致命 Bug**：

- 原 `MoELoraModel._create_and_replace` 调用 peft 的 `_create_new_module`，它**硬编码创建单专家的 `peft Linear`**，把 `num_experts`/`expert_ids` 参数静默吞掉。
- 因此 **原项目的多专家 MoE 从未真正生效** —— 实际跑的是"单专家 LoRA + 原型路由"，专家隔离（`freeze_old_experts`）从未生效，每个任务都在覆盖同一组 LoRA 权重。
- 验证方式：原 `0717camoe` checkpoint 里 lora 参数是 `lora_A.default.weight`（单组，无专家索引）。
- 修复：`_create_and_replace` 直接实例化 `DMoLELinear`。

**影响**：新项目无法直接加载旧 checkpoint（参数布局不同），需要**从头重新训练**。

## 五、使用

### 训练

```bash
# 从头训练 9 个任务（共享专家从 task 1 生效）
bash train.sh

# 可调共享专家超参
SHARED_LR_SCALE=0.2 SHARED_ANCHOR_LAMBDA=1e-3 bash train.sh
```

### 评估

```bash
bash val.sh continual --tasks all
```

### 结果解析

```bash
python cl_metrics_parser.py   # EXPERIMENT_PREFIX 已设为 SE01camoe
```

### 冒烟测试

```bash
/data/xiaomeng/anaconda3/envs/QwenVL/bin/python smoke_test.py
```

验证：DMoLELinear 层数量、共享专家可训练、路由含共享专家、多专家门控路径。

## 六、超参数说明

| 参数 | 默认 | 说明 |
|------|------|------|
| `shared_lr_scale` | 0.2 | 共享专家学习率 = 0.2 × 主 LR |
| `shared_anchor_lambda` | 1e-3 | 共享专家 L2 锚定权重（EWC 式） |
