# OPD 验证清单（On-Policy Distillation + 视觉 token 主动丢弃）

> 状态：代码已在 `feat/opd-token-drop` 分支实现并单测通过；本文梳理**还需要哪些实验**才能证明 OPD 有效。
> 基线参考（fast 4 任务，`checkpoints/0811fast4_router`）：**AVG 74.69 / Last 76.80 / BWT −18.44**。
> 对比纪律：同 seed、同 `FAST_SCALE`、同 batch，**只改 OPD 开关**。

---

## 0. 先声明一个诚实的边界（重要）

当前实现用 **attention-mask 剪枝**（被丢 token 退出注意力），但 token 仍在序列里、仍过 Transformer，
所以 **FLOPs / 墙钟时间不会下降**。

- 能 claim 的：*精度保持 + 主动丢弃冗余视觉 token + 蒸馏信号质量*。
- 不能 claim 的：*加速*。要提速必须做 **compact 版**（真正从序列里移除被丢 token，KV 长度动态缩短）——
  这是后续工作，验证时可先忽略速度指标。

所有结论都按这个边界来解读。

---

## A. 单任务有效性（最优先）

### A1. 剪枝器行为 sanity（训练日志即可看）
- `keep_ratio` 是否稳定贴近目标（0.5）；训练初期 Gumbel 噪声导致的抖动是否收敛。
- selector 的决策 margin（保留分 − 丢弃分，log 里有 `opd_loss`/`keep_ratio`）是否随训练上升。
  margin 上升 ⇒ 选择器真的在学"什么该留"，而不只是随机丢一半。

### A2. 零-shot 对照：OPD ON vs OFF（第一个必须跑的实验）
```
USE_OPD=True  FAST_BASE_DIR=checkpoints/opd4_keep50 bash fast_train.sh
USE_OPD=False FAST_BASE_DIR=checkpoints/baseline4          bash fast_train.sh
bash fast_val.sh                                            # 各评一遍
```
判读：
- **ΔACC = ACC(opd) − ACC(baseline) ≈ 0（±2 内）** ⇒ OPD 在 50% 保留率下不伤精度 ⇒ 有效。
- 若显著掉分：先看 A1 的 margin 是否上升，再看蒸馏是否没起作用（见 B5 的 `opd_loss_weight=0` 对照）。

### A3. 保留率消融：`OPD_KEEP_RATIO ∈ {1.0, 0.7, 0.5, 0.3, 0.1}`
- **keep_ratio=1.0 必须≈ baseline** —— 这是"代码没引入额外偏差"的自检。如果 1.0 都对不上，
  说明蒸馏损失或 CKA 在 OPD 路径上加了不该有的东西，先查代码再谈效果。
- 画 精度−稀疏率 曲线：斜率平缓 ⇒ 冗余 token 确实多；陡降点 ⇒ 该任务的"必要 token 下限"。

---

## B. 蒸馏信号质量（OPD 机制本身）

### B4. 证据加权是否有效：`opd_evidence_deg=True vs False`
- True = Med-OPD MEA（视觉依赖强的 token 监督更强）；False = 均匀加权。
- 若 MEA 有效：caption / grounding（强视觉任务）上 True 应优于 False，或至少不掉。
- 这也是验证"教师 logits 真的被用上了"（原实现里 teacher_logits 是死的）。

### B5. 蒸馏强度消融：`opd_loss_weight ∈ {0, 0.1, 1.0, 10.0}`
- **0 相当于"纯硬剪枝 + 只训 CE"**（不蒸馏）→ 这是最关键的对照：如果 0 和 1.0 差不多，
  说明蒸馏没有帮学生恢复被剪 token 的信息，OPD 的价值就只是"硬剪枝"（那就该叫 FastV 而非 OPD）。
- 蒸馏值钱应该体现在：`opd_loss_weight=1.0` 比 0 的 ΔACC 更接近 0。

### B6. 温度消融：`opd_temperature ∈ {1, 2, 4, 8}`
- 蒸馏 KL 的软化温度；太高会淹没 CE，太低≈ 硬 label。

---

## C. CL 遗忘控制（CAMoE 主线目标，OPD 的最终卖点）

### C7. 完整 9 任务：OPD vs 0731SE baseline
- 用正式版（非 fast）在全部 9 任务上跑一遍，对比 **AVG / Last / BWT**。
- 核心假设：学生只保留"任务关键 token"，减少共享专家被冗余 token 干扰 ⇒ **BWT 改善**（当前 −17.40 有改善空间）。
- 若 BWT 不变但 AVG 不降：仍是有效结论（精度保持 + 主动丢弃）。

### C8. selector 的跨任务遗忘（当前代码的已知短板）
- 现在 `visual_token_selector` **每个任务重置**（continual 加载只覆盖 lora / 原型，见 finetune 第 865 行附近）。
- 验证方式：任务 N 结束后，用历史任务的图喂当前 selector，看保留的 token 是否还是历史任务的合理关键区。
- 若遗忘明显，后续再加 selector 的 L2 anchor（仿 shared_anchor）或按任务冻结。**这一步只观测，不改代码。**

---

## D. 一致性 / 健壮性自检

### D9. on-policy 一致性：`opd_drop_eval=True vs False`
- 训练剪、推理不剪（False） vs 训练推理都剪（True）。
- 若差异大 ⇒ 剪枝在训练中造成了分布偏移（学生学的"带孔表示"在完整输入下失效），说明剪枝强度过大或蒸馏没兜住。
- 期望两者都≈ baseline，且差距 < keep_ratio=1.0 自检的差距。

### D10. 可解释性证据（可选但加分）
- dump 每张测试图的 keep_mask，把保留的 top-k patch 映射回原图可视化。
- 人工确认保留区落在任务关键对象上（VQA：被问的对象；caption：主体）；若随机散布 ⇒ 选择器没学出语义。

---

## 建议执行顺序（fast 4 任务上按性价比排序）

| 优先级 | 实验 | 成本 | 回答的问题 |
|---|---|---|---|
| P0 | A2 零-shot ON/OFF | 2×fast 训练+1×val | OPD 是否成立 |
| P0 | A3 keep_ratio=1.0 自检 | 1×fast 训练 | 代码是否有偏差 |
| P1 | B5 opd_loss_weight=0 | 1×fast 训练 | 蒸馏是否真有用（区分 OPD vs 硬剪枝） |
| P1 | C7 完整 9 任务 | 大 | CL 主线结论 |
| P2 | A3 完整保留率曲线 | 3×fast 训练 | 冗余边界 |
| P2 | B4 证据加权 ON/OFF | 1×fast 训练 | MEA 是否值得 3× 前向成本 |
| P3 | D9/D10/C8 | 低 | 一致性 / 可解释性 / selector 遗忘观测 |

> 任何一次 P0/P1 失败都先回到 A1 看选择器是否真的在学，再决定调 `opd_keep_ratio` / `opd_loss_weight` / `opd_temperature`，而不是改架构。

## 相关文件
- 模型：`internvl_chat/internvl/model/internvl_chat/modeling_internvl_chat.py`（`forward` + `generate` + `gumbel_topk_mask` + `compute_evidence_weight`）
- 训练：`internvl_chat/internvl/train/internvl_chat_finetune.py`（`CAMoETrainer.compute_loss` 教师前向）
- 脚本：`fast_train.sh`（`USE_OPD=True` 启用）、`fast_val.sh`
