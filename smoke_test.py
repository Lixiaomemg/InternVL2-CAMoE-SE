"""
CAMoE-SE 冒烟测试
=================
验证共享专家设计的核心代码路径：
  1. expert_ids 含共享专家（索引 0）
  2. DMoLELinear 新 forward：共享专家满权重 + 任务专家门控
  3. set_expert_masks 恒含共享专家
  4. freeze_old_experts 豁免共享专家
  5. 前向 + 反向能跑通，共享专家/router 有梯度

用法（在 InternVL2-CAMoE-SE 根目录）：
  /data/xiaomeng/anaconda3/envs/QwenVL/bin/python smoke_test.py
"""
import os
import sys
import ast

ROOT = "/data/xiaomeng/model/CL/InternVL2-CAMoE-SE"
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "internvl_chat"))

import torch
import torch.nn as nn
from transformers import AutoTokenizer
from peft import get_peft_model

from internvl.model.internvl_chat import InternVLChatConfig, InternVLChatModel
from internvl.dmole.config import MoELoraConfig
from internvl.dmole.mapping import hijack_peft_mappings
from internvl.dmole.layer import DMoLELinear
from internvl.train.constants import (IMG_START_TOKEN, IMG_END_TOKEN,
                                      IMG_CONTEXT_TOKEN, QUAD_START_TOKEN,
                                      QUAD_END_TOKEN, REF_START_TOKEN,
                                      REF_END_TOKEN, BOX_START_TOKEN,
                                      BOX_END_TOKEN)
from internvl.train.internvl_chat_finetune import LazySupervisedDataset

BASE_MODEL = "/data/xiaomeng/large_model/parameter/InternVL2-2B"
META = {
    "root": ".",
    "annotation": "/data/xiaomeng/dataset/data/ocrvqa/ocrvqa_train.jsonl",
    "data_augment": False,
    "repeat_time": 1,
    "length": 166043,
}
SPECIAL_TOKENS = [IMG_START_TOKEN, IMG_END_TOKEN, IMG_CONTEXT_TOKEN,
                  QUAD_START_TOKEN, QUAD_END_TOKEN, REF_START_TOKEN,
                  REF_END_TOKEN, BOX_START_TOKEN, BOX_END_TOKEN]


def main():
    InternVLChatConfig.has_no_defaults_at_init = True

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL, add_eos_token=False, trust_remote_code=True, use_fast=False)
    tokenizer.model_max_length = 2048
    num_new_tokens = tokenizer.add_tokens(SPECIAL_TOKENS, special_tokens=True)
    print(f"[tokenizer] added {num_new_tokens} special tokens")

    config = InternVLChatConfig.from_pretrained(BASE_MODEL)
    config.llm_config.attn_implementation = "flash_attention_2"
    config.template = "internlm2-chat"
    config.select_layer = -1
    config.dynamic_image_size = True
    config.use_thumbnail = True
    config.ps_version = "v2"
    config.min_dynamic_patch = 1
    config.max_dynamic_patch = 6
    config.task_id = 1
    config.use_cka_loss = True
    config.cka_loss_weight = 0.1

    model = InternVLChatModel.from_pretrained(BASE_MODEL,
                                              torch_dtype=torch.bfloat16,
                                              config=config)
    model.img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)

    model.language_model.resize_token_embeddings(len(tokenizer))
    model.config.force_image_size = 448
    model.num_image_token = int((448 // 14) ** 2 * (0.5 ** 2))

    # ---- 注入含共享专家的 MoE（task_id=1 => expert_ids=[0,1]）----
    expert_ids = [0] + list(range(1, config.task_id + 1))
    print(f"[expert_ids] {expert_ids} (0 = shared)")

    v_targets = ["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"]
    v_dmole = {n: expert_ids for n, _ in model.vision_model.named_modules()
               if any(t in n for t in v_targets)}
    with hijack_peft_mappings():
        model.vision_model = get_peft_model(
            model.vision_model, MoELoraConfig(r=8, lora_alpha=16,
                                              target_modules=v_targets,
                                              dmole_arch=v_dmole))

    llm_targets = ["attention.wqkv", "attention.wo",
                   "feed_forward.w1", "feed_forward.w2", "feed_forward.w3"]
    l_dmole = {n: expert_ids for n, _ in model.language_model.named_modules()
               if any(t in n for t in llm_targets)}
    with hijack_peft_mappings():
        model.language_model = get_peft_model(
            model.language_model, MoELoraConfig(r=8, lora_alpha=16,
                                                target_modules=llm_targets,
                                                dmole_arch=l_dmole))

    model.vision_model.to(torch.bfloat16)
    model.language_model.to(torch.bfloat16)
    model.to(torch.bfloat16).cuda()
    model.train()

    # ---- 验证 1：DMoLELinear 层结构 ----
    n_shared_layers = 0
    n_router = 0
    for name, module in model.named_modules():
        if isinstance(module, DMoLELinear):
            n_shared_layers += 1
            assert hasattr(module, "router"), f"{name} missing router"
            assert module.num_experts >= 2, f"{name} num_experts {module.num_experts} < 2"
            n_router += 1
    print(f"[check] {n_shared_layers} DMoLELinear layers, all with router")

    # ---- 验证 2：freeze_old_experts 豁免共享专家 ----
    model.vision_model.freeze_old_experts(config.task_id)
    model.vision_model.set_expert_masks([config.task_id])
    model.language_model.freeze_old_experts(config.task_id)
    model.language_model.set_expert_masks([config.task_id])

    shared_grad = 0
    task1_grad = 0
    for name, p in model.named_parameters():
        if ".lora_A.default.0." in name or ".lora_B.default.0." in name:
            shared_grad += int(p.requires_grad)
        if ".lora_A.default.1." in name or ".lora_B.default.1." in name:
            task1_grad += int(p.requires_grad)
    print(f"[check] shared expert trainable tensors: {shared_grad}")
    print(f"[check] task-1 expert trainable tensors: {task1_grad}")
    assert shared_grad > 0, "shared expert should be trainable"
    assert task1_grad > 0, "task-1 expert should be trainable"

    # ---- 验证 3：构造 batch 前向 + 反向 ----
    dataset = LazySupervisedDataset(
        template_name="internlm2-chat", meta=META, tokenizer=tokenizer,
        tcs_loader=None, ds_name="OCRVQA", num_image_token=model.num_image_token,
        image_size=448, is_train=True, pad2square=False, group_by_length=False,
        dynamic_image_size=True, use_thumbnail=True, min_dynamic_patch=1,
        max_dynamic_patch=6, repeat_time=1, normalize_type="imagenet",
        use_packed_ds=False, data_rank=0, data_world_size=1,
        distributed_mode=False, force_shuffle=False, random_seed=0)
    item = dataset[0]
    batch = {
        "input_ids": item["input_ids"].unsqueeze(0).cuda(),
        "attention_mask": item["attention_mask"].unsqueeze(0).cuda(),
        "position_ids": item["position_ids"].unsqueeze(0).cuda(),
        "labels": item["labels"].unsqueeze(0).cuda(),
        "pixel_values": item["pixel_values"].to(torch.bfloat16).cuda(),
        "image_flags": item["image_flags"].cuda(),
    }
    print(f"[batch] seq_len={batch['input_ids'].shape[1]}")

    outputs = model(**batch, output_hidden_states=True)
    loss = outputs.loss
    print(f"[forward] loss = {loss.item():.4f}")

    loss.backward()
    shared_g = sum(p.grad.abs().sum().item() for n, p in model.named_parameters()
                   if (".lora_A.default.0." in n or ".lora_B.default.0." in n)
                   and p.grad is not None)
    print(f"[backward] shared-expert grad sum = {shared_g:.4f}")
    assert shared_g > 0, "shared expert should receive gradients"
    # 单任务专家激活时走 len(task_indices)==1 分支，router 不参与计算（无梯度）是预期的，
    # 多专家分支在下面的独立单元测试中验证。

    # ---- 验证 4：推理路由含共享专家 ----
    model.eval()
    active = model.update_and_route_experts(batch["pixel_values"], 1)
    print(f"[infer] routed experts = {active}  (0 = shared always-on)")
    assert 0 in active, "inference routing must include shared expert"
    model.train()

    # ---- 验证 5：多专家 softmax 门控路径（独立单元测试）----
    base_lin = nn.Linear(16, 16)
    dl = DMoLELinear(base_lin, "default", r=4, lora_alpha=8,
                     expert_ids=[0, 1, 2], num_experts=3)
    dl.to(torch.float32)
    # 激活共享专家 + 2 个任务专家 => 触发 len(task_indices)>1 的 router 分支
    dl.set_expert_masks(torch.tensor([True, True, True]))
    # LoRA 零初始化下 lora_B=0 => 专家输出全 0 => loss 不依赖 gate => router 梯度为 0
    # （这是零初始化的正确行为）。为验证 router 路径，先给任务专家赋非零权重。
    with torch.no_grad():
        for i in [1, 2]:
            nn.init.kaiming_uniform_(dl.lora_A["default"][i].weight, a=5 ** 0.5)
            nn.init.kaiming_uniform_(dl.lora_B["default"][i].weight)
    x = torch.randn(2, 5, 16)
    out = dl(x)
    assert out.shape == (2, 5, 16), f"unexpected out shape {out.shape}"
    out.sum().backward()
    router_g = dl.router.weight.grad.abs().sum().item()
    print(f"[multi-expert] router grad sum = {router_g:.4f}")
    assert router_g > 0, "router should receive gradients when >1 task experts active"
    print("[multi-expert] softmax gating path OK")

    print("\n✅ ALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
