# --------------------------------------------------------
# InternVL
# Copyright (c) 2024 OpenGVLab
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------

import copy
import glob
import math
import os

import torch
from internvl_chat.internvl.dmole.config import MoELoraConfig
from internvl_chat.internvl.dmole.mapping import hijack_peft_mappings
from internvl_chat.internvl.model.internvl_chat import InternVLChatConfig, InternVLChatModel
from peft import get_peft_model
from transformers import AutoTokenizer


def split_model(num_layers, vit_alpha=0.5):
    device_map = {}
    world_size = torch.cuda.device_count()
    # Since the first GPU will be used for ViT, treat it as half a GPU.
    num_layers_per_gpu = math.ceil(num_layers / (world_size - vit_alpha))
    num_layers_per_gpu = [num_layers_per_gpu] * world_size
    num_layers_per_gpu[0] = math.ceil(num_layers_per_gpu[0] * (1 - vit_alpha))
    layer_cnt = 0
    for i, num_layer in enumerate(num_layers_per_gpu):
        for j in range(num_layer):
            device_map[f'language_model.model.layers.{layer_cnt}'] = i
            layer_cnt += 1
    device_map['vision_model'] = 0
    device_map['mlp1'] = 0
    device_map['language_model.model.tok_embeddings'] = 0
    device_map['language_model.model.embed_tokens'] = 0
    device_map['language_model.output'] = 0
    device_map['language_model.model.norm'] = 0
    device_map['language_model.lm_head'] = 0
    device_map[f'language_model.model.layers.{num_layers - 1}'] = 0
    device_map['language_model.model.rotary_emb'] = 0

    return device_map


def _is_camoe_checkpoint(checkpoint_path, config):
    """判断 checkpoint 是否为 CAMoE 动态专家模型（config 带 task_id 或含多专家 lora 权重）。"""
    if getattr(config, 'task_id', 0) > 0:
        return True
    weight_files = glob.glob(os.path.join(checkpoint_path, 'model.safetensors')) + \
                   glob.glob(os.path.join(checkpoint_path, 'pytorch_model*.bin'))
    if weight_files:
        from safetensors import safe_open
        try:
            with safe_open(weight_files[0], framework='pt') as f:
                for k in f.keys():
                    if '.lora_A.default.' in k or '.lora_B.default.' in k:
                        return True
        except Exception:
            pass
    return False


def _wrap_camoe_model(model, config, checkpoint_path):
    """把已加载的基础模型重新包装成 CAMoE 动态专家结构，并载入专家权重。

    训练脚本 (internvl_chat_finetune.py) 加载基础模型后，在 MoELoraConfig +
    hijack_peft_mappings 下用 get_peft_model 注入多专家 LoRA。这里复刻同样的
    流程，保证 checkpoint 中 `lora_A.default.{0..task_id}` / `router.*` /
    `expert_prototypes` 等权重真正加载进来。
    """
    task_id = getattr(config, 'task_id', 1)
    expert_ids = [0] + list(range(1, task_id + 1))

    # 1. 视觉端专家
    if getattr(config, 'use_backbone_lora', 0) > 0:
        v_target_modules = ["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"]
        v_dmole_arch = {}
        for name, _ in model.vision_model.named_modules():
            if any(target in name for target in v_target_modules):
                v_dmole_arch[name] = expert_ids
        vision_camoe_config = MoELoraConfig(
            r=config.use_backbone_lora,
            lora_alpha=2 * config.use_backbone_lora,
            target_modules=v_target_modules,
            dmole_arch=v_dmole_arch,
        )
        with hijack_peft_mappings():
            model.vision_model = get_peft_model(model.vision_model, vision_camoe_config)
        model.config.use_backbone_lora = config.use_backbone_lora

    # 2. 文本端 (LLM) 专家
    if getattr(config, 'use_llm_lora', 0) > 0:
        if model.llm_arch_name == 'InternLM2ForCausalLM':
            llm_targets = ['attention.wqkv', 'attention.wo', 'feed_forward.w1', 'feed_forward.w2', 'feed_forward.w3']
        else:
            llm_targets = ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj',
                           'self_attn.o_proj', 'mlp.gate_proj', 'mlp.down_proj', 'mlp.up_proj']
        l_dmole_arch = {}
        for name, _ in model.language_model.named_modules():
            if any(target in name for target in llm_targets):
                l_dmole_arch[name] = expert_ids
        llm_camoe_config = MoELoraConfig(
            r=config.use_llm_lora,
            lora_alpha=2 * config.use_llm_lora,
            target_modules=llm_targets,
            dmole_arch=l_dmole_arch,
        )
        with hijack_peft_mappings():
            model.language_model = get_peft_model(model.language_model, llm_camoe_config)
        model.config.use_llm_lora = config.use_llm_lora

    model.vision_model.to(torch.bfloat16)
    model.language_model.to(torch.bfloat16)

    # 3. 从 checkpoint 载入完整权重（含专家 LoRA / router / 原型）
    weight_files = glob.glob(os.path.join(checkpoint_path, 'model.safetensors')) + \
                   glob.glob(os.path.join(checkpoint_path, 'pytorch_model*.bin'))
    if not weight_files:
        print(f'[CAMoE] WARNING: 未找到权重文件: {checkpoint_path}')
        return
    from safetensors.torch import load_file
    state_dict = load_file(weight_files[0]) if weight_files[0].endswith('.safetensors') \
        else torch.load(weight_files[0], map_location='cpu')
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    expert_keys = [k for k in state_dict if '.lora_' in k or '.router.' in k or k == 'expert_prototypes']
    print(f'[CAMoE] 专家/原型权重加载完成: {len(expert_keys)} / missing={len(missing)} unexpected={len(unexpected)}')


def load_model_and_tokenizer(args):
    config = InternVLChatConfig.from_pretrained(args.checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=True, use_fast=False)

    is_camoe = _is_camoe_checkpoint(args.checkpoint, config)
    if args.auto and not is_camoe:
        num_hidden_layers = config.llm_config.num_hidden_layers
        device_map = split_model(num_hidden_layers)
    kwargs = {'device_map': device_map} if (args.auto and not is_camoe) else {}

    if is_camoe:
        # 用 0 覆盖 lora 配置，让 __init__ 不执行普通单专家 LoRA 包裹
        # （否则结构不匹配，checkpoint 中的多专家权重会被丢弃）
        load_config = copy.deepcopy(config)
        load_config.use_backbone_lora = 0
        load_config.use_llm_lora = 0
    else:
        load_config = config

    model = InternVLChatModel.from_pretrained(
        args.checkpoint, low_cpu_mem_usage=True, torch_dtype=torch.bfloat16,
        config=load_config,
        load_in_8bit=args.load_in_8bit, load_in_4bit=args.load_in_4bit, **kwargs).eval()

    if is_camoe:
        _wrap_camoe_model(model, config, args.checkpoint)

    if not args.load_in_8bit and not args.load_in_4bit and (not args.auto or is_camoe):
        model = model.cuda()
    return model, tokenizer
