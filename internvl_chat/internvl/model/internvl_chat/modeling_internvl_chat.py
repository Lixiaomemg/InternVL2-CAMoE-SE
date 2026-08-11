import warnings
from typing import List, Optional, Tuple, Union

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch.utils.checkpoint
import transformers
from internvl_chat.internvl.conversation import get_conv_template
from internvl_chat.internvl.model.internlm2.modeling_internlm2 import InternLM2ForCausalLM
from internvl_chat.internvl.model.phi3.modeling_phi3 import Phi3ForCausalLM
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.nn import CrossEntropyLoss
from transformers import (AutoModel, GenerationConfig, LlamaForCausalLM,
                          LlamaTokenizer, Qwen2ForCausalLM)
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import ModelOutput, logging

from .configuration_internvl_chat import InternVLChatConfig
from .modeling_intern_vit import InternVisionModel, has_flash_attn

logger = logging.get_logger(__name__)


def version_cmp(v1, v2, op='eq'):
    import operator
    from packaging import version
    op_func = getattr(operator, op)
    return op_func(version.parse(v1), version.parse(v2))


class InternVLChatModel(PreTrainedModel):
    config_class = InternVLChatConfig
    main_input_name = 'pixel_values'
    base_model_prefix = 'language_model'
    _no_split_modules = ['InternVisionModel', 'LlamaDecoderLayer', 'InternLM2DecoderLayer',
                         'Phi3DecoderLayer', 'Qwen2DecoderLayer']
    _supports_flash_attn_2 = True
    supports_gradient_checkpointing = True

    def __init__(self, config: InternVLChatConfig, vision_model=None, language_model=None, use_flash_attn=True):
        super().__init__(config)

        assert version_cmp(transformers.__version__, '4.37.0', 'ge')
        image_size = config.force_image_size or config.vision_config.image_size
        patch_size = config.vision_config.patch_size
        self.patch_size = patch_size
        self.select_layer = config.select_layer
        self.template = config.template
        self.num_image_token = int((image_size // patch_size) ** 2 * (config.downsample_ratio ** 2))
        self.downsample_ratio = config.downsample_ratio
        self.ps_version = config.ps_version
        self.llm_arch_name = config.llm_config.architectures[0]
        
        use_flash_attn = use_flash_attn if has_flash_attn else False
        config.vision_config.use_flash_attn = True if use_flash_attn else False
        config.llm_config.attn_implementation = 'flash_attention_2' if use_flash_attn else 'eager'

        logger.info(f'num_image_token: {self.num_image_token}')
        logger.info(f'ps_version: {self.ps_version}')
        
        if vision_model is not None:
            self.vision_model = vision_model
        else:
            self.vision_model = InternVisionModel(config.vision_config)
            
        if language_model is not None:
            self.language_model = language_model
        else:
            if config.llm_config.architectures[0] == 'LlamaForCausalLM':
                self.language_model = LlamaForCausalLM(config.llm_config)
            elif config.llm_config.architectures[0] == 'InternLM2ForCausalLM':
                self.language_model = InternLM2ForCausalLM(config.llm_config)
            elif config.llm_config.architectures[0] == 'Phi3ForCausalLM':
                self.language_model = Phi3ForCausalLM(config.llm_config)
            elif config.llm_config.architectures[0] == 'Qwen2ForCausalLM':
                self.language_model = Qwen2ForCausalLM(config.llm_config)
            else:
                raise NotImplementedError(f'{config.llm_config.architectures[0]} is not implemented.')

        vit_hidden_size = config.vision_config.hidden_size
        llm_hidden_size = config.llm_config.hidden_size

        self.mlp1 = nn.Sequential(
            nn.LayerNorm(vit_hidden_size * int(1 / self.downsample_ratio) ** 2),
            nn.Linear(vit_hidden_size * int(1 / self.downsample_ratio) ** 2, llm_hidden_size),
            nn.GELU(),
            nn.Linear(llm_hidden_size, llm_hidden_size)
        )

        self.img_context_token_id = None
        self.conv_template = get_conv_template(self.template)
        if hasattr(config, 'system_message'):
            self.system_message = config.system_message
        else:
            self.system_message = self.conv_template.system_message
            
        # 仅保留原型，用于推理时的 Task-Free 检索
        self.register_buffer('expert_prototypes', torch.zeros(20, vit_hidden_size))

        if config.use_backbone_lora:
            self.wrap_backbone_lora(r=config.use_backbone_lora, lora_alpha=2 * config.use_backbone_lora)

        if config.use_llm_lora:
            self.wrap_llm_lora(r=config.use_llm_lora, lora_alpha=2 * config.use_llm_lora)

        # ===== OPD 视觉 token 剪枝（默认关闭，use_opd=True 才构建）=====
        self.use_opd = getattr(config, "use_opd", False)
        if self.use_opd:
            # selector 输出每个视觉 token 的保留分数（值越大越应保留）
            self.visual_token_selector = nn.Sequential(
                nn.Linear(llm_hidden_size, llm_hidden_size // 2),
                nn.GELU(),
                nn.Linear(llm_hidden_size // 2, 1),
            )
        else:
            self.visual_token_selector = None

        self.post_init()

    # =====================================================================
    # OPD：可微 Top-K 视觉 token 选择器（Gumbel-STE）
    #   与 softmax 门控不同，top-k 保证每张图精确保留 k 个 token，
    #   消除 "无预算 → 塌缩成全丢弃" 的失败模式。
    # =====================================================================
    def gumbel_topk_mask(self, logits: torch.Tensor, keep_ratio: float,
                         tau: float = 1.0, hard: bool = True, eps: float = 1e-10):
        """
        logits: [N, 1]（每个视觉 token 一个保留分数）
        返回: [N, 1] 的软/硬 mask。训练时用 Gumbel 噪声 + STE；推理时直接 top-k 硬截断。
        """
        scores = logits.squeeze(-1)            # [N]
        n = scores.numel()
        k = max(1, min(n, int(n * keep_ratio)))
        if self.training:
            u = torch.rand_like(scores)
            gumbel = -torch.log(-torch.log(u + eps) + eps)
            noisy = scores + gumbel
            soft = torch.sigmoid(noisy / tau)  # 软权重（可微）
        else:
            soft = torch.sigmoid(scores)
        topk_vals, topk_idx = torch.topk(noisy if self.training else scores, k, dim=0)
        hard_mask = torch.zeros_like(scores).scatter_(0, topk_idx, 1.0)
        if hard and self.training:
            # 直通估计器：正传用硬 mask，反传用 soft 的梯度
            mask = hard_mask + (soft - soft.detach())
        else:
            mask = hard_mask.float() if hard else soft
        return mask.unsqueeze(-1), k

    def compute_evidence_weight(self, teacher_full, teacher_deg, valid_mask, T=1.0):
        """
        视觉证据依赖度（Med-OPD 的 MEA 思想）：
          w_t = KL(p_teacher(y_t|全图) || p_teacher(y_t|图像退化))
        依赖视觉证据越强的 token，w_t 越大 → 蒸馏时越该重点监督。
        输入都是 logits [num_valid, vocab]。
        """
        pf = F.softmax(teacher_full / T, dim=-1)
        pd = F.softmax(teacher_deg / T, dim=-1)
        # KL(p_full || p_deg) = Σ pf·log(pf/pd) >= 0：图像退化后教师置信度变化越大 → 越依赖视觉
        # ⚠️ 注意方向：Σ pf·log_pd - Σ pf·log_pf = -KL，是反的；这里用 log_pf - log_pd
        log_pf = (pf + 1e-10).log()
        log_pd = (pd + 1e-10).log()
        w = (pf * (log_pf - log_pd)).sum(dim=-1)  # [num_valid]
        # 与 valid_mask 对齐（valid_mask 是 bool），非标签位置权重 0
        w = w * valid_mask.to(w.dtype)
        if w.sum() > 0:
            w = w / w.sum() * valid_mask.sum().to(w.dtype)  # 归一化：均值=1
        return w.detach()

    def compute_cka_loss(self, vis_features, text_features):
        if vis_features.size(0) <= 1 or text_features.size(0) <= 1:
            return torch.tensor(0.0, device=vis_features.device)
            
        vis = vis_features.float()
        txt = text_features.float()

        # 长度对齐：如果视觉和文本特征数量不一致，通过随机降采样对齐长度
        min_len = min(vis.size(0), txt.size(0))
        if vis.size(0) > min_len:
            indices = torch.randperm(vis.size(0), device=vis.device)[:min_len]
            vis = vis[indices]
        if txt.size(0) > min_len:
            indices = torch.randperm(txt.size(0), device=txt.device)[:min_len]
            txt = txt[indices]

        vis_c = vis - vis.mean(dim=0, keepdim=True)
        txt_c = txt - txt.mean(dim=0, keepdim=True)

        c_vis = torch.mm(vis_c.t(), vis_c)
        c_txt = torch.mm(txt_c.t(), txt_c)

        d = c_vis.size(0)
        if d > 0:
            c_vis = c_vis / d
            c_txt = c_txt / d

        hsic = (c_vis * c_txt).sum()
        norm_vis = torch.sqrt((c_vis * c_vis).sum() + 1e-8)
        norm_txt = torch.sqrt((c_txt * c_txt).sum() + 1e-8)

        cka = hsic / (norm_vis * norm_txt + 1e-8)
        cka = torch.clamp(cka, min=0.0, max=1.0)
        
        return (1.0 - cka).to(vis_features.dtype)

    def update_and_route_experts(self, pixel_values, task_id, update_prototype=True):
        # 共享专家（索引 0）永远激活。返回值传给 set_expert_masks，
        # 其中 set_expert_masks 也会强制保留索引 0，这里显式返回双保险。
        # 推理阶段 (Task-Free)：无任务边界，完全基于视觉全局特征检索历史原型
        if not self.training:
            if task_id <= 1 and self.expert_prototypes[0].sum() == 0:
                return [0, 1]
            with torch.no_grad():
                patch_embeds = self.vision_model.embeddings.patch_embedding(pixel_values.to(self.dtype))
                batch_feature = patch_embeds.flatten(2).transpose(1, 2).mean(dim=1).mean(dim=0).float()

                valid_mask = (self.expert_prototypes.sum(dim=-1) != 0)
                valid_prototypes = self.expert_prototypes[valid_mask]

                if len(valid_prototypes) == 0:
                    return [0, 1]

                similarities = F.cosine_similarity(batch_feature.unsqueeze(0), valid_prototypes, dim=-1)
                best_old_expert_idx = torch.argmax(similarities).item() + 1
            return [0, best_old_expert_idx]

        # 训练阶段：直接使用 Task ID 激活对应的新专家（共享专家恒激活），并动量更新原型（供推理用）
        if update_prototype:
            with torch.no_grad():
                patch_embeds = self.vision_model.embeddings.patch_embedding(pixel_values.to(self.dtype))
                batch_feature = patch_embeds.flatten(2).transpose(1, 2).mean(dim=1).mean(dim=0).float()

                # 原型池只存任务专家（expert_id 1..T -> 原型索引 0..T-1），共享专家无原型
                old_proto = self.expert_prototypes[task_id - 1]
                if old_proto.sum() == 0:
                    self.expert_prototypes[task_id - 1] = batch_feature
                else:
                    self.expert_prototypes[task_id - 1] = 0.9 * old_proto + 0.1 * batch_feature
        # update_prototype=False（OPD 教师前向）：只返回专家激活，不更新原型

        return [0, task_id]

    def wrap_backbone_lora(self, r=128, lora_alpha=256, lora_dropout=0.05):
        lora_config = LoraConfig(
            r=r, target_modules=['attn.qkv', 'attn.proj', 'mlp.fc1', 'mlp.fc2'],
            lora_alpha=lora_alpha, lora_dropout=lora_dropout,
        )
        self.vision_model = get_peft_model(self.vision_model, lora_config)
        self.vision_model.print_trainable_parameters()

    def wrap_llm_lora(self, r=128, lora_alpha=256, lora_dropout=0.05):
        if self.llm_arch_name == 'InternLM2ForCausalLM':
            target_modules = ['attention.wqkv', 'attention.wo', 'feed_forward.w1', 'feed_forward.w2', 'feed_forward.w3']
        elif self.llm_arch_name == 'Phi3ForCausalLM':
            target_modules = ['mlp.down_proj', 'mlp.gate_up_proj', 'self_attn.o_proj', 'self_attn.qkv_proj']
        elif self.llm_arch_name in ['Qwen2ForCausalLM', 'LlamaForCausalLM']:
            target_modules = ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj',
                              'mlp.gate_proj', 'mlp.down_proj', 'mlp.up_proj']
        else:
            raise NotImplementedError
        lora_config = LoraConfig(
            r=r, target_modules=target_modules, lora_alpha=lora_alpha,
            lora_dropout=lora_dropout, task_type='CAUSAL_LM'
        )
        self.language_model = get_peft_model(self.language_model, lora_config)
        self.language_model.enable_input_require_grads()
        self.language_model.print_trainable_parameters()

    def forward(
                self, pixel_values: torch.FloatTensor, input_ids: torch.LongTensor = None,
                attention_mask: Optional[torch.Tensor] = None, position_ids: Optional[torch.LongTensor] = None,
                image_flags: Optional[torch.LongTensor] = None, past_key_values: Optional[List[torch.FloatTensor]] = None,
                labels: Optional[torch.LongTensor] = None, use_cache: Optional[bool] = None,
                output_attentions: Optional[bool] = None, output_hidden_states: Optional[bool] = None,
                return_dict: Optional[bool] = None, statistics: Optional[torch.LongTensor] = None,
                loss_weight: Optional[List] = None, loss_reduction_all_gather: Optional[bool] = False,
                # ===== OPD：教师 logits 由 trainer 前向传入；教师前向 enable_token_drop=False =====
                teacher_logits: Optional[torch.FloatTensor] = None,
                teacher_deg_logits: Optional[torch.FloatTensor] = None,
                enable_token_drop: Optional[bool] = None,
                mask_all_visual: bool = False,
                update_prototype: bool = True,
        ) -> Union[Tuple, CausalLMOutputWithPast]:
            return_dict = return_dict if return_dict is not None else self.config.use_return_dict

            use_cka_loss = getattr(self.config, "use_cka_loss", False)
            use_opd = getattr(self, "use_opd", False)
            if (use_cka_loss or use_opd) and self.training and labels is not None:
                # 强制输出隐层状态，以提取 LLM 的深层文本特征（CKA）与 OPD 诊断。
                # labels is None 的教师前向不强制，节省显存。
                output_hidden_states = True

            image_flags = image_flags.squeeze(-1)
            input_embeds = self.language_model.get_input_embeddings()(input_ids).clone()

            task_id = getattr(self.config, "task_id", 1)
            active_experts = self.update_and_route_experts(pixel_values, task_id, update_prototype=update_prototype)

            # 双端 MoE：同时通知视觉模型和语言模型当前应激活的专家
            if hasattr(self.vision_model, "set_expert_masks"):
                self.vision_model.set_expert_masks(active_experts)
            if hasattr(self.language_model, "set_expert_masks"):
                self.language_model.set_expert_masks(active_experts)

            vit_embeds = self.extract_feature(pixel_values)
            vit_embeds = vit_embeds[image_flags == 1]
            # 未剪枝视觉特征备份：CKA 用它，避免“剪枝稀疏化”与“跨模态对齐”互相打架
            vit_embeds_orig = vit_embeds

            # ===== OPD 视觉 token 剪枝（预算 top-k）=====
            # do_drop：训练与推理默认都剪（on-policy 一致）；教师前向显式 enable_token_drop=False
            do_drop = use_opd and self.visual_token_selector is not None and (
                enable_token_drop if enable_token_drop is not None
                else (self.training or getattr(self.config, "opd_drop_eval", True)))
            keep_mask = token_keep_logits = None
            if do_drop:
                token_keep_logits = self.visual_token_selector(vit_embeds)   # [N_vit, 1]
                keep_ratio = getattr(self.config, "opd_keep_ratio", 0.5)
                keep_mask, _k = self.gumbel_topk_mask(
                    token_keep_logits, keep_ratio=keep_ratio,
                    tau=getattr(self.config, "opd_tau", 1.0), hard=True)
                vit_embeds = vit_embeds * keep_mask
            if mask_all_visual:
                # 退化教师：视觉输入整体 mask 掉 → 教师只能靠文本先验预测
                vit_embeds = torch.zeros_like(vit_embeds)

            B, N, C = input_embeds.shape
            input_embeds = input_embeds.reshape(B * N, C)
            input_ids_flat = input_ids.reshape(B * N)
            selected = (input_ids_flat == self.img_context_token_id)

            vit_embeds_flat = vit_embeds.reshape(-1, C)
            input_embeds[selected] = vit_embeds_flat
            input_embeds = input_embeds.reshape(B, N, C)

            # 被丢弃的视觉 token 退出注意力计算（mask 而非 compact，保持序列长度与教师 logits 对齐）
            if do_drop and keep_mask is not None and attention_mask is not None:
                attention_mask = attention_mask.clone()
                attention_mask_flat = attention_mask.reshape(-1)
                attention_mask_flat[selected] = attention_mask_flat[selected] * keep_mask.reshape(-1).long()
                attention_mask = attention_mask_flat.reshape(B, N)

            outputs = self.language_model(
                inputs_embeds=input_embeds, attention_mask=attention_mask, position_ids=position_ids,
                past_key_values=past_key_values, use_cache=use_cache, output_attentions=output_attentions,
                output_hidden_states=output_hidden_states, return_dict=return_dict,
            )
            logits = outputs.logits

            loss = None
            if labels is not None:
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                loss_fct = CrossEntropyLoss()
                shift_logits_flat = shift_logits.view(-1, self.language_model.config.vocab_size)
                shift_labels_flat = shift_labels.view(-1).to(shift_logits.device)

                valid_labels_count = (shift_labels_flat != -100).sum()
                if valid_labels_count == 0:
                    loss = torch.nan_to_num(shift_logits_flat.sum()) * 0.0
                else:
                    loss = loss_fct(shift_logits_flat, shift_labels_flat)

                if torch.isnan(loss):
                    loss = torch.nan_to_num(shift_logits_flat.sum()) * 0.0

                # 初始化报告变量（供最外层返回对象挂载）
                ce_loss_report = cka_loss_report = opd_loss_report = None
                ce_loss_comp = cka_loss_comp = None
                keep_ratio_report = None

                # ===== OPD 蒸馏损失（仅学生前向 + 有教师信号时）=====
                if self.training and use_opd and do_drop and teacher_logits is not None:
                    T = getattr(self.config, "opd_temperature", 2.0)
                    valid = (shift_labels_flat != -100)
                    if valid.sum() > 0:
                        vocab_size = self.language_model.config.vocab_size
                        tt = teacher_logits[..., :-1, :].reshape(-1, vocab_size)[valid]
                        st = shift_logits_flat[valid]
                        # 只对标签位置蒸馏（修复旧实现 KL 覆盖非标签/填充位置的问题）
                        kl = F.kl_div(
                            F.log_softmax(st / T, dim=-1),
                            F.softmax(tt / T, dim=-1),
                            reduction='none').sum(-1)                      # [num_valid]
                        # 证据加权：越依赖视觉证据的 token 监督越强（Med-OPD MEA）
                        if getattr(self.config, "opd_evidence_deg", True) and teacher_deg_logits is not None:
                            dt = teacher_deg_logits[..., :-1, :].reshape(-1, vocab_size)[valid]
                            ones = torch.ones(tt.size(0), device=tt.device).bool()
                            w = self.compute_evidence_weight(tt, dt, ones, T)
                            kl = kl * w
                        kl_loss = kl.mean()

                        # 决策质量奖励：让保留分数整体高于丢弃分数（强化 top-k 判别性）
                        margin_loss = torch.tensor(0.0, device=logits.device)
                        margin_weight = getattr(self.config, "opd_margin_weight", 0.01)
                        if margin_weight > 0 and token_keep_logits is not None:
                            s = torch.sigmoid(token_keep_logits.squeeze(-1))
                            n = s.numel()
                            k = max(1, min(n, int(n * getattr(self.config, "opd_keep_ratio", 0.5))))
                            if 0 < k < n:
                                margin_loss = s.topk(k).values.mean() - s.topk(n - k, largest=False).values.mean()

                        loss = (loss
                                + getattr(self.config, "opd_loss_weight", 1.0) * kl_loss
                                + margin_weight * (1.0 - margin_loss))
                        opd_loss_report = kl_loss.detach()
                        keep_ratio_report = keep_mask.mean().item()

                # ===== CKA：视觉用“未剪枝”输入特征，避免与 sparsity 冲突 =====
                if self.training and use_cka_loss and outputs.hidden_states is not None:
                    # 获取 LLM 最后一层的输出特征 (已融合文本专家的知识)
                    final_hidden_states = outputs.hidden_states[-1]
                    final_hidden_flat = final_hidden_states.reshape(B * N, -1)

                    # 根据 cka_mode 选择不同的对齐层级组合
                    cka_mode = getattr(self.config, "cka_mode", "current")
                    if cka_mode == "deep":
                        # 深对深：视觉用 LLM 最后一层中图像 token 位置的隐状态
                        vis_expert_outputs = final_hidden_flat[selected]
                        text_expert_outputs = final_hidden_flat[~selected]
                    elif cka_mode == "shallow":
                        # 浅对浅：视觉用输入层（vit_embeds），文本用第一层 transformer 之后
                        first_hidden_flat = outputs.hidden_states[1].reshape(B * N, -1)
                        vis_expert_outputs = vit_embeds_orig
                        text_expert_outputs = first_hidden_flat[~selected]
                    else:
                        # current（默认）：视觉用输入层，文本用最后一层
                        vis_expert_outputs = vit_embeds_orig
                        text_expert_outputs = final_hidden_flat[~selected]

                    cka_loss = self.compute_cka_loss(vis_expert_outputs, text_expert_outputs)

                    cka_alpha = getattr(self.config, "cka_loss_weight", 0.1)
                    # ===== 分别记录纯 CE loss 与纯 CKA loss（供训练日志输出）=====
                    ce_loss_report = loss.detach()       # 未叠加 CKA 的纯 CE loss
                    cka_loss_report = cka_loss.detach()  # 纯 CKA loss
                    # ===== 供梯度诊断：图张量（未 detach），可分别反传 =====
                    ce_loss_comp = loss                  # 纯 CE（尚未加 CKA）
                    cka_loss_comp = cka_loss             # 纯 CKA
                    loss = loss + cka_alpha * cka_loss

            if not return_dict:
                output = (logits,) + outputs[1:]
                return (loss,) + output if loss is not None else output

            output_obj = CausalLMOutputWithPast(
                loss=loss, logits=logits, past_key_values=outputs.past_key_values,
                hidden_states=outputs.hidden_states, attentions=outputs.attentions,
            )
            # 把 CKA 诊断张量挂载到最终返回对象（trainer/诊断脚本使用）
            if ce_loss_comp is not None:
                output_obj.ce_loss = ce_loss_report
                output_obj.cka_loss = cka_loss_report
                output_obj.ce_loss_comp = ce_loss_comp
                output_obj.cka_loss_comp = cka_loss_comp
            if opd_loss_report is not None:
                output_obj.opd_loss = opd_loss_report
                output_obj.keep_ratio = keep_ratio_report
            return output_obj

    def pixel_shuffle(self, x, scale_factor=0.5):
        n, w, h, c = x.size()
        x = x.view(n, w, int(h * scale_factor), int(c / scale_factor))
        x = x.permute(0, 2, 1, 3).contiguous()
        x = x.view(n, int(h * scale_factor), int(w * scale_factor),
                   int(c / (scale_factor * scale_factor)))
        if self.ps_version == 'v1':
            warnings.warn("In ps_version 'v1', the height and width have not been swapped back, "
                          'which results in a transposed image.')
        else:
            x = x.permute(0, 2, 1, 3).contiguous()
        return x

    def extract_feature(self, pixel_values):
        if self.select_layer == -1:
            vit_embeds = self.vision_model(
                pixel_values=pixel_values,
                output_hidden_states=False,
                return_dict=True).last_hidden_state
        else:
            vit_embeds = self.vision_model(
                pixel_values=pixel_values,
                output_hidden_states=True,
                return_dict=True).hidden_states[self.select_layer]
        vit_embeds = vit_embeds[:, 1:, :]

        h = w = int(vit_embeds.shape[1] ** 0.5)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], h, w, -1)
        vit_embeds = self.pixel_shuffle(vit_embeds, scale_factor=self.downsample_ratio)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], -1, vit_embeds.shape[-1])
        vit_embeds = self.mlp1(vit_embeds)
        return vit_embeds

    def batch_chat(self, tokenizer, pixel_values, questions, generation_config, num_patches_list=None,
                   history=None, return_history=False, IMG_START_TOKEN='<img>', IMG_END_TOKEN='</img>',
                   IMG_CONTEXT_TOKEN='<IMG_CONTEXT>', verbose=False, image_counts=None):
        if history is not None or return_history:
            print('Now multi-turn chat is not supported in batch_chat.')
            raise NotImplementedError

        if image_counts is not None:
            num_patches_list = image_counts

        img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        self.img_context_token_id = img_context_token_id

        queries = []
        for idx, num_patches in enumerate(num_patches_list):
            question = questions[idx]
            if pixel_values is not None and '<image>' not in question:
                question = '<image>\n' + question
            template = get_conv_template(self.template)
            template.system_message = self.system_message
            template.append_message(template.roles[0], question)
            template.append_message(template.roles[1], None)
            query = template.get_prompt()

            image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * self.num_image_token * num_patches + IMG_END_TOKEN
            query = query.replace('<image>', image_tokens, 1)
            queries.append(query)

        tokenizer.padding_side = 'left'
        model_inputs = tokenizer(queries, return_tensors='pt', padding=True)
        device = torch.device(self.language_model.device if torch.cuda.is_available() else 'cpu')
        input_ids = model_inputs['input_ids'].to(device)
        attention_mask = model_inputs['attention_mask'].to(device)
        eos_token_id = tokenizer.convert_tokens_to_ids(template.sep.strip())
        generation_config['eos_token_id'] = eos_token_id
        generation_output = self.generate(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            **generation_config
        )
        responses = tokenizer.batch_decode(generation_output, skip_special_tokens=True)
        responses = [response.split(template.sep.strip())[0].strip() for response in responses]
        return responses

    def chat(self, tokenizer, pixel_values, question, generation_config, history=None, return_history=False,
             num_patches_list=None, IMG_START_TOKEN='<img>', IMG_END_TOKEN='</img>', IMG_CONTEXT_TOKEN='<IMG_CONTEXT>',
             verbose=False):

        if history is None and pixel_values is not None and '<image>' not in question:
            question = '<image>\n' + question

        if num_patches_list is None:
            num_patches_list = [pixel_values.shape[0]] if pixel_values is not None else []
        assert pixel_values is None or len(pixel_values) == sum(num_patches_list)

        img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        self.img_context_token_id = img_context_token_id

        template = get_conv_template(self.template)
        template.system_message = self.system_message
        eos_token_id = tokenizer.convert_tokens_to_ids(template.sep.strip())

        history = [] if history is None else history
        for (old_question, old_answer) in history:
            template.append_message(template.roles[0], old_question)
            template.append_message(template.roles[1], old_answer)
        template.append_message(template.roles[0], question)
        template.append_message(template.roles[1], None)
        query = template.get_prompt()

        for num_patches in num_patches_list:
            image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * self.num_image_token * num_patches + IMG_END_TOKEN
            query = query.replace('<image>', image_tokens, 1)

        model_inputs = tokenizer(query, return_tensors='pt')
        device = torch.device(self.language_model.device if torch.cuda.is_available() else 'cpu')
        input_ids = model_inputs['input_ids'].to(device)
        attention_mask = model_inputs['attention_mask'].to(device)
        generation_config['eos_token_id'] = eos_token_id
        generation_output = self.generate(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            **generation_config
        )
        response = tokenizer.batch_decode(generation_output, skip_special_tokens=True)[0]
        response = response.split(template.sep.strip())[0].strip()
        history.append((question, response))
        if return_history:
            return response, history
        else:
            query_to_print = query.replace(IMG_CONTEXT_TOKEN, '')
            query_to_print = query_to_print.replace(f'{IMG_START_TOKEN}{IMG_END_TOKEN}', '<image>')
            if verbose:
                print(query_to_print, response)
            return response

    @torch.no_grad()
    def generate(
            self,
            pixel_values: Optional[torch.FloatTensor] = None,
            input_ids: Optional[torch.FloatTensor] = None,
            attention_mask: Optional[torch.LongTensor] = None,
            visual_features: Optional[torch.FloatTensor] = None,
            generation_config: Optional[GenerationConfig] = None,
            output_hidden_states: Optional[bool] = None,
            **generate_kwargs,
    ) -> torch.LongTensor:

        assert self.img_context_token_id is not None
        if pixel_values is not None:
            # ===== 专家激活 =====
            # generate() 直接调用 language_model 自回归解码，绕过了 forward()，
            # 而 forward() 是唯一设置专家掩码的地方。若不在此显式激活，掩码会
            # 停留在默认“全激活”，导致当前 checkpoint 的多个任务专家同时参与
            # 前向计算，进而触发 DMoLE router（构造为 out_features 维）与
            # gate_in（输入侧 x.mean 为 in_features 维）的维度不匹配而崩溃。
            # 训练阶段 generate() 不会被调用，这里按 eval 语义路由即可。
            task_id = getattr(self.config, "task_id", 1)
            if self.training:
                active_experts = [0, task_id]
            else:
                active_experts = self.update_and_route_experts(pixel_values, task_id)
            if hasattr(self.vision_model, "set_expert_masks"):
                self.vision_model.set_expert_masks(active_experts)
            if hasattr(self.language_model, "set_expert_masks"):
                self.language_model.set_expert_masks(active_experts)

            if visual_features is not None:
                vit_embeds = visual_features
            else:
                vit_embeds = self.extract_feature(pixel_values)
            # ===== OPD 推理剪枝（on-policy：与训练一样主动丢弃冗余视觉 token）=====
            # generate() 不走 forward()，这里手动复刻剪枝逻辑，保证推理与训练行为一致
            opd_keep_mask = None
            if getattr(self, "use_opd", False) and self.visual_token_selector is not None \
                    and getattr(self.config, "opd_drop_eval", True):
                keep_ratio = getattr(self.config, "opd_keep_ratio", 0.5)
                opd_keep_mask, _k = self.gumbel_topk_mask(
                    self.visual_token_selector(vit_embeds),
                    keep_ratio=keep_ratio, tau=getattr(self.config, "opd_tau", 1.0), hard=True)
                vit_embeds = vit_embeds * opd_keep_mask
            input_embeds = self.language_model.get_input_embeddings()(input_ids)
            B, N, C = input_embeds.shape
            input_embeds = input_embeds.reshape(B * N, C)

            input_ids_flat = input_ids.reshape(B * N)
            selected = (input_ids_flat == self.img_context_token_id)

            assert selected.sum() != 0
            input_embeds[selected] = vit_embeds.reshape(-1, C).to(input_embeds.device)

            input_embeds = input_embeds.reshape(B, N, C)
        else:
            input_embeds = self.language_model.get_input_embeddings()(input_ids)
            opd_keep_mask = None
            
        # ------------------------------------------------------------------
        # 自包含解码循环：不使用 language_model.generate()。
        # 原因：本项目打包的 InternLM2 实现（transformers 4.53 已无原生
        # internlm2）不继承 GenerationMixin、且使用旧式 tuple KV cache，
        # 直接调用 generate() 会导致 inputs_embeds 生成路径失效（输出为空）。
        # 这里手动逐 token 自回归解码，直接复用旧式 cache 格式。
        # ------------------------------------------------------------------
        defaults = {}
        model_gc = GenerationConfig.from_model_config(self.language_model.config)
        for _name in ['max_new_tokens', 'min_new_tokens', 'do_sample', 'temperature',
                      'top_p', 'top_k', 'eos_token_id', 'pad_token_id', 'bos_token_id']:
            defaults[_name] = getattr(model_gc, _name, None)
        if isinstance(generation_config, dict):
            defaults.update(generation_config)
        elif generation_config is not None:
            defaults.update(generation_config.to_dict())
        for _name in list(defaults.keys()):
            if _name in generate_kwargs:
                defaults[_name] = generate_kwargs.pop(_name)

        device = input_embeds.device
        batch_size = input_embeds.shape[0]
        if attention_mask is None:
            attention_mask = torch.ones((batch_size, input_embeds.shape[1]),
                                        dtype=torch.long, device=device)
        else:
            attention_mask = attention_mask.to(device)

        # OPD：被丢弃的视觉 token 也退出注意力计算（仅 prefill 的图像位置）
        if opd_keep_mask is not None:
            attention_mask = attention_mask.clone()
            am_flat = attention_mask.reshape(-1)
            am_flat[selected] = am_flat[selected] * opd_keep_mask.reshape(-1).long()
            attention_mask = am_flat.reshape(batch_size, -1)

        eos_token_id = defaults['eos_token_id']
        if eos_token_id is None:
            eos_token_id = self.language_model.config.eos_token_id
        eos_ids = set(eos_token_id) if isinstance(eos_token_id, (list, tuple)) else \
            ({int(eos_token_id)} if eos_token_id is not None else set())

        pad_token_id = defaults['pad_token_id']
        if pad_token_id is None:
            pad_token_id = self.language_model.config.pad_token_id
        if pad_token_id is None and eos_ids:
            pad_token_id = sorted(eos_ids)[0]
        if pad_token_id is None:
            pad_token_id = 0
        pad_token_id = int(pad_token_id)

        max_new_tokens = int(defaults['max_new_tokens']) if defaults['max_new_tokens'] else 200
        max_new_tokens = max(1, max_new_tokens)
        min_new_tokens = int(defaults['min_new_tokens']) if defaults['min_new_tokens'] else 0

        do_sample = bool(defaults['do_sample'])
        temperature = float(defaults['temperature']) if defaults['temperature'] else 1.0
        if temperature <= 0.0:
            do_sample = False
            temperature = 1.0
        top_p = float(defaults['top_p']) if defaults['top_p'] else 1.0
        top_k = int(defaults['top_k']) if defaults['top_k'] else 0

        emb_fn = self.language_model.get_input_embeddings()
        past_key_values = None
        gen_ids = torch.empty((batch_size, 0), dtype=torch.long, device=device)
        unfinished = torch.ones(batch_size, dtype=torch.bool, device=device)

        for step in range(max_new_tokens):
            if past_key_values is None:
                outputs = self.language_model(
                    inputs_embeds=input_embeds,
                    attention_mask=attention_mask,
                    use_cache=True,
                    return_dict=True,
                    output_hidden_states=output_hidden_states,
                )
            else:
                outputs = self.language_model(
                    inputs_embeds=emb_fn(next_ids.unsqueeze(1)),
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    use_cache=True,
                    return_dict=True,
                    output_hidden_states=output_hidden_states,
                )

            logits = outputs.logits[:, -1, :].float()  # [B, V]
            past_key_values = outputs.past_key_values

            # 未达到最小生成长度前，禁止输出 EOS
            if step < min_new_tokens and eos_ids:
                logits = logits.clone()
                for eid in eos_ids:
                    if 0 <= eid < logits.size(-1):
                        logits[:, eid] = float('-inf')

            if do_sample:
                if temperature != 1.0:
                    logits = logits / temperature
                if top_k > 0:
                    k = min(top_k, logits.size(-1))
                    topk_vals, _ = torch.topk(logits, k)
                    logits[logits < topk_vals[:, -1:]] = float('-inf')
                probs = F.softmax(logits, dim=-1)
                if 0.0 < top_p < 1.0:
                    sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
                    cumsum = torch.cumsum(sorted_probs, dim=-1)
                    remove_mask = cumsum - sorted_probs > top_p
                    remove_mask[..., 0] = False
                    probs[sorted_idx[remove_mask]] = 0.0
                    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-9)
                next_ids = torch.multinomial(probs, num_samples=1).squeeze(-1)
            else:
                next_ids = logits.argmax(dim=-1)

            # 已结束的样本填入 pad 继续占位，避免干扰其他样本
            next_ids = torch.where(unfinished, next_ids,
                                   torch.full_like(next_ids, pad_token_id))
            gen_ids = torch.cat([gen_ids, next_ids.unsqueeze(1)], dim=1)

            finished_now = torch.zeros(batch_size, dtype=torch.bool, device=device)
            for eid in eos_ids:
                finished_now |= (next_ids == eid)
            unfinished &= ~finished_now

            attention_mask = torch.cat(
                [attention_mask, torch.ones((batch_size, 1), dtype=attention_mask.dtype, device=device)],
                dim=1)

            if not unfinished.any():
                break

        # 与 transformers generate(inputs_embeds=...) 的返回一致：
        # 只返回“新生成的 token”（不含 prompt），否则 batch_chat 的
        # response.split(template.sep.strip()) 会把整段 prompt 带进答案。
        return gen_ids

    @property
    def lm_head(self):
        return self.language_model.get_output_embeddings()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def get_output_embeddings(self):
        return self.language_model.get_output_embeddings()