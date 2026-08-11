from itertools import chain

import regex as re
import torch
from peft.tuners.lora import LoraLayer, LoraModel
from peft.utils import get_quantization_config

try:
    from internvl.dist_utils import rank0_print  # 训练脚本在 internvl_chat/ 下运行
except ImportError:
    from internvl_chat.internvl.dist_utils import rank0_print  # 评测脚本在仓库根目录运行

from .layer import DMoLELinear


class MoELoraModel(LoraModel):
    def __init__(self, model, config, adapter_name):
        super().__init__(model, config, adapter_name)

    def _create_and_replace(
        self,
        lora_config,
        adapter_name,
        target,
        target_name,
        parent,
        current_key=None,
        **optional_kwargs,  # 允许接收并忽略新版 PEFT 传来的额外参数
    ):
        if lora_config.dmole_arch and not any(
            prefix in current_key for prefix in lora_config.dmole_arch
        ):
            rank0_print(
                f"Skipping {current_key} for D-MoLE because it is not in dmole_arch"
            )
            return

        if lora_config.dmole_arch and len(lora_config.dmole_arch[current_key]) == 0:
            rank0_print(
                f"Skipping {current_key} for D-MoLE because it is empty in dmole_arch"
            )
            return

        if current_key is None:
            raise ValueError(
                "Current Key shouldn't be `None` because it is the key of the target module"
            )

        rank0_print(f"Updating {current_key} for D-MoLE")

        expert_ids = num_experts = None
        if lora_config.dmole_arch:
            expert_ids = lora_config.dmole_arch.get(current_key)
            num_experts = len(expert_ids)

        # Regexp matching - Find key which matches current target_name in patterns provided
        pattern_keys = list(
            chain(lora_config.rank_pattern.keys(), lora_config.alpha_pattern.keys())
        )
        target_name_key = next(
            filter(lambda key: re.match(rf".*\.{key}$", current_key), pattern_keys),
            current_key,
        )
        r = lora_config.rank_pattern.get(target_name_key, lora_config.r)
        alpha = lora_config.alpha_pattern.get(target_name_key, lora_config.lora_alpha)
        
        
        # >>> 安全获取所有可能缺失的属性 <<<
        safe_use_rslora = getattr(lora_config, "use_rslora", False)
        safe_use_dora = getattr(lora_config, "use_dora", False)
        safe_fan_in_fan_out = getattr(lora_config, "fan_in_fan_out", False)
        safe_init_lora_weights = getattr(lora_config, "init_lora_weights", True)
        safe_lora_dropout = getattr(lora_config, "lora_dropout", 0.0)
        
        # 安全获取 runtime_config
        runtime_cfg = getattr(lora_config, "runtime_config", None)
        safe_ephemeral_offload = getattr(runtime_cfg, "ephemeral_gpu_offload", False) if runtime_cfg else False

        kwargs = {
            "r": r,
            "lora_alpha": alpha,
            "lora_dropout": safe_lora_dropout,
            "fan_in_fan_out": safe_fan_in_fan_out,
            "init_lora_weights": safe_init_lora_weights,
            "use_rslora": safe_use_rslora,
            "use_dora": safe_use_dora,
            "ephemeral_gpu_offload": safe_ephemeral_offload,
            "loaded_in_8bit": getattr(self.model, "is_loaded_in_8bit", False),
            "loaded_in_4bit": getattr(self.model, "is_loaded_in_4bit", False),
            "expert_ids": expert_ids,
            "num_experts": num_experts,
        }

        quant_methods = ["gptq", "aqlm", "awq"]
        for quant_method in quant_methods:
            quantization_config = get_quantization_config(
                self.model, method=quant_method
            )
            if quantization_config is not None:
                kwargs[f"{quant_method}_quantization_config"] = quantization_config

        # note: AdaLoraLayer is a subclass of LoraLayer, we need to exclude it
        from peft.tuners.adalora import AdaLoraLayer

        if isinstance(target, LoraLayer) and not isinstance(target, AdaLoraLayer):
            try:
                # 尝试带新参数更新
                target.update_layer(
                    adapter_name,
                    r,
                    lora_alpha=alpha,
                    lora_dropout=safe_lora_dropout,
                    init_lora_weights=safe_init_lora_weights,
                    use_rslora=safe_use_rslora,
                    use_dora=safe_use_dora,
                )
            except TypeError:
                # 兼容旧版 PEFT，去掉它不认识的新参数
                target.update_layer(
                    adapter_name,
                    r,
                    lora_alpha=alpha,
                    lora_dropout=safe_lora_dropout,
                    init_lora_weights=safe_init_lora_weights,
                )
        else:
            # 🚨 关键修复：必须直接实例化 DMoLELinear（多专家 LoRA）。
            # 原代码调用 peft 的 _create_new_module，它会创建单专家的 peft Linear，
            # 并把 num_experts/expert_ids 参数静默吞掉 —— 导致多专家隔离从未生效。
            # 这里显式用 DMoLELinear 构造，使 num_experts 个专家真正创建。
            new_module = DMoLELinear(
                target, adapter_name,
                r=r,
                lora_alpha=alpha,
                lora_dropout=safe_lora_dropout,
                fan_in_fan_out=safe_fan_in_fan_out,
                init_lora_weights=safe_init_lora_weights,
                use_rslora=safe_use_rslora,
                use_dora=safe_use_dora,
                expert_ids=expert_ids,
                num_experts=num_experts,
            )
            if adapter_name not in self.active_adapters:
                # adding an additional adapter: it is not automatically trainable
                new_module.requires_grad_(False)
            self._replace_module(parent, target_name, new_module, target)

    def set_expert_masks(self, task_ids):
        if not isinstance(task_ids, list):
            task_ids = [task_ids]
        for _, layer in self.named_modules():
            if isinstance(layer, DMoLELinear):
                # 共享专家（索引 0）恒激活；任务专家按 task_ids 激活
                expert_masks = torch.tensor(
                    [
                        1 if (expert_id == 0 or expert_id in task_ids) else 0
                        for expert_id in layer.expert_ids
                    ],
                    dtype=torch.bool,
                )
                layer.set_expert_masks(expert_masks)

    def freeze_old_experts(self, task_id):
        adapter_name = self.active_adapters[0]
        for _, layer in self.named_modules():
            if isinstance(layer, DMoLELinear):
                for i, expert_id in enumerate(layer.expert_ids):
                    # 共享专家（索引 0）永不被冻结；只冻结"非当前任务"的历史任务专家
                    if expert_id != 0 and expert_id != task_id:
                        layer.lora_A[adapter_name][i].requires_grad_(False)
                        layer.lora_B[adapter_name][i].requires_grad_(False)
