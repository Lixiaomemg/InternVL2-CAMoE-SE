from contextlib import contextmanager

from peft import PEFT_TYPE_TO_CONFIG_MAPPING, PeftType
from peft.peft_model import PEFT_TYPE_TO_MODEL_MAPPING

from .config import MoELoraConfig
from .model import MoELoraModel

@contextmanager
def hijack_peft_mappings():
    # 1. 在劫持前，先备份 Hugging Face 原生的 LoRA 映射类
    original_config = PEFT_TYPE_TO_CONFIG_MAPPING.get(PeftType.LORA)
    original_model = PEFT_TYPE_TO_MODEL_MAPPING.get(PeftType.LORA)
    
    try:
        # 2. 劫持为 CAMoE 的动态多专家架构
        PEFT_TYPE_TO_CONFIG_MAPPING[PeftType.LORA] = MoELoraConfig
        PEFT_TYPE_TO_MODEL_MAPPING[PeftType.LORA] = MoELoraModel
        yield
    finally:
        # 3. 退出 with 块时，安全地把原生映射还给系统，防止污染后续 LLM 的初始化！
        if original_config is not None:
            PEFT_TYPE_TO_CONFIG_MAPPING[PeftType.LORA] = original_config
        if original_model is not None:
            PEFT_TYPE_TO_MODEL_MAPPING[PeftType.LORA] = original_model