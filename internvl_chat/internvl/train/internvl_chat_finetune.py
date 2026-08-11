
import logging
import math
import os
import random
import sys
import traceback
import warnings
from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial
from typing import Dict, Literal, Optional

import numpy as np

try:
    import orjson as json
except:
    import json

import torch
import torch.distributed as dist
import torch.nn as nn
import transformers
from internvl.dist_utils import init_dist
from internvl.model.internlm2.modeling_internlm2 import InternLM2ForCausalLM
from internvl.model.internvl_chat import (InternVisionConfig,
                                          InternVisionModel,
                                          InternVLChatConfig,
                                          InternVLChatModel)
from internvl.patch import (concat_pad_data_collator,
                            replace_internlm2_attention_class,
                            replace_llama_attention_class,
                            replace_llama_rmsnorm_with_fused_rmsnorm,
                            replace_phi3_attention_class,
                            replace_qwen2_attention_class,
                            replace_train_dataloader, replace_train_sampler)
from internvl.train.constants import (BOX_END_TOKEN, BOX_START_TOKEN,
                                      IMG_CONTEXT_TOKEN, IMG_END_TOKEN,
                                      IMG_START_TOKEN, QUAD_END_TOKEN,
                                      QUAD_START_TOKEN, REF_END_TOKEN,
                                      REF_START_TOKEN)
from internvl.train.dataset import (ConcatDataset, TCSLoader,
                                    WeightedConcatDataset, build_transform,
                                    check_conversations_repetition,
                                    dynamic_preprocess, preprocess,
                                    preprocess_internlm,
                                    preprocess_internvl2_5, preprocess_mpt,
                                    preprocess_phi3)
from internvl.train.dataset_packed import PackedDataset, packed_collate_fn
from PIL import Image, ImageFile, PngImagePlugin, UnidentifiedImageError
from torch.utils.data import Dataset
from transformers import (AutoConfig, AutoModelForCausalLM, AutoTokenizer,
                          HfArgumentParser, Trainer, TrainingArguments,
                          set_seed)
from transformers.trainer_utils import get_last_checkpoint
from transformers.utils.logging import (enable_default_handler,
                                        enable_explicit_format, set_verbosity)

from internvl.dmole.config import MoELoraConfig
from internvl.dmole.mapping import hijack_peft_mappings
from peft import get_peft_model

try:
    from petrel_client.client import Client
    from petrel_client.common.config import Config
    has_tcs_loader = True
except ImportError as E:
    print('petrel_client is not installed. Using PIL to load images.')
    has_tcs_loader = False

IGNORE_INDEX = -100
Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True
MaximumDecompressedSize = 1024
MegaByte = 2 ** 20
PngImagePlugin.MAX_TEXT_CHUNK = MaximumDecompressedSize * MegaByte

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)

os.environ['TOKENIZERS_PARALLELISM'] = 'true'

@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default=None)
    vision_path: Optional[str] = field(default=None)
    llm_path: Optional[str] = field(default=None)
    mlp_path: Optional[str] = field(default=None)
    freeze_llm: bool = field(default=False)
    freeze_backbone: bool = field(default=False)
    freeze_mlp: bool = field(default=False)
    unfreeze_vit_layers: int = field(default=0)
    vision_select_layer: int = field(default=-1)
    use_backbone_lora: int = field(default=0)
    use_llm_lora: int = field(default=0)
    unfreeze_lm_head: bool = field(default=False)
    grad_checkpoint: bool = field(default=True)
    drop_path_rate: float = field(default=0.0)
    ps_version: Literal['v1', 'v2'] = field(default='v2')
    use_fast_tokenizer: bool = field(default=False)
    use_liger: bool = field(default=False)
    continual_model_path: Optional[str] = field(default=None, metadata={'help': '上一个增量任务的检查点路径'})
    use_camoe: bool = field(default=False, metadata={'help': '是否启用双端 MoE 完全隔离框架'})
    task_id: int = field(default=1, metadata={'help': '当前持续学习的任务阶段 ID'})
    cka_loss_weight: float = field(default=0.1, metadata={'help': '跨模态 CKA 对齐损失的权重 alpha'})
    #=================================
    use_cka_loss: bool = field(default=True, metadata={'help': '是否开启 CKA 对齐 (默认关闭)'})
    # ===== Shared Expert 超参 =====
    shared_lr_scale: float = field(default=0.2, metadata={'help': '共享专家（索引0）相对主学习率的缩放，默认 0.2x'})
    shared_anchor_lambda: float = field(default=1e-3, metadata={'help': '共享专家 L2 锚定到 task-1 状态的权重 lambda'})
    # ===== OPD（On-Policy Distillation）视觉 token 剪枝 =====
    use_opd: bool = field(default=False, metadata={'help': '是否开启 OPD：全 token 教师蒸馏主动剪枝的学生'})
    opd_keep_ratio: float = field(default=0.5, metadata={'help': '视觉 token 保留比例（预算 top-k）'})
    opd_tau: float = field(default=1.0, metadata={'help': 'Gumbel-STE 温度'})
    opd_temperature: float = field(default=2.0, metadata={'help': 'KL 蒸馏温度 T'})
    opd_loss_weight: float = field(default=1.0, metadata={'help': 'OPD KL 蒸馏损失的权重'})
    opd_margin_weight: float = field(default=0.01, metadata={'help': '决策质量奖励权重（保留分>丢弃分）'})
    opd_evidence_deg: bool = field(default=True, metadata={'help': '用退化图像教师计算证据加权（Med-OPD MEA）；False 则均匀加权'})
    opd_drop_eval: bool = field(default=True, metadata={'help': '推理/评估时是否同样剪枝（on-policy 一致）'})
@dataclass
class DataTrainingArguments:
    max_seq_length: int = field(default=8192)
    force_image_size: int = field(default=448)
    down_sample_ratio: float = field(default=0.5)
    pad2square: bool = field(default=False)
    conv_style: str = field(default='internlm2-chat')
    meta_path: str = field(default=None)
    use_data_resampling: bool = field(default=False)
    dynamic_image_size: bool = field(default=False)
    use_thumbnail: bool = field(default=False)
    min_dynamic_patch: int = field(default=1)
    max_dynamic_patch: int = field(default=12)
    min_num_frame: int = field(default=8)
    max_num_frame: int = field(default=32)
    normalize_type: Literal['imagenet', 'clip', 'siglip'] = field(default='imagenet')
    use_packed_ds: bool = field(default=False)
    num_images_expected: int = field(default=40)
    max_packed_tokens: int = field(default=8192)
    max_buffer_size: int = field(default=20)
    log_freq: int = field(default=1000)
    strict_mode: bool = field(default=True)
    replacement: bool = field(default=False)
    allow_overflow: bool = field(default=False)
    loss_reduction: str = field(default='token')
    loss_reduction_all_gather: bool = field(default=False)

class LazySupervisedDataset(Dataset):
    """Dataset for supervised fine-tuning."""

    def __init__(
        self, template_name, meta, tokenizer, tcs_loader, ds_name, num_image_token,
        image_size=448, is_train=True, pad2square=False, group_by_length=False,
        dynamic_image_size=False, use_thumbnail=False, min_dynamic_patch=1,
        max_dynamic_patch=12, min_num_frame=8, max_num_frame=32, sampling_method='rand',
        repeat_time=1, normalize_type='imagenet', use_packed_ds=False, data_rank=0,
        data_world_size=1, distributed_mode=False, force_shuffle=False, random_seed=0,
    ):
        super(LazySupervisedDataset, self).__init__()
        self.ds_name = ds_name
        self.tokenizer = tokenizer
        self.template_name = template_name
        self.num_image_token = num_image_token
        logger.info(f'[Dataset] num_image_token: {num_image_token}')
        logger.info(f'[Dataset] dynamic_image_size: {dynamic_image_size}')
        logger.info(f'[Dataset] use_thumbnail: {use_thumbnail}')
        logger.info(f'[Dataset] min_dynamic_patch: {min_dynamic_patch}, max_dynamic_patch: {max_dynamic_patch}')

        self.image_size = image_size
        self.is_train = is_train
        self.pad2square = pad2square
        self.max_num_frame = max_num_frame
        self.min_num_frame = min_num_frame
        self.sampling_method = sampling_method

        self.use_packed_ds = use_packed_ds
        self.data_rank = data_rank
        self.data_world_size = data_world_size
        self.worker_id = None
        self.worker_state_key = None
        self.worker_distributed = False
        self.distributed_mode = distributed_mode
        self.dataset_type = 'pair'
        self.max_num_images = 1
        self.max_tokens = tokenizer.model_max_length
        self.force_shuffle = force_shuffle
        self._state_dict = {}

        logger.info('Formatting inputs...Skip in lazy mode')
        assert meta['annotation'].endswith('jsonl'), f'annotation must be jsonl, but got {meta["annotation"]}'

        with open(meta['annotation'], 'r') as f:
            self.raw_data = f.readlines()
            if repeat_time < 1:
                self.raw_data = self.raw_data[:int(len(self.raw_data) * repeat_time)]
            if repeat_time > 1:
                assert isinstance(repeat_time, int)
                self.raw_data = self.raw_data * repeat_time

        self.rng = np.random.default_rng(seed=random_seed)
        if self.force_shuffle:
            self.rng.shuffle(self.raw_data)

        self.root = meta['root']
        self.cached_data_dict = {}
        self.tcs_loader = tcs_loader
        self.group_by_length = group_by_length
        self.dynamic_image_size = dynamic_image_size
        self.use_thumbnail = use_thumbnail
        self.min_dynamic_patch = min_dynamic_patch
        self.max_dynamic_patch = max_dynamic_patch
        self.normalize_type = normalize_type

        if self.group_by_length:
            self.conv2length = {} 
            self.length = []
            for data_item in self.raw_data:
                data_item = json.loads(data_item)
                # 🚀 新增兼容层：如果发现是 VQA 格式，动态转换为对话格式
                if 'conversations' not in data_item and 'question' in data_item and 'answer' in data_item:
                    data_item['conversations'] = [
                        {'from': 'human', 'value': data_item['question']},
                        {'from': 'gpt', 'value': str(data_item['answer'])}
                    ]
                
                if 'length' in data_item:
                    token_length = data_item['length'] 
                else:
                    conversations = '\n'.join([temp['value'] for temp in data_item['conversations']])


                    str_length = len(conversations)
                    if str_length not in self.conv2length:
                        token_length = tokenizer(
                            conversations, return_tensors='pt', padding=False, truncation=False,
                        ).input_ids.size(1)
                        self.conv2length[str_length] = token_length + num_image_token * (
                                    max_dynamic_patch + use_thumbnail)
                    else:
                        token_length = self.conv2length[str_length]
                self.length.append(token_length)

    def __len__(self):
        return len(self.raw_data)

    def get_preprocess_function(self):
        if self.template_name == 'Hermes-2':
            preprocess_function = preprocess_mpt
        elif self.template_name == 'internlm2-chat':
            preprocess_function = preprocess_internlm
        elif self.template_name == 'phi3-chat':
            preprocess_function = preprocess_phi3
        elif self.template_name == 'internvl2_5':
            preprocess_function = preprocess_internvl2_5
        else:
            preprocess_function = preprocess
        return preprocess_function

    def load_image(self, image_path):
        if self.tcs_loader is not None and 's3://' in image_path:
            return self.tcs_loader(image_path)
        return Image.open(image_path).convert('RGB')

    def get_image_path(self, image_path):
        if image_path.startswith('s3://'):
            image_path = self.root + image_path
        else:
            image_path = os.path.join(self.root, image_path)
        return image_path

    def get_transform(self):
        transform = build_transform(is_train=self.is_train, input_size=self.image_size,
                                    pad2square=self.pad2square, normalize_type=self.normalize_type)
        return transform

    def multi_modal_get_item(self, data_item):
        transform = self.get_transform()
        if '<image>' not in data_item['conversations'][0]['value']:
            data_item['conversations'][0]['value'] = '<image>\n' + data_item['conversations'][0]['value']

        image_path = self.get_image_path(data_item['image'])
        image = self.load_image(image_path)

        if self.dynamic_image_size:
            images = dynamic_preprocess(image, min_num=self.min_dynamic_patch, max_num=self.max_dynamic_patch,
                                        image_size=self.image_size, use_thumbnail=self.use_thumbnail)
        else:
            images = [image]

        pixel_values = [transform(image) for image in images]
        pixel_values = torch.stack(pixel_values)

        num_patches = pixel_values.size(0)
        if not self.dynamic_image_size:
            assert num_patches == 1, f'The number of patches should be 1, but got {num_patches}.'

        preprocess_function = self.get_preprocess_function()
        ret = preprocess_function(self.template_name, [deepcopy(data_item['conversations'])],
                                  self.tokenizer, [self.num_image_token * num_patches],
                                  group_by_length=self.group_by_length,
                                  use_packed_ds=self.use_packed_ds, ds_name=self.ds_name)

        position_ids = ret['attention_mask'].long().cumsum(-1) - 1
        position_ids.masked_fill_(ret['attention_mask'] == 0, 1)
        image_end_token_id = self.tokenizer.convert_tokens_to_ids(IMG_END_TOKEN)
        assert (ret['input_ids'][0] == image_end_token_id).sum() == 1, f'image tokens are truncated, this dataset is {self.ds_name}'

        ret = dict(
            input_ids=ret['input_ids'][0],
            labels=ret['labels'][0],
            attention_mask=ret['attention_mask'][0],
            position_ids=position_ids[0],
            pixel_values=pixel_values,
            image_flags=torch.tensor([1] * num_patches, dtype=torch.long)
        )
        return ret

    def multi_modal_multi_image_get_item(self, data_item):
        transform = self.get_transform()
        images, num_tiles = [], []
        num_image = len(data_item['image'])
        for image_path in data_item['image']:
            image_path = self.get_image_path(image_path)
            image = self.load_image(image_path)
            if self.dynamic_image_size:
                image = dynamic_preprocess(image, min_num=self.min_dynamic_patch,
                                           max_num=max(1, self.max_dynamic_patch // num_image),
                                           image_size=self.image_size, use_thumbnail=self.use_thumbnail)
                images += image
                num_tiles.append(len(image))
            else:
                images.append(image)
                num_tiles.append(1)
        pixel_values = [transform(image) for image in images]
        pixel_values = torch.stack(pixel_values)
        num_patches = pixel_values.size(0)

        preprocess_function = self.get_preprocess_function()
        num_image_tokens = [self.num_image_token * num_tile for num_tile in num_tiles]
        ret = preprocess_function(self.template_name, [deepcopy(data_item['conversations'])],
                                  self.tokenizer, num_image_tokens, group_by_length=self.group_by_length,
                                  use_packed_ds=self.use_packed_ds, ds_name=self.ds_name, num_image=num_image)

        position_ids = ret['attention_mask'].long().cumsum(-1) - 1
        position_ids.masked_fill_(ret['attention_mask'] == 0, 1)
        image_end_token_id = self.tokenizer.convert_tokens_to_ids(IMG_END_TOKEN)
        assert (ret['input_ids'][0] == image_end_token_id).sum() == num_image, f'image tokens are truncated, this dataset is {self.ds_name}'

        ret = dict(
            input_ids=ret['input_ids'][0],
            labels=ret['labels'][0],
            attention_mask=ret['attention_mask'][0],
            position_ids=position_ids[0],
            pixel_values=pixel_values,
            image_flags=torch.tensor([1] * num_patches, dtype=torch.long)
        )
        return ret

    def video_get_item(self, data_item):
        transform = self.get_transform()
        if '<video>' not in data_item['conversations'][0]['value']:
            data_item['conversations'][0]['value'] = '<video>\n' + data_item['conversations'][0]['value']

        video_file = data_item['video']
        video_path = os.path.join(self.root, video_file)

        image_list = self.tcs_loader(
            video_path,
            image_type='video',
            max_num_frames=self.max_num_frame,
            min_num_frames=self.min_num_frame,
            sample=self.sampling_method,
            clip=data_item.get('clip', None))

        special_tokens = '\n'.join(['Frame-{}: <image>'.format(i + 1) for i in range(len(image_list))])
        data_item['conversations'][0]['value'] = data_item['conversations'][0]['value'].replace(
            '<video>\n', special_tokens + '\n')

        pixel_values = [transform(image) for image in image_list]
        pixel_values = torch.stack(pixel_values)
        num_patches = pixel_values.size(0)

        preprocess_function = self.get_preprocess_function()
        num_image_tokens = [self.num_image_token] * num_patches
        ret = preprocess_function(self.template_name, [deepcopy(data_item['conversations'])],
                                  self.tokenizer, num_image_tokens, group_by_length=self.group_by_length,
                                  use_packed_ds=self.use_packed_ds, ds_name=self.ds_name, num_image=num_patches)

        position_ids = ret['attention_mask'].long().cumsum(-1) - 1
        position_ids.masked_fill_(ret['attention_mask'] == 0, 1)

        ret = dict(
            input_ids=ret['input_ids'][0],
            labels=ret['labels'][0],
            attention_mask=ret['attention_mask'][0],
            position_ids=position_ids[0],
            pixel_values=pixel_values,
            image_flags=torch.tensor([1] * num_patches, dtype=torch.long)
        )
        return ret

    def pure_text_get_item(self, data_item):
        transform = self.get_transform()
        image = Image.new('RGB', (224, 224), (255, 255, 255))
        images = dynamic_preprocess(image, min_num=self.min_dynamic_patch, max_num=1,
                                    image_size=self.image_size, use_thumbnail=self.use_thumbnail)

        pixel_values = [transform(image) for image in images]
        pixel_values = torch.stack(pixel_values)
        num_patches = pixel_values.size(0)

        assert num_patches == 1, f'The number of patches should be 1, but got {num_patches}.'

        preprocess_function = self.get_preprocess_function()
        ret = preprocess_function(self.template_name, [deepcopy(data_item['conversations'])],
                                  self.tokenizer, [self.num_image_token * num_patches], text_only=True,
                                  group_by_length=self.group_by_length, use_packed_ds=self.use_packed_ds,
                                  ds_name=self.ds_name)

        position_ids = ret['attention_mask'].long().cumsum(-1) - 1
        position_ids.masked_fill_(ret['attention_mask'] == 0, 1)

        ret = dict(
            input_ids=ret['input_ids'][0],
            labels=ret['labels'][0],
            attention_mask=ret['attention_mask'][0],
            position_ids=position_ids[0],
            pixel_values=pixel_values,
            image_flags=torch.tensor([0] * num_patches, dtype=torch.long)
        )
        return ret

    def _enable_worker_distributed(self):
        if (
            self.distributed_mode
            and not self.worker_distributed
            and self.worker_id is not None
        ):
            self.worker_distributed = True
            self.raw_data = self.raw_data[self.worker_id::self.num_workers]
            logger.info(f'worker_distributed is enabled, {self.num_workers=}, {len(self.raw_data)=}')

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        if i >= len(self.raw_data):
            if self.use_packed_ds:
                raise NotImplementedError
            else:
                i = i % len(self.raw_data)

        try_cnt, max_try = 0, 10
        while True:
            if try_cnt > max_try:
                raise StopIteration
            try:
                data_item = json.loads(self.raw_data[i])
                # 🚀 新增兼容层：保证前向传播时数据格式一致
                if 'conversations' not in data_item and 'question' in data_item and 'answer' in data_item:
                    data_item['conversations'] = [
                        {'from': 'human', 'value': data_item['question']},
                        {'from': 'gpt', 'value': str(data_item['answer'])}
                    ]
                if 'image' in data_item and len(data_item['image']) != 0:
                    if type(data_item['image']) == list:
                        ret = self.multi_modal_multi_image_get_item(data_item)
                    else:
                        ret = self.multi_modal_get_item(data_item)
                elif 'video' in data_item and data_item['video'] is not None and data_item['video'] != '':
                    ret = self.video_get_item(data_item)
                else:
                    ret = self.pure_text_get_item(data_item)
                break
            except Exception as e:
                try_cnt += 1
                print(e, self.ds_name, flush=True)
                if not isinstance(e, (UnidentifiedImageError, FileNotFoundError)):
                    traceback.print_exc()
                data_item = json.loads(self.raw_data[i])
                if 'image' in data_item:
                    if type(data_item['image']) == list:
                        images = [self.root + item for item in data_item['image']]
                        print(f'Failed to load image: {images}, the dataset is: {self.ds_name}')
                    else:
                        if data_item['image'].startswith('s3://'):
                            data_path = self.root + data_item['image']
                        else:
                            data_path = os.path.join(self.root, data_item['image'])
                        print(f'Failed to load image: {data_path}, the dataset is: {self.ds_name}')
                elif 'video' in data_item:
                    data_path = os.path.join(self.root, data_item['video'])
                    print(f'Failed to load video: {data_path}, the dataset is: {self.ds_name}')
                i = random.randint(0, len(self.raw_data) - 1)
        return ret

    def __iter__(self):
        self._enable_worker_distributed()
        start_idx = 0

        assert self.worker_state_key is not None
        if self.worker_state_key in self._state_dict and len(self._state_dict[self.worker_state_key]) > 0:
            start_idx = self._state_dict[self.worker_state_key]['current_idx']

            self._state_dict.pop(self.worker_state_key)

        if self.worker_id == 0:
            logger.info(
                f'[{self.ds_name}] [Worker id {self.worker_id}] '
                f'begin to iter with {start_idx=}'
            )

        for i in range(start_idx, len(self)):
            yield self[i]


def build_datasets(
    data_args, tokenizer, tcs_loader, model, group_by_length=False, dynamic_image_size=False,
    use_thumbnail=False, min_dynamic_patch=1, max_dynamic_patch=12, min_num_frame=8,
    max_num_frame=32, normalize_type='imagenet',
):
    datasets = []
    lengths = []
    data_rank = dist.get_rank()
    data_world_size = dist.get_world_size()
    ds_collections = json.loads(open(data_args.meta_path).read())
    for ds_idx, ds_name in enumerate(ds_collections.keys()):
        repeat_time = ds_collections[ds_name]['repeat_time']
        if 'max_dynamic_patch' in ds_collections[ds_name]:
            max_num = ds_collections[ds_name]['max_dynamic_patch']
            logger.info(f'max_dynamic_patch is set to {max_num} according to the meta file')
        else:
            max_num = max_dynamic_patch
        dataset = LazySupervisedDataset(
            data_args.conv_style, ds_collections[ds_name], tokenizer, tcs_loader, ds_name=ds_name,
            num_image_token=model.num_image_token, image_size=data_args.force_image_size,
            is_train=ds_collections[ds_name]['data_augment'], pad2square=data_args.pad2square,
            group_by_length=group_by_length and not data_args.use_packed_ds,
            dynamic_image_size=dynamic_image_size, use_thumbnail=use_thumbnail,
            min_dynamic_patch=min_dynamic_patch, max_dynamic_patch=max_num, min_num_frame=min_num_frame,
            max_num_frame=max_num_frame, repeat_time=repeat_time, normalize_type=normalize_type,
            use_packed_ds=data_args.use_packed_ds, data_rank=data_rank, data_world_size=data_world_size,
            distributed_mode=data_args.use_packed_ds, force_shuffle=data_args.use_packed_ds, random_seed=ds_idx,
        )
        logger.info(f'Add dataset: {ds_name} with length: {len(dataset)}')
        datasets.append(dataset)
        if data_args.use_data_resampling:
            lengths.append(math.sqrt(len(dataset)))
        else:
            lengths.append(len(dataset))

    if data_args.use_packed_ds:
        total_length = sum(lengths)
        train_dataset = PackedDataset(
            tokenizer=tokenizer, data_rank=data_rank, data_world_size=data_world_size, datasets=datasets,
            dataset_weight=[l / total_length for l in lengths], num_images_expected=data_args.num_images_expected,
            max_packed_tokens=data_args.max_packed_tokens, max_buffer_size=data_args.max_buffer_size,
            log_freq=data_args.log_freq, strict_mode=data_args.strict_mode, replacement=data_args.replacement,
            allow_overflow=data_args.allow_overflow, allow_deduplicated_ds_name=False,
        )
    elif data_args.use_data_resampling:
        total_length = sum(lengths)
        weights = [l / total_length for l in lengths]
        train_dataset = WeightedConcatDataset(datasets, weights)
    else:
        train_dataset = ConcatDataset(datasets)
    return train_dataset


def len2weight(x, loss_reduction):
    if x == 0:
        return x
    if loss_reduction == 'token':
        return 1
    if loss_reduction == 'sample':
        return 1 / x
    if loss_reduction == 'square':
        return 1 / (x ** 0.5)
    raise NotImplementedError(loss_reduction)



class CAMoETrainer(Trainer):
    def __init__(self, *args, shared_anchor_path=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.shared_anchor = None
        self.shared_anchor_lambda = getattr(self.args, "shared_anchor_lambda", 0.0)
        # 共享专家 L2 锚定：task_id > 1 时加载 task-1 训练结束时的共享专家权重
        if shared_anchor_path and os.path.exists(shared_anchor_path):
            from safetensors.torch import load_file
            state = load_file(shared_anchor_path)
            self.shared_anchor = {k: v for k, v in state.items()}
            logger.info(f"🔗 Loaded shared expert anchor ({len(self.shared_anchor)} tensors) "
                        f"from {shared_anchor_path}")

    def get_optimizer_grouped_parameters(self):
        """共享专家（索引 0）使用低学习率，其余参数保持默认分组。"""
        no_decay = ["bias", "LayerNorm.weight", "layernorm.weight",
                    "ln_1.weight", "ln_2.weight", "downsample.0.weight"]
        shared_lr_scale = getattr(self.args, "shared_lr_scale", 0.2)

        shared_params, params_decay, params_no_decay = [], [], []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            # 共享专家标志：lora_A/B 的索引 0（约定索引 0 = 共享专家）
            is_shared = (".lora_A.default.0." in name) or (".lora_B.default.0." in name)
            # OPD selector 是跨任务共享组件，同样低学习率，防止被单一任务带偏
            is_shared = is_shared or ("visual_token_selector" in name)
            if is_shared:
                shared_params.append(param)
            elif any(nd in name for nd in no_decay):
                params_no_decay.append(param)
            else:
                params_decay.append(param)

        optimizer_grouped_parameters = [
            {"params": params_decay, "weight_decay": self.args.weight_decay},
            {"params": params_no_decay, "weight_decay": 0.0},
            # 共享专家：低学习率，防止被最新任务带偏
            {"params": shared_params, "weight_decay": self.args.weight_decay,
             "lr": self.args.learning_rate * shared_lr_scale},
        ]
        return optimizer_grouped_parameters

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        use_camoe = getattr(self.args, "use_camoe", False)
        use_opd = getattr(self.args, "use_opd", False)

        if use_camoe and use_opd and model.training:
            # ===== OPD：先跑“全 token 教师”，再让“剪枝学生”去蒸馏教师 =====
            # 教师前向：不剪枝、不更新原型、无梯度；退化教师用于证据加权（Med-OPD MEA）
            t_inputs = {k: v for k, v in inputs.items() if k != "labels"}
            with torch.no_grad():
                teacher_out = model(**t_inputs, enable_token_drop=False, update_prototype=False,
                                    output_hidden_states=False)
                teacher_logits = teacher_out.logits.detach()
                teacher_deg_logits = None
                if getattr(self.args, "opd_evidence_deg", True):
                    deg_out = model(**t_inputs, enable_token_drop=False, update_prototype=False,
                                    mask_all_visual=True, output_hidden_states=False)
                    teacher_deg_logits = deg_out.logits.detach()
            # 学生前向：主动剪枝视觉 token，蒸馏教师 logits
            outputs = model(**inputs, teacher_logits=teacher_logits,
                            teacher_deg_logits=teacher_deg_logits,
                            enable_token_drop=True, update_prototype=True,
                            output_hidden_states=True)
        elif use_camoe:
            outputs = model(**inputs, output_hidden_states=True)
        else:
            outputs = model(**inputs)

        base_loss = outputs.loss
        if not use_camoe:
            return (base_loss, outputs) if return_outputs else base_loss

        # ===== 在训练日志中分别输出 CE / CKA / OPD 损失 =====
        log_metrics = {}
        if getattr(outputs, "ce_loss", None) is not None:
            log_metrics["ce_loss"] = outputs.ce_loss.item()
        if getattr(outputs, "cka_loss", None) is not None:
            log_metrics["cka_loss"] = outputs.cka_loss.item()
        if getattr(outputs, "opd_loss", None) is not None:
            log_metrics["opd_loss"] = outputs.opd_loss.item()
        if getattr(outputs, "keep_ratio", None) is not None:
            log_metrics["keep_ratio"] = outputs.keep_ratio
        if log_metrics:
            self.log(log_metrics)

        # ===== 共享专家 L2 锚定（EWC 思想）：拉向 task-1 的通用知识状态 =====
        if self.shared_anchor is not None and self.shared_anchor_lambda > 0:
            anchor_loss = None
            for name, param in model.named_parameters():
                if (".lora_A.default.0." in name or ".lora_B.default.0." in name) \
                        and name in self.shared_anchor:
                    term = ((param - self.shared_anchor[name].to(param.device)) ** 2).sum()
                    anchor_loss = term if anchor_loss is None else anchor_loss + term
            if anchor_loss is not None:
                base_loss = base_loss + self.shared_anchor_lambda * anchor_loss
                log_metrics["shared_anchor_loss"] = anchor_loss.item()
                self.log(log_metrics)

        total_loss = base_loss
        return (total_loss, outputs) if return_outputs else total_loss


def main():
    replace_llama_rmsnorm_with_fused_rmsnorm()
    replace_train_sampler()
    replace_train_dataloader()

    launcher = os.environ.get('LAUNCHER', 'slurm')
    init_dist(launcher=launcher, backend='nccl')
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith('.json'):
        model_args, data_args, training_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    training_args.use_camoe = model_args.use_camoe
    training_args.use_packed_ds = data_args.use_packed_ds
    # ===== 共享专家超参同步到 TrainingArguments =====
    training_args.shared_lr_scale = model_args.shared_lr_scale
    training_args.shared_anchor_lambda = model_args.shared_anchor_lambda

    logging.basicConfig(
        format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
        datefmt='%m/%d/%Y %H:%M:%S',
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    if training_args.should_log:
        transformers.utils.logging.set_verbosity_info()

    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    set_verbosity(log_level)
    enable_default_handler()
    enable_explicit_format()

    last_checkpoint = None
    if os.path.isdir(training_args.output_dir) and training_args.do_train and not training_args.overwrite_output_dir:
        last_checkpoint = get_last_checkpoint(training_args.output_dir)

    set_seed(training_args.seed)

    tokenizer_path = model_args.model_name_or_path or model_args.llm_path
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path, add_eos_token=False, trust_remote_code=True, use_fast=model_args.use_fast_tokenizer)
    tokenizer.tokenizer_path = tokenizer_path
    tokenizer.model_max_length = data_args.max_seq_length
    
    token_list = [IMG_START_TOKEN, IMG_END_TOKEN, IMG_CONTEXT_TOKEN,
                  QUAD_START_TOKEN, QUAD_END_TOKEN, REF_START_TOKEN,
                  REF_END_TOKEN, BOX_START_TOKEN, BOX_END_TOKEN]
    num_new_tokens = tokenizer.add_tokens(token_list, special_tokens=True)
    img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    tcs_loader = TCSLoader('~/petreloss.conf') if has_tcs_loader else None

    if data_args.use_packed_ds:
        replace_internlm2_attention_class()
        replace_qwen2_attention_class()
        replace_phi3_attention_class()
        replace_llama_attention_class()

    InternVLChatConfig.has_no_defaults_at_init = True

    if model_args.model_name_or_path is not None:
        logger.info('Loading InternVLChatModel...')
        config = InternVLChatConfig.from_pretrained(model_args.model_name_or_path)
        config.vision_config.drop_path_rate = model_args.drop_path_rate
        if config.llm_config.model_type == 'internlm2':
            config.llm_config.attn_implementation = 'flash_attention_2' 
        else:
            config.llm_config._attn_implementation = 'flash_attention_2'
            
        config.template = data_args.conv_style
        config.select_layer = model_args.vision_select_layer
        config.dynamic_image_size = data_args.dynamic_image_size
        config.use_thumbnail = data_args.use_thumbnail
        config.ps_version = model_args.ps_version
        config.min_dynamic_patch = data_args.min_dynamic_patch
        config.max_dynamic_patch = data_args.max_dynamic_patch
        config.task_id = model_args.task_id
        config.use_cka_loss = model_args.use_cka_loss
        config.cka_loss_weight = model_args.cka_loss_weight
        # ===== OPD config 注入（模型 forward 通过 self.config 读取）=====
        config.use_opd = model_args.use_opd
        config.opd_keep_ratio = model_args.opd_keep_ratio
        config.opd_tau = model_args.opd_tau
        config.opd_temperature = model_args.opd_temperature
        config.opd_loss_weight = model_args.opd_loss_weight
        config.opd_margin_weight = model_args.opd_margin_weight
        config.opd_evidence_deg = model_args.opd_evidence_deg
        config.opd_drop_eval = model_args.opd_drop_eval
        model = InternVLChatModel.from_pretrained(
            model_args.model_name_or_path, torch_dtype=torch.bfloat16, config=config)
    else:
        # [ ... 省略 base_model_loading 代码 ... ]
        pass
     
    model.img_context_token_id = img_context_token_id
    assert model.config.downsample_ratio == data_args.down_sample_ratio

    patch_size = model.config.vision_config.patch_size
    if model.config.vision_config.image_size != data_args.force_image_size:
        model.vision_model.resize_pos_embeddings(old_size=model.config.vision_config.image_size,
                                                 new_size=data_args.force_image_size,
                                                 patch_size=patch_size)
        model.config.vision_config.image_size = data_args.force_image_size
    model.config.force_image_size = data_args.force_image_size
    model.num_image_token = int((data_args.force_image_size // patch_size) ** 2 * (data_args.down_sample_ratio ** 2))

    if num_new_tokens > 0:
        model.language_model.resize_token_embeddings(len(tokenizer))
        output_embeddings = model.language_model.get_output_embeddings().weight.data
        output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)
        output_embeddings[-num_new_tokens:] = output_embeddings_avg

        model.config.llm_config.vocab_size = len(tokenizer)
        model.language_model.config.vocab_size = len(tokenizer)

    model.language_model.config.use_cache = False
    model.vision_model.gradient_checkpointing = True
    model.vision_model.encoder.gradient_checkpointing = True
    if model_args.grad_checkpoint:
        model.language_model._set_gradient_checkpointing()

    train_dataset = build_datasets(
        data_args, tokenizer, tcs_loader, model, group_by_length=training_args.group_by_length,
        dynamic_image_size=data_args.dynamic_image_size, use_thumbnail=data_args.use_thumbnail,
        min_dynamic_patch=data_args.min_dynamic_patch, max_dynamic_patch=data_args.max_dynamic_patch,
        normalize_type=data_args.normalize_type, min_num_frame=data_args.min_num_frame,
        max_num_frame=data_args.max_num_frame)

    def _freeze_params(module):
        for param in module.parameters():
            param.requires_grad = False

    if model_args.freeze_backbone:
        _freeze_params(model.vision_model)
    if model_args.freeze_llm:
        model.language_model = model.language_model.eval()
        _freeze_params(model.language_model)
    if model_args.unfreeze_lm_head:
        model.language_model.lm_head.requires_grad = True

    # if model_args.use_camoe and model_args.use_backbone_lora > 0:
    if model_args.use_camoe:
        logger.info(f"🚀 Initializing CAMoE Dynamic Expert Pool (Task ID: {model_args.task_id})")
        # 索引 0 = 共享专家（永远激活，慢 LR + L2 锚定）；索引 1..task_id = 各任务专家
        expert_ids = [0] + list(range(1, model_args.task_id + 1))
        # ----------------------------------------------------
        # 1. 注入视觉端 MoE 专家
        # ----------------------------------------------------
        if model_args.use_backbone_lora > 0:
            v_target_modules = ["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"]
            v_dmole_arch_dict = {}
            for name, _ in model.vision_model.named_modules():
                if any(target in name for target in v_target_modules):
                    v_dmole_arch_dict[name] = expert_ids

            vision_camoe_config = MoELoraConfig(
                r=model_args.use_backbone_lora,
                lora_alpha=2 * model_args.use_backbone_lora,
                target_modules=v_target_modules,
                dmole_arch=v_dmole_arch_dict,
            )
            with hijack_peft_mappings():
                model.vision_model = get_peft_model(model.vision_model, vision_camoe_config)
            model.config.use_backbone_lora = model_args.use_backbone_lora

        # ----------------------------------------------------
        # 2. 注入文本端 (LLM) MoE 专家
        # ----------------------------------------------------
        if model_args.use_llm_lora > 0:
            if model.llm_arch_name == 'InternLM2ForCausalLM':
                llm_targets = ['attention.wqkv', 'attention.wo', 'feed_forward.w1', 'feed_forward.w2', 'feed_forward.w3']
            elif model.llm_arch_name in ['Qwen2ForCausalLM', 'LlamaForCausalLM']:
                llm_targets = ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj', 'mlp.gate_proj', 'mlp.down_proj', 'mlp.up_proj']
            else:
                llm_targets = ['self_attn.qkv_proj', 'self_attn.o_proj']

            l_dmole_arch_dict = {}
            for name, _ in model.language_model.named_modules():
                if any(target in name for target in llm_targets):
                    l_dmole_arch_dict[name] = expert_ids

            llm_camoe_config = MoELoraConfig(
                r=model_args.use_llm_lora,
                lora_alpha=2 * model_args.use_llm_lora,
                target_modules=llm_targets,
                dmole_arch=l_dmole_arch_dict,
            )
            with hijack_peft_mappings():
                model.language_model = get_peft_model(model.language_model, llm_camoe_config)
            model.config.use_llm_lora = model_args.use_llm_lora

        # 类型转换兜底
        model.vision_model.to(torch.bfloat16)
        model.language_model.to(torch.bfloat16)

        # ----------------------------------------------------
        # 3. 严格参数隔离：冻结旧任务专家
        # ----------------------------------------------------
        logger.info("🛡️ Freezing all previous experts to achieve strict parameter isolation...")
        if hasattr(model.vision_model, "freeze_old_experts"):
            model.vision_model.freeze_old_experts(model_args.task_id)
            model.vision_model.set_expert_masks([model_args.task_id])
        if hasattr(model.language_model, "freeze_old_experts"):
            model.language_model.freeze_old_experts(model_args.task_id)
            model.language_model.set_expert_masks([model_args.task_id])

    # 4. 加载历史任务权重
    if getattr(model_args, "task_id", 1) > 1 and model_args.continual_model_path is not None:
        logger.info(f"🔄 Reloading historical weights from {model_args.continual_model_path}")
        import glob
        from safetensors.torch import load_file

        weight_files = glob.glob(os.path.join(model_args.continual_model_path, "*.safetensors"))
        if not weight_files:
            weight_files = glob.glob(os.path.join(model_args.continual_model_path, "pytorch_model*.bin"))

        for w_file in weight_files:
            state_dict = load_file(w_file) if w_file.endswith(".safetensors") else torch.load(w_file, map_location="cpu")
            model_dict = model.state_dict()
            loaded_keys = 0

            for k, v in state_dict.items():
                if k in model_dict:
                    # "expert_prototypes" 负责原型，"lora" 负责双端的 PEFT 专家模块
                    if "expert_prototypes" not in k and "lora" not in k:
                        continue
                    target = model_dict[k]
                    if target.shape != v.shape:
                        with torch.no_grad():
                            if target.dim() > 0 and target.shape[0] > v.shape[0]:
                                target[:v.shape[0]] = v 
                                loaded_keys += 1
                    else:
                        with torch.no_grad():
                            target.copy_(v)
                            loaded_keys += 1
            logger.info(f"✅ Loaded {loaded_keys} legacy tensors from {os.path.basename(w_file)}.")

    # 5. 安全初始化当前任务对应的新专家
    if model_args.use_camoe and getattr(model_args, "task_id", 1) > 0:
        logger.info(f"🧹 Zero-initializing Task {model_args.task_id} experts...")
        # 索引与 expert_id 一致：共享专家=0，任务 task_id 的专家索引 = task_id
        idx = model_args.task_id
        for model_module in [model.vision_model, model.language_model]:
            for name, module in model_module.named_modules():
                if isinstance(module, torch.nn.Module) and module.__class__.__name__ == "DMoLELinear":
                    if hasattr(module, 'lora_B') and 'default' in module.lora_B:
                        with torch.no_grad():
                            # lora_B['default'] 是 nn.ModuleList，元素是 nn.Linear（Module）。
                            # torch.nn.init 需要 tensor，必须访问 .weight。
                            torch.nn.init.zeros_(module.lora_B['default'][idx].weight)
                            import math
                            torch.nn.init.kaiming_uniform_(module.lora_A['default'][idx].weight, a=math.sqrt(5))
    logger.info("🛡️ All dynamic experts initialized safely. Backbone is secure.")
            
    if model_args.freeze_mlp:
        _freeze_params(model.mlp1)

    if dist.get_rank() == 0:
        for name, param in model.named_parameters():
            if param.requires_grad:
                logger.info(f"Trainable Param: {name}")

    set_seed(training_args.seed)
    collator = concat_pad_data_collator

    # ===== 共享专家锚定路径：task_id>1 时从历史 checkpoint 加载 task-1 的共享专家权重 =====
    shared_anchor_path = None
    if model_args.task_id > 1 and model_args.continual_model_path is not None:
        shared_anchor_path = os.path.join(model_args.continual_model_path,
                                          "shared_expert_anchor.safetensors")
        logger.info(f"🔗 Shared expert anchor path: {shared_anchor_path}")

    trainer = CAMoETrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset if training_args.do_train else None,
        eval_dataset=None,
        tokenizer=tokenizer,
        data_collator=collator,
        shared_anchor_path=shared_anchor_path,
    )

    if training_args.do_train:
        checkpoint = None
        if training_args.resume_from_checkpoint is not None:
            checkpoint = training_args.resume_from_checkpoint
        elif last_checkpoint is not None:
            checkpoint = last_checkpoint
        train_result = trainer.train(resume_from_checkpoint=checkpoint)
        trainer.save_model()

        metrics = train_result.metrics
        metrics['train_samples'] = len(train_dataset)
        trainer.log_metrics('train', metrics)
        trainer.save_metrics('train', metrics)
        trainer.save_state()

        # ===== task-1 训练完成后，保存共享专家权重作为后续任务的 L2 锚定点 =====
        if model_args.task_id == 1 and model_args.use_camoe and dist.get_rank() == 0:
            from safetensors.torch import save_file
            anchor_state = {}
            for name, param in model.named_parameters():
                if ".lora_A.default.0." in name or ".lora_B.default.0." in name:
                    anchor_state[name] = param.detach().clone().contiguous()
            if anchor_state:
                anchor_path = os.path.join(training_args.output_dir,
                                           "shared_expert_anchor.safetensors")
                save_file(anchor_state, anchor_path)
                logger.info(f"🔗 Saved shared expert anchor ({len(anchor_state)} tensors) "
                            f"-> {anchor_path}")

if __name__ == '__main__':
    main()





    