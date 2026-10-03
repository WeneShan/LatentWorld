"""Pinned ChatGLM hidden-state interface. Frozen weights retain input gradients."""
from pathlib import Path
import sys

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .common import ROOT

GLM_REPO = 'zai-org/chatglm3-6b-32k'
GLM_REVISION = '5e12a231fe1640a5bac73363de0044be6e20b54a'


def official_classes():
    vendor = str(ROOT / 'vendor')
    if vendor not in sys.path:
        sys.path.insert(0, vendor)
    from chatglm3.configuration_chatglm import ChatGLMConfig
    from chatglm3.modeling_chatglm import ChatGLMModel, ChatGLMForConditionalGeneration
    return ChatGLMConfig, ChatGLMModel, ChatGLMForConditionalGeneration


class FrozenGLM(nn.Module):
    def __init__(self, core, gradient_checkpointing=True):
        super().__init__()
        self.core = core.requires_grad_(False).eval()
        self.dimension = core.config.hidden_size
        self.max_length = core.config.seq_length
        # Native GLM checkpointing depends on train mode. Keep the frozen model
        # in eval mode and checkpoint blocks explicitly with input gradients.
        self.core.encoder.gradient_checkpointing = False
        if gradient_checkpointing:
            for block in self.core.encoder.layers:
                original = block.forward
                def forward(*args, original=original, **kwargs):
                    if torch.is_grad_enabled():
                        return checkpoint(original, *args, use_reentrant=False, **kwargs)
                    return original(*args, **kwargs)
                block.forward = forward

    def train(self, mode=True):
        super().train(False)
        return self

    @classmethod
    def from_local(cls, directory, device, dtype=torch.bfloat16, gradient_checkpointing=True):
        directory = Path(directory)
        if not (directory / 'pytorch_model.bin.index.json').is_file():
            raise FileNotFoundError('GLM weights missing; run scripts/download_models.py --model glm explicitly')
        config_cls, _, model_cls = official_classes()
        config = config_cls.from_pretrained(str(directory), local_files_only=True)
        if (config.hidden_size, config.num_layers, config.seq_length) != (4096, 28, 32768):
            raise ValueError('Expected ChatGLM3-6B-32K configuration')
        # Use our pinned official implementation, not arbitrary code in an asset directory.
        model = model_cls.from_pretrained(str(directory), config=config, local_files_only=True,
                                         torch_dtype=dtype, low_cpu_mem_usage=True)
        return cls(model.transformer.to(device), gradient_checkpointing)

    @classmethod
    def tiny(cls, gradient_checkpointing=False):
        config_cls, core_cls, _ = official_classes()
        config = config_cls(num_layers=2, hidden_size=64, ffn_hidden_size=128,
                            kv_channels=16, num_attention_heads=4, padded_vocab_size=128,
                            seq_length=512, multi_query_attention=True, multi_query_group_num=2,
                            original_rope=True, rope_ratio=50, add_qkv_bias=True,
                            torch_dtype=torch.float32, eos_token_id=2, pad_token_id=0)
        core = core_cls(config, device=torch.device('cpu'), empty_init=False)
        # Official RMSNorm uses torch.empty: explicitly initialize the random fixture.
        with torch.no_grad():
            for name, param in core.named_parameters():
                if param.ndim == 1:
                    param.fill_(1. if name.endswith('weight') else 0.)
                else:
                    param.normal_(0, .02)
        return cls(core, gradient_checkpointing)

    def forward(self, embeddings, mask=None):
        if embeddings.ndim != 3 or embeddings.shape[-1] != self.dimension:
            raise ValueError('GLM inputs must be [batch, length, hidden_size]')
        batch, length, _ = embeddings.shape
        if not 0 < length <= self.max_length:
            raise ValueError('Full observation prefix exceeds GLM context; truncation is forbidden')
        if mask is None:
            mask = torch.ones((batch, length), device=embeddings.device, dtype=torch.long)
        if mask.shape != (batch, length) or not mask.bool().any(-1).all():
            raise ValueError('Invalid GLM padding mask')
        parameter = next(self.core.parameters())
        result = self.core(
            # GLM still reads input_ids.shape when continuous inputs are provided.
            input_ids=torch.zeros((batch, length), device=embeddings.device, dtype=torch.long),
            inputs_embeds=embeddings.to(parameter.dtype).transpose(0, 1).contiguous(),
            attention_mask=mask.long(), use_cache=False,
            output_hidden_states=False, return_dict=True)
        return result.last_hidden_state.transpose(0, 1).float()

    def embed(self, ids):
        return self.core.get_input_embeddings()(ids)

    def logits(self, embeddings):
        hidden = self(embeddings)
        head = self.core.output_layer
        return head(hidden.to(head.weight.dtype)).float()

    @torch.no_grad()
    def cached_next(self, embeddings, past=None):
        """Pinned native KV-cache call, without the HF generation wrapper."""
        batch, length, width = embeddings.shape
        offset = past[0][0].shape[0] if past is not None else 0
        if width != self.dimension or offset + length > self.max_length:
            raise ValueError('Invalid cached GLM input/context length')
        weight = next(self.core.parameters())
        positions = torch.arange(offset, offset + length, device=embeddings.device)[None].expand(batch, -1)
        result = self.core(input_ids=torch.zeros((batch, length), device=embeddings.device, dtype=torch.long),
                           inputs_embeds=embeddings.to(weight.dtype).transpose(0, 1).contiguous(),
                           position_ids=positions, past_key_values=past, use_cache=True, return_dict=True)
        head = self.core.output_layer
        logits = head(result.last_hidden_state[-1].to(head.weight.dtype)).float()
        return logits, result.past_key_values


def local_tokenizer(directory):
    official_classes()  # put the pinned vendor package on sys.path
    from chatglm3.tokenization_chatglm import ChatGLMTokenizer
    return ChatGLMTokenizer.from_pretrained(str(directory), local_files_only=True)
