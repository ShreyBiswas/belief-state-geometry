"""Tiny Hugging Face networks for the tests of pretrained models, built from a config.

Nothing is downloaded. network() is a Llama of 5,552 parameters, causal or attending both ways,
with or without a LoRA adapter. llada_like() is a transformers PreTrainedModel with the module names
of LLaDA, whose own class is code in its hub repository and is never loaded in a test. register()
enters a tiny model in the model table for the length of a test, so that load_model and
each_model load it by name.

Importing this module imports torch, transformers and peft: a test file gets it by
pytest.importorskip("tests.tiny").
"""

import types

import torch
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM, PretrainedConfig, PreTrainedModel

from belief_state_geometry import models
from belief_state_geometry.models import Adapter, ModelEntry, TokenLayout
from belief_state_geometry.pretrained import PretrainedModel

CAUSAL = TokenLayout((0, 1, 2), start_token=9, mask_token=None)  # spelt as Llama spells
CAUSAL_NO_START = TokenLayout((0, 1, 2), start_token=None, mask_token=None)  # as Qwen
BIDIRECTIONAL = TokenLayout((0, 1, 2), start_token=None, mask_token=10)  # as LLaDA
CAUSAL_TWO_SYMBOLS = TokenLayout((0, 1), start_token=9, mask_token=None)
BIDIRECTIONAL_TWO_SYMBOLS = TokenLayout((0, 1), start_token=None, mask_token=10)
SEVEN_MAPS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class BidirectionalLlama(LlamaForCausalLM):
    """A Llama that attends both ways: under eager attention, no mask means no mask at all."""

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__(config)
        self.model._update_causal_mask = lambda *arguments, **options: None


def config() -> LlamaConfig:
    made = LlamaConfig(
        vocab_size=11,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=80,
        tie_word_embeddings=False,
    )
    made._attn_implementation = "eager"  # the bidirectional override holds under eager only
    return made


def with_lora(network: torch.nn.Module, targets, *, seed: int) -> torch.nn.Module:
    """The network wrapped by a LoRA adapter of rank 4 whose every lora_B is drawn, not zero."""
    adapted = get_peft_model(
        network,
        LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, bias="none", target_modules=targets),
    )
    draw = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for name, parameter in adapted.named_parameters():
            if "lora_B" in name:
                parameter.copy_(0.5 * torch.randn(parameter.shape, generator=draw))
    return adapted


def network(
    attention: str, *, seed: int = 0, lora: bool = False, bf16: bool = False
) -> torch.nn.Module:
    """A Llama of 5,552 parameters, causal or bidirectional, in eval mode."""
    kind = {"causal": LlamaForCausalLM, "bidirectional": BidirectionalLlama}[attention]
    torch.manual_seed(seed)
    made = kind(config())
    if lora:
        made = with_lora(made, SEVEN_MAPS, seed=seed)
    if bf16:
        made = made.to(torch.bfloat16)
    return made.eval()


class LladaLikeConfig(PretrainedConfig):
    model_type = "llada"


class _Block(torch.nn.Module):
    """A pre-norm block with LLaDA's names: attention both ways, then a gated MLP."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.attn_norm = torch.nn.LayerNorm(width)
        self.q_proj = torch.nn.Linear(width, width, bias=False)
        self.k_proj = torch.nn.Linear(width, width, bias=False)
        self.v_proj = torch.nn.Linear(width, width, bias=False)
        self.attn_out = torch.nn.Linear(width, width, bias=False)
        self.ff_norm = torch.nn.LayerNorm(width)
        self.ff_proj = torch.nn.Linear(width, 2 * width, bias=False)
        self.up_proj = torch.nn.Linear(width, 2 * width, bias=False)
        self.ff_out = torch.nn.Linear(2 * width, width, bias=False)

    def forward(self, x, attention_bias=None, layer_past=None, use_cache=False):
        h = self.attn_norm(x)
        q, k, v = self.q_proj(h), self.k_proj(h), self.v_proj(h)
        weights = torch.softmax(q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5, dim=-1)
        x = x + self.attn_out(weights @ v)
        h = self.ff_norm(x)
        return x + self.ff_out(torch.nn.functional.silu(self.ff_proj(h)) * self.up_proj(h)), None


class _Transformer(torch.nn.Module):
    def __init__(self, blocks: int, width: int, vocabulary: int) -> None:
        super().__init__()
        self.transformer = torch.nn.ModuleDict(
            {
                "wte": torch.nn.Embedding(vocabulary, width),
                "wpe": torch.nn.Embedding(80, width),
                "blocks": torch.nn.ModuleList(_Block(width) for _ in range(blocks)),
                "ln_f": torch.nn.LayerNorm(width),
                "ff_out": torch.nn.Linear(width, vocabulary, bias=False),
            }
        )


class LladaLike(PreTrainedModel):
    """A stand-in for LLaDA's own class, with its module names; it attends both ways."""

    config_class = LladaLikeConfig

    def __init__(self, blocks: int, width: int, vocabulary: int) -> None:
        super().__init__(LladaLikeConfig())
        self.model = _Transformer(blocks, width, vocabulary)

    def get_input_embeddings(self) -> torch.nn.Module:
        return self.model.transformer.wte

    def get_output_embeddings(self) -> torch.nn.Module:
        return self.model.transformer.ff_out

    def forward(self, input_ids, use_cache=False, output_hidden_states=False):
        parts = self.model.transformer
        x = parts.wte(input_ids) + parts.wpe(
            torch.arange(input_ids.shape[1], device=input_ids.device)
        )
        hidden_states = []
        for block in parts.blocks:
            hidden_states.append(x)
            x, _ = block(x)
        x = parts.ln_f(x)
        hidden_states.append(x)
        return types.SimpleNamespace(
            logits=parts.ff_out(x),
            hidden_states=tuple(hidden_states) if output_hidden_states else None,
        )


def llada_like(
    *, blocks: int = 2, width: int = 16, vocabulary: int = 11, seed: int = 0
) -> torch.nn.Module:
    """A PreTrainedModel with LLaDA's module names and its adapter targets, in eval mode."""
    torch.manual_seed(seed)
    return LladaLike(blocks, width, vocabulary).eval()


def entry(name: str, attention: str, layout: TokenLayout, process=None) -> ModelEntry:
    """A pretrained entry for a tiny model; one trained on a process has an adapter."""
    adapter = None if process is None else Adapter(name, "0" * 64)
    return ModelEntry(
        name, "pretrained", f"tiny/{name}", "0" * 40, attention, process, layout, adapter
    )


def register(
    monkeypatch, name: str, attention: str, layout: TokenLayout, process=None, *, seed: int = 0
) -> ModelEntry:
    """Enter a tiny model in MODELS for the length of the test, loadable by name."""
    made = entry(name, attention, layout, process)
    monkeypatch.setitem(models.MODELS, name, made)
    load, check = models.load_model, models.check_loadable

    def load_model(asked):
        if asked != name:
            return load(asked)
        return PretrainedModel(made, network(attention, seed=seed, lora=process is not None))

    def check_loadable(asked):
        if asked != name:
            check(asked)

    monkeypatch.setattr(models, "load_model", load_model)
    monkeypatch.setattr(models, "check_loadable", check_loadable)
    return made
