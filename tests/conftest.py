"""CPU fixtures: tiny random models (a Qwen3.5-style hybrid and a dense Llama) with two different in-memory fast
tokenizers (word-level and char-level), so cross-tokenizer alignment is exercised without any download."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from platokey.models import Loaded

CORPUS = ("the cat sat on the mat . the dog bit the man . paris is the capital of france . berlin is the capital of "
          "germany . rome is in italy . a b c d e question answer document notes : ? 0 1 2 3 4 5 6 7 8 9")


def _word_tok():
    words = sorted(set(CORPUS.split()))
    vocab = {"<pad>": 0, "<unk>": 1, **{w: i + 2 for i, w in enumerate(words)}}
    t = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<pad>", unk_token="<unk>", eos_token="<pad>")


def _char_tok():
    chars = sorted(set(CORPUS))
    vocab = {"<pad>": 0, "<unk>": 1, **{c: i + 2 for i, c in enumerate(chars)}}
    t = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    return PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<pad>", unk_token="<unk>", eos_token="<pad>")


def _hybrid(vocab: int):
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    cfg = Qwen3_5TextConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                            num_key_value_heads=2, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
                            linear_key_head_dim=16, linear_value_head_dim=16, vocab_size=vocab,
                            layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"])
    return Qwen3_5ForCausalLM(cfg)


def _dense(vocab: int):
    cfg = LlamaConfig(hidden_size=48, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4,
                      num_key_value_heads=2, vocab_size=vocab, max_position_embeddings=512)
    return LlamaForCausalLM(cfg)


def _loaded(name, model, tok):
    torch.manual_seed(0)
    model = model.float().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return Loaded(name, model, tok, None, torch.device("cpu"))


@pytest.fixture(scope="session")
def word_tok():
    return _word_tok()


@pytest.fixture(scope="session")
def char_tok():
    return _char_tok()


@pytest.fixture(scope="session")
def hybrid(word_tok):
    torch.manual_seed(0)
    return _loaded("tiny-hybrid", _hybrid(len(word_tok)), word_tok)


@pytest.fixture(scope="session")
def dense(char_tok):
    torch.manual_seed(1)
    return _loaded("tiny-dense", _dense(len(char_tok)), char_tok)
