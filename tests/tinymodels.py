"""Tiny language models built in memory, for the tests that run real model code.

Nothing is downloaded. The tokenizer is a word-level vocabulary of ``w0`` to ``w299``, and
the models are randomly initialized two-layer Qwen2 networks. They predict nothing
useful, but they run exactly the code the real scoring models and watermark readers
run. Callers skip first when the ``[text]`` extra is missing.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

VOCAB = 300


def word_tokenizer(size: int = VOCAB) -> Any:
    """Build a tokenizer that maps each word ``w<i>`` to the id ``i``.

    Args:
        size: How many words.

    Returns:
        A ``transformers`` fast tokenizer. Decoding joins words with spaces, so token ids
        survive a round trip through text unchanged.
    """
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    raw = Tokenizer(models.WordLevel(vocab={f"w{i}": i for i in range(size)}, unk_token="w0"))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object=raw)


def tiny_model(seed: int, size: int = VOCAB) -> Any:
    """Build a randomly initialized causal language model over the word vocabulary.

    Args:
        seed: The seed its weights are drawn with.
        size: The vocabulary size.

    Returns:
        The model, in evaluation mode, in single precision on the CPU.
    """
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=1024,
    )
    return Qwen2ForCausalLM(config).eval()


def word_text(ids: Iterable[int]) -> str:
    """Write token ids out as text.

    Args:
        ids: The token ids.

    Returns:
        The words, separated by spaces.
    """
    return " ".join(f"w{i}" for i in ids)
