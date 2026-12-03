"""Run a pinned pair of language models over text and collect the token statistics.

This is the one module that needs the ``[text]`` extra (``torch`` and ``transformers``).
It loads an observer and a performer model from exact Hugging Face revisions, in
safetensors form only, and for each text computes the per-token numbers that
``textstats`` defines. Nothing here decides anything: it measures.

Three things keep the numbers reproducible:

- **Texts are scored one at a time.** Padding a text into a batch with others changes its
  half-precision arithmetic slightly, so a text scored alone at detection time would not
  match the same text scored in a batch at fit time. Scoring singly makes the two equal.
- **Revisions are pinned.** A model repository can change under a name; a commit cannot.
- **The device is reported.** GPU half precision and CPU single precision differ in the
  last digits, so every result names where it was computed.

The two model bodies run once per text. The vocabulary projection, which is the memory
cost (one row of vocabulary size per token), runs a slice of positions at a time.
"""

from __future__ import annotations

import os
import sys
import threading
from collections.abc import Sequence
from typing import Any

import torch
from huggingface_hub import try_to_load_from_cache
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as transformers_logging

from .profile import ModelPair
from .textstats import LENGTH_GRID, TokenStats, prefix_sums

DEVICE_ENV = "BONAFIDE_DEVICE"
"""Environment variable choosing where the models run: ``cuda``, ``cpu`` or unset for auto."""

# Positions projected to the vocabulary at once. 256 rows of a 150k-token vocabulary in
# single precision is about 150 MB per tensor, small next to the models themselves.
_POSITIONS_PER_SLICE = 256
# No tokenizer averages anywhere near this many characters per token, so text past
# this many characters per scored token cannot reach the models. Cutting it first keeps
# tokenizing a very large upload cheap.
_MAX_CHARS_PER_TOKEN = 64


def pick_device() -> str:
    """Choose where the models run.

    Returns:
        ``cuda`` or ``cpu``: the ``BONAFIDE_DEVICE`` setting if there is one, else the
        GPU when PyTorch can use one.

    Raises:
        ValueError: If ``BONAFIDE_DEVICE`` is set to something other than ``cuda`` or
            ``cpu``.
    """
    wanted = os.environ.get(DEVICE_ENV, "").strip().lower()
    if wanted in {"cuda", "cpu"}:
        return wanted
    if wanted not in {"", "auto"}:
        raise ValueError(f"{DEVICE_ENV} must be 'cuda', 'cpu' or 'auto', not {wanted!r}")
    return "cuda" if torch.cuda.is_available() else "cpu"


def _announce_download(repo: str, revision: str) -> None:
    """Say on stderr that a model is about to be downloaded, if it is not cached yet.

    Args:
        repo: The model's Hugging Face repository.
        revision: The pinned commit.
    """
    cached = try_to_load_from_cache(repo, "config.json", revision=revision)
    if not isinstance(cached, str):
        print(
            f"bonafide: downloading scoring model {repo} (first use only; several GB)",
            file=sys.stderr,
        )


def _load_model(repo: str, revision: str, *, device: str, dtype: Any) -> Any:
    _announce_download(repo, revision)
    # The weights load from disk in a second or two; a progress bar for that is noise in
    # a terminal. The setting is process-wide in transformers, so it is put back after.
    bars_were_on = transformers_logging.is_progress_bar_enabled()
    transformers_logging.disable_progress_bar()
    try:
        model = AutoModelForCausalLM.from_pretrained(
            repo, revision=revision, dtype=dtype, use_safetensors=True
        )
    finally:
        if bars_were_on:
            transformers_logging.enable_progress_bar()
    model.requires_grad_(False)
    return model.to(device).eval()


class PairScorer:
    """Scores text with an observer and a performer model that share a tokenizer.

    Args:
        pair: The model pair, with its token limit.
        tokenizer: The pair's tokenizer.
        observer: The observer, a causal language model in evaluation mode.
        performer: The performer, a causal language model in evaluation mode.
        device: Where the models are: ``cuda`` or ``cpu``.
        grid: The prefix lengths, in scored tokens, to keep statistics at.

    Attributes:
        pair: The model pair.
        pair_id: The pair's id, revisions included.
        compute: Where and how the models run, such as ``cuda/float16``.
    """

    pair: ModelPair
    pair_id: str
    compute: str

    def __init__(
        self,
        pair: ModelPair,
        tokenizer: Any,
        observer: Any,
        performer: Any,
        *,
        device: str,
        grid: Sequence[int] = LENGTH_GRID,
    ) -> None:
        self.pair = pair
        self.pair_id = pair.id
        self._tokenizer = tokenizer
        self._observer = observer
        self._performer = performer
        self._device = device
        self._grid = tuple(g for g in grid if g <= pair.max_tokens)
        self._lock = threading.Lock()
        dtype = str(next(observer.parameters()).dtype).removeprefix("torch.")
        self.compute = f"{device}/{dtype}"

    @classmethod
    def load(cls, pair: ModelPair, *, device: str | None = None) -> PairScorer:
        """Load a pair's models from the Hugging Face cache, downloading them on first use.

        On a GPU the models run in half precision; on a CPU, in single precision.

        Args:
            pair: The model pair.
            device: ``cuda`` or ``cpu``; None picks one (see `pick_device`).

        Returns:
            The scorer.

        Raises:
            ValueError: If the two models do not share a vocabulary, which the
                statistics require.
        """
        where = device or pick_device()
        dtype = torch.float16 if where == "cuda" else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(pair.observer, revision=pair.observer_revision)
        other = AutoTokenizer.from_pretrained(pair.performer, revision=pair.performer_revision)
        if tokenizer.get_vocab() != other.get_vocab():
            raise ValueError(
                f"{pair.observer} and {pair.performer} have different vocabularies; "
                "an observer and performer must share a tokenizer"
            )
        observer = _load_model(pair.observer, pair.observer_revision, device=where, dtype=dtype)
        performer = _load_model(pair.performer, pair.performer_revision, device=where, dtype=dtype)
        return cls(pair, tokenizer, observer, performer, device=where)

    def _encode(self, text: str) -> tuple[list[int], bool]:
        """Tokenize a text, cut to the pair's limit.

        Args:
            text: The text.

        Returns:
            The token ids, at most one more than the pair's limit of scored tokens, and
            whether the text ran past that.
        """
        limit = self.pair.max_tokens + 1  # the first token is context only, never scored
        max_chars = limit * _MAX_CHARS_PER_TOKEN
        ids: list[int] = self._tokenizer(text[:max_chars])["input_ids"]
        truncated = len(text) > max_chars or len(ids) > limit
        return ids[:limit], truncated

    @staticmethod
    def _body(model: Any, batch: Any) -> Any:
        """Run a model without its vocabulary projection.

        Args:
            model: The causal language model.
            batch: One text's token ids, shaped ``[1, tokens]``.

        Returns:
            The final hidden state at every position but the last, ``[tokens - 1, hidden]``:
            the last position predicts a token that was never written.
        """
        hidden = model.base_model(input_ids=batch, use_cache=False).last_hidden_state
        return hidden[0, :-1]

    def _token_stats(self, text: str) -> TokenStats:
        ids, truncated = self._encode(text)
        if len(ids) < 2:  # nothing to predict: a text needs a token and a token before it
            return TokenStats(pair=self.pair_id, n_tokens=0, truncated=truncated, prefixes=())
        batch = torch.tensor([ids], dtype=torch.long, device=self._device)
        nll: list[float] = []
        xent: list[float] = []
        var: list[float] = []
        with torch.inference_mode():
            # The model bodies, without their vocabulary projection: [1, tokens, hidden].
            seen = self._body(self._observer, batch)
            read = self._body(self._performer, batch)
            observer_head = self._observer.get_output_embeddings()
            performer_head = self._performer.get_output_embeddings()
            targets = batch[0, 1:]
            for start in range(0, len(ids) - 1, _POSITIONS_PER_SLICE):
                stop = start + _POSITIONS_PER_SLICE
                expected = torch.softmax(observer_head(seen[start:stop]).float(), dim=-1)
                log_prob = torch.log_softmax(performer_head(read[start:stop]).float(), dim=-1)
                mean = (expected * log_prob).sum(dim=-1)
                spread = (expected * (log_prob - mean.unsqueeze(-1)).square()).sum(dim=-1)
                written = log_prob.gather(-1, targets[start:stop].unsqueeze(-1)).squeeze(-1)
                nll += (-written).double().tolist()
                xent += (-mean).double().tolist()
                var += spread.double().tolist()
        return TokenStats(
            pair=self.pair_id,
            n_tokens=len(nll),
            truncated=truncated,
            prefixes=prefix_sums(nll, xent, var, grid=self._grid),
        )

    def token_stats(self, texts: Sequence[str]) -> list[TokenStats]:
        """Score texts, one at a time.

        Args:
            texts: The texts.

        Returns:
            One set of statistics per text, in order. A text of fewer than two tokens
            has no scored token and gets empty statistics.
        """
        with self._lock:  # one text on the device at a time, also across threads
            return [self._token_stats(text) for text in texts]


_SCORERS: dict[tuple[str, str], PairScorer] = {}
_SCORERS_LOCK = threading.Lock()


def shared_scorer(pair: ModelPair, *, device: str | None = None) -> PairScorer:
    """Load a pair's scorer once per process and hand the same one out after that.

    Args:
        pair: The model pair.
        device: ``cuda`` or ``cpu``; None picks one (see `pick_device`).

    Returns:
        The scorer.
    """
    where = device or pick_device()
    key = (pair.id, where)
    with _SCORERS_LOCK:
        if key not in _SCORERS:
            _SCORERS[key] = PairScorer.load(pair, device=where)
        return _SCORERS[key]
