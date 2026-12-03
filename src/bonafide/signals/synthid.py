"""The SynthID-Text watermark reader, behind the ``Signal`` port.

SynthID-Text (Dathathri et al., Nature 2024) watermarks a language model's output as it is
generated. For every token and every one of a set of secret keys, a hash of the key, the
few tokens before it and the token itself picks a bit from a random table: a *g-value*.
A watermarking generator leans toward tokens whose g-values are 1. A reader with the same
keys recomputes the g-values of a text and counts the ones.

**What this reads.** A watermark is specific to its keys, so this signal exists only for
the watermarks an operator configures (``BONAFIDE_SYNTHID``): typically the ones their own
models write. It cannot see the watermark of a service whose keys are private.

**How a count becomes evidence.** In text written without the keys, every g-value is an
independent draw from the table, so the number of ones is binomial with a known rate.
That gives an exact p-value: the chance that unwatermarked text shows at least this many
ones. No detector is trained and no threshold is tuned.

A p-value is not yet a likelihood ratio: how small it gets for watermarked text depends on
the writer's settings and the text, which a reader does not know. `watermark_evidence`
converts it with a calibrator that needs no such knowledge (Vovk and Wang, 2021). The
result is weaker than ``1 / p`` by a factor of about ``log(1/p)`` squared, and it is
certified: unwatermarked text reaches a ratio of ``c`` or more with probability at most
``1 / c``, whatever ``c``. The ratio toward AI then mixes in ``share``, the configured
share of AI-written text that carries this watermark, because AI text without the
watermark looks like human text to this test.

**Absence is not evidence.** Most AI text carries no configured watermark, so a text
without one says nothing either way. The signal reports ``applicable=False`` unless the
watermark shows more clearly than chance would explain in the texts expected to carry it
(``p < share``).

This departs from the first design, which named the weighted-mean and the Bayesian
detectors: the plain count is the one statistic with an exact null distribution, and a
conclusive-tier signal should rest on an error rate that can be stated, not estimated
(ADR-0007).

Reading g-values uses the ``transformers`` implementation that also writes the
watermark, so it needs the ``[text]`` extra.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..types import Evidence, InputContext, Modality, SignalTier
from .zeroshot import runtime_available

SYNTHID_ENV = "BONAFIDE_SYNTHID"
"""Environment variable naming a JSON file of watermark configurations to read."""

# The most tokens read from one text. The repeated-context check walks the tokens one by
# one, and a watermark that is there shows long before this.
MAX_TOKENS = 2048

# No p-value below this is used. The binomial tail keeps shrinking with every token, but
# it rests on the hash behind the g-values behaving as independent draws, which holds to
# engineering precision and not to one part in 10^30. The floor caps what one watermark
# can claim at about ten million to one.
P_FLOOR = 1e-12


def log_binomial_tail(successes: int, trials: int, rate: float) -> float:
    """Compute the log-probability that a binomial count reaches at least ``successes``.

    Args:
        successes: The count observed.
        trials: The number of draws.
        rate: The chance of a one on each draw, strictly between 0 and 1.

    Returns:
        ``log P(X >= successes)`` for ``X ~ Binomial(trials, rate)``; 0.0 when
        ``successes`` is not positive.

    Raises:
        ValueError: If the rate is not strictly between 0 and 1, or the count is more
            than the number of draws.
    """
    if not 0.0 < rate < 1.0:
        raise ValueError("a binomial rate must be strictly between 0 and 1")
    if successes > trials:
        raise ValueError("a binomial count cannot exceed its number of draws")
    if successes <= 0:
        return 0.0
    log_rate, log_miss = math.log(rate), math.log1p(-rate)
    log_choose = math.lgamma(trials + 1)
    terms = [
        log_choose
        - math.lgamma(k + 1)
        - math.lgamma(trials - k + 1)
        + k * log_rate
        + (trials - k) * log_miss
        for k in range(successes, trials + 1)
    ]
    top = max(terms)
    return min(0.0, top + math.log(math.fsum(math.exp(term - top) for term in terms)))


def watermark_evidence(log_p: float, share: float) -> float:
    """Convert the watermark test's p-value to a log-likelihood ratio toward AI.

    The p-value is first calibrated to an e-value with Vovk and Wang's averaged
    calibrator, ``(1 - p + p log p) / (p log^2 p)``. That is the likelihood ratio of a
    p-value drawn from ``Beta(k, 1)``, with ``k`` uniform on (0, 1), against a uniform
    one: an alternative that says only "smaller than chance", not how much smaller. Its
    expectation over unwatermarked text is at most 1, which is what certifies it.

    The ratio toward AI is then ``share * e + (1 - share)``: AI text carries the
    watermark with probability ``share`` and otherwise looks like human text.

    Args:
        log_p: The log of the p-value; values below ``P_FLOOR`` are raised to it.
        share: The share of AI-written text that carries the watermark.

    Returns:
        The log-likelihood ratio toward AI. It is near zero at ``p = 0.01``, about 4 at
        ``p = 1e-6`` and about 10 at ``p = 1e-9`` for a share of 0.01, and slightly
        negative for a p-value near 1.
    """
    log_p = max(log_p, math.log(P_FLOOR))
    if log_p > -1e-9:  # p = 1: the calibrator's limit is one half
        e_value = 0.5
    else:
        p = math.exp(log_p)
        e_value = (1.0 - p + p * log_p) / (p * log_p * log_p)
    return math.log1p(share * (e_value - 1.0))


@dataclass(frozen=True)
class WatermarkConfig:
    """One SynthID-Text watermark to look for.

    The first seven fields must equal the settings the watermark was written with.

    Attributes:
        name: A short name for the watermark, used in the signal's id and reports.
        tokenizer: The Hugging Face repository of the writing model's tokenizer.
        keys: The secret watermarking keys, one per tournament layer.
        ngram_len: The length of the token window each g-value is hashed from.
        context_history_size: How many recent contexts the writer tracked for repeats.
        sampling_table_size: The size of the random table g-values are drawn from.
        sampling_table_seed: The seed of that table.
        tokenizer_revision: The exact commit of the tokenizer; None for the latest.
        share: The share of AI-written text, among the text this deployment checks,
            that is expected to carry this watermark.
    """

    name: str
    tokenizer: str
    keys: tuple[int, ...]
    ngram_len: int = 5
    context_history_size: int = 1024
    sampling_table_size: int = 65536
    sampling_table_seed: int = 0
    tokenizer_revision: str | None = None
    share: float = 0.01

    def __post_init__(self) -> None:
        if not self.keys:
            raise ValueError("a watermark needs at least one key")
        if self.ngram_len < 2:
            raise ValueError("a watermark's ngram_len must be at least 2")
        if not 0.0 < self.share <= 1.0:
            raise ValueError("a watermark's share must be above 0 and at most 1")

    @property
    def fingerprint(self) -> str:
        """A 12-hex content hash of the settings; it does not reveal the keys."""
        payload = json.dumps(
            {
                "tokenizer": self.tokenizer,
                "tokenizer_revision": self.tokenizer_revision,
                "keys": list(self.keys),
                "ngram_len": self.ngram_len,
                "context_history_size": self.context_history_size,
                "sampling_table_size": self.sampling_table_size,
                "sampling_table_seed": self.sampling_table_seed,
                "share": self.share,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WatermarkConfig:
        """Build a configuration from JSON data.

        Args:
            data: The settings, by field name. ``name``, ``tokenizer`` and ``keys``
                are required.

        Returns:
            The configuration.
        """
        revision = data.get("tokenizer_revision")
        return cls(
            name=str(data["name"]),
            tokenizer=str(data["tokenizer"]),
            keys=tuple(int(key) for key in data["keys"]),
            ngram_len=int(data.get("ngram_len", 5)),
            context_history_size=int(data.get("context_history_size", 1024)),
            sampling_table_size=int(data.get("sampling_table_size", 65536)),
            sampling_table_seed=int(data.get("sampling_table_seed", 0)),
            tokenizer_revision=str(revision) if revision is not None else None,
            share=float(data.get("share", 0.01)),
        )


def load_watermarks(path: str | Path) -> list[WatermarkConfig]:
    """Read watermark configurations from a JSON file.

    Args:
        path: The file: one configuration object, or a list of them.

    Returns:
        The configurations.

    Raises:
        ValueError: If two configurations share a name.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data if isinstance(data, list) else [data]
    configs = [WatermarkConfig.from_dict(item) for item in items]
    names = [config.name for config in configs]
    if len(set(names)) != len(names):
        raise ValueError("watermark configurations must have distinct names")
    return configs


def active_watermarks() -> list[WatermarkConfig]:
    """Load the watermarks this deployment is configured to look for.

    Returns:
        The configurations in the file ``BONAFIDE_SYNTHID`` names; none if it is unset.
    """
    path = os.environ.get(SYNTHID_ENV, "").strip()
    return load_watermarks(path) if path else []


@dataclass(frozen=True)
class WatermarkReading:
    """The g-values counted in one text.

    Attributes:
        tokens: How many tokens were read.
        g_values: How many g-values were counted, repeated contexts left out.
        ones: How many of them were 1.
        rate: The chance of a 1 in unwatermarked text: the mean of the random table.
        log_p: The log of the p-value: the chance unwatermarked text shows at least
            this many ones.
    """

    tokens: int
    g_values: int
    ones: int
    rate: float
    log_p: float


def read_g_values(ids: list[int], processor: Any) -> WatermarkReading:
    """Count a token sequence's g-values and test the count against chance.

    Args:
        ids: The token ids, in order.
        processor: A ``transformers`` ``SynthIDTextWatermarkLogitsProcessor`` built with
            the watermark's settings.

    Returns:
        The reading. A sequence shorter than the watermark's n-gram has no g-values and
        a p-value of 1.
    """
    import torch

    rate = float(processor.sampling_table.float().mean())
    if len(ids) < processor.ngram_len:
        return WatermarkReading(tokens=len(ids), g_values=0, ones=0, rate=rate, log_p=0.0)
    batch = torch.tensor([ids], dtype=torch.long, device=processor.device)
    with torch.inference_mode():
        g_values = processor.compute_g_values(batch)[0]
        fresh = processor.compute_context_repetition_mask(batch)[0].bool()
        counted = g_values[fresh]
    total = int(counted.numel())
    ones = int(counted.sum().item())
    log_p = log_binomial_tail(ones, total, rate) if total else 0.0
    return WatermarkReading(tokens=len(ids), g_values=total, ones=ones, rate=rate, log_p=log_p)


class SynthIdTextSignal:
    """Looks for one configured SynthID-Text watermark in a text.

    Args:
        config: The watermark to look for.
        tokenizer: The writing model's tokenizer, if it is already loaded; None loads the
            one the configuration names, on first use.

    Attributes:
        id: The signal's id: ``synthid-text/`` and the watermark's name.
        modalities: Text only.
        tier: Conclusive: a watermark is a deliberate, keyed mark, not a statistic.
        version: The reader and a hash of the watermark's settings.
        config: The watermark this signal looks for.
    """

    id: str
    modalities = frozenset({Modality.TEXT})
    tier = SignalTier.CONCLUSIVE
    version: str
    config: WatermarkConfig

    def __init__(self, config: WatermarkConfig, *, tokenizer: Any = None) -> None:
        self.config = config
        self.id = f"synthid-text/{config.name}"
        self.version = f"synthid-text-v1+cfg/{config.fingerprint}"
        self._lock = threading.Lock()
        self._tokenizer: Any = tokenizer
        self._processor: Any = None
        self._problem: str | None = None

    def _load(self) -> str | None:
        """Load the tokenizer and build the g-value processor, once.

        Returns:
            None when both are ready, else why they are not.
        """
        with self._lock:
            if self._processor is not None or self._problem is not None:
                return self._problem
            if not runtime_available():
                self._problem = "the [text] extra is not installed: pip install 'bonafide[text]'"
                return self._problem
            try:
                import torch
                from transformers import AutoTokenizer, SynthIDTextWatermarkLogitsProcessor

                if self._tokenizer is None:
                    self._tokenizer = AutoTokenizer.from_pretrained(
                        self.config.tokenizer, revision=self.config.tokenizer_revision
                    )
                self._processor = SynthIDTextWatermarkLogitsProcessor(
                    ngram_len=self.config.ngram_len,
                    keys=list(self.config.keys),
                    sampling_table_size=self.config.sampling_table_size,
                    sampling_table_seed=self.config.sampling_table_seed,
                    context_history_size=self.config.context_history_size,
                    device=torch.device("cpu"),
                )
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                lines = str(exc).strip().splitlines()
                reason = f"{type(exc).__name__}: {lines[0]}" if lines else type(exc).__name__
                self._problem = f"the watermark's tokenizer could not be loaded ({reason})"
            return self._problem

    def applies_to(self, ctx: InputContext) -> bool:
        """Apply to any text that is not blank.

        Args:
            ctx: The input.

        Returns:
            Whether there is text to read.
        """
        return ctx.modality in self.modalities and bool(ctx.text and ctx.text.strip())

    def _silent(self, note: str, extra: dict[str, Any] | None = None) -> Evidence:
        return Evidence(
            signal_id=self.id,
            applicable=False,
            tier=self.tier,
            model_version=self.version,
            detail={"note": note, **(extra or {})},
        )

    def analyze(self, ctx: InputContext) -> Evidence:
        """Count the text's g-values and report a watermark if one shows.

        Args:
            ctx: The input.

        Returns:
            The evidence: a positive log-likelihood ratio when the watermark is
            likelier than chance, otherwise not applicable with the reason.
        """
        problem = self._load()
        if problem is not None:
            return self._silent(problem)
        ids: list[int] = self._tokenizer(ctx.text or "", add_special_tokens=False)["input_ids"]
        reading = read_g_values(ids[:MAX_TOKENS], self._processor)
        p_value = math.exp(reading.log_p)
        found = {"p_value": float(f"{p_value:.3g}"), "g_values": reading.g_values}
        if reading.g_values == 0:
            return self._silent("too short to carry a watermark", found)
        log_share = math.log(self.config.share)
        if reading.log_p >= log_share:
            return self._silent(
                f"no watermark found for the configured keys (p = {p_value:.2g})", found
            )
        return Evidence(
            signal_id=self.id,
            applicable=True,
            llr=watermark_evidence(reading.log_p, self.config.share),
            reliability=1.0,
            tier=self.tier,
            model_version=self.version,
            detail={
                "watermark": self.config.name,
                **found,
                "ones": float(f"{reading.ones / reading.g_values:.4f}"),
                "expected": float(f"{reading.rate:.4f}"),
            },
        )
