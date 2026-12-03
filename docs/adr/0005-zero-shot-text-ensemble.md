# 5. The zero-shot text ensemble: one small model pair, fitted links, chosen by measurement

- **Status:** Accepted
- **Date:** 2026-12-02

## Context

M2b puts real text detectors behind the `Signal` port. DESIGN names Binoculars and
Fast-DetectGPT over an Apache-2.0 scoring model. Both are zero-shot: each reads a statistic
off a language model and needs no training on labeled text. But a statistic is not
evidence. Fusion takes a log-likelihood ratio (ADR-0002), and a guessed one is a bug, so
every score has to be linked to evidence by a fit on labeled text.

The constraints:

- The core stays pure Python; `torch` and `transformers` live in the `[text]` extra.
- It has to run on a laptop: a mid GPU, or a CPU more slowly.
- A verdict has to be reproducible from its inputs and versions.

## Decision

**One pass of one pair feeds both detectors.** An observer (a base model) and a performer
(its instruction-tuned sibling) share a tokenizer. One forward pass of each gives, at every
token, the performer's surprise at the written token, its cross-entropy against the
observer's expectation, and the variance of that. Binoculars is the ratio of the first two
sums; Fast-DetectGPT (analytic form) is their difference over the root of the third. The
sums are kept at a grid of prefix lengths (32, 48, 64, 96, 128, 192, 256, 384, 512 tokens):
a causal model's numbers for a prefix do not depend on what follows it, so one pass over a
labeled corpus fits every length.

**Reproducible by construction.** Texts are scored one at a time, because padding a text
into a batch changes its half-precision arithmetic. Model revisions are pinned to commits
and loaded as safetensors only. Scores are rounded to four decimals before they are linked,
so the last digits of a device's arithmetic never change evidence. Every signal's version
carries the pair, its revisions and a hash of the fitted profile.

**The link is a fitted table, shaped by the data.** The first plan was a logistic link,
linear in the score. On RAID the relation is not monotone. Human text sits in a band of
Binoculars scores. Machine text spreads to *both* sides of it: greedy decoding is more
predictable than people, and sampling with a repetition penalty is less. At 128 tokens
(Qwen2.5-0.5B pair), 117 of 450 texts sampled with a repetition penalty scored above 1.14,
against 8 of 1,161 without one. A linear link reads that high-surprise tail as human, which is the wrong sign.

So each detector gets a table per length (`textfit.fit_valley`): rows sorted by score and
pooled into cells of about 32, a split point chosen by likelihood, the left side fitted
non-increasing and the right non-decreasing (pool-adjacent-violators), each block's
evidence the log ratio of its AI and human counts (Jeffreys-smoothed, the class balance
removed), and the table read by linear interpolation and held flat past its ends. A table
can never claim more than its counts show. Cross-validated on 3,640 RAID training texts
(Qwen2.5-0.5B pair, folds by source document):

| Binoculars link | log-loss 64 / 128 / 256 tokens | AUROC 64 / 128 / 256 |
|---|---|---|
| logistic, linear in the score | 0.543 / 0.553 / 0.576 | 0.817 / 0.820 / 0.807 |
| logistic, quadratic | 0.476 / 0.408 / 0.373 | 0.835 / 0.877 / 0.888 |
| valley table (chosen) | 0.478 / 0.409 / 0.381 | 0.835 / 0.878 / 0.885 |

The quadratic is about as good where the data is, but a parabola keeps climbing where the
data runs out, which is a guessed likelihood ratio by another name. The table stops at its
counts.

**Fusion weights are fitted on held-out evidence.** The two detectors read the same sums, so
counted at full weight each they would count one piece of evidence twice. Each detector's
reliability is fitted by minimizing log-loss over evidence from texts its tables never saw:
the rows are split in two by a hash of their source document, each half linked by tables
fitted on the other. Binoculars carries nearly all the weight; Fast-DetectGPT adds a little.

**A guard declines what the fit never saw.** Words spelled with letters from two alphabets
(the homoglyph attack, which makes any text look human to these detectors) and text whose
share of common English function words is below what the fit saw are declined, and so is
text under 32 scored tokens. Declined means `applicable=False`, which contributes zero. The
limits are fitted with the profile, at the 1% edges of the training text. RAID's training
text includes about 0.6% that is not English prose (posts in Turkish or Hindi, bare
ingredient lists); an edge at 0.5% fell among those and let Dutch or Portuguese prose
through, while the 1% edge sits in the lower tail of the English text.

**The pair was chosen by measurement.** Four Apache-2.0 base + instruct pairs, scored on the
same 1,214 RAID training texts and compared on held-out evidence, fitted exactly as above:

| Pair | AUROC 32 / 64 / 128 / 256 tokens | Held-out log-loss |
|---|---|---|
| SmolLM2-360M (chosen) | 0.801 / 0.856 / 0.912 / 0.946 | 0.283 |
| SmolLM2-1.7B | 0.819 / 0.882 / 0.907 / 0.931 | 0.331 |
| Qwen2.5-0.5B | 0.770 / 0.821 / 0.877 / 0.877 | 0.392 |
| Qwen2.5-1.5B | 0.772 / 0.817 / 0.851 / 0.882 | 0.412 |

The smallest pair gives the best-calibrated evidence and separates long texts best, and it
is the smallest download (about 1.4 GB for both models) and the fastest on a CPU. Bigger
was not better here; SmolLM2-1.7B is ahead only on very short texts. DESIGN's 7B pair was
never a candidate on a laptop.

## Consequences

- Text detection is real and reproducible: the package ships the fitted profile (pair,
  revisions, tables, weights, guard) and a calibration fitted on top of it, and verdicts
  name both.
- The first text detection downloads the pair from Hugging Face (about 1.4 GB) unless it is
  cached; without the `[text]` extra the detectors report that they cannot run and the
  verdict abstains.
- What the fit does not cover is declined, not guessed: non-English text, text under 32
  tokens, look-alike letters. A text longer than the longest fitted length (384 tokens
  in the shipped profile, 512 at most) is judged on its start.
- Refitting is four commands on any labeled JSONL corpus: `bonafide score`,
  `bonafide fit-profile`, `bonafide fit`, `bonafide eval`. The measured results of the
  shipped fit are in [`docs/eval/text.md`](../eval/text.md).
