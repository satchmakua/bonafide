# 7. SynthID-Text is read with an exact test and a certified evidence conversion

- **Status:** Accepted
- **Date:** 2026-12-02

## Context

SynthID-Text watermarks a model's output while it is generated: for each token and each of a
set of secret keys, a hash of the key, the preceding tokens and the token picks a bit (a
*g-value*) from a random table, and the generator leans toward tokens whose g-values are 1.
The open implementation in `transformers` computes g-values, and the paper describes two
detectors over them: a weighted mean with a threshold, and a Bayesian classifier trained on
watermarked and unwatermarked text for each key set.

A watermark sits in the CONCLUSIVE tier, where a verdict leans on it almost entirely. That
tier needs an error rate that can be stated, not estimated:

- The weighted mean has no closed-form null distribution, so its threshold has to be tuned
  on text, per key set and per tokenizer.
- The Bayesian detector has to be trained per key set, on watermarked text the reader may
  not have.
- Neither yields a likelihood ratio, which is what fusion takes (ADR-0002).

Keys are private to whoever runs the watermarking model, so a reader exists only for
watermarks its operator configures.

## Decision

**Count the ones and test the count exactly.** In text written without the keys, every
g-value is an independent draw from the table, so the number of ones among `n` counted
g-values is `Binomial(n, r)`, with `r` the table's mean. Contexts repeated within a text are
left out (the generator's own repetition mask), which keeps the draws independent. The exact
upper tail gives a p-value, computed in log space so it never underflows
(`log_binomial_tail`).

**Convert the p-value with a calibrator that needs no model of the watermark.** How small
`p` gets for watermarked text depends on the writer's settings and the text, which a reader
does not know. Vovk and Wang's averaged calibrator,
`e(p) = (1 - p + p ln p) / (p ln^2 p)`, is the likelihood ratio of a p-value drawn from
`Beta(k, 1)` with `k` uniform on (0, 1) against a uniform one: an alternative that says only
"smaller than chance". Its average over unwatermarked text is at most 1, so by Markov's
inequality unwatermarked text reaches `e >= c` with probability at most `1/c`, for every `c`.
The ratio toward AI then mixes in `share`, the configured share of AI-written text that
carries this watermark: `LR = share * e + (1 - share)`, because AI text without the watermark
looks like human text to this test.

**Report only what the test can see.** The signal is applicable only when `p < share`. A text
without the watermark is not evidence of human writing (absence is not evidence), and a
p-value below `1e-12` is raised to it, which caps one watermark at about ten million to one:
the hash behind the g-values is an engineering approximation of independent draws, good to
far better than that but not to one part in 10^30.

**Configure per deployment.** `BONAFIDE_SYNTHID` names a JSON file of watermarks: name,
tokenizer (pinned to a revision), keys, n-gram length, table size and seed, context history,
share. The signal's version carries a hash of all of it, which does not reveal the keys.

## Consequences

- The false-alarm rate is certified and needs no unwatermarked training text. The test
  suite checks the exact tail against hand values, checks that the calibrator's average over
  unwatermarked text stays at or below 1, generates watermarked text through the
  `transformers` generator itself and finds it, and checks that p-values of unwatermarked
  text are uniform.
- The evidence is weaker than `1/p` by a factor of about `ln^2(1/p)`: with a share of 0.01,
  `p = 1e-6` gives a log-likelihood ratio of about 4 and `p = 1e-9` about 10. A long
  watermarked text reaches the cap easily; a short one may not, and then the statistical
  detectors carry more of the verdict.
- Only configured watermarks are read. Bonafide cannot see the watermark of a service whose
  keys are private, and says nothing about text that lacks one.
- Reading g-values needs the `[text]` extra, because it uses the same `transformers` code that
  writes the watermark.
