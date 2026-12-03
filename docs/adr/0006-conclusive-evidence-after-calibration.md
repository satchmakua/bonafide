# 6. Conclusive evidence is added after calibration

- **Status:** Accepted
- **Date:** 2026-12-02

## Context

ADR-0002 fuses every applicable signal into one log-odds sum, and ADR-0004 calibrates that
sum. Once a calibration is fitted on real data, the two no longer fit together.

A calibration is fitted on the log-odds of the statistical detectors alone. Conclusive
signals (verified provenance, a keyed watermark) apply to few inputs and decide those on
their own, so a calibration set has almost none of them, and `fitted_signals` leaves them
out of what an artifact records. Pushing a watermark's evidence through that calibration
misreads it:

- An isotonic map is flat past the top of the scores it was fitted on. A watermark worth
  ten million to one (a log-likelihood ratio of about 16) would come out at whatever the
  detectors' strongest fitted probability was, perhaps 0.97.
- A Platt map rescales by its fitted slope, so the same watermark would count for less or
  more depending on how well the statistical detectors happened to separate.

Either way a likelihood ratio that is already exact gets bent by a map fitted for something
else.

## Decision

Combine the two kinds of evidence in two steps (`fusion.split_log_odds` and
`fusion.judge`):

1. The non-conclusive signals are fused as before, `L_stat = logit(prior) + sum(w_i * s_i)`,
   and calibrated: `p = g(L_stat)`, with the calibrator's interval.
2. Conclusive evidence is added after calibration, in log-odds:
   `p' = sigmoid(logit(p) + L_conclusive)`. The interval's ends move the same way.
3. When only conclusive evidence applies, there is nothing for the calibration to map, so
   the evidence is read as it is: `p = sigmoid(logit(prior) + L_conclusive)`.
4. The abstention gate sees the total, `L_stat + L_conclusive`.

Conflicting conclusive signals still force `abstain`, and a signal's own declared conflict
still does.

`bonafide eval` judges every example through the same `judge` function as detection, so an
evaluation measures exactly what detection does. The fusion version becomes `logodds-v1`,
which changes every verdict's engine version.

## Consequences

- A verified watermark or a trusted provenance claim moves the answer as far as its
  likelihood ratio says, whatever calibration is installed, and a calibration can be refitted
  without changing what conclusive evidence means.
- The conformal guarantee (ADR-0004) is a statement about the statistical detectors' scale.
  For an input that a conclusive signal speaks to, the decision rests on that signal's own
  error rate: the trust list for provenance (ADR-0003), the certified test for a watermark
  (ADR-0007).
- Statistical and conclusive evidence are assumed independent given the class, as in
  ADR-0002. For a watermark that is close to true: a model's sampling pattern and its
  keyed g-values are separate things.
- Verdicts produced before this change carry `fuse-logodds-v0` in their engine version, so
  the two can never be mistaken for each other.
