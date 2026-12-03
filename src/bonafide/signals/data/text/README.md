# Bundled text fit

The text detectors read these two files by default. Both were fitted on Dec 2, 2026, from the
corpus described in [docs/eval/text.md](../../../../../docs/eval/text.md), which also has
their results on held-out text and the commands that rebuild them.

| File | What it is |
|---|---|
| `profile.json` | Text profile `cd14c0351ec4`, fitted on the `train` split: the model pair (SmolLM2-360M and SmolLM2-360M-Instruct, each pinned to a commit), each detector's score-to-evidence table at every text length, the weights the two detectors are fused with, and the guard's limits. |
| `calibration.json` | Calibration `isotonic-v2+split-conformal-v1+fit/d5f115601050`, fitted on the `calibration` split with this profile: an isotonic calibrator and a split-conformal abstention gate at alpha 0.01, at a prior of 0.5. It is used only by runs whose text signals are exactly the ones it was fitted on. |

`BONAFIDE_TEXT_PROFILE` and `BONAFIDE_CALIBRATION` name other files to use instead, and
`BONAFIDE_TEXT_PROFILE=none` turns the text detectors off.
