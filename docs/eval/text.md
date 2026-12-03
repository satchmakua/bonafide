# Text detectors: measured results

The text profile and calibration that ship in `src/bonafide/signals/data/text/` were fitted on
Dec 2, 2026. This page gives their results on text the fit never saw, and the commands that
rebuild them.

- **Profile** `cd14c0351ec4`: Binoculars and Fast-DetectGPT over SmolLM2-360M
  (observer) and SmolLM2-360M-Instruct (performer), fitted on the `train` split.
- **Calibration** `isotonic-v2+split-conformal-v1+fit/d5f115601050`: isotonic, with a conformal gate at α = 0.01, fitted
  on the `calibration` split at a prior of 0.5.

## Results

RESULTS

## The corpus

One labeled JSONL file built from three public sources, all MIT-licensed:

- **RAID, without attacks** (`train_none.csv`): every human document, and an equal number
  of machine generations spread evenly over RAID's 11 generators and 8 domains. Rows are
  split into `train`, `calibration` and `test` by a hash of the source document, so a human
  document and every generation prompted from it land in the same split.
- **RAID, with attacks** (`train.csv`): about 100 texts for each of RAID's 11 attacks,
  from `test` source documents only. They form the `attacked` split.
- **Liang et al. 2023**: the essays behind "GPT detectors are biased against non-native
  English writers", TOEFL essays by non-native writers among them. They form the
  `external` split.

Only `train` and `calibration` are fitted on. Each split is sampled down by hash rank to what
a laptop GPU scores in a few hours:

| Split | AI | Human | Used for |
|---|---|---|---|
| train | 2,552 | 2,448 | the profile: score links, fusion weights, guard limits |
| calibration | 1,575 | 1,625 | the calibrator and the abstention gate |
| test | 1,615 | 1,585 | held-out results |
| external | 443 | 306 | held-out results, other writers |
| attacked | 839 | 261 | held-out results, adversarial edits |

## Reproduce

Run from the repository root in Git Bash, after `uv pip install -e ".[dev,text]"`.

1. Download RAID's attack-free training file (802 MB):

   ```bash
   mkdir -p .cache/raid .cache/liang
   curl -L --fail -o .cache/raid/train_none.csv https://dataset.raid-bench.xyz/train_none.csv
   ```

   Its SHA-256 is `c5467bca6fc7f5c728c676450c7f84ce401df6c6ccc6d82c47e3b5f3c6d6fce4`.

2. Download Liang et al.'s essays (1 MB):

   ```bash
   curl -L --fail -o .cache/liang/all_data.json https://huggingface.co/datasets/WxWx/ChatGPT-Detector-Bias/resolve/ca6b48c8ce435b4750efc895d3c40bfab8bd7d9a/all_data.json
   ```

   Its SHA-256 is `4afbf07bbeebac0e2d9ee4845b87ea6c0077ce22b7264f6d9396bc2ce442acae`.

3. Build the corpus. This also reads about 210 MB of byte ranges from RAID's 11.8 GB
   attacked file over HTTPS:

   ```bash
   uv run python scripts/build_text_corpus.py --raid-none .cache/raid/train_none.csv --liang .cache/liang/all_data.json --out .cache/corpus/text.jsonl
   ```

   Expect 31,004 rows with SHA-256
   `a5c7a8b6234f87df7d454774ccabd690904993cbeedde57169fd3f3eab1b5dc4`, and a manifest beside
   it.

4. Draw the sample:

   ```bash
   uv run python scripts/sample_corpus.py .cache/corpus/text.jsonl --out .cache/corpus/sample.jsonl
   ```

   Expect 13,249 rows with SHA-256
   `18f9100de9ef6a74970966bde8df8862c7ac32ae772347b8f0bdf7d8123f625e`.

5. Score every sampled text with the model pair. The first run downloads the pair (about
   1.4 GB). SCORING_TIME_NOTE

   ```bash
   uv run bonafide score .cache/corpus/sample.jsonl --stats .cache/stats/smollm2-360m.jsonl --pair smollm2-360m
   ```

   A stopped run resumes where it left off.

6. Fit the profile on `train`:

   ```bash
   uv run bonafide fit-profile .cache/corpus/sample.jsonl --split train --stats .cache/stats/smollm2-360m.jsonl --pair smollm2-360m -o profile.json
   ```

7. Fit the calibration on `calibration`:

   ```bash
   uv run bonafide fit .cache/corpus/sample.jsonl --split calibration --stats .cache/stats/smollm2-360m.jsonl --profile profile.json --alpha 0.01 --method isotonic -o calibration.json
   ```

8. Evaluate on each held-out split:

   ```bash
   uv run bonafide eval .cache/corpus/sample.jsonl --split test --by domain --stats .cache/stats/smollm2-360m.jsonl --profile profile.json -c calibration.json
   uv run bonafide eval .cache/corpus/sample.jsonl --split external --by group --stats .cache/stats/smollm2-360m.jsonl --profile profile.json -c calibration.json
   uv run bonafide eval .cache/corpus/sample.jsonl --split attacked --by attack --stats .cache/stats/smollm2-360m.jsonl --profile profile.json -c calibration.json
   ```

   `--by model`, `--by decoding` and `--by repetition_penalty` slice the test split the
   other ways shown above.

## Notes

- **Reading the rates.** FPR is the share of *all* human texts that got the decision "AI";
  an abstention counts as not "AI". TPR is the share of AI texts called "AI", FNR the share
  called "human", and the rest of each class was abstained on. A text the guard declined
  counts as an abstention. ECE (expected calibration error over ten confidence bins),
  Brier score and AUROC cover the texts the detectors read. Coverage is how often the
  conformal gate's prediction set held the true label.
- **The operating point.** The gate is fitted at α = 0.01: it calls a text only when the
  calibration split says that call errs on at most 1% of that class. Everything in
  between is an abstention. A lower α abstains more; a higher one decides more and errs
  more.
- **Hardware.** The models run in half precision on a GPU and single precision on a CPU,
  and the detectors' scores are rounded to four decimals before they are linked to
  evidence. Another machine can still change a rounded digit now and then, so a rebuild
  elsewhere gives nearly the same numbers rather than identical files.
- **Why a sample.** At the 1.3 texts a second the shipped fit was scored at, the whole
  31,004-row corpus would take about seven hours. The sample is drawn by a fixed hash
  rank, so it is the same on every rebuild.
