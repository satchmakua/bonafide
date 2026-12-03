# Bonafide

**Bonafide checks whether a piece of media was AI-generated, and it tells you when it can't tell.**

Most AI detectors answer "did a person make this?" with a confident yes or no. They're wrong often
enough, and biased enough, that a lot of their own customers have turned them off. Bonafide
treats the question as evidence under uncertainty. It combines hard provenance
(C2PA / Content Credentials), watermarks (SynthID) and ML detectors into **one calibrated
probability with a confidence interval and a readable evidence report**, and it
**abstains** when the evidence doesn't support a call. It hands you evidence. It doesn't
accuse anyone.

![bonafide detect on two signed images: an AI claim is believed, a self-signed camera claim counts for nothing](docs/img/detect.svg)

Two things to notice in that run. A signed "this is AI-generated" claim is believed even
from a signer nobody has heard of (discounted a bit), since nobody lies in that direction.
A signed "a camera took this" claim from the same unknown signer counts for zero, because
self-signing a camera claim onto an AI image is exactly how provenance gets spoofed.

How it's put together:

- **Fusion and calibration.** A Bayesian engine combines cryptographic proof and noisy ML
  scores into one verdict you can audit.
- **Ports and adapters.** Any detector for any medium plugs in as an adapter. Text and
  images are built; audio or video would be new adapters, with no change to the core.
- **Why now.** The EU AI Act's Article 50 transparency rules apply from 2 Aug 2026.

See [DESIGN.md](DESIGN.md) for the full technical design.

**Status: finished at milestone M2b on Dec 2, 2026. No further work is planned.** What works:

- **Images:** a trust-verified C2PA / Content Credentials check.
- **Text:** two zero-shot detectors, Binoculars and Fast-DetectGPT, read off one small
  open model pair (SmolLM2-360M, Apache-2.0). Their scores are linked to evidence and
  calibrated on the RAID benchmark. TEXT_RESULTS_SENTENCE A SynthID-Text reader finds watermarks
  whose keys you configure.
- **The core:** log-odds fusion, calibration with conformal abstention, and the fit and
  evaluation commands that produced those numbers
  ([docs/eval/text.md](docs/eval/text.md) has them all, with the commands).

What isn't built: ML detectors for images (M3) and the milestones after it in
[ROADMAP.md](ROADMAP.md).

---

## Run it

**Prerequisites:** Python 3.11 or later and [`uv`](https://docs.astral.sh/uv/)
(check: `python --version`, `uv --version`).

```bash
uv venv                                          # create .venv
uv pip install -e ".[dev,provenance,text]"       # install with both detector extras

# CLI: read a text file, some text, or an image's Content Credentials
uv run bonafide detect essay.txt
uv run bonafide detect --text "Paste a paragraph or more here."
uv run bonafide detect ./photo.jpg
uv run bonafide detect essay.txt --json          # the raw Verdict

# API: starts on http://localhost:8000 (interactive docs at /docs)
uv run uvicorn bonafide.service.app:app --reload
```

The first text detection downloads the scoring models (SmolLM2-360M and
SmolLM2-360M-Instruct, about 1.4 GB together) from Hugging Face into its cache. They run on
the GPU when PyTorch finds one, and on the CPU otherwise (CPU_SPEED_NOTE). Without the
`[text]` extra, text detection abstains and says the models aren't installed.

A news article from RAID's held-out test split:

```
TEXT_EXAMPLE
```

Text the detectors weren't fitted for is declined, not guessed at: under 32 tokens, not
English prose, or spelled with look-alike letters from another alphabet. A longer text is
judged on its first 384 tokens, the longest length the fit had enough texts for.

### Commands

| Command | What it does |
|---|---|
| `uv run bonafide detect <src>` | Run a detection and print the evidence report |
| `uv run bonafide score <corpus.jsonl> -s stats.jsonl` | Run the scoring models over a labeled corpus and save each text's statistics |
| `uv run bonafide fit-profile <corpus.jsonl> -s stats.jsonl -o profile.json` | Fit the text detectors' score-to-evidence links |
| `uv run bonafide fit <corpus.jsonl> -s stats.jsonl -p profile.json -o cal.json` | Fit a calibration and abstention artifact |
| `uv run bonafide eval <corpus.jsonl> -s stats.jsonl -p profile.json -c cal.json` | Evaluate calibration and decisions (ECE, FPR, coverage, per group) |
| `uv run uvicorn bonafide.service.app:app --reload` | Run the HTTP API |
| `uv run pytest` | Run the tests |
| `uv run ruff check . && uv run pydoclint src scripts && uv run mypy` | Lint, check docstrings against signatures, typecheck |
| `uv build` | Build the wheel and sdist |

The fitted text profile and its calibration ship inside the package and are used by
default. These environment variables change that:

| Variable | Effect |
|---|---|
| `BONAFIDE_TEXT_PROFILE` | A fitted profile to use in place of the bundled one; `none` turns the text detectors off |
| `BONAFIDE_CALIBRATION` | A calibration artifact to use in place of the bundled one |
| `BONAFIDE_SYNTHID` | A JSON file of SynthID-Text watermarks to read (keys, tokenizer, share of AI text that carries it) |
| `BONAFIDE_DEVICE` | `cpu` to keep the scoring models off the GPU |

## Optional extras

| Extra | Adds |
|---|---|
| `.[provenance]` | C2PA / Content Credentials verification (`c2pa-python`) |
| `.[text]` | The text detectors and the SynthID-Text reader (`torch`, `transformers`) |
| `.[all]` | Both of the above |
| `.[dev]` | Tests, lint and typecheck tools |

## Project docs

| Doc | What's in it |
|---|---|
| [DESIGN.md](DESIGN.md) | The full design and the reasons behind it |
| [ROADMAP.md](ROADMAP.md) | The milestone checklist: what's done and what isn't |
| [docs/eval/text.md](docs/eval/text.md) | Measured results of the shipped text fit, and how to reproduce them |
| [docs/adr/](docs/adr/) | Architecture Decision Records |

## Tech stack

Python 3.11+ · Pydantic v2 · FastAPI + Uvicorn · Typer CLI · `uv` + hatchling. Fusion,
calibration and conformal abstention are pure Python. The optional extras add
`c2pa-python` for provenance, and PyTorch with Hugging Face `transformers` for the text
detectors.

## License

MIT, see [LICENSE](LICENSE).
