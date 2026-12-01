# Bonafide

**Bonafide checks whether a piece of media was AI-generated, and it tells you when it can't tell.**

Most AI detectors answer "did a person make this?" with a confident yes or no. They're wrong often
enough, and biased enough, that a lot of their own customers have turned them off. Bonafide
treats the question as evidence under uncertainty. The design combines hard provenance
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
- **Ports and adapters.** Any detector for any medium plugs in. Text and images come first.
  Audio and video can be added later as adapters without touching the core.
- **Why now.** The EU AI Act's Article 50 transparency rules apply from 2 Aug 2026.

See [DESIGN.md](DESIGN.md) for the full technical design.

**Status: paused since 2026-11-28.** What works and stays installable: a real,
trust-verified **C2PA / Content Credentials** check for images, and the **calibration +
conformal-abstention** core with an evaluation harness (`bonafide fit` / `bonafide eval`).
What isn't built: the neural text and image detectors. Text still uses a placeholder
heuristic and mostly returns `abstain`. I'll pick it back up when I have a real workload to
run it on, and [ROADMAP.md](ROADMAP.md) says what would restart the work.

---

## Run it

**Prerequisites:** Python ≥ 3.11 and [`uv`](https://docs.astral.sh/uv/) (check: `python --version`, `uv --version`).

```bash
uv venv                                     # create .venv
uv pip install -e ".[dev,provenance]"       # install (core is pure-Python; ML is an extra)

# CLI: analyze an image's Content Credentials, or some text
uv run bonafide detect ./photo.jpg
uv run bonafide detect --text "The quick brown fox jumps over the lazy dog near the bridge."
uv run bonafide detect ./photo.jpg --json

# API: starts on http://localhost:8000 (interactive docs at /docs)
uv run uvicorn bonafide.service.app:app --reload
```

A C2PA-signed image gives a real, explained verdict:

```
Bonafide verdict: 100% AI-generated (CI 99-100%)  |  decision: AI
modality: image  |  engine: bonafide/0.0.1+fuse-logodds-v0  |  coverage: 95%

Evidence:
  [+] c2pa.manifest        conclusive llr +6.00  x0.95  -> +5.70   (basis=digitalSourceType:
      trainedAlgorithmicMedia, validation_state=Trusted, signer=Adobe Inc., ...)

Conflicts: none
```

Everything else still answers honestly. An unsigned image, a self-signed "a camera took
this" spoof and ordinary text all return **abstain**, because Bonafide won't guess.

### Commands

| Command | What it does |
|---|---|
| `uv run bonafide detect <src>` | Run a detection and print the evidence report |
| `uv run bonafide fit <corpus.jsonl> -o cal.json` | Fit a calibration + abstention artifact from labeled data |
| `uv run bonafide eval <corpus.jsonl> -c cal.json` | Evaluate calibration + decisions (ECE, FPR, coverage) |
| `uv run bonafide detect <src> -c cal.json` | Detect using a fitted calibration artifact |
| `uv run uvicorn bonafide.service.app:app --reload` | Run the HTTP API |
| `uv run pytest` | Run the tests |
| `uv run ruff check . && uv run pydoclint src && uv run mypy src tests` | Lint, docstrings checked against signatures, typecheck |
| `uv build` | Build the wheel/sdist |

## Optional extras (installed per milestone)

| Extra | Adds | Milestone |
|---|---|---|
| `.[provenance]` | C2PA / Content Credentials verification (`c2pa-python`) | M1 |
| `.[calibrate]` | isotonic calibration + conformal abstention | M2 |
| `.[text]` | zero-shot text detectors + SynthID-Text (`torch`, `transformers`) | M2 |
| `.[image]` | image forensic detectors | M3 |
| `.[explain]` | Claude-rendered evidence reports | M4 |
| `.[all]` | everything above | |

## Project docs

| Doc | What's in it |
|---|---|
| [DESIGN.md](DESIGN.md) | The full design and the reasons behind it. |
| [ROADMAP.md](ROADMAP.md) | The milestone checklist (the plan + what's done). |
| [docs/adr/](docs/adr/) | Architecture Decision Records. |

## Tech stack

Python 3.11+ · Pydantic v2 · FastAPI + Uvicorn · Typer CLI · `uv` + hatchling. ML/provenance
(`c2pa-python`, `transformers`, `torch`, scikit-learn, conformal) load as optional extras.

## License

MIT, see [LICENSE](LICENSE).
