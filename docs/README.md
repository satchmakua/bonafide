# docs/

Deeper and longer-form documentation that doesn't belong in the top-level files.

The root docs (`README`, `DESIGN`, `ROADMAP`) stay lean and
authoritative. Everything that would bloat them goes here:

- **`adr/`** — Architecture Decision Records: one short file per significant,
  hard-to-reverse decision, capturing the context, the choice, and the
  consequences.
  - [`0001-record-architecture-decisions.md`](adr/0001-record-architecture-decisions.md)
  - [`0002-evidence-fusion-in-log-odds-space.md`](adr/0002-evidence-fusion-in-log-odds-space.md)
  - [`0003-direction-aware-provenance-trust.md`](adr/0003-direction-aware-provenance-trust.md)
  - [`0004-calibration-and-conformal-abstention.md`](adr/0004-calibration-and-conformal-abstention.md)
  - [`0005-zero-shot-text-ensemble.md`](adr/0005-zero-shot-text-ensemble.md)
  - [`0006-conclusive-evidence-after-calibration.md`](adr/0006-conclusive-evidence-after-calibration.md)
  - [`0007-synthid-text-exact-test.md`](adr/0007-synthid-text-exact-test.md)
- **`eval/`** — measured results of the fits that ship, with the commands that reproduce
  them: [`text.md`](eval/text.md) for the text detectors.
- Long-form design notes, research, API references, runbooks, diagrams, etc.
