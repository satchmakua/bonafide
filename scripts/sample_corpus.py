"""Draw the fixed sample of the text corpus that the bundled text fit uses.

Scoring every text of the corpus that ``build_text_corpus.py`` writes takes hours on a
laptop GPU, and a few thousand texts per split measure what is needed. Each split keeps a
fixed number of rows (``attacked`` keeps a fixed number per attack, ``external`` keeps
everything), chosen by rank: rows are ordered by a SHA-256 hash of their source document
and their text, and the first ones are kept. The same corpus gives the same sample, byte
for byte, whatever its file order.

Run from the repository root::

    python scripts/sample_corpus.py .cache/corpus/text.jsonl --out .cache/corpus/sample.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from bonafide.signals.textguard import inspect
from bonafide.signals.textstats import text_key

# Rows kept per split. A split missing here keeps every row.
SPLIT_SIZES = {"train": 5000, "calibration": 3200, "test": 3200}

# Rows kept per attack in the ``attacked`` split.
PER_ATTACK = 100


def rank(row: dict[str, Any]) -> str:
    """Order a row for sampling.

    The hash covers the source document and the text as a detector reads it (zero-width
    characters removed), so a rank never depends on where a row sits in the file.

    Args:
        row: A corpus row.

    Returns:
        The row's sampling rank: lower ranks are kept first.
    """
    meta = row.get("meta") or {}
    source = str(meta.get("source_id", ""))
    key = text_key(inspect(row["text"]).text)
    return hashlib.sha256(f"sample:{source}:{key}".encode()).hexdigest()


def sample(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Choose the sample from a corpus.

    Args:
        rows: The corpus rows.

    Returns:
        The kept rows, in their corpus order.
    """
    groups: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    for index, row in enumerate(rows):
        split = row["split"]
        attack = str((row.get("meta") or {}).get("attack", "none"))
        groups[(split, attack if split == "attacked" else "")].append((rank(row), index))
    keep: set[int] = set()
    for (split, _), ranked in groups.items():
        size = PER_ATTACK if split == "attacked" else SPLIT_SIZES.get(split, len(ranked))
        keep.update(index for _, index in sorted(ranked)[:size])
    return [rows[index] for index in sorted(keep)]


def main() -> None:
    """Read a corpus, write its sample and print the sample's counts."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("corpus", type=Path, help="corpus JSONL from build_text_corpus.py")
    parser.add_argument("--out", type=Path, required=True, help="sample JSONL to write")
    args = parser.parse_args()
    with args.corpus.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    chosen = sample(rows)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in chosen:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = Counter((row["split"], row["label"]) for row in chosen)
    print(f"{len(chosen)} of {len(rows)} rows -> {args.out}")
    for (split, label), count in sorted(counts.items()):
        print(f"  {split:12s} {label:6s} {count}")


if __name__ == "__main__":
    main()
