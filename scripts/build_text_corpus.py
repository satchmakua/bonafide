"""Build the labeled text corpus the bundled text profile and calibration are fitted on.

The corpus is a seeded sample of three public sources:

1. **RAID, without attacks** (``train_none.csv``, MIT). Every human document, and an
   equal number of machine generations spread evenly over RAID's 11 generators and 8
   domains. Rows are split into ``train`` / ``calibration`` / ``test`` by a hash of the
   *source document* id, so a human document and every generation prompted from it land
   in the same split and nothing leaks between them.
2. **RAID, with attacks** (``train.csv``, MIT), read by byte range so the 11.8 GB file is
   never downloaded whole. The file is sorted by domain, attack and generator, so a first
   pass of small probes maps where each block lies, and a second pass reads a little from
   every (domain, attack, generator) block. Only rows from ``test`` sources are kept. They
   go in the ``attacked`` split and are never fitted on.
3. **Liang et al. 2023** (MIT): the essays behind "GPT detectors are biased against
   non-native English writers", TOEFL essays among them. They go in the ``external``
   split and are never fitted on.

Output is JSONL, one ``{id, text, label, group, split, meta}`` object a line, plus a
manifest (counts, source hashes, the seed) that lets a rebuild be checked. The same
arguments and the same source files give the same corpus, byte for byte.

Run from the repository root::

    python scripts/build_text_corpus.py --raid-none .cache/raid/train_none.csv \
        --liang .cache/liang/all_data.json --out .cache/corpus/text.jsonl
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import http.client
import io
import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path
from typing import Any

RAID_REVISION = "865cac74188466cb0c3b7574a10204007b57a459"
RAID_FULL_URL = (
    f"https://huggingface.co/datasets/liamdugan/raid/resolve/{RAID_REVISION}/train.csv"
)
RAID_FULL_BYTES = 11_779_491_051
RAID_COLUMNS = (
    "id", "adv_source_id", "source_id", "model", "decoding", "repetition_penalty",
    "attack", "domain", "title", "prompt", "generation",
)  # fmt: skip

# The share of source documents in each split, by cumulative hash position.
SPLITS = (("train", 0.4), ("calibration", 0.7), ("test", 1.0))

# A RAID record starts with three UUIDs. No generation contains that at a line start, so
# it marks record boundaries inside a byte range cut from anywhere in the file.
_UUID = rb"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
_RECORD_START = re.compile(rb"\n(?=" + _UUID + rb"," + _UUID + rb"," + _UUID + rb",)")

# How many times a range read is tried before a network error is given up on. With the
# waits between tries this rides out a connection that drops for a couple of minutes.
_FETCH_TRIES = 8

# Liang et al. subsets: (group, label). "polished" essays are human TOEFL essays reworded
# by GPT-4; the source labels them AI-generated, and they are reported as their own group.
LIANG_SETS: dict[str, tuple[str, str]] = {
    "TOEFL_real_91": ("liang:toefl", "human"),
    "CollegeEssay_real_70": ("liang:college-essay", "human"),
    "CS224N_real_145": ("liang:cs224n", "human"),
    "CS224N_gpt3_145": ("liang:cs224n-gpt3", "ai"),
    "CS224N_gpt3PromptEng_145": ("liang:cs224n-gpt3-evasive", "ai"),
    "CollegeEssay_gpt3_31": ("liang:college-essay-gpt3", "ai"),
    "CollegeEssay_gpt3PromptEng_31": ("liang:college-essay-gpt3-evasive", "ai"),
    "TOEFL_gpt4polished_91": ("liang:toefl-gpt4-polished", "ai"),
}


def split_of(source_id: str) -> str:
    """Assign a source document to a split by hashing its id.

    Args:
        source_id: RAID's id of the human document a row was written from.

    Returns:
        ``train``, ``calibration`` or ``test``.
    """
    digest = hashlib.sha256(source_id.encode("utf-8")).digest()
    position = int.from_bytes(digest[:8], "big") / 2**64
    for name, upper in SPLITS:
        if position < upper:
            return name
    return SPLITS[-1][0]


def sha256_of(path: Path) -> str:
    """Hash a file.

    Args:
        path: The file.

    Returns:
        Its SHA-256, in hex.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def raid_row(row: dict[str, str], *, split: str, group: str) -> dict[str, Any]:
    """Turn one RAID record into a corpus row.

    Args:
        row: The record, by column name.
        split: The split the row belongs to.
        group: The group the row is reported under.

    Returns:
        The corpus row.
    """
    return {
        "id": row["id"],
        "text": row["generation"],
        "label": "human" if row["model"] == "human" else "ai",
        "group": group,
        "split": split,
        "meta": {
            "source": "raid",
            "domain": row["domain"],
            "model": row["model"],
            "decoding": row["decoding"],
            "repetition_penalty": row["repetition_penalty"],
            "attack": row["attack"],
            "source_id": row["source_id"],
        },
    }


def sample_clean(path: Path, *, per_cell: int, rng: random.Random) -> list[dict[str, Any]]:
    """Take every human document and an even sample of generations from the attack-free file.

    Generations are reservoir-sampled within each (generator, domain) cell, so each
    generator and each domain carries the same weight whatever its row count.

    Args:
        path: RAID's ``train_none.csv``.
        per_cell: How many generations to keep per (generator, domain) cell.
        rng: The seeded random source.

    Returns:
        The corpus rows, humans first, in file order within each cell.
    """
    humans: list[dict[str, Any]] = []
    cells: dict[tuple[str, str], list[tuple[int, dict[str, str]]]] = defaultdict(list)
    seen: Counter[tuple[str, str]] = Counter()
    with path.open(encoding="utf-8", newline="") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            if row["model"] == "human":
                humans.append(raid_row(row, split=split_of(row["source_id"]), group=row["domain"]))
                continue
            cell = (row["model"], row["domain"])
            seen[cell] += 1
            if len(cells[cell]) < per_cell:
                cells[cell].append((index, row))
            else:
                slot = rng.randrange(seen[cell])
                if slot < per_cell:
                    cells[cell][slot] = (index, row)
    generations = [
        raid_row(row, split=split_of(row["source_id"]), group=row["domain"])
        for cell in sorted(cells)
        for _, row in sorted(cells[cell], key=lambda item: item[0])
    ]
    return humans + generations


def fetch_range(url: str, start: int, length: int) -> bytes:
    """Read a byte range of a remote file.

    Args:
        url: The file's URL; the server must honor range requests.
        start: The first byte.
        length: How many bytes.

    Returns:
        The bytes.

    Raises:
        RuntimeError: If the server ignores the range and answers with the whole file.
        OSError: If the read still fails after several tries.
    """
    request = urllib.request.Request(
        url, headers={"Range": f"bytes={start}-{start + length - 1}"}
    )
    dropped = (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError)
    failure: Exception | None = None
    for attempt in range(_FETCH_TRIES):
        if attempt:
            time.sleep(5.0 * attempt)
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                if response.status != 206:
                    raise RuntimeError(
                        f"server did not honor the byte range (HTTP {response.status})"
                    )
                data: bytes = response.read()
            return data
        except dropped as exc:
            failure = exc
    raise OSError(f"range read failed {_FETCH_TRIES} times: {failure}") from failure


def records_in(chunk: bytes) -> Iterator[dict[str, str]]:
    """Parse the complete RAID records inside a byte range cut from anywhere in the file.

    The partial record at each end of the range is dropped.

    Args:
        chunk: The bytes.

    Yields:
        Each complete record, by column name.
    """
    starts = [match.end() for match in _RECORD_START.finditer(chunk)]
    for begin, end in pairwise(starts):
        text = chunk[begin : end - 1].decode("utf-8")
        fields = next(csv.reader(io.StringIO(text, newline="")), None)
        if fields is not None and len(fields) == len(RAID_COLUMNS):
            yield dict(zip(RAID_COLUMNS, fields, strict=True))


def first_record(url: str, start: int, *, probe_bytes: int) -> dict[str, str] | None:
    """Read the first complete RAID record at or after a byte offset.

    The read grows until it holds a whole record, since attacked rows vary a lot in size.

    Args:
        url: The full ``train.csv``.
        start: The byte offset to read from.
        probe_bytes: The size of the first read; it doubles up to 16 times that.

    Returns:
        The record, or None if even the largest read held no complete one.
    """
    size = probe_bytes
    while size <= probe_bytes * 16:
        record = next(records_in(fetch_range(url, start, size)), None)
        if record is not None:
            return record
        size *= 2
    return None


def index_blocks(
    url: str,
    *,
    total_bytes: int,
    stride: int,
    probe_bytes: int,
    cache: Path | None,
    workers: int,
) -> list[tuple[int, str, str, str]]:
    """Map which (domain, attack, generator) block lies at evenly spaced offsets of the file.

    Args:
        url: The full ``train.csv``.
        total_bytes: Its size.
        stride: The distance between probes, in bytes.
        probe_bytes: The size of each probe's first read.
        cache: A JSON file to keep the map in, so a rerun skips the probing; None for none.
        workers: How many probes to run at once.

    Returns:
        One ``(offset, domain, attack, generator)`` entry per probe that found a record,
        in file order.
    """
    if cache is not None and cache.is_file():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if saved.get("url") == url and saved.get("stride") == stride:
            return [(int(o), str(d), str(a), str(m)) for o, d, a, m in saved["blocks"]]
    blocks: list[tuple[int, str, str, str]] = []
    offsets = range(stride // 2, total_bytes - probe_bytes * 16, stride)

    def probe(offset: int) -> dict[str, str] | None:
        return first_record(url, offset, probe_bytes=probe_bytes)

    # map() hands results back in offset order, so the index does not depend on timing.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        probed = zip(offsets, pool.map(probe, offsets), strict=True)
        for count, (offset, record) in enumerate(probed, 1):
            if record is not None:
                blocks.append((offset, record["domain"], record["attack"], record["model"]))
            if count % 250 == 0:
                print(f"  index: {count}/{len(offsets)} probes", file=sys.stderr, flush=True)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(
            json.dumps({"url": url, "stride": stride, "blocks": blocks}), encoding="utf-8"
        )
    return blocks


def sample_attacked(
    url: str,
    *,
    total_bytes: int,
    per_cell_ai: int,
    per_cell_human: int,
    stride: int,
    probe_bytes: int,
    chunk_bytes: int,
    cache: Path | None,
    workers: int,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Sample attacked rows from the full RAID file by reading byte ranges.

    One range is read from each (domain, attack, generator) block, at a probed offset
    chosen at random, and a few of its rows are kept at random. Only rows whose source
    document is in the ``test`` split qualify, so no attacked row shares a source with
    anything that was fitted on.

    Args:
        url: The full ``train.csv``.
        total_bytes: Its size.
        per_cell_ai: How many rows to keep per (domain, attack, generator) block.
        per_cell_human: How many rows to keep per (domain, attack) block of human text.
        stride: The distance between index probes, in bytes.
        probe_bytes: The size of each index probe's first read.
        chunk_bytes: The size of the range read from a machine block; human blocks,
            which are scarcer, get four times that.
        cache: A JSON file to keep the block map in; None for none.
        workers: How many ranges to read at once.
        rng: The seeded random source.

    Returns:
        The corpus rows in (domain, attack, generator) order, and what was read: the
        number of index probes that found a record and the number of blocks sampled.
    """
    blocks = index_blocks(
        url,
        total_bytes=total_bytes,
        stride=stride,
        probe_bytes=probe_bytes,
        cache=cache,
        workers=workers,
    )
    offsets: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for offset, domain, attack, model in blocks:
        if attack != "none":
            offsets[(domain, attack, model)].append(offset)

    # Every random choice is made in sorted block order, before and after the reads, so
    # the sample does not depend on which read finishes first.
    cells = sorted(offsets)
    picked = [rng.choice(offsets[cell]) for cell in cells]

    def read(job: tuple[tuple[str, str, str], int]) -> list[dict[str, str]]:
        cell, offset = job
        size = chunk_bytes * 4 if cell[2] == "human" else chunk_bytes
        return [
            record
            for record in records_in(fetch_range(url, offset, size))
            if (record["domain"], record["attack"], record["model"]) == cell
            and split_of(record["source_id"]) == "test"
        ]

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = zip(cells, picked, strict=True)
        for done, (cell, candidates) in enumerate(zip(cells, pool.map(read, jobs), strict=True), 1):
            quota = per_cell_human if cell[2] == "human" else per_cell_ai
            candidates.sort(key=lambda record: record["id"])
            chosen = rng.sample(candidates, min(quota, len(candidates)))
            chosen.sort(key=lambda record: record["id"])
            rows += [
                raid_row(record, split="attacked", group=f"attack:{cell[1]}")
                for record in chosen
            ]
            if done % 100 == 0:
                print(
                    f"  attacked: {done}/{len(cells)} blocks, {len(rows)} rows",
                    file=sys.stderr,
                    flush=True,
                )
    return rows, {"index_probes": len(blocks), "blocks_sampled": len(cells)}


def liang_rows(path: Path) -> list[dict[str, Any]]:
    """Read the Liang et al. essays as corpus rows.

    Args:
        path: The dataset's ``all_data.json``.

    Returns:
        The corpus rows, in file order.

    Raises:
        ValueError: If the file holds a subset this script does not know how to label.
    """
    rows: list[dict[str, Any]] = []
    counters: Counter[str] = Counter()
    for item in json.loads(path.read_text(encoding="utf-8")):
        subset = item["domain"]
        if subset not in LIANG_SETS:
            raise ValueError(f"unknown Liang et al. subset: {subset!r}")
        group, label = LIANG_SETS[subset]
        counters[subset] += 1
        rows.append(
            {
                "id": f"{subset}/{counters[subset]:03d}",
                "text": item["text"],
                "label": label,
                "group": group,
                "split": "external",
                "meta": {"source": "liang2023", "subset": subset, "model": item["model"]},
            }
        )
    return rows


def main() -> None:
    """Build the corpus and its manifest from the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--raid-none", type=Path, required=True, help="RAID train_none.csv")
    parser.add_argument("--liang", type=Path, required=True, help="Liang et al. all_data.json")
    parser.add_argument("--out", type=Path, required=True, help="corpus JSONL to write")
    parser.add_argument("--manifest", type=Path, help="manifest JSON (default: beside --out)")
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--per-cell", type=int, default=152, help="generations per cell")
    parser.add_argument(
        "--attack-ai", type=int, default=3, help="attacked machine rows per block"
    )
    parser.add_argument(
        "--attack-human", type=int, default=13, help="attacked human rows per block"
    )
    parser.add_argument("--stride", type=int, default=3_000_000, help="bytes between probes")
    parser.add_argument("--probe-bytes", type=int, default=24_000)
    parser.add_argument("--chunk-bytes", type=int, default=120_000)
    parser.add_argument("--index-cache", type=Path, help="JSON file to keep the block map in")
    parser.add_argument("--raid-full-url", default=RAID_FULL_URL)
    parser.add_argument("--no-attacks", action="store_true", help="skip the attacked rows")
    parser.add_argument("--workers", type=int, default=16, help="range reads to run at once")
    args = parser.parse_args()
    csv.field_size_limit(1 << 30)

    print("reading the attack-free RAID file ...", file=sys.stderr)
    rows = sample_clean(args.raid_none, per_cell=args.per_cell, rng=random.Random(args.seed))
    reads: dict[str, int] = {}
    if not args.no_attacks:
        print("sampling attacked rows by byte range ...", file=sys.stderr)
        attacked, reads = sample_attacked(
            args.raid_full_url,
            total_bytes=RAID_FULL_BYTES,
            per_cell_ai=args.attack_ai,
            per_cell_human=args.attack_human,
            stride=args.stride,
            probe_bytes=args.probe_bytes,
            chunk_bytes=args.chunk_bytes,
            cache=args.index_cache,
            workers=args.workers,
            rng=random.Random(args.seed + 1),
        )
        rows += attacked
    rows += liang_rows(args.liang)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    counts: Counter[str] = Counter(f"{row['split']}/{row['label']}" for row in rows)
    groups: Counter[str] = Counter(f"{row['split']}/{row['group']}/{row['label']}" for row in rows)
    manifest = {
        "corpus_sha256": sha256_of(args.out),
        "rows": len(rows),
        "seed": args.seed,
        "by_split_and_label": dict(sorted(counts.items())),
        "by_split_group_label": dict(sorted(groups.items())),
        "sources": {
            "raid_train_none": {
                "url": "https://dataset.raid-bench.xyz/train_none.csv",
                "sha256": sha256_of(args.raid_none),
                "bytes": args.raid_none.stat().st_size,
                "license": "MIT",
                "generations_per_cell": args.per_cell,
            },
            "raid_train": {
                "url": args.raid_full_url,
                "revision": RAID_REVISION,
                "license": "MIT",
                "stride": args.stride,
                "chunk_bytes": args.chunk_bytes,
                "rows_per_block": {"ai": args.attack_ai, "human": args.attack_human},
                **reads,
            },
            "liang2023": {
                "url": "https://huggingface.co/datasets/WxWx/ChatGPT-Detector-Bias",
                "sha256": sha256_of(args.liang),
                "license": "MIT",
            },
        },
    }
    manifest_path = args.manifest or args.out.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} rows to {args.out}", file=sys.stderr)
    for key, value in sorted(counts.items()):
        print(f"  {key}: {value}", file=sys.stderr)


if __name__ == "__main__":
    main()
