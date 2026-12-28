"""Validate ranks, neuron bounds and exact alignment with the WordNet index."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def frequency(ids, width):
    counts = np.bincount(ids.ravel())
    winners = sorted(np.flatnonzero(counts), key=lambda i: -counts[i])[:10]
    return [
        dict(
            layer=int(i) // width,
            neuron=int(i) % width,
            words=int(counts[i]),
            rate=float(counts[i] / len(ids)),
        )
        for i in winners
    ]


def validate(words, ids, scores, width, layers):
    if not words or ids.shape != scores.shape or ids.shape != (len(words), 10):
        raise ValueError("Unexpected screen dimensions")
    if not np.isfinite(scores).all() or (np.diff(scores, axis=1) > 0).any():
        raise ValueError("Invalid activation or rank order")
    if (
        ids.min() < 0
        or ids.max() >= width * layers
        or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any()
    ):
        raise ValueError("Invalid or repeated neuron ID")


def main():
    with closing(
        sqlite3.connect((ROOT / "wordnet.sqlite").as_uri() + "?mode=ro", uri=True)
    ) as db:
        words = [
            w for w, in db.execute("SELECT DISTINCT word FROM lemmas ORDER BY word")
        ]
    with np.load(ROOT / "wordnet_screen.npz") as data:
        if data["words"].tolist() != words:
            raise ValueError("WordNet and screen rows differ")
        ids, width = data["ids"], int(data["width"])
        validate(words, ids, data["scores"], width, int(data.get("layers", 32)))
    report = dict(
        entries=len(words),
        unique_inputs=len({w.replace("_", " ") for w in words}),
        top1=frequency(ids[:, 0], width),
        top10=frequency(ids, width),
        distinct_winners=len(set(ids[:, 0])),
    )
    (ROOT / "screen_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["entries"], report["top1"][0])


if __name__ == "__main__":
    main()
