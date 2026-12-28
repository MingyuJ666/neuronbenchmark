"""Rank channels by signed activation for each distinct WordNet spelling."""

import sqlite3
from contextlib import closing

import numpy as np

from inference import NAME, PREFIX, REV, ROOT, SCREEN, load, prompt, scan


def main():
    uri = (ROOT / "wordnet.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        words = [
            w for w, in db.execute("SELECT DISTINCT word FROM lemmas ORDER BY word")
        ]
    model, tok = load()
    tokens = tok([prompt(w) for w in words], verbose=False)
    lengths = np.array([len(x) for x in tokens.input_ids])
    ids = np.empty((len(words), 10), dtype=np.int32)
    scores = np.empty_like(ids, dtype=np.float32)
    count = 0
    for rows, values in scan(model, tok, words, lengths):
        peaks, indices = values.topk(10)
        ids[rows] = indices.cpu().numpy()
        scores[rows] = peaks.float().cpu().numpy()
        count += len(rows)
        if count % 16384 == 0 or count == len(words):
            print(count, "/", len(words), flush=True)
    if count != len(words) or not np.isfinite(scores).all():
        raise ValueError("Incomplete or non-finite screen")
    np.savez_compressed(
        SCREEN,
        words=words,
        ids=ids,
        scores=scores,
        lengths=lengths,
        width=model.config.intermediate_size,
        layers=len(model.layers),
        prefix=PREFIX,
        model=NAME,
        revision=REV,
    )


if __name__ == "__main__":
    main()
