"""Build a deterministic WordNet gloss pilot, including unmatched entries."""

import csv
import hashlib
import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STATUSES = ("matched", "non_simple", "gloss_overlap", "no_peer", "no_cross_category")


def bucket(n):
    return "1" if n == 1 else "2-4" if n <= 4 else "5+"


def rotate(items, key):
    offset = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
    for i in range(len(items)):
        yield items[(offset + i) % len(items)]


@cache
def forms(token):
    from nltk.corpus import wordnet as wn
    return {token, *(base for pos in "nvar" for base in wn._morphy(token, pos))}


def definition(gloss):
    return re.split(r"[;:]\s+", gloss, maxsplit=1)[0].strip()


def build(entries, lengths, forms):
    # entries are sorted by synset and spelling. Count senses across all POS.
    senses = defaultdict(set)
    categories = defaultdict(set)
    lemmas = defaultdict(list)
    contexts = {}
    pools = defaultdict(lambda: defaultdict(list))
    for sid, pos, category, gloss, word in entries:
        senses[word].add(sid)
        categories[word].add(category)
        lemmas[sid].append(word)
        contexts[sid] = definition(gloss)

    blocked = {}
    for sid, context in contexts.items():
        tokens = re.findall("[a-z]+", context.lower())
        blocked[sid] = {form for token in tokens for form in forms(token)}

    def group(pos, word):
        return pos, bucket(len(senses[word])), lengths.get(word)

    for sid, pos, category, _, word in entries:
        if word in lengths:
            pools[group(pos, word)][category].append((sid, word))

    for sid, pos, category, _, word in entries:
        key = group(pos, word)
        row = dict(synset=sid, pos=pos, category=category, target=word,
                   senses=len(senses[word]), bucket=key[1], tokens=key[2],
                   prefix=f"Definition: {contexts[sid]}\nWord:",
                   peer=None, cross_category=None, synonyms=[], other_senses=[])
        if word not in lengths:
            yield dict(row, status="non_simple")
            continue
        if word in blocked[sid]:
            yield dict(row, status="gloss_overlap")
            continue
        synonyms = [w for w in lemmas[sid] if w in lengths and w != word and w not in blocked[sid]]
        row["synonyms"] = [dict(word=w, tokens=lengths[w]) for w in synonyms]
        row["other_senses"] = sorted(s for s in senses[word]
                                     if word not in blocked[s] and contexts[s] != contexts[sid])
        shared = set().union(*(senses[w] for w in [word, *synonyms]))
        pool = pools[key]
        seed = sid + "/" + word

        def pick(cat, key):
            for ref, w in rotate(pool[cat], key):
                if w in blocked[sid] or senses[w] & shared:
                    continue
                if cat == category or categories[w].isdisjoint(categories[word]):
                    return dict(synset=ref, word=w)

        row["peer"] = pick(category, seed)
        if not row["peer"]:
            yield dict(row, status="no_peer")
            continue
        shared.update(senses[row["peer"]["word"]])
        for cat in rotate(list(pool), seed):
            if cat not in categories[word]:
                row["cross_category"] = pick(cat, seed + "/" + cat)
                if row["cross_category"]:
                    break
        yield dict(row, status="matched" if row["cross_category"] else "no_cross_category")


def write(rows, output):
    counts = defaultdict(Counter)
    total = Counter()
    matched = set()
    with (output / "pairs.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            key = row["pos"], row["category"], row["bucket"], row["tokens"] or 0
            stats = counts[key]
            stats["total"] += 1
            stats[row["status"]] += 1
            total[row["status"]] += 1
            if row["status"] == "matched":
                matched.add(row["synset"])
                for field in ("synonyms", "other_senses"):
                    if row[field]:
                        stats[field] += 1
                        total[field] += 1
    fields = ("total", *STATUSES, "synonyms", "other_senses")
    with (output / "coverage.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pos", "category", "bucket", "tokens", *fields])
        for key, stats in sorted(counts.items()):
            writer.writerow([*key, *(stats[f] for f in fields)])
    return dict(total, matched_synsets=len(matched))


def load_entries():
    with closing(
        sqlite3.connect((ROOT / "wordnet.sqlite").as_uri() + "?mode=ro", uri=True)
    ) as db:
        return db.execute("""
            SELECT id, pos, category, gloss, word FROM senses JOIN lemmas USING(id)
            ORDER BY id, word
        """).fetchall()


def main():
    from nltk.corpus import wordnet as wn
    from transformers import AutoTokenizer
    from inference import NAME, REV

    entries = load_entries()
    words = sorted({w for *_, w in entries if re.fullmatch("[a-z]+", w)})
    tok = AutoTokenizer.from_pretrained(NAME, revision=REV, local_files_only=True)
    ids = tok([" " + w for w in words], add_special_tokens=False, verbose=False).input_ids
    lengths = dict(zip(words, map(len, ids), strict=True))
    output = ROOT / "pilot"
    output.mkdir(exist_ok=True)
    report = write(build(entries, lengths, forms), output)
    report.update(
        model=NAME, revision=REV, wordnet=wn.get_version(), entries=len(entries)
    )
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
