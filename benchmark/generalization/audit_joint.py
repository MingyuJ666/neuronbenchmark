"""Check joined probes, their provenance, and the three answer tokenizations."""

import json
from collections import Counter
from audit_pairs import check_tokens
from build_joint import OUT, LABELS, FIELDS, edges, index_pilot, resolve


def main():
    from inference import NAME, REV, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(NAME, revision=REV, local_files_only=True)
    senses, pilot = index_pilot()
    report = json.loads((OUT / "summary.json").read_text())
    seen = set()
    expected = {}
    counts = Counter()
    batch = []
    n_cloze = 0
    with (OUT / "probes.jsonl").open() as stream, (
        OUT / "cloze.jsonl"
    ).open() as subset:
        for line in stream:
            r = json.loads(line)
            start, end, rel = r["start"], r["end"], r["relation"]
            clue = end.split("/")[3]
            sid, method = resolve(start, rel, end, senses)
            key = (start.split("/")[3], sid, rel, clue)
            if key in seen or (sid, method) != (r["synset"], r["alignment"]):
                raise ValueError(f"Duplicate or misaligned probe {key}")
            seen.add(key)
            pair = pilot[key[:2]]
            if any(pair[k] != r[k] for k in FIELDS) or pair["prefix"] != r["definition_prefix"]:
                raise ValueError(f"Pilot mismatch {key}")
            if r["prefix"] != f"{LABELS[rel]}: {clue.replace('_',' ')}\nWord:":
                raise ValueError(f"Bad clue {key}")
            expected[r["assertion"]] = (rel, start, end, r["dataset"], r["license"], r["weight"])
            counts[rel] += 1
            if r["cloze_prefix"]:
                if next(subset, None) != line or r["cloze_prefix"].count("___") != 1:
                    raise ValueError(f"Invalid cloze {key}")
                n_cloze += 1
            words = (r["target"], r["peer"]["word"], r["cross_category"]["word"])
            for prefix in (r["prefix"], r["cloze_prefix"]):
                if prefix:
                    batch.extend((prefix, w, r["tokens"]) for w in words)
            if len(batch) >= 2048:
                check_tokens(tok, batch)
                batch.clear()
        if next(subset, None) or n_cloze != report["cloze"]:
            raise ValueError("Unexpected cloze count")
    if batch:
        check_tokens(tok, batch)
    if counts != report["by_relation"] or len(expected) != report["probes"]:
        raise ValueError("Summary mismatch")
    for uri, rel, start, end, meta in edges(OUT / "english.tsv"):
        if uri in expected:
            data = json.loads(meta)
            source = (rel, start, end, data["dataset"], data["license"], data["weight"])
            if expected.pop(uri) != source:
                raise ValueError(f"Provenance mismatch {uri}")
    if expected:
        raise ValueError("Missing source assertions")
    print(f"Verified {len(seen)} probes and {n_cloze} clozes")


if __name__ == "__main__":
    main()
