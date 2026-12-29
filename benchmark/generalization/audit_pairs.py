"""Verify pilot records against WordNet and tokenize the actual substitutions."""

import json
from collections import Counter, defaultdict

from build_pairs import ROOT, bucket, definition, load_entries


def check_tokens(tok, batch):
    texts = [
        text for prefix, word, _ in batch for text in (prefix, prefix + " " + word)
    ]
    ids = tok(texts, add_special_tokens=False, verbose=False).input_ids
    for (prefix, word, length), before, after in zip(
        batch, ids[::2], ids[1::2], strict=True
    ):
        if after[: len(before)] != before or len(after) != len(before) + length:
            raise ValueError(f"Token boundary changed for {prefix!r} / {word}")


def main():
    from inference import NAME, REV, AutoTokenizer

    pilot = ROOT / "pilot"
    report = json.loads((pilot / "summary.json").read_text())
    if (report["model"], report["revision"]) != (NAME, REV):
        raise ValueError("Unexpected tokenizer version")
    tok = AutoTokenizer.from_pretrained(NAME, revision=REV, local_files_only=True)
    entries = load_entries()
    senses = defaultdict(set)
    categories = defaultdict(set)
    metadata = {}
    for sid, pos, category, gloss, word in entries:
        senses[word].add(sid)
        categories[word].add(category)
        metadata[sid] = pos, category

    counts = Counter()
    batch = []
    checked = 0
    with (pilot / "pairs.jsonl").open() as stream:
        for (sid, pos, category, gloss, word), line in zip(
            entries, stream, strict=True
        ):
            row = json.loads(line)
            n = len(senses[word])
            expected = dict(synset=sid, pos=pos, category=category, target=word,
                            senses=n, bucket=bucket(n), prefix=f"Definition: {definition(gloss)}\nWord:")
            if any(row[k] != v for k, v in expected.items()):
                raise ValueError(f"Index mismatch at {sid}/{word}")
            counts[row["status"]] += 1
            if row["status"] != "matched":
                continue
            variants = [(word, row["tokens"])]
            shared = senses[word].copy()
            for alt in row["synonyms"]:
                w = alt["word"]
                if sid not in senses[w] or w == word:
                    raise ValueError(f"Invalid synonym for {sid}/{word}")
                shared.update(senses[w])
                variants.append((w, alt["tokens"]))
            if not set(row["other_senses"]) <= senses[word] - {sid}:
                raise ValueError(f"Invalid alternate sense for {sid}/{word}")
            for role in ("peer", "cross_category"):
                control = row[role]
                w, ref = control["word"], control["synset"]
                if (
                    ref not in senses[w]
                    or metadata[ref][0] != pos
                    or bucket(len(senses[w])) != row["bucket"]
                    or shared & senses[w]
                    or (role == "peer" and metadata[ref][1] != category)
                    or (role == "cross_category" and categories[word] & categories[w])
                ):
                    raise ValueError(f"Invalid {role} for {sid}/{word}")
                shared.update(senses[w])
                variants.append((w, row["tokens"]))
            batch.extend((row["prefix"], w, length) for w, length in variants)
            checked += len(variants)
            if len(batch) >= 1024:
                check_tokens(tok, batch)
                batch.clear()
    if batch:
        check_tokens(tok, batch)
    if report["entries"] != len(entries) or any(
        report[k] != v for k, v in counts.items()
    ):
        raise ValueError("Summary mismatch")
    print(
        f"{len(entries)} entries, {counts['matched']} matched, {checked} substitutions verified"
    )


if __name__ == "__main__":
    main()
