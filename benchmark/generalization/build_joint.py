"""Join outgoing English ConceptNet clues to the WordNet pilot."""

import json
import re
from collections import Counter, defaultdict
from build_pairs import ROOT, forms

OUT = ROOT / "joint"
FIELDS = ("synset", "target", "pos", "category", "tokens", "peer", "cross_category")
LABELS = {
    "IsA": "Kind of", "HasProperty": "Property", "CapableOf": "Can do",
    "AtLocation": "Typical location", "HasA": "Has", "PartOf": "Part of",
    "UsedFor": "Used for", "RelatedTo": "Associated with", "Synonym": "Synonym",
}
# Only these exact unqualified assertions receive an explicit sense assignment.
SEEDS = {
    ("cat", "CapableOf", "meow"): "cat.n.01",
    ("cat", "HasA", "whiskers"): "cat.n.01",
    ("dog", "CapableOf", "bark"): "dog.n.01",
    ("bird", "CapableOf", "fly"): "bird.n.01",
    ("hammer", "UsedFor", "hit_nail"): "hammer.n.02",
    ("knife", "CapableOf", "cut"): "knife.n.01",
    ("bank", "RelatedTo", "deposit_money"): "depository_financial_institution.n.01",
}


def resolve(start, rel, end, senses):
    # Use all senses, including excluded pilot rows and case variants.
    word, *tags = start.split("/")[3:]
    choices = senses.get(word, {})
    seed = SEEDS.get((word, rel, end.split("/")[3]))
    if not tags and end.count("/") == 3 and seed:
        if seed not in choices:
            raise ValueError(f"Missing seed synset {seed}")
        return seed, "seed"
    match tags:
        case []:
            method = "spelling"
        case [pos] | [pos, "wn", _] if pos in ("n", "v", "a", "r", "s"):
            allowed = {"a", "s"} if pos == "a" else {pos}
            choices = {s:c for s,c in choices.items() if c[0] in allowed}
            method = "pos"
            if len(tags) == 3:
                choices = {s:c for s,c in choices.items() if c[1].lower().endswith("." + tags[2])}
                method = "category"
        case _:
            return None, "unsupported_tag"
    if len(choices) != 1:
        return None, "ambiguous" if choices else "unmapped"
    return next(iter(choices)), method


def edges(path):
    with path.open() as stream:
        for line in stream:
            uri, relation, start, end, meta = line.split("\t", 4)
            yield uri, relation[3:], start, end, meta


def index_pilot():
    senses = defaultdict(dict)
    pilot = {}
    with (ROOT / "pilot/pairs.jsonl").open() as stream:
        for row in map(json.loads, stream):
            w, sid = row["target"], row["synset"]
            senses[w.lower()][sid] = (row["pos"], row["category"])
            if row["status"] == "matched":
                pilot[w, sid] = row
    return senses, pilot


def known_edges(path):
    known = defaultdict(set)
    for _, rel, start, end, _ in edges(path):
        w, clue = start.split("/")[3], end.split("/")[3]
        known[rel, clue].add(w)
        if rel in ("Synonym", "RelatedTo"):
            known[rel, w].add(clue)
    return known


def conflict(row, rel, clue, known, forms):
    controls = {row[k]["word"] for k in ("peer", "cross_category")}
    if controls & known[rel, clue]:
        return "known_control"
    candidates = controls | {row["target"]}
    if any(candidates.intersection(forms(t)) for t in clue.split("_")):
        return "leak"
    return None


def cloze(data, row, forms):
    """Mask the complete subject span, including any article."""
    if data["dataset"] != "/d/conceptnet/4/en":
        return None
    text = data.get("surfaceText") or ""
    spans = re.findall(r"\[\[([^\[\]]+)\]\]", text)
    if len(spans) != 2 or text.startswith("*") or "\n" in text:
        return None
    if re.sub(r"^(?:a|an|the) ", "", spans[0].lower()) != row["target"]:
        return None
    sentence = text.replace(f"[[{spans[0]}]]", "___", 1).replace(f"[[{spans[1]}]]", spans[1], 1)
    words = {row["target"], row["peer"]["word"], row["cross_category"]["word"]}
    if any(words.intersection(forms(t)) for t in re.findall("[a-z]+", sentence.lower())):
        return None
    return f"Fill in the blank: {sentence}\nWord:"


def main():
    from nltk.corpus import wordnet as wn

    path = OUT / "english.tsv"
    senses, pilot = index_pilot()
    known = known_edges(path)
    reasons = Counter()
    best = {}
    with (OUT / "ambiguous.tsv").open("w") as review:
        for uri, rel, start, end, meta in edges(path):
            word, clue = start.split("/")[3], end.split("/")[3]
            if not re.fullmatch("[a-z]+(?:_[a-z]+){0,5}", clue):
                reasons["clue_format"] += 1
                continue
            sid, method = resolve(start, rel, end, senses)
            if not sid:
                reasons[method] += 1
                if method == "ambiguous":
                    review.write(uri + "\t" + start + "\t" + rel + "\t" + end + "\n")
                continue
            row = pilot.get((word, sid))
            if not row:
                reasons["no_pair"] += 1
                continue
            reason = conflict(row, rel, clue, known, forms)
            if reason:
                reasons[reason] += 1
                continue
            data = json.loads(meta)
            if data["weight"] <= 0:
                reasons["nonpositive"] += 1
                continue
            key = (word, sid, rel, clue)
            if key in best:
                reasons["duplicate"] += 1
                if best[key]["weight"] >= data["weight"]:
                    continue
            best[key] = dict(assertion=uri, start=start, end=end, alignment=method,
                             cloze_prefix=cloze(data, row, forms), dataset=data["dataset"],
                             license=data["license"], weight=data["weight"])

    n_cloze = 0
    with (OUT / "probes.jsonl").open("w") as probes, (OUT / "cloze.jsonl").open("w") as subset:
        for (word, sid, rel, clue), item in sorted(best.items()):
            row = pilot[word, sid]
            record = {k: row[k] for k in FIELDS}
            prefix = f"{LABELS[rel]}: {clue.replace('_',' ')}\nWord:"
            record.update(item, relation=rel, prefix=prefix, definition_prefix=row["prefix"])
            line = json.dumps(record, ensure_ascii=False) + "\n"
            probes.write(line)
            if item["cloze_prefix"]:
                subset.write(line)
                n_cloze += 1

    report = dict(
        cloze=n_cloze, conceptnet="5.7.0", wordnet=wn.get_version(),
        input_edges=sum(reasons.values()) + len(best), excluded=reasons, probes=len(best),
        synsets=len({sid for _, sid, _, _ in best}),
        by_relation=Counter(rel for _, _, rel, _ in best),
        by_alignment=Counter(r["alignment"] for r in best.values()),
        by_source=Counter(r["dataset"] for r in best.values()),
    )
    (OUT / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(report)


if __name__ == "__main__":
    main()
