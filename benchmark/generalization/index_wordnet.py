import json
import sqlite3
from pathlib import Path
from collections import Counter
from itertools import combinations
from nltk.corpus import wordnet as wn

root = Path(__file__).resolve().parent


def main():
    db = sqlite3.connect(root / "wordnet.sqlite")

    db.executescript("""
    DROP TABLE IF EXISTS senses;
    DROP TABLE IF EXISTS lemmas;
    CREATE TABLE senses(id TEXT PRIMARY KEY, pos TEXT, category TEXT, gloss TEXT);
    CREATE TABLE lemmas(id TEXT, word TEXT, PRIMARY KEY(id,word));
    """)
    pos, categories = Counter(), Counter()
    pairs = Counter()
    for s in wn.all_synsets():
        words = s.lemma_names()
        pos[s.pos()] += 1
        categories[s.lexname()] += 1
        db.execute(
            "INSERT INTO senses VALUES (?,?,?,?)",
            (s.name(), s.pos(), s.lexname(), s.definition()),
        )
        db.executemany(
            "INSERT INTO lemmas VALUES (?,?)", [(s.name(), w) for w in words]
        )
        simple = sorted(
            set(w for w in words if w.isascii() and w.isalpha() and w.islower())
        )
        for a, b in combinations(simple, 2):
            pairs[s.pos()] += 1
    db.execute("CREATE INDEX lookup ON lemmas(word)")
    db.commit()

    def count(q):
        return db.execute(q).fetchone()[0]

    summary = dict(
        version=wn.get_version(),
        synsets=sum(pos.values()),
        by_pos=pos,
        by_category=categories,
        entries=count("select count(*) from lemmas"),
        words=count("select count(distinct word) from lemmas"),
        simple_words=count(
            "select count(distinct word) from lemmas where word not glob '*[^a-z]*'"
        ),
        polysemous=count(
            "select count(*) from (select word from lemmas group by word having count(*)>1)"
        ),
        simple_pairs_by_pos=pairs,
    )
    (root / "wordnet_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    db.close()
    print(summary)


if __name__ == "__main__":
    main()
