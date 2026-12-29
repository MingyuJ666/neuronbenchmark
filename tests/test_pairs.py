import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "benchmark/generalization")
)
from build_pairs import build
from audit_pairs import check_tokens


class PairTests(unittest.TestCase):
    def rows(self, entries):
        lengths = {w: 1 for *_, w in entries if w.isalpha()}
        lengths["elephant"] = 2

        def forms(w):
            return {w, w.rstrip("s")}

        return list(build(entries, lengths, forms))

    def test_matched_and_exclusions(self):
        entries = [
            ("a", "n", "animal", "small pet: cats; example", "cat"),
            ("a", "n", "animal", "small pet: cats; example", "kitty"),
            ("a", "n", "animal", "small pet: cats; example", "pet_cat"),
            ("b", "n", "animal", "hunts cats", "dog"),
            ("c", "n", "animal", "a large animal", "elephant"),
            ("d", "n", "food", "fruit", "pear"),
            ("e", "n", "food", "ripe plums", "plum"),
        ]
        rows = self.rows(entries)
        self.assertEqual(rows, self.rows(entries))
        cat = rows[0]
        self.assertEqual(cat["status"], "matched")
        self.assertEqual(cat["prefix"], "Definition: small pet\nWord:")
        self.assertEqual(cat["peer"]["word"], "dog")
        self.assertEqual(cat["synonyms"], [dict(word="kitty", tokens=1)])
        self.assertEqual(rows[2]["status"], "non_simple")
        self.assertEqual(rows[4]["status"], "no_peer")
        self.assertEqual(rows[-1]["status"], "gloss_overlap")

    def test_polysemy_and_category_overlap(self):
        entries = [
            ("a", "n", "animal", "a pet", "cat"),
            ("b", "n", "person", "a man", "cat"),
            ("c", "n", "animal", "a pet", "dog"),
            ("d", "v", "motion", "to follow", "dog"),
            ("e", "n", "food", "fish", "bass"),
            ("f", "n", "animal", "fish", "bass"),
        ]
        cat = self.rows(entries)[0]
        self.assertEqual(cat["other_senses"], ["b"])
        self.assertEqual(cat["status"], "no_cross_category")

    def test_token_boundary(self):
        def tok(texts, **kwargs):
            return SimpleNamespace(input_ids=[[1], [2, 3]])

        with self.assertRaises(ValueError):
            check_tokens(tok, [("Word:", "cat", 1)])
