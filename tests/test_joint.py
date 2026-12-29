import sys
import unittest
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "benchmark/generalization")
)
from build_joint import resolve, conflict, cloze


class JointTests(unittest.TestCase):
    def setUp(self):
        self.senses = {
            "cat": {
                "cat.n.01": ("n", "noun.animal"),
                "guy.n.01": ("n", "noun.person"),
                "cat.v.01": ("v", "verb.contact"),
            }
        }
        self.row = dict(
            target="cat", peer=dict(word="dog"), cross_category=dict(word="chair")
        )

    def test_no_implicit_first_sense(self):
        for start in ["/c/en/cat", "/c/en/cat/n"]:
            self.assertEqual(
                resolve(start, "RelatedTo", "/c/en/meow", self.senses),
                (None, "ambiguous"),
            )
        self.assertEqual(
            resolve("/c/en/cat/n/wn/person", "IsA", "/c/en/man", self.senses),
            ("guy.n.01", "category"),
        )
        self.assertEqual(
            resolve("/c/en/cat", "CapableOf", "/c/en/meow", self.senses),
            ("cat.n.01", "seed"),
        )
        self.assertEqual(
            resolve("/c/en/cat/n/wp/novel", "IsA", "/c/en/book", self.senses),
            (None, "unsupported_tag"),
        )

    def test_conflicts(self):
        known = {("CapableOf", "run"): {"dog"}, ("RelatedTo", "cats"): set()}
        self.assertEqual(
            conflict(self.row, "CapableOf", "run", known, lambda t: {t}),
            "known_control",
        )
        self.assertEqual(
            conflict(self.row, "RelatedTo", "cats", known, lambda t: {t.rstrip("s")}),
            "leak",
        )

    def test_mask_article_and_reject_leaks(self):
        data = dict(
            dataset="/d/conceptnet/4/en", surfaceText="[[A cat]] has [[whiskers]]"
        )
        self.assertEqual(
            cloze(data, self.row, lambda t: {t}),
            "Fill in the blank: ___ has whiskers\nWord:",
        )
        for text in (
            "[[A cat]] sees [[a dog]]",
            "[[A dog]] sees [[a cat]]",
            "*[[A cat]] sees [[fish]]",
        ):
            data["surfaceText"] = text
            self.assertIsNone(cloze(data, self.row, lambda t: {t}))
