import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers import BatchEncoding

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "benchmark/generalization")
)
from audit import frequency, validate
from inference import prompt, scan


class TinyModel:
    device = "cpu"

    def __init__(self):
        self.layers = [
            SimpleNamespace(mlp=SimpleNamespace(down_proj=torch.nn.Identity()))
            for _ in range(2)
        ]

    def __call__(self, input_ids, use_cache):
        for i, layer in enumerate(self.layers):
            layer.mlp.down_proj(torch.stack((input_ids, input_ids + 10 * i), dim=-1))


class WordNetTests(unittest.TestCase):
    def test_ranking_and_bounds(self):
        ids = np.arange(10)[None, :]
        scores = -ids.astype(float)
        validate(["cat"], ids, scores, 5, 2)
        self.assertEqual(frequency(ids[:, 9], 5)[0]["neuron"], 4)
        for bad_ids, bad_scores in [
            (ids + 1, scores),
            (ids, -scores),
            (ids * 0, scores),
            (ids, scores * np.nan),
        ]:
            with self.assertRaises(ValueError):
                validate(["cat"], bad_ids, bad_scores, 5, 2)

    def test_padding_and_target(self):
        model = TinyModel()
        self.assertEqual(prompt("New_York"), "The term New York")

        def tokenize(texts, **kwargs):
            self.assertEqual(texts, ["The term cat", "The term New York"])
            return BatchEncoding(
                dict(
                    input_ids=torch.tensor([[1, 2, 99], [1, 3, 4]]),
                    attention_mask=torch.tensor([[1, 1, 0], [1, 1, 1]]),
                )
            )

        args = model, tokenize, ["New_York", "cat"], [3, 2]
        ((rows, full),) = list(scan(*args))
        ((_, single),) = list(scan(*args, target=(1, 1)))
        self.assertEqual(rows.tolist(), [1, 0])
        self.assertEqual(single.tolist(), [[12], [14]])
        self.assertTrue(torch.equal(single[:, 0], full[:, 3]))
        for layer in model.layers:
            self.assertFalse(layer.mlp.down_proj._forward_pre_hooks)

    def test_empty_input(self):
        with self.assertRaises(ValueError):
            list(scan(TinyModel(), None, [], []))
