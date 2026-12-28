"""Shared WordNet prompt construction and gated MLP activation extraction."""

from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent
NAME = "meta-llama/Llama-3.1-8B-Instruct"
REV = "0e9e39f249a16976918f6564b8830bc894c89659"
PREFIX = "The term"
SCREEN = ROOT / "wordnet_screen.npz"


def load(target=None):
    options = dict(local_files_only=True, revision=REV)
    config = AutoConfig.from_pretrained(NAME, **options)
    if target is not None:
        layer, neuron = target
        if not (
            0 <= layer < config.num_hidden_layers
            and 0 <= neuron < config.intermediate_size
        ):
            raise ValueError("Invalid layer or neuron")
        config.num_hidden_layers = layer + 1
    tok = AutoTokenizer.from_pretrained(NAME, padding_side="right", **options)
    tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(NAME, config=config, dtype="auto", **options)
    return model.eval().to("cuda" if torch.cuda.is_available() else "cpu"), tok


def prompt(word):
    return PREFIX + " " + word.replace("_", " ")


@torch.inference_mode()
def scan(model, tok, words, lengths, target=None, batch=256):
    """Yield original row indices and [batch, channels] last-token activations."""
    if not len(words) or len(words) != len(lengths) or batch < 1:
        raise ValueError("Expected nonempty aligned inputs and positive batch size")
    order = np.argsort(lengths, kind="stable")
    layers = range(len(model.layers)) if target is None else [target[0]]
    handles = []
    outputs = []

    def capture(module, args):
        values = args[0][positions, ends]
        if target is not None:
            values = values[:, target[1] : target[1] + 1]
        outputs.append(values)

    try:
        for layer in layers:
            projection = model.layers[layer].mlp.down_proj
            handles.append(projection.register_forward_pre_hook(capture))
        for start in range(0, len(order), batch):
            rows = order[start : start + batch]
            texts = [prompt(words[i]) for i in rows]
            ids = tok(texts, padding=True, return_tensors="pt").to(model.device)
            positions = torch.arange(len(rows), device=model.device)
            ends = ids.attention_mask.sum(1) - 1
            outputs.clear()
            # Causal attention excludes all right padding from the selected positions.
            model(input_ids=ids.input_ids, use_cache=False)
            yield rows, torch.cat(outputs, dim=1)
    finally:
        for handle in handles:
            handle.remove()
