"""Score a neuron on WordNet. Run python Method/evaluate.py 17 1234 [--label]."""

import argparse
import json
from pathlib import Path

import numpy as np
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "benchmark" / "generalization"))
from inference import NAME, PREFIX, REV, SCREEN, load, prompt, scan


def evaluate(layer, neuron):
    # Absence from a top-10 list tells us no exact activation value.
    with np.load(SCREEN) as data:
        if str(data["revision"]) != REV or str(data["prefix"]) != PREFIX:
            raise ValueError("Screen and model settings differ")
        words, lengths = data["words"], data["lengths"]
    target = (layer, neuron)
    model, tok = load(target)
    scores = np.full(len(words), np.nan, dtype=np.float32)
    for rows, values in scan(model, tok, words, lengths, target):
        scores[rows] = values[:, 0].float().cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite activations")

    def example(i):
        ids = tok.encode(prompt(words[i]), add_special_tokens=False)
        return [float(scores[i]), tok.decode(ids[:-1]), tok.decode(ids[-1])]

    ranked = np.argsort(abs(scores))
    summary = dict(
        model=NAME,
        revision=REV,
        layer=layer,
        neuron=neuron,
        source="wordnet",
        prefix=PREFIX,
        count=len(words),
        mean=float(scores.mean()),
        peaks=[example(i) for i in ranked[-10:][::-1]],
        controls=[example(i) for i in ranked[:5]],
    )
    np.savez_compressed(
        HERE / f"wordnet_{layer}_{neuron}.npz", words=words, scores=scores
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layer", type=int)
    parser.add_argument("neuron", type=int)
    parser.add_argument(
        "--label", action="store_true", help="Send 15 examples to the labeling API"
    )
    args = parser.parse_args()
    result = evaluate(args.layer, args.neuron)
    path = HERE / f"wordnet_{args.layer}_{args.neuron}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(path, result["count"])
    if args.label:
        from label import label

        path.with_suffix(".label.json").write_text(
            json.dumps(label(result), ensure_ascii=False, indent=2) + "\n"
        )
