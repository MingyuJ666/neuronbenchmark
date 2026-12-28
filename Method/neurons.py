import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "meta-llama/Llama-3.1-8B-Instruct"
text = "The capital of France is Paris. The capital of Japan is"
layer = 17


@torch.inference_mode()
def capture(model, ids, layer):
    """返回模型输出和 down_proj 之前的门控激活，保留 BOS。"""
    values = []
    mlp = model.base_model.layers[layer].mlp
    handle = mlp.down_proj.register_forward_pre_hook(
        lambda _, args: values.append(args[0])
    )
    try:
        return model(ids), values[0]
    finally:
        handle.remove()


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        name, dtype="auto", local_files_only=True
    ).eval()
    ids = tokenizer.encode(text, return_tensors="pt")

    output, activations = capture(model, ids, layer)
    logits = output.logits
    next_token = tokenizer.decode(logits[0, -1].argmax().item())
    print(text + next_token)

    # 每个 token 选绝对值最大的神经元，按首次出现顺序去重。
    acts = activations[0, 1:].float()  # [token, neuron]
    peaks = acts.abs().argmax(dim=1).tolist()
    neurons = list(dict.fromkeys(peaks))
    tokens = [tokenizer.decode(i) for i in ids[0, 1:].tolist()]
    limit = acts.abs().max().item()

    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    im = ax.imshow(
        acts[:, neurons].T, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto"
    )
    ax.set_xticks(range(len(tokens)), tokens)
    ax.set_yticks(range(len(neurons)), neurons)
    ax.set_ylabel("Neuron ID")
    ax.set_title(
        f"Llama 3.1 8B Instruct  ·  MLP layer {layer}",
        loc="left",
        weight="bold",
        pad=14,
    )
    ax.set_title(f"Next token → {next_token.strip()}", loc="right", pad=14)
    for x, neuron in enumerate(peaks):
        value = acts[x, neuron].item()
        color = "white" if abs(value) > 0.55 * limit else "black"
        ax.text(
            x,
            neurons.index(neuron),
            f"{value:+.2f}",
            ha="center",
            va="center",
            color=color,
        )
    fig.colorbar(im, label="Activation")
    fig.savefig("neurons.png", dpi=180)
