"""Generate an offline-capable Colab walkthrough from the tested Python files."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def notebook():
    cells = []

    def add(kind, text):
        cell = dict(cell_type=kind, metadata={}, source=text.strip().splitlines(True))
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    model = (ROOT / "model.py").read_text()
    experiment = (ROOT / "experiment.py").read_text()
    add("markdown", """# Hydra Research · Which path copies a sequence?

[Trevor Ewert](https://www.linkedin.com/in/trevor-ewert/) · [KWIP research notes](https://kwip.info/work/hydra/) · [Source and tests](https://github.com/kwip-info/hydra-research)

Choose a CPU runtime and run all cells. PyTorch is the only imported third-party package. The notebook starts from random weights and creates its own sequences. It needs no Drive mount, external dataset, downloads or credentials in a standard Colab runtime.

**Question.** Given eight random digits, can a small model repeat them? Before training, predict what happens if we remove attention or force equal weights on all three paths.""")
    add("code", """import torch
torch.set_num_threads(1)
print(torch.__version__)""")
    add("markdown", """## 1 · Three ways to process a token

Causal attention reads earlier positions. The gated feed-forward network transforms the current position. The recurrent path blends an update with the previous state. Each sequence begins with a zero state.""")
    add("code", model[:model.index("class Router")])
    add("markdown", """## 2 · Verify the recurrence

The scan composes affine updates at doubling distances. Check its result against a literal loop on a sequence whose length is not a power of two.""")
    add("code", """torch.manual_seed(9)
gain = torch.rand(2, 7, 4)
value = torch.randn_like(gain)
state = torch.zeros(2, 4)
steps = []
for t in range(7):
    state = gain[:, t] * state + value[:, t]
    steps.append(state)
torch.testing.assert_close(scan(gain, value), torch.stack(steps, dim=1))
print("Parallel and sequential states agree.")""")
    add("markdown", """## 3 · Route and combine

Each token has two groups of channels called factors. A separate router at each of three steps assigns three weights per factor. Every path runs. The weights start equal. A small attention layer exchanges information between factors at the same position.""")
    add("code", model[model.index("class Router"):])
    add("markdown", """## 4 · Build the copy task

Digits run from 0 to 7. Token 8 separates the prompt and replay. We score the eight predictions starting at the separator. Each prediction sees the correct preceding digits, a technique called teacher forcing. Held-out prompts are excluded from training.""")
    add("code", experiment[experiment.index("def examples"):experiment.index("@torch.no_grad")])
    add("code", """example, target = examples(1, torch.Generator().manual_seed(3))
print("Input ", example[0].tolist())
print("Target", target[0].tolist())""")
    add("markdown", """## 5 · Train on CPU

The reference run uses 200 AdamW updates with 32 prompts per batch. Try a smaller step count to inspect an earlier stage. Rerunning this cell starts over.""")
    add("code", """network, validation = train(steps=200, seed=42)
print(sum(p.numel() for p in network.parameters()), "parameters")""")
    add("markdown", """## 6 · Change one component at a time

Freeze weights and keep the same inputs. For a missing path, replace its output with zeros and leave its weight in place. For the router control, use equal weights. For the mix control, bypass only the exchange between factors.

Compare the percentage of changed predictions with the mean cosine of the logit vectors. Can a path change scores without changing the winning digit?""")
    add("code", experiment[experiment.index("@torch.no_grad"):experiment.index('if __name__')])
    add("code", "results = compare(network, validation)")
    add("markdown", """## 7 · Inspect one decision

Read the first replay prediction at position 8. Compare the two factors at every step with the averages above. A large weight is a clue about allocation. To measure the effect of a path, use the intervention above.""")
    add("code", """with torch.no_grad():
    scores, routes = network(validation[0][:1], trace=True)
print("Target", validation[1][0].tolist())
print("Predicted", scores[0, 8:].argmax(-1).tolist())
print("Rows are factors, columns are attention, FFN, state")
print(routes[:, 0, 8])""")
    add("markdown", """The scores measure a short synthetic copy problem. They do not estimate language quality or recreate the [historical T4 run](https://kwip.info/work/hydra-colab/). Change the training seed and see which conclusions survive.

© 2026 KWIP LLC · [MIT license](https://github.com/kwip-info/hydra-research/blob/main/LICENSE)""")
    return dict(cells=cells, metadata={"kernelspec": dict(name="python3", display_name="Python 3",
                                                         language="python")},
                nbformat=4, nbformat_minor=4)


if __name__ == "__main__":
    (ROOT / "Hydra.ipynb").write_text(json.dumps(notebook(), indent=1, ensure_ascii=False) + "\n")
