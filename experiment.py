"""CPU copy experiment with matched inputs and frozen weights for all ablations."""
import argparse
import torch
from torch.nn import functional as F
from model import HydraModel


def examples(count, rng, exclude=None):
    """Sample eight digits, a delimiter and the first seven digits of the replay."""
    rows = torch.randint(8, (count, 8), generator=rng)
    if exclude:
        for row in rows:
            while tuple(row.tolist()) in exclude:
                row.random_(0, 8, generator=rng)
    separator = torch.full((count, 1), 8)
    return torch.cat([rows, separator, rows[:, :-1]], dim=1), rows


def train(steps=200, seed=42):
    if steps < 1:
        raise ValueError("Choose at least one step")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = HydraModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    rng = torch.Generator().manual_seed(seed + 1)
    test = examples(256, torch.Generator().manual_seed(seed + 2))
    held_out = set(map(tuple, test[1].tolist()))
    for step in range(steps):
        inputs, labels = examples(32, rng, held_out)
        # Position 8 holds the separator and predicts the first repeated digit.
        predictions = model(inputs)[:, 8:]
        loss = F.cross_entropy(predictions.flatten(0, 1), labels.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 0 or (step + 1) % 50 == 0 or step + 1 == steps:
            print(f"Update {step+1:3d}   batch loss {loss.item():.4f}")
    return model.eval(), test


@torch.no_grad()
def compare(model, test):
    """Teacher-forced accuracy, logit cosine and changed top predictions."""
    inputs, labels = test
    logits, routes = model(inputs, trace=True)
    reference = logits[:, 8:]
    print("Mean route weights over scored positions (attention, FFN, state)")
    for step, weights in enumerate(routes[:, :, 8:], 1):
        print(f"Step {step}", *(f"{x:.3f}" for x in weights.mean((0, 1, 2))))
    results = {}
    print("Disabled    accuracy    changed    cosine")
    for disabled in (None, *model.paths, "router", "mix"):
        scores = reference if disabled is None else model(inputs, disable=disabled)[:, 8:]
        best = scores.argmax(-1)
        accuracy = (best == labels).float().mean().item()
        changed = (best != reference.argmax(-1)).float().mean().item()
        cosine = F.cosine_similarity(reference, scores, dim=-1).mean().item()
        key = disabled or "none"
        results[key] = accuracy, changed, cosine
        print(f"{key:10} {accuracy:9.2%} {changed:10.2%} {cosine:9.5f}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    network, validation = train(args.steps, args.seed)
    print(sum(p.numel() for p in network.parameters()), "parameters")
    compare(network, validation)
