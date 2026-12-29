"""Tiny end-to-end check on synthetic images: python -m btmri.smoke

This only proves that the install, device and training step work. It is not a result.
"""

import torch
from torch import nn

from btmri.models import build_classifier
from btmri.utils import get_device, set_seed


def run(steps: int = 30, seed: int = 0, device: torch.device | None = None) -> list[float]:
    set_seed(seed)
    device = device or get_device()
    # One bright quadrant per class, so the task is learnable.
    y = torch.arange(16) % 4
    x = 0.1 * torch.randn(16, 3, 64, 64)
    for i, c in enumerate(y.tolist()):
        r, col = divmod(c, 2)
        x[i, :, r * 32 : (r + 1) * 32, col * 32 : (col + 1) * 32] += (c + 1) / 2
    x, y = x.to(device), y.to(device)

    model = build_classifier("baseline_cnn").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


if __name__ == "__main__":
    losses = run()
    print(f"device={get_device()} loss {losses[0]:.3f} -> {losses[-1]:.3f}")
    if losses[-1] >= losses[0] / 2:
        raise SystemExit("Smoke test failed: loss did not halve")
    print("smoke test OK")
