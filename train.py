"""Tiny CNN training loop on random tensors — no external dataset."""

from __future__ import annotations

from pathlib import Path

try:
    import torch
    import torch.nn as nn
except ImportError as exc:
    raise SystemExit("install torch first: pip install torch") from exc


class TinyCNN(nn.Module):
    def __init__(self, n_classes: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(16, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    steps = 20
    for step in range(1, steps + 1):
        x = torch.randn(32, 1, 28, 28, device=device)
        y = torch.randint(0, 3, (32,), device=device)
        logits = model(x)
        loss = loss_fn(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 5 == 0 or step == 1:
            acc = (logits.argmax(1) == y).float().mean().item()
            print(f"step {step:02d}  loss={loss.item():.4f}  acc={acc:.2f}")

    ckpt = Path(__file__).with_name("tiny_cnn.pt")
    torch.save({"model": model.state_dict()}, ckpt)
    print(f"saved {ckpt.name} on {device}")


if __name__ == "__main__":
    main()
