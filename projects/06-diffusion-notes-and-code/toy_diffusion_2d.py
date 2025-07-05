import math
import torch
import torch.nn as nn
import torch.optim as optim


class Denoiser(nn.Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t = t.float().unsqueeze(1) / 100.0
        inp = torch.cat([x_t, t], dim=1)
        return self.net(inp)


def make_data(n: int = 1024) -> torch.Tensor:
    theta = torch.rand(n) * 2 * math.pi
    r = 1.0 + 0.05 * torch.randn(n)
    x = torch.stack([r * torch.cos(theta), r * torch.sin(theta)], dim=1)
    return x


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Denoiser().to(device)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    data = make_data().to(device)

    for step in range(1200):
        idx = torch.randint(0, data.size(0), (128,), device=device)
        x0 = data[idx]
        t = torch.randint(1, 101, (128,), device=device)
        sigma = 0.01 + 0.3 * (t.float() / 100.0)
        eps = torch.randn_like(x0)
        x_t = x0 + sigma.unsqueeze(1) * eps

        pred_eps = model(x_t, t)
        loss = ((pred_eps - eps) ** 2).mean()

        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 200 == 0:
            print(f"step={step} loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
