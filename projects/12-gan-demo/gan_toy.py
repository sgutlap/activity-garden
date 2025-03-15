import torch
import torch.nn as nn
import torch.optim as optim

def make_data(n=256):
    return torch.rand(n, 1) * 2 - 1

class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 1)
        )
    def forward(self, z):
        return self.net(z)

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 1), nn.Sigmoid()
        )
    def forward(self, x):
        return self.net(x)

def main():
    G, D = Generator(), Discriminator()
    opt_G = optim.Adam(G.parameters(), lr=1e-3)
    opt_D = optim.Adam(D.parameters(), lr=1e-3)
    for step in range(300):
        real = make_data(32)
        z = torch.randn(32, 1)
        fake = G(z)
        # Train D
        loss_D = -torch.log(D(real)).mean() - torch.log(1 - D(fake.detach())).mean()
        opt_D.zero_grad(); loss_D.backward(); opt_D.step()
        # Train G
        loss_G = -torch.log(D(fake)).mean()
        opt_G.zero_grad(); loss_G.backward(); opt_G.step()
        if step % 100 == 0:
            print(f"step={step} loss_D={loss_D.item():.3f} loss_G={loss_G.item():.3f}")
if __name__ == "__main__":
    main()
