"""
03c_train_conditional_wgangp.py

Conditional WGAN-GP for airfoil generation conditioned on max thickness.

Updated version:
- matches the FiLM generator used in 04c_generate_conditional_airfoils.py
- LATENT_DIM = 256
- saves to G_ul_conditional_wgangp.pt
- uses balanced bin sampling instead of extreme thick oversampling
- keeps geometry-aware losses, including thickness loss
"""

import os
import random
random.seed(42)
import numpy as np
np.random.seed(42)
import torch
from torch import autograd
torch.manual_seed(42)
import numpy as np
import pandas as pd
import torch
from torch import autograd
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

# -------------------------
# CONFIG
# -------------------------
BASE_DIR   = "/Users/anushayella/Downloads/uiuc_airfoils/raw_dat"
NORM_CSV   = os.path.join(BASE_DIR, "airfoils_ul_100_norm.csv")
COND_FILE  = os.path.join(BASE_DIR, "ul_thickness_cond.npy")
STATS_FILE = os.path.join(BASE_DIR, "ul_thickness_cond_stats.npz")
NORM_FILE  = os.path.join(BASE_DIR, "ul_norm_params.npz")

# IMPORTANT: match generation script
SAVE_PATH  = os.path.join(BASE_DIR, "G_ul_conditional_wgangp.pt")

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LATENT_DIM = 256
COND_DIM   = 1
OUT_DIM    = 200

EPOCHS     = 800
BATCH_SIZE = 64
LR         = 1e-4
N_CRITIC   = 5

LAMBDA_GP      = 10.0
LAMBDA_SMOOTH  = 10.0
LAMBDA_NOCROSS = 5.0
LAMBDA_TE      = 5.0
LAMBDA_LE      = 5.0
LAMBDA_FLOOR   = 1.0
LAMBDA_THICK = 20.0

# -------------------------
class GNet(nn.Module):
    def __init__(self, zdim=256, cdim=1, out=200):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(zdim + cdim, 512), nn.LayerNorm(512), nn.LeakyReLU(0.2),
            nn.Linear(512, 512),         nn.LayerNorm(512), nn.LeakyReLU(0.2),
            nn.Linear(512, 512),         nn.LayerNorm(512), nn.LeakyReLU(0.2),
            nn.Linear(512, 256),         nn.LayerNorm(256), nn.LeakyReLU(0.2),
            nn.Linear(256, out),         nn.Tanh(),
        )
    def forward(self, z, c):
        return self.net(torch.cat([z, c], dim=1))
class DNet(nn.Module):
    def __init__(self, in_dim=OUT_DIM, cdim=COND_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim + cdim, 512), nn.LeakyReLU(0.2),
            nn.Linear(512, 512),           nn.LeakyReLU(0.2),
            nn.Linear(512, 256),           nn.LeakyReLU(0.2),
            nn.Linear(256, 128),           nn.LeakyReLU(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, x, c):
        return self.net(torch.cat([x, c], dim=1)).view(-1)

# -------------------------
# LOSSES
# -------------------------
def gradient_penalty(D, real, fake, cond):
    bsz = real.size(0)
    eps = torch.rand(bsz, 1, device=real.device).expand_as(real)
    xhat = (eps * real + (1 - eps) * fake).requires_grad_(True)
    d = D(xhat, cond)
    grads = autograd.grad(
        d, xhat, torch.ones_like(d),
        create_graph=True, retain_graph=True
    )[0]
    return ((grads.view(bsz, -1).norm(2, dim=1) - 1) ** 2).mean()

def smoothness_loss(y):
    d1 = y[:, 1:] - y[:, :-1]
    d2 = d1[:, 1:] - d1[:, :-1]
    return (d1 ** 2).mean() + (d2 ** 2).mean()

def no_cross_loss(yu, yl):
    return torch.relu(yl - yu + 1e-3).mean()

def te_loss(yu, yl):
    return ((yu[:, -1] - yl[:, -1]) ** 2).mean()

def le_loss(yu, yl):
    return ((yu[:, 0] - yl[:, 0]) ** 2).mean()

def floor_loss(yu, yl):
    return torch.relu(-(yu - yl)).mean()

def physics_thick_loss(fake, cond, x_min, x_max, c_mean, c_std):
    """
    Measure thickness in denormalized space and compare to the target thickness.
    """
    def denorm(x):
        return x * (x_max - x_min) / 2.0 + (x_max + x_min) / 2.0

    target = cond.squeeze(1) * c_std + c_mean
    raw = denorm(fake)
    actual = (raw[:, :100] - raw[:, 100:]).clamp(min=0).max(dim=1).values
    return torch.mean((actual - target) ** 2)

# -------------------------
# BALANCED SAMPLING
# -------------------------
def build_balanced_weights(tmax_raw):
    """
    Assign inverse-frequency weights by thickness bins.
    This avoids heavily biasing thick airfoils.
    """
    bins = np.array([0.0, 0.15, 0.20, 0.25, 0.30, 0.50], dtype=np.float32)
    bin_ids = np.digitize(tmax_raw, bins) - 1
    n_bins = len(bins) - 1

    counts = np.zeros(n_bins, dtype=np.float32)
    for b in range(n_bins):
        counts[b] = np.sum(bin_ids == b)

    weights = np.ones_like(tmax_raw, dtype=np.float32)
    for b in range(n_bins):
        if counts[b] > 0:
            weights[bin_ids == b] = 1.0 / counts[b]

    # normalize weights for stability
    weights = weights / np.mean(weights)
    return weights.astype(np.float32)

# -------------------------
# MAIN
# -------------------------
def main():
    df = pd.read_csv(NORM_CSV)
    if df.iloc[:, 0].dtype == object:
        df = df.iloc[:, 1:]

    X = df.values.astype(np.float32)
    C = np.load(COND_FILE).astype(np.float32)

    stats = np.load(STATS_FILE)
    C_MEAN, C_STD = float(stats["mean"]), float(stats["std"])

    norm = np.load(NORM_FILE)
    X_MIN, X_MAX = float(norm["x_min"]), float(norm["x_max"])

    if C.ndim == 1:
        C = C.reshape(-1, 1)

    print(f"X shape: {X.shape}")
    print(f"C shape: {C.shape}")
    print(f"X range: {X.min():.3f} to {X.max():.3f}")
    print(f"Condition mean/std: {C_MEAN:.6f} / {C_STD:.6f}")

    tmax_raw = C[:, 0] * C_STD + C_MEAN
    print(f"Thickness range: {tmax_raw.min():.3f} to {tmax_raw.max():.3f}")

    # Balanced sampling instead of thick-heavy bias
    weights = build_balanced_weights(tmax_raw)
    print("Using balanced thickness-bin sampling")

    sampler = WeightedRandomSampler(
        torch.from_numpy(weights),
        len(weights),
        replacement=True
    )

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X), torch.from_numpy(C)),
        batch_size=BATCH_SIZE,
        sampler=sampler,
        drop_last=True
    )

    G = GNet().to(DEVICE)
    D = DNet().to(DEVICE)

    opt_G = torch.optim.Adam(G.parameters(), lr=LR, betas=(0.0, 0.9))
    opt_D = torch.optim.Adam(D.parameters(), lr=LR, betas=(0.0, 0.9))

    print(f"Training on: {DEVICE}")

    for epoch in range(1, EPOCHS + 1):
        ed = eg = et = es = en = ef = nb = 0

        for xb, cb in loader:
            xb, cb = xb.to(DEVICE), cb.to(DEVICE)

            # ---- critic
            for _ in range(N_CRITIC):
                z = torch.randn(xb.size(0), LATENT_DIM, device=DEVICE)
                fake = G(z, cb).detach()

                gp = gradient_penalty(D, xb, fake, cb)
                d_loss = D(fake, cb).mean() - D(xb, cb).mean() + LAMBDA_GP * gp

                opt_D.zero_grad()
                d_loss.backward()
                opt_D.step()

            # ---- generator
            z = torch.randn(xb.size(0), LATENT_DIM, device=DEVICE)
            fake = G(z, cb)

            yu, yl = fake[:, :100], fake[:, 100:]

            g_adv   = -D(fake, cb).mean()
            thick   = physics_thick_loss(fake, cb, X_MIN, X_MAX, C_MEAN, C_STD)
            smooth  = smoothness_loss(yu) + smoothness_loss(yl)
            nocross = no_cross_loss(yu, yl)
            floor   = floor_loss(yu, yl)
            te      = te_loss(yu, yl)
            le      = le_loss(yu, yl)

            g_loss = (
                g_adv
                + LAMBDA_THICK   * thick
                + LAMBDA_SMOOTH  * smooth
                + LAMBDA_NOCROSS * nocross
                + LAMBDA_FLOOR   * floor
                + LAMBDA_TE      * te
                + LAMBDA_LE      * le
            )

            opt_G.zero_grad()
            g_loss.backward()
            opt_G.step()

            ed += d_loss.item()
            eg += g_adv.item()
            et += thick.item()
            es += smooth.item()
            en += nocross.item()
            ef += floor.item()
            nb += 1

        if epoch == 1 or epoch % 50 == 0 or epoch == EPOCHS:
            print(
                f"Epoch {epoch}/{EPOCHS} | "
                f"D: {ed/nb:.4f} | "
                f"G_adv: {eg/nb:.4f} | "
                f"thick: {et/nb:.4f} | "
                f"smooth: {es/nb:.4f} | "
                f"nocross: {en/nb:.4f} | "
                f"floor: {ef/nb:.4f}"
            )

    torch.save(G.state_dict(), SAVE_PATH)
    print(f"Saved model: {SAVE_PATH}")

if __name__ == "__main__":
    main()