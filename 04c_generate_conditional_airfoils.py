"""
04c_generate_conditional_airfoils.py
Generates 500 conditional airfoils using the trained GAN.
"""
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

BASE_DIR   = "/Users/anushayella/Downloads/uiuc_airfoils/raw_dat"
MODEL_PATH = os.path.join(BASE_DIR, "G_ul_conditional_wgangp.pt")
STATS_FILE = os.path.join(BASE_DIR, "ul_thickness_cond_stats.npz")
NORM_FILE  = os.path.join(BASE_DIR, "ul_norm_params.npz")

LATENT_DIM = 256
N_PER_TARGET = 100
TARGETS = [0.15, 0.20, 0.25, 0.30, 0.40]

class GNet(nn.Module):
    def __init__(self, zdim=LATENT_DIM, cdim=1, out=200):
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

# Load stats
stats = np.load(STATS_FILE)
C_MEAN, C_STD = float(stats["mean"]), float(stats["std"])
norm  = np.load(NORM_FILE)
X_MIN, X_MAX  = float(norm["x_min"]), float(norm["x_max"])

print(f"✅ Condition mean/std: {C_MEAN:.6f} / {C_STD:.6f}")
print(f"✅ Requested target thicknesses: {TARGETS}")

# Load model
G = GNet()
G.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
G.eval()
print(f"✅ Loaded model: {MODEL_PATH}")

def denorm(x):
    return x * (X_MAX - X_MIN) / 2 + (X_MAX + X_MIN) / 2

all_norm, all_raw, meta_rows = [], [], []

with torch.no_grad():
    for target in TARGETS:
        c_val = (target - C_MEAN) / C_STD
        c_tensor = torch.full((N_PER_TARGET, 1), c_val)
        z = torch.randn(N_PER_TARGET, LATENT_DIM)
        fake_norm = G(z, c_tensor).numpy()  # in [-1, 1]
        fake_raw  = denorm(fake_norm)

        for i in range(N_PER_TARGET):
            yu = fake_raw[i, :100]
            yl = fake_raw[i, 100:]
            actual = float((yu - yl).max())
            err    = abs(actual - target)
            all_norm.append(fake_norm[i])
            all_raw.append(fake_raw[i])
            meta_rows.append({
                "target_thickness": target,
                "actual_thickness": actual,
                "abs_error": err,
                "score": err / target
            })

        print(f"target={target:.3f} | actual mean={np.mean([r['actual_thickness'] for r in meta_rows[-N_PER_TARGET:]]):.4f} | "
              f"std={np.std([r['actual_thickness'] for r in meta_rows[-N_PER_TARGET:]]):.4f} | "
              f"mean abs err={np.mean([r['abs_error'] for r in meta_rows[-N_PER_TARGET:]]):.4f}")

gen_norm = np.array(all_norm, dtype=np.float32)
gen_raw  = np.array(all_raw,  dtype=np.float32)
meta_df  = pd.DataFrame(meta_rows)

np.save(os.path.join(BASE_DIR, "gen_cond_ul_norm.npy"), gen_norm)
np.save(os.path.join(BASE_DIR, "gen_cond_ul_raw.npy"),  gen_raw)
meta_df.to_csv(os.path.join(BASE_DIR, "gen_cond_metadata.csv"), index=False)

print(f"✅ Saved 500 generated airfoils")
print(f"   norm: gen_cond_ul_norm.npy  shape={gen_norm.shape}")
print(f"   raw:  gen_cond_ul_raw.npy   shape={gen_raw.shape}")
print(f"   norm range: {gen_norm.min():.3f} to {gen_norm.max():.3f}")