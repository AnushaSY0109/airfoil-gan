"""
04c_generate_conditional_airfoils.py

Generate airfoils from the reverted clean conditional WGAN-GP FiLM model.

Updated version:
- latent clamping
- smoothing of upper/lower surfaces
- enforced leading/trailing edge closure
- enforced upper >= lower
- thickness rescaling so generated max thickness matches the requested target

Outputs:
- gen_cond_ul_raw.npy
- gen_cond_metadata.csv
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# -------------------------
# CONFIG
# -------------------------
BASE_DIR = "/Users/anushayella/Downloads/uiuc_airfoils/raw_dat"

MODEL_PATH = os.path.join(BASE_DIR, "G_ul_conditional_wgangp_film_clean.pt")

OUT_GEN = os.path.join(BASE_DIR, "gen_cond_ul_raw.npy")
OUT_META = os.path.join(BASE_DIR, "gen_cond_metadata.csv")

LATENT_DIM = 128
COND_DIM = 1
OUT_DIM = 200
COND_SCALE = 0.40

N_PER_TARGET = 100
TARGET_THICKNESSES = [0.15, 0.20, 0.25, 0.30, 0.40]

MIN_GAP = 0.002
EPS = 1e-8

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------
# FiLM LAYER
# -------------------------
class FiLMLayer(nn.Module):
    def __init__(self, cond_dim, feat_dim):
        super().__init__()
        self.gamma = nn.Linear(cond_dim, feat_dim)
        self.beta = nn.Linear(cond_dim, feat_dim)

    def forward(self, x, c):
        gamma = self.gamma(c)
        beta = self.beta(c)
        return x * (1.0 + gamma) + beta

# -------------------------
# GENERATOR
# -------------------------
class GNet(nn.Module):
    def __init__(self, zdim=LATENT_DIM, cdim=COND_DIM, out_dim=OUT_DIM):
        super().__init__()

        self.fc1 = nn.Linear(zdim, 256)
        self.film1 = FiLMLayer(cdim, 256)

        self.fc2 = nn.Linear(256, 512)
        self.film2 = FiLMLayer(cdim, 512)

        self.fc3 = nn.Linear(512, 512)
        self.film3 = FiLMLayer(cdim, 512)

        self.fc4 = nn.Linear(512, out_dim)

        self.act = nn.ReLU(True)
        self.out_act = nn.Tanh()

    def forward(self, z, c):
        x = self.fc1(z)
        x = self.film1(x, c)
        x = self.act(x)

        x = self.fc2(x)
        x = self.film2(x, c)
        x = self.act(x)

        x = self.fc3(x)
        x = self.film3(x, c)
        x = self.act(x)

        x = self.fc4(x)
        x = self.out_act(x)
        return x

# -------------------------
# SMOOTHING
# -------------------------
def moving_average_smooth(y, kernel_size=7):
    """
    Smooth a 1D curve with edge padding.
    Keeps length unchanged.
    """
    if kernel_size < 3 or kernel_size % 2 == 0:
        return y.copy()

    pad = kernel_size // 2
    ypad = np.pad(y, (pad, pad), mode="edge")
    kernel = np.ones(kernel_size, dtype=np.float32) / kernel_size
    ys = np.convolve(ypad, kernel, mode="valid")
    return ys.astype(np.float32)

def enforce_ordering(yu, yl, gap=MIN_GAP):
    """
    Ensure upper surface stays above lower surface by at least `gap`.
    """
    mid = 0.5 * (yu + yl)
    half_thickness = 0.5 * np.maximum(yu - yl, gap)
    yu_new = mid + half_thickness
    yl_new = mid - half_thickness
    return yu_new.astype(np.float32), yl_new.astype(np.float32)

def close_edges(yu, yl):
  
    yu = yu.copy()
    yl = yl.copy()

    yu[0] = 0.0
    yl[0] = 0.0
    yu[-1] = 0.0
    yl[-1] = 0.0

    return yu, yl

def rescale_thickness_to_target(yu, yl, target_thickness, gap=MIN_GAP):
    """
    Rescale the thickness distribution so max thickness matches target_thickness.
    Keeps camber approximately unchanged.
    """
    yu = yu.copy()
    yl = yl.copy()

    camber = 0.5 * (yu + yl)
    thickness = yu - yl

    current_t = float(np.max(thickness))
    if current_t < EPS:
        # fallback: create a tiny valid thickness if something collapses
        thickness = np.full_like(thickness, gap, dtype=np.float32)
        current_t = float(np.max(thickness))

    scale = target_thickness / max(current_t, EPS)
    thickness = thickness * scale

    # enforce at least a tiny gap in the interior
    thickness = np.maximum(thickness, gap)

    yu_new = camber + 0.5 * thickness
    yl_new = camber - 0.5 * thickness

    # exact closure at ends
    yu_new[0] = yl_new[0] = 0.0
    yu_new[-1] = yl_new[-1] = 0.0

    return yu_new.astype(np.float32), yl_new.astype(np.float32)

def postprocess_airfoil(sample, target_thickness):
    """
    sample: [200] = [yu(100), yl(100)]

    Steps:
    1. smooth upper/lower
    2. close LE/TE
    3. enforce upper >= lower
    4. rescale thickness to match target
    5. enforce ordering again
    6. close edges again
    """
    yu = sample[:100].copy().astype(np.float32)
    yl = sample[100:].copy().astype(np.float32)

    # Smooth overall shape
    yu = moving_average_smooth(yu, kernel_size=7)
    yl = moving_average_smooth(yl, kernel_size=7)

    # Close edges first
    yu, yl = close_edges(yu, yl)

    # Enforce valid ordering
    yu, yl = enforce_ordering(yu, yl, gap=MIN_GAP)

    # Rescale thickness to requested target
    yu, yl = rescale_thickness_to_target(yu, yl, target_thickness, gap=MIN_GAP)

    # Enforce ordering again after rescaling
    yu, yl = enforce_ordering(yu, yl, gap=MIN_GAP)

    # Final closure
    yu, yl = close_edges(yu, yl)

    return np.concatenate([yu, yl]).astype(np.float32)

# -------------------------
# LOAD MODEL
# -------------------------
print("Loading model:", MODEL_PATH)

G = GNet().to(device)
G.load_state_dict(torch.load(MODEL_PATH, map_location=device))
G.eval()

# -------------------------
# GENERATION
# -------------------------
all_samples = []
metadata = []

print("Requested target thicknesses:", TARGET_THICKNESSES)

with torch.no_grad():
    for target in TARGET_THICKNESSES:
        cond_norm = np.clip(target / COND_SCALE, 0.0, 1.0)

        cond_tensor = torch.full(
            (N_PER_TARGET, 1),
            cond_norm,
            dtype=torch.float32,
            device=device,
        )

        # safer latent range
        z = torch.randn(N_PER_TARGET, LATENT_DIM, device=device)
        z = torch.clamp(z, -1.0, 1.0)
        

        fake = G(z, cond_tensor).cpu().numpy()

        for i in range(N_PER_TARGET):
            sample = fake[i]
            sample = postprocess_airfoil(sample, target_thickness=target)

            yu = sample[:100]
            yl = sample[100:]

            actual_t = float((yu - yl).max())
            error = abs(actual_t - target)

            all_samples.append(sample)
            metadata.append({
                "target_thickness": target,
                "actual_thickness": actual_t,
                "abs_error": error
            })

all_samples = np.array(all_samples, dtype=np.float32)

pd.DataFrame(metadata).to_csv(OUT_META, index=False)
np.save(OUT_GEN, all_samples)

print("Generated shape:", all_samples.shape)
print("Metadata columns:", list(pd.DataFrame(metadata).columns))
print("Saved:", OUT_GEN)
print("Saved:", OUT_META)