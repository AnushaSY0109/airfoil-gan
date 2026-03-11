import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = "/Users/anushayella/Downloads/uiuc_airfoils/raw_dat"

REAL_CSV = os.path.join(BASE_DIR, "airfoils_ul_100_norm.csv")  # real (normalized)
GEN_NPY  = os.path.join(BASE_DIR, "gen_ul_norm.npy")           # generated (normalized)

OUT_PNG  = os.path.join(BASE_DIR, "pca_real_vs_generated.png")

# -----------------------------
# LOAD
# -----------------------------
df = pd.read_csv(REAL_CSV)
if "Airfoil_Name" in df.columns:
    real = df.drop(columns=["Airfoil_Name"]).values.astype(np.float32)
else:
    real = df.values.astype(np.float32)

gen = np.load(GEN_NPY).astype(np.float32)

print("Real shape:", real.shape)
print("Gen  shape:", gen.shape)

# -----------------------------
# PCA (no sklearn needed)
# Fit PCA on REAL, then project both REAL and GEN
# -----------------------------
real_c = real - real.mean(axis=0, keepdims=True)

# SVD: real_c = U S Vt
U, S, Vt = np.linalg.svd(real_c, full_matrices=False)

# top 2 principal directions
W = Vt[:2].T  # (200,2)

Z_real = real_c @ W
Z_gen  = (gen - real.mean(axis=0, keepdims=True)) @ W

# explained variance ratio (approx)
var = (S ** 2)
var_ratio = var / (var.sum() + 1e-12)
ev1 = float(var_ratio[0])
ev2 = float(var_ratio[1])

# -----------------------------
# PLOT
# -----------------------------
plt.figure(figsize=(7, 6))

# real first (faint)
plt.scatter(Z_real[:, 0], Z_real[:, 1], alpha=0.25, s=18, label="Real")

# generated on top (more visible)
plt.scatter(Z_gen[:, 0], Z_gen[:, 1], alpha=0.55, s=22, label="Generated")

plt.title("PCA: Real vs Generated (fit on Real)")
plt.xlabel(f"PC1 ({ev1*100:.1f}% var)")
plt.ylabel(f"PC2 ({ev2*100:.1f}% var)")

plt.grid(alpha=0.25)
plt.legend()
plt.tight_layout()

plt.savefig(OUT_PNG, dpi=220)
print("Saved:", OUT_PNG)

plt.show()