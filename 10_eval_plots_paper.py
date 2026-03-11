import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = "/Users/anushayella/Downloads/uiuc_airfoils/raw_dat"

REAL_CSV = os.path.join(BASE_DIR, "airfoils_ul_100_norm.csv")   # real (normalized)
GEN_NPY  = os.path.join(BASE_DIR, "gen_ul_norm.npy")            # gen  (normalized)
X_GRID   = os.path.join(BASE_DIR, "x_cos_100.npy")

OUT_THICK = os.path.join(BASE_DIR, "eval_thickness_real_vs_gen.png")
OUT_CAMB  = os.path.join(BASE_DIR, "eval_camber_real_vs_gen.png")
OUT_NNOV  = os.path.join(BASE_DIR, "eval_novelty_hist.png")

def band_stats(Y):
    med = np.median(Y, axis=0)
    lo  = np.quantile(Y, 0.05, axis=0)
    hi  = np.quantile(Y, 0.95, axis=0)
    return med, lo, hi

# ---- load ----
df = pd.read_csv(REAL_CSV)
real = df.drop(columns=["Airfoil_Name"]).values.astype(np.float32) if "Airfoil_Name" in df.columns else df.values.astype(np.float32)
gen = np.load(GEN_NPY).astype(np.float32)
x = np.load(X_GRID).astype(np.float32)

yu_r, yl_r = real[:, :100], real[:, 100:]
yu_g, yl_g = gen[:, :100],  gen[:, 100:]

# ---- thickness + camber ----
t_r = yu_r - yl_r
t_g = yu_g - yl_g

c_r = 0.5 * (yu_r + yl_r)
c_g = 0.5 * (yu_g + yl_g)

# ---- Plot 1: Thickness band ----
tr_med, tr_lo, tr_hi = band_stats(t_r)
tg_med, tg_lo, tg_hi = band_stats(t_g)

plt.figure(figsize=(9, 5.5))
plt.fill_between(x, tr_lo, tr_hi, alpha=0.22, label="Real (5–95%)")
plt.plot(x, tr_med, linewidth=2.2, label="Real median")
plt.fill_between(x, tg_lo, tg_hi, color="red", alpha=0.18, label="Generated (5–95%)")
plt.plot(x, tg_med, color="red", linewidth=2.2, label="Generated median")
plt.title("Thickness Distribution: Real vs Generated")
plt.xlabel("x"); plt.ylabel("thickness (normalized)")
plt.grid(alpha=0.25); plt.legend(); plt.tight_layout()
plt.savefig(OUT_THICK, dpi=220)
print("Saved:", OUT_THICK)
plt.show()

# ---- Plot 2: Camber band ----
cr_med, cr_lo, cr_hi = band_stats(c_r)
cg_med, cg_lo, cg_hi = band_stats(c_g)

plt.figure(figsize=(9, 5.5))
plt.fill_between(x, cr_lo, cr_hi, alpha=0.22, label="Real (5–95%)")
plt.plot(x, cr_med, linewidth=2.2, label="Real median")
plt.fill_between(x, cg_lo, cg_hi, color="red", alpha=0.18, label="Generated (5–95%)")
plt.plot(x, cg_med, color="red", linewidth=2.2, label="Generated median")
plt.title("Camber Distribution: Real vs Generated")
plt.xlabel("x"); plt.ylabel("camber (normalized)")
plt.grid(alpha=0.25); plt.legend(); plt.tight_layout()
plt.savefig(OUT_CAMB, dpi=220)
print("Saved:", OUT_CAMB)
plt.show()

# ---- Plot 3: Novelty histogram (Gen→Train nearest neighbor L2) ----
# dist^2 = ||g||^2 + ||t||^2 - 2 g.t
g2 = np.sum(gen * gen, axis=1, keepdims=True)
t2 = np.sum(real * real, axis=1, keepdims=True).T
dist2 = g2 + t2 - 2.0 * (gen @ real.T)
dist2 = np.maximum(dist2, 0.0)
dist = np.sqrt(dist2 + 1e-12)
g_to_t_nn = dist.min(axis=1)

plt.figure(figsize=(8, 5))
plt.hist(g_to_t_nn, bins=30)
plt.title("Novelty vs Training: Gen→Train Nearest Neighbor (L2, normalized)")
plt.xlabel("Nearest neighbor distance"); plt.ylabel("Count")
plt.grid(alpha=0.25); plt.tight_layout()
plt.savefig(OUT_NNOV, dpi=220)
print("Saved:", OUT_NNOV)
plt.show()
plt.xlim(0,1)
plt.ylim(0,0.7)

print("Gen→Train NN mean/median/min:", float(g_to_t_nn.mean()), float(np.median(g_to_t_nn)), float(g_to_t_nn.min()))