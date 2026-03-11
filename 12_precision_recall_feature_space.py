import os
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

BASE_DIR  = "/Users/anushayella/Downloads/uiuc_airfoils/raw_dat"
REAL_DATA = os.path.join(BASE_DIR, "airfoils_ul_100_norm.csv")
GEN_DATA  = os.path.join(BASE_DIR, "gen_cond_ul_norm.npy")
META_CSV  = os.path.join(BASE_DIR, "gen_cond_metadata.csv")

K         = 5
N_PCA     = 50

# Load real
real_df = pd.read_csv(REAL_DATA)
if "Airfoil_Name" in real_df.columns:
    real_df = real_df.drop(columns=["Airfoil_Name"])
real = real_df.values.astype(np.float32)

# Load generated — use direct generator output (already in [-1,1])
gen = np.load(GEN_DATA).astype(np.float32)

print(f"Real shape: {real.shape}")
print(f"Generated shape: {gen.shape}")

# PCA fit on real
pca = PCA(n_components=N_PCA)
real_pca = pca.fit_transform(real)
gen_pca  = pca.transform(gen)
print(f"PCA explained variance: {pca.explained_variance_ratio_.sum():.3f}")

# Real manifold radius — 95th percentile cap
nbr_real = NearestNeighbors(n_neighbors=K+1, metric="euclidean")
nbr_real.fit(real_pca)
dist_rr, _ = nbr_real.kneighbors(real_pca)
radii_real = dist_rr[:, K]
cap = np.percentile(radii_real, 95)
radii_real_capped = np.minimum(radii_real, cap)

print(f"Real manifold radius stats (raw):")
print(f"  mean={radii_real.mean():.4f}, median={np.median(radii_real):.4f}, min={radii_real.min():.4f}, max={radii_real.max():.4f}")
print(f"  95th percentile cap: {cap:.4f}")

# Gen→Real distances
print("Computing gen-to-real distances...")
nbr_real2 = NearestNeighbors(n_neighbors=1, metric="euclidean")
nbr_real2.fit(real_pca)
dist_gr, _ = nbr_real2.kneighbors(gen_pca)
dist_gr = dist_gr[:, 0]

# Real→Gen distances
nbr_gen = NearestNeighbors(n_neighbors=1, metric="euclidean")
nbr_gen.fit(gen_pca)
dist_rg, _ = nbr_gen.kneighbors(real_pca)
dist_rg = dist_rg[:, 0]

# Gen radii
nbr_gen2 = NearestNeighbors(n_neighbors=K+1, metric="euclidean")
nbr_gen2.fit(gen_pca)
dist_gg, _ = nbr_gen2.kneighbors(gen_pca)
radii_gen = dist_gg[:, K]

# Precision: fraction of generated inside real manifold
precision = float((dist_gr <= radii_real_capped[nbr_real2.kneighbors(gen_pca)[1][:,0]]).mean())

# Recall: fraction of real inside gen manifold
recall = float((dist_rg <= radii_gen[nbr_gen.kneighbors(real_pca)[1][:,0]]).mean())

print(f"\n----- GAN Precision / Recall -----")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"Extra distance diagnostics:")
print(f"Gen→Real NN mean/median: {dist_gr.mean():.4f} / {np.median(dist_gr):.4f}")
print(f"Real→Gen NN mean/median: {dist_rg.mean():.4f} / {np.median(dist_rg):.4f}")
print(f"Gen radius mean/median:  {radii_gen.mean():.4f} / {np.median(radii_gen):.4f}")

# Conditioning accuracy
meta = pd.read_csv(META_CSV)
print(f"\n----- Conditioning Accuracy -----")
print(f"{'Target':>8} {'Mean':>8} {'Error':>8} {'Precision':>10}")
for target in sorted(meta["target_thickness"].unique()):
    mask = meta["target_thickness"] == target
    mean_actual = meta.loc[mask, "actual_thickness"].mean()
    mean_err    = meta.loc[mask, "abs_error"].mean()
    print(f"  {target:.3f}  {mean_actual:.4f}  {mean_err:.4f}")
