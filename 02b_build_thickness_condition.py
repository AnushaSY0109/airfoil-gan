import os
import numpy as np
import pandas as pd

# -----------------------------
# CONFIG
# -----------------------------
BASE_DIR = "/Users/anushayella/Downloads/uiuc_airfoils/raw_dat"

IN_CSV = os.path.join(BASE_DIR, "airfoils_ul_100_norm.csv")
OUT_COND_NPY = os.path.join(BASE_DIR, "ul_thickness_cond.npy")
OUT_COND_CSV = os.path.join(BASE_DIR, "ul_thickness_cond.csv")
OUT_STATS_NPZ = os.path.join(BASE_DIR, "ul_thickness_cond_stats.npz")

# -----------------------------
# MAIN
# -----------------------------
def main():
    if not os.path.isfile(IN_CSV):
        raise FileNotFoundError(f"Missing input CSV: {IN_CSV}")

    df = pd.read_csv(IN_CSV)

    if "Airfoil_Name" in df.columns:
        names = df["Airfoil_Name"].values
        X = df.drop(columns=["Airfoil_Name"]).values.astype(np.float32)
    else:
        names = np.array([f"sample_{i}" for i in range(len(df))])
        X = df.values.astype(np.float32)

    if X.shape[1] != 200:
        raise ValueError(f"Expected 200 features, got {X.shape[1]}")

    yu = X[:, :100]
    yl = X[:, 100:]

    thickness = yu - yl
    tmax = thickness.max(axis=1).astype(np.float32)   # shape (N,)

    # standardize condition for easier training
    c_mean = float(tmax.mean())
    c_std = float(tmax.std())

    if c_std < 1e-8:
        raise ValueError("Thickness std is too small; cannot standardize.")

    c = ((tmax - c_mean) / c_std).reshape(-1, 1).astype(np.float32)  # shape (N,1)

    np.save(OUT_COND_NPY, c)
    np.savez(OUT_STATS_NPZ, mean=c_mean, std=c_std)

    out_df = pd.DataFrame({
        "Airfoil_Name": names,
        "tmax_norm_space": tmax,
        "cond_standardized": c[:, 0],
    })
    out_df.to_csv(OUT_COND_CSV, index=False)

    print(f"✅ Loaded dataset shape: {X.shape}")
    print(f"✅ Raw thickness condition shape: {tmax.shape}")
    print(f"✅ Condition array shape: {c.shape}")
    print(f"✅ tmax mean/std: {c_mean:.6f} / {c_std:.6f}")
    print(f"✅ tmax min/max: {tmax.min():.6f} / {tmax.max():.6f}")
    print(f"✅ Saved condition NPY: {OUT_COND_NPY}")
    print(f"✅ Saved condition CSV: {OUT_COND_CSV}")
    print(f"✅ Saved stats NPZ: {OUT_STATS_NPZ}")

if __name__ == "__main__":
    main()