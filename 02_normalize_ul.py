import os
import numpy as np
import pandas as pd

# -----------------------------
# CONFIG
# -----------------------------
BASE_DIR = "/Users/anushayella/Downloads/uiuc_airfoils/raw_dat"

IN_CSV  = os.path.join(BASE_DIR, "airfoils_ul_100_raw.csv")
OUT_CSV = os.path.join(BASE_DIR, "airfoils_ul_100_norm.csv")
OUT_NPZ = os.path.join(BASE_DIR, "ul_norm_params.npz")

# -----------------------------
# MAIN
# -----------------------------
def main():

    if not os.path.isfile(IN_CSV):
        raise FileNotFoundError(f"Missing input CSV: {IN_CSV}")

    df = pd.read_csv(IN_CSV)

    if "Airfoil_Name" not in df.columns:
        raise ValueError("CSV must contain Airfoil_Name column")

    names = df["Airfoil_Name"].values
    X = df.drop(columns=["Airfoil_Name"]).values.astype(np.float32)

    print("Loaded dataset")
    print("Shape:", X.shape)
    print("Raw range:", X.min(), "to", X.max())

    # global min max
    x_min = X.min()
    x_max = X.max()

    Xn = 2 * (X - x_min) / (x_max - x_min) - 1
    Xn = np.clip(Xn, -1, 1)

    print("Normalized range:", Xn.min(), "to", Xn.max())

    # save normalized dataset
    out_df = pd.DataFrame(
        Xn,
        columns=df.drop(columns=["Airfoil_Name"]).columns
    )

    out_df.insert(0, "Airfoil_Name", names)
    out_df.to_csv(OUT_CSV, index=False)

    # save normalization params
    np.savez(OUT_NPZ, x_min=x_min, x_max=x_max)

    print("Saved normalized CSV:", OUT_CSV)
    print("Saved normalization params:", OUT_NPZ)

    # thickness check
    yu = Xn[:, :100]
    yl = Xn[:, 100:]

    print("Min (yu-yl):", (yu - yl).min())

if __name__ == "__main__":
    main()