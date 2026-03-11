import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================
# CONFIG
# =========================
BASE_DIR = "/Users/anushayella/Downloads/uiuc_airfoils/raw_dat"

GEN = os.path.join(BASE_DIR, "gen_cond_ul_raw.npy")
META = os.path.join(BASE_DIR, "gen_cond_metadata.csv")
OUT_CSV = os.path.join(BASE_DIR, "thickness_eval_summary.csv")
OUT_PNG = os.path.join(BASE_DIR, "thickness_eval_plot.png")

# =========================
# LOAD
# =========================
X = np.load(GEN)
meta = pd.read_csv(META)

print("Generated array shape:", X.shape)
print("Metadata shape:", meta.shape)

if len(X) != len(meta):
    raise ValueError(
        f"Mismatch: generated samples = {len(X)}, metadata rows = {len(meta)}"
    )

# =========================
# COMPUTE GENERATED THICKNESS
# =========================
yu = X[:, :100]
yl = X[:, 100:]

thickness = yu - yl
computed_tmax = thickness.max(axis=1)

# =========================
# MERGE / CLEAN METADATA
# =========================
if "target_thickness" not in meta.columns:
    raise ValueError("Column 'target_thickness' not found in metadata")

meta["target_thickness"] = pd.to_numeric(meta["target_thickness"], errors="coerce")

if "actual_thickness" in meta.columns:
    meta["actual_thickness"] = pd.to_numeric(meta["actual_thickness"], errors="coerce")
else:
    meta["actual_thickness"] = np.nan

meta["computed_thickness"] = computed_tmax

# Prefer computed thickness for consistency
meta["used_thickness"] = meta["computed_thickness"]

meta["abs_error"] = np.abs(meta["used_thickness"] - meta["target_thickness"])

# Drop invalid rows
meta = meta.dropna(subset=["target_thickness", "used_thickness"]).reset_index(drop=True)

# =========================
# SUMMARY TABLE
# =========================
summary = (
    meta.groupby("target_thickness", as_index=False)
    .agg(
        n_samples=("used_thickness", "size"),
        mean_generated_thickness=("used_thickness", "mean"),
        std_generated_thickness=("used_thickness", "std"),
        mean_abs_error=("abs_error", "mean"),
        median_abs_error=("abs_error", "median"),
        min_generated_thickness=("used_thickness", "min"),
        max_generated_thickness=("used_thickness", "max"),
    )
    .sort_values("target_thickness")
)

summary.to_csv(OUT_CSV, index=False)

print("\nThickness evaluation summary:")
print(summary.to_string(index=False))
print("\nSaved summary:", OUT_CSV)

# =========================
# PLOT
# =========================
plt.figure(figsize=(8, 5.5))

targets = summary["target_thickness"].values
means = summary["mean_generated_thickness"].values
stds = summary["std_generated_thickness"].fillna(0).values

plt.errorbar(
    targets,
    means,
    yerr=stds,
    fmt="o-",
    linewidth=2,
    markersize=7,
    capsize=4,
    label="Generated thickness (mean ± std)"
)

plt.plot(
    targets,
    targets,
    "--",
    linewidth=1.5,
    label="Ideal: generated = target"
)

plt.xlabel("Target thickness")
plt.ylabel("Generated thickness")
plt.title("Thickness Evaluation of Generated Airfoils")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
print("Saved plot:", OUT_PNG)

plt.show()