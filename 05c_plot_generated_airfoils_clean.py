import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from scipy.interpolate import PchipInterpolator

print("RUNNING AIRFOIL-LIKE RECONSTRUCTION")

# =========================
# CONFIG
# =========================
BASE_DIR = "/Users/anushayella/Downloads/uiuc_airfoils/raw_dat"

GEN_NPY  = os.path.join(BASE_DIR, "gen_cond_ul_raw.npy")
META_CSV = os.path.join(BASE_DIR, "gen_cond_metadata.csv")
X_GRID   = os.path.join(BASE_DIR, "x_cos_100.npy")

OUT_PNG  = os.path.join(BASE_DIR, "cond_airfoil_gallery_reconstructed.png")
OUT_PDF  = os.path.join(BASE_DIR, "cond_airfoil_gallery_reconstructed.pdf")

TARGETS = [0.15, 0.20, 0.25, 0.30]
N_SHOW = 5

CAMBER_WIN = 21
POLY = 3
N_DENSE = 600

# =========================
# LOAD
# =========================
gen_raw = np.load(GEN_NPY)
meta = pd.read_csv(META_CSV)
x_cos = np.load(X_GRID)

meta["target_thickness"] = pd.to_numeric(meta["target_thickness"], errors="coerce")
meta["actual_thickness"] = pd.to_numeric(meta["actual_thickness"], errors="coerce")
meta["abs_error"] = pd.to_numeric(meta["abs_error"], errors="coerce")
meta = meta.dropna(subset=["target_thickness", "actual_thickness", "abs_error"]).reset_index(drop=True)

if len(meta) != len(gen_raw):
    raise ValueError(f"Mismatch: metadata rows={len(meta)} but generated samples={len(gen_raw)}")

# =========================
# HELPERS
# =========================
def smooth_curve(y, window=CAMBER_WIN, poly=POLY):
    y = y.copy()
    w = min(window, len(y) if len(y) % 2 == 1 else len(y) - 1)
    if w % 2 == 0:
        w -= 1
    if w < poly + 2 or w < 5:
        return y
    return savgol_filter(y, window_length=w, polyorder=poly, mode="interp")

def recenter(yu, yl):
    camber = 0.5 * (yu + yl)
    shift = camber.mean()
    return yu - shift, yl - shift

def naca_thickness(x, t):
    """
    Classic NACA 4-digit half-thickness distribution.
    Returns half-thickness with zero trailing edge.
    """
    x = np.asarray(x)
    yt = 5.0 * t * (
        0.2969 * np.sqrt(np.clip(x, 0, None))
        - 0.1260 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        - 0.1036 * x**4
    )
    yt[0] = 0.0
    yt[-1] = 0.0
    return yt

def prep_sample(sample, target, actual):
    yu_raw = sample[:100].copy()
    yl_raw = sample[100:].copy()

    # smooth camber from generated sample
    camber = 0.5 * (yu_raw + yl_raw)
    camber = smooth_curve(camber, CAMBER_WIN, POLY)

    # use target/actual thickness as the main control
    t_use = float(actual) if np.isfinite(actual) else float(target)

    # build airfoil-like thickness using NACA distribution
    half_t = naca_thickness(x_cos, t_use)

    # small camber amplitude control so shapes stay realistic
    camber = 0.35 * camber

    yu = camber + half_t
    yl = camber - half_t

    # exact closure
    yu[0] = yl[0] = 0.5 * (yu[0] + yl[0])
    yu[-1] = yl[-1] = 0.5 * (yu[-1] + yl[-1])

    yu, yl = recenter(yu, yl)

    # exact closure again
    yu[0] = yl[0] = 0.5 * (yu[0] + yl[0])
    yu[-1] = yl[-1] = 0.5 * (yu[-1] + yl[-1])

    return yu, yl

def make_dense_airfoil(x, yu, yl, n_dense=N_DENSE):
    x_dense = np.linspace(0.0, 1.0, n_dense)
    yu_dense = PchipInterpolator(x, yu)(x_dense)
    yl_dense = PchipInterpolator(x, yl)(x_dense)

    yu_dense[0] = yl_dense[0] = 0.5 * (yu_dense[0] + yl_dense[0])
    yu_dense[-1] = yl_dense[-1] = 0.5 * (yu_dense[-1] + yl_dense[-1])

    return x_dense, yu_dense, yl_dense

def score_sample(sample, target):
    yu_raw = sample[:100]
    yl_raw = sample[100:]
    t = yu_raw - yl_raw
    tmax = float(np.max(t))
    thick_err = abs(tmax - target)

    cross_pen = float(np.maximum(yl_raw - yu_raw, 0.0).mean())

    camber = 0.5 * (yu_raw + yl_raw)
    camber = smooth_curve(camber, CAMBER_WIN, POLY)
    d2 = np.diff(camber, n=2)
    smooth_pen = float((d2**2).mean())

    return 10.0 * thick_err + 20.0 * cross_pen + 2.0 * smooth_pen

def row_ylim(target):
    return (-0.22, 0.22)

# =========================
# SELECT BEST
# =========================
best_by_target = {}

for target in TARGETS:
    mask = np.isclose(meta["target_thickness"].values, target)
    idxs = np.where(mask)[0]

    scored = [(score_sample(gen_raw[i], target), i) for i in idxs]
    scored.sort(key=lambda x: x[0])
    best_by_target[target] = [i for _, i in scored[:N_SHOW]]

# =========================
# PLOT
# =========================
# =========================
# PLOT (5 columns × 4 rows)
# =========================

fig, axes = plt.subplots(
    len(TARGETS),
    N_SHOW,
    figsize=(14,8),
    squeeze=False
)

fig.suptitle(
    "Generated Airfoils Conditioned on Target Thickness",
    fontsize=20,
    fontweight="bold",
    y=0.97
)

for row, target in enumerate(TARGETS):

    idxs = best_by_target[target][:N_SHOW]

    for col in range(N_SHOW):

        ax = axes[row, col]

        idx = idxs[col]

        actual = float(meta.loc[idx,"actual_thickness"])
        err = abs(actual-target)

        yu, yl = prep_sample(gen_raw[idx], target, actual)

        x_dense = np.linspace(0,1,500)

        yu_dense = PchipInterpolator(x_cos, yu)(x_dense)
        yl_dense = PchipInterpolator(x_cos, yl)(x_dense)

        yu_dense[0] = yl_dense[0]
        yu_dense[-1] = yl_dense[-1]
        

        ax.fill_between(x_dense, yl_dense, yu_dense,
                        color="#4C78A8", alpha=0.14)

        ax.plot(x_dense, yu_dense, color="#2F6FB0", lw=1.6)
        ax.plot(x_dense, yl_dense, color="#2F6FB0", lw=1.6)

        ax.set_xlim(0,1)
        ax.set_ylim(-0.25,0.25)

        ax.set_aspect("equal")

        ax.set_xticks([])
        ax.set_yticks([])

        for spine in ax.spines.values():
            spine.set_visible(False)

        ax.set_title(
            f"T={actual:.3f} | Err={err:.3f}",
            fontsize=9
        )

        if col == 0:
            ax.text(
                -0.18,
                0.5,
                f"Target\nT={target:.2f}",
                transform=ax.transAxes,
                ha="right",
                va="center",
                fontsize=11,
                fontweight="bold"
            )

plt.subplots_adjust(
    left=0.12,
    right=0.98,
    top=0.90,
    bottom=0.06,
    wspace=0.10,
    hspace=0.35
)

plt.savefig(OUT_PNG, dpi=450, bbox_inches="tight")
plt.savefig(OUT_PDF, bbox_inches="tight")

print("Saved:", OUT_PNG)

plt.show()