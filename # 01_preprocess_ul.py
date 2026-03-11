# 01_preprocess_ul.py
# ------------------------------------------------------------
# Step 1: Data preprocessing
# - Read UIUC-style .dat files (messy ordering allowed)
# - Clean + chord-normalize x -> [0,1]
# - Build upper/lower ENVELOPE by x-binning (robust to file ordering)
# - Resample upper/lower onto cosine-spaced x grid (100 points)
# - Enforce yu >= yl (tiny epsilon) to prevent crossings due to interpolation
# - Save: airfoils_ul_100_raw.csv  (Airfoil_Name + 200 cols)
# - Save: x_cos_100.npy
# ------------------------------------------------------------

import os
import glob
import numpy as np
import pandas as pd

# -----------------------------
# CONFIG
# -----------------------------
BASE_DIR = "/Users/anushayella/Downloads/uiuc_airfoils/raw_dat"
IN_DIR = BASE_DIR
OUT_CSV = os.path.join(BASE_DIR, "airfoils_ul_100_raw.csv")
OUT_X   = os.path.join(BASE_DIR, "x_cos_100.npy")

N_PTS = 100
MIN_POINTS_REQUIRED = 50

# Plausibility filters (reject corrupted files)
MAX_ABS_Y = 5.0
MIN_KEEP_RATIO = 0.95

# Envelope building
N_BINS = 400
MIN_BINS_GOOD = 25

# No-cross epsilon
EPS_NOCROSS = 1e-5


# -----------------------------
# COSINE X GRID
# -----------------------------
def cosine_x(n=100):
    beta = np.linspace(0.0, np.pi, n)
    x = 0.5 * (1 - np.cos(beta))
    return x.astype(np.float32)


# -----------------------------
# READ UIUC .dat
# -----------------------------
def read_dat(path):
    pts = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            parts = line.replace(",", " ").split()
            if len(parts) < 2:
                continue

            try:
                x = float(parts[0])
                y = float(parts[1])
            except ValueError:
                continue

            if not np.isfinite(x) or not np.isfinite(y):
                continue
            if abs(y) > 1e4:  # extreme safety
                continue

            pts.append((x, y))

    if len(pts) < MIN_POINTS_REQUIRED:
        return None
    return np.array(pts, dtype=np.float32)


# -----------------------------
# CLEAN + CHORD NORMALIZE
# -----------------------------
def clean_and_chord_normalize(xy):
    xy = xy[~np.isnan(xy).any(axis=1)]
    xy = np.unique(xy, axis=0)

    x = xy[:, 0].astype(np.float32)
    y = xy[:, 1].astype(np.float32)

    # Remove absurd y points
    mask = np.isfinite(x) & np.isfinite(y) & (np.abs(y) <= MAX_ABS_Y)
    if mask.mean() < MIN_KEEP_RATIO:
        return None

    x = x[mask]
    y = y[mask]

    xmin = float(np.min(x))
    xmax = float(np.max(x))
    chord = xmax - xmin
    if chord <= 1e-8:
        return None

    x = (x - xmin) / chord
    x = np.clip(x, 0.0, 1.0)

    return np.stack([x, y], axis=1).astype(np.float32)


# -----------------------------
# BUILD U/L ENVELOPE (robust)
# -----------------------------
def build_ul_envelope(xy, n_bins=400, min_points_per_bin=1):
    """
    Robust upper/lower construction: bin points in x and take max/min y per bin.
    Works regardless of input point ordering / loop direction / whether closed.
    """
    x = xy[:, 0].astype(np.float32)
    y = xy[:, 1].astype(np.float32)

    edges = np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float32)
    idx = np.clip(np.digitize(x, edges) - 1, 0, n_bins - 1)

    yu = np.full(n_bins, -np.inf, dtype=np.float32)
    yl = np.full(n_bins,  np.inf, dtype=np.float32)
    cnt = np.zeros(n_bins, dtype=np.int32)

    for i in range(len(x)):
        b = idx[i]
        yi = y[i]
        if yi > yu[b]:
            yu[b] = yi
        if yi < yl[b]:
            yl[b] = yi
        cnt[b] += 1

    good = cnt >= min_points_per_bin
    if good.sum() < MIN_BINS_GOOD:
        return None, None

    centers = 0.5 * (edges[:-1] + edges[1:])
    xg = centers[good]
    yu_g = yu[good]
    yl_g = yl[good]

    order = np.argsort(xg)
    xg = xg[order]
    yu_g = yu_g[order]
    yl_g = yl_g[order]

    # Collapse duplicate x safely
    x_unique, inv = np.unique(xg, return_inverse=True)
    yu_u = np.full_like(x_unique, -np.inf)
    yl_u = np.full_like(x_unique,  np.inf)
    for i in range(len(xg)):
        k = inv[i]
        yu_u[k] = max(yu_u[k], yu_g[i])
        yl_u[k] = min(yl_u[k], yl_g[i])

    upper_xy = np.stack([x_unique, yu_u], axis=1).astype(np.float32)
    lower_xy = np.stack([x_unique, yl_u], axis=1).astype(np.float32)
    return upper_xy, lower_xy


# -----------------------------
# RESAMPLE y(x) ON TARGET x GRID
# -----------------------------
def resample_curve(curve_xy, x_new):
    x = curve_xy[:, 0]
    y = curve_xy[:, 1]

    order = np.argsort(x)
    x = x[order]
    y = y[order]

    if len(x) < 2 or np.any(np.diff(x) <= 0):
        return None

    # clamp to domain to avoid weird extrap behavior
    x0, x1 = float(x[0]), float(x[-1])
    xn = np.clip(x_new, x0, x1)

    y_new = np.interp(xn, x, y).astype(np.float32)
    return y_new


# -----------------------------
# MAIN
# -----------------------------
def main():
    xg = cosine_x(N_PTS)
    np.save(OUT_X, xg)
    print(f"✅ Saved x-grid: {OUT_X}  shape={xg.shape}")

    files = sorted(glob.glob(os.path.join(IN_DIR, "*.dat")))
    if not files:
        raise FileNotFoundError(f"No .dat files found in: {IN_DIR}")

    rows = []
    kept = 0
    skipped = 0

    for fp in files:
        name = os.path.splitext(os.path.basename(fp))[0]

        xy = read_dat(fp)
        if xy is None:
            skipped += 1
            continue

        xy = clean_and_chord_normalize(xy)
        if xy is None:
            skipped += 1
            continue

        upper_xy, lower_xy = build_ul_envelope(xy, n_bins=N_BINS, min_points_per_bin=1)
        if upper_xy is None:
            skipped += 1
            continue

        yu = resample_curve(upper_xy, xg)
        yl = resample_curve(lower_xy, xg)
        if yu is None or yl is None:
            skipped += 1
            continue

        # Enforce no-cross (guards against interpolation edge cases)
        bad = yl > yu
        if np.any(bad):
            mid = 0.5 * (yu[bad] + yl[bad])
            yu[bad] = mid + EPS_NOCROSS
            yl[bad] = mid - EPS_NOCROSS

        # Store one row
        row = {"Airfoil_Name": name}
        for i in range(N_PTS):
            row[f"yu_{i:03d}"] = float(yu[i])
        for i in range(N_PTS):
            row[f"yl_{i:03d}"] = float(yl[i])
        rows.append(row)
        kept += 1

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    print(f"✅ Saved: {OUT_CSV}")
    print(f"✅ Kept airfoils: {kept}")
    print(f"⚠️ Skipped files: {skipped}")
    print(f"✅ Data shape: {df.shape}   (rows, cols)")

    Y = df.drop(columns=["Airfoil_Name"]).values.astype(np.float32)
    print(f"✅ Raw y range: {Y.min():.6f} to {Y.max():.6f}")
import os
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

# -----------------------------
# CONFIG
# -----------------------------
BASE_DIR = "/Users/anushayella/Downloads/uiuc_airfoils/raw_dat"
OUT_CSV  = os.path.join(BASE_DIR, "airfoils_ul_100_raw.csv")
OUT_X    = os.path.join(BASE_DIR, "x_cos_100.npy")
N = 100  # number of points per surface

# -----------------------------
# COSINE GRID
# -----------------------------
x_cos = 0.5 * (1 - np.cos(np.linspace(0, np.pi, N)))
np.save(OUT_X, x_cos)
print(f"✅ Saved x-grid: {OUT_X}  shape={x_cos.shape}")

# -----------------------------
# HELPERS
# -----------------------------
def parse_selig(path):
    coords = []
    with open(path, 'r', errors='ignore') as f:
        lines = f.readlines()
    for line in lines[1:]:
        parts = line.strip().split()
        if len(parts) == 2:
            try:
                x, y = float(parts[0]), float(parts[1])
                if 0.0 <= x <= 1.0:
                    coords.append((x, y))
            except:
                continue
    return coords

def build_upper_lower(coords):
    coords = np.array(coords)
    if len(coords) < 10:
        return None, None

    # find LE (min x)
    le_idx = np.argmin(coords[:, 0])

    upper = coords[:le_idx+1][::-1]
    lower = coords[le_idx:]

    # need at least a few points
    if len(upper) < 4 or len(lower) < 4:
        return None, None

    # sort by x
    upper = upper[np.argsort(upper[:, 0])]
    lower = lower[np.argsort(lower[:, 0])]

    return upper, lower

def resample(surface, x_new):
    x, y = surface[:, 0], surface[:, 1]
    # remove duplicate x
    _, idx = np.unique(x, return_index=True)
    x, y = x[idx], y[idx]
    if len(x) < 2:
        return None
    f = interp1d(x, y, kind='linear', bounds_error=False, fill_value=(y[0], y[-1]))
    return f(x_new)

# -----------------------------
# PROCESS ALL DAT FILES
# -----------------------------
records = []
skipped = 0
kept    = 0

for fname in sorted(os.listdir(BASE_DIR)):
    # ✅ Skip generated airfoils
    if fname.startswith('gen_'):
        skipped += 1
        continue

    if not fname.lower().endswith('.dat'):
        continue

    path = os.path.join(BASE_DIR, fname)
    name = os.path.splitext(fname)[0]

    coords = parse_selig(path)
    if len(coords) < 10:
        skipped += 1
        continue

    upper, lower = build_upper_lower(coords)
    if upper is None or lower is None:
        skipped += 1
        continue

    yu = resample(upper, x_cos)
    yl = resample(lower, x_cos)

    if yu is None or yl is None:
        skipped += 1
        continue

    # sanity: upper >= lower everywhere
    if np.any(yu - yl < 0):
        skipped += 1
        continue

    row = [name] + list(yu) + list(yl)
    records.append(row)
    kept += 1

# -----------------------------
# SAVE
# -----------------------------
cols = ["Airfoil_Name"] + \
       [f"yu_{i}" for i in range(N)] + \
       [f"yl_{i}" for i in range(N)]

df = pd.DataFrame(records, columns=cols)
df.to_csv(OUT_CSV, index=False)

print(f"✅ Saved: {OUT_CSV}")
print(f"✅ Kept airfoils: {kept}")
print(f"⚠️ Skipped files: {skipped}")
print(f"✅ Data shape: {df.shape}   (rows, cols)")

yu_vals = df[[c for c in df.columns if c.startswith('yu_')]].values
yl_vals = df[[c for c in df.columns if c.startswith('yl_')]].values
all_y = np.concatenate([yu_vals, yl_vals])
print(f"✅ Raw y range: {all_y.min():.6f} to {all_y.max():.6f}")
print(f"✅ Min (yu-yl) in RAW space: {(yu_vals - yl_vals).min():.6f}")
    # Quick diagnostic: no-cross should now be >= ~0
    yu = Y[:, :100]
    yl = Y[:, 100:]
    print(f"✅ Min (yu-yl) in RAW space: {(yu-yl).min():.6f}")

if __name__ == "__main__":
    main()