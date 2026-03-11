"""
00e_generate_thick_naca.py
Generates ONLY thick NACA airfoils (T=25%-36%) to supplement UIUC dataset.
"""

import numpy as np
import os

OUT_DIR = "/Users/anushayella/Downloads/uiuc_airfoils/raw_dat"
os.makedirs(OUT_DIR, exist_ok=True)

def naca4(m_pct, p_pct, t_pct, n=200):
    m = m_pct / 100.0
    p = p_pct / 10.0 if p_pct > 0 else 0.0
    t = t_pct / 100.0
    beta = np.linspace(0, np.pi, n)
    x = 0.5 * (1 - np.cos(beta))
    yt = 5*t * (0.2969*np.sqrt(x) - 0.1260*x - 0.3516*x**2 + 0.2843*x**3 - 0.1015*x**4)
    if m == 0 or p == 0:
        yc = np.zeros_like(x)
    else:
        yc = np.where(x < p, m/p**2 * (2*p*x - x**2), m/(1-p)**2 * ((1-2*p) + 2*p*x - x**2))
    return x, yc + yt, yc - yt

def write_selig(path, name, x, yu, yl):
    with open(path, 'w') as f:
        f.write(f"{name}\n")
        for i in range(len(x)-1, -1, -1):
            f.write(f"  {x[i]:.6f}  {yu[i]:.6f}\n")
        for i in range(1, len(x)):
            f.write(f"  {x[i]:.6f}  {yl[i]:.6f}\n")

TARGET_PER_BIN = 200
thick_bins = {"t25_29": (25, 29), "t30_36": (30, 36)}
total = 0
bin_counts = {b: 0 for b in thick_bins}

for t_pct in range(25, 37):
    for m_pct in range(0, 10):
        for p_pct in range(0, 10):
            if m_pct == 0 and p_pct != 0: continue
            if m_pct > 0 and p_pct == 0: continue
            bin_key = None
            for bk, (tlo, thi) in thick_bins.items():
                if tlo <= t_pct <= thi:
                    bin_key = bk
                    break
            if bin_key is None: continue
            if bin_counts[bin_key] >= TARGET_PER_BIN: continue
            x, yu, yl = naca4(m_pct, p_pct, t_pct)
            if np.any(yu - yl < -1e-6): continue
            name = f"naca_thick_{m_pct}{p_pct}{t_pct:02d}"
            path = os.path.join(OUT_DIR, f"{name}.dat")
            if not os.path.exists(path):
                write_selig(path, name, x, yu, yl)
            bin_counts[bin_key] += 1
            total += 1

print(f"\n✅ Generated {total} thick NACA airfoils")
for bk, count in bin_counts.items():
    tlo, thi = thick_bins[bk]
    print(f"  T={tlo:02d}%-{thi:02d}%: {count} airfoils")