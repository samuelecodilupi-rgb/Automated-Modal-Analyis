# -*- coding: utf-8 -*-
"""
Created on Tue May 20 11:10:57 2025

Script to analyse and plot force timeseries and FFT

@author: Samuele Codilupi
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Times"],  
    "font.size": 18,
    "axes.labelsize": 18,
    "axes.titlesize": 20,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 16,
})

# ======================
# PATHS
# ======================
script_dir = Path(__file__).resolve().parent
wake_dir = script_dir / "wake_probes"
file_str = "wake_probes_p_U.xy"

# ======================
# INITIALIZATION
# ======================
U_inf = 0.605
min_revvel = []
x = []
y = []

# ======================
# LOOP OVER TIME FOLDERS
# ======================
folders = sorted([f for f in wake_dir.iterdir() if f.is_dir()])

print("Processing folders in the following order:")
for f in folders:
    print(f.name)

for time_folder in folders:

    file_path = time_folder / file_str

    if not file_path.exists():
        continue

    temp = np.loadtxt(file_path)

    U = temp[:, 5]
    ind = np.argmin(U)

    min_revvel.append(U[ind] / U_inf)
    x.append(temp[ind, 0])
    y.append(temp[ind, 1])

print(f"Processed {len(min_revvel)} time steps")

# ======================
# PLOTTING
# ======================
colors = sns.color_palette("turbo", as_cmap=True)

fig, ax = plt.subplots(figsize=(6, 3.5))

scatter = ax.scatter(
    x, y,
    s=8,
    alpha=0.8,
    c=min_revvel,
    cmap=colors,
    vmin=-2,      # <--- set lower bound
    vmax=0       # <--- set upper bound
)


cbar = fig.colorbar(scatter, ax=ax)
cbar.set_label(r"$U/U_{\infty}$")

# Shaded region
rect = plt.Rectangle((0, -0.5), 1, 1,
                     facecolor="black",
                     alpha=0.1)
ax.add_patch(rect)

ax.set_xlim([0, 4])
ax.set_ylim([-1.5, 1.5])

ax.set_ylabel(r"$y/D$", fontsize=14)
ax.set_xlabel(r"$x/D$", fontsize=14)

ax.tick_params(direction="in", top=True, right=True)

plt.tight_layout()

fig.savefig(script_dir / "wake_scatter.png", dpi=300, bbox_inches="tight")
fig.savefig(script_dir / "wake_scatter.pdf", dpi=600, bbox_inches="tight")

plt.show()

