# -*- coding: utf-8 -*-
"""
Created on Tue May 20 11:10:57 2025

Script to analyse and plot force timeseries and FFT

@author: Samuele Codilupi
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import scienceplots

plt.style.use(['science'])

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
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
base_dir = script_dir / "sample.lines"
output_dir = script_dir / "postImages"
output_dir.mkdir(exist_ok=True)

filename_x0 = "half_D_p_U_UMean_UPrime2Mean.xy"
filename_x1 = "two_D_p_U_UMean_UPrime2Mean.xy"
filename_x2 = "three_D_p_U_UMean_UPrime2Mean.xy"

# ======================
# GET LATEST TIME FOLDER (numerically sorted)
# ======================
time_dirs = [d for d in base_dir.iterdir() if d.is_dir()]
time_dirs_sorted = sorted(time_dirs, key=lambda x: float(x.name))
latest_time_dir = time_dirs_sorted[-1]

print(f"Using time folder: {latest_time_dir.name}")

# ======================
# LOAD DATA
# ======================
x0 = np.load(script_dir / "x0.npy")
x1 = np.load(script_dir / "x1.npy")
x2 = np.load(script_dir / "x2.npy")

sim_x0 = np.loadtxt(latest_time_dir / filename_x0)
sim_x1 = np.loadtxt(latest_time_dir / filename_x1)
sim_x2 = np.loadtxt(latest_time_dir / filename_x2)

# ======================
# COMMON PLOT FUNCTION
# ======================
def make_plot(exp, sim, exp_col, sim_col,
              xlim, ylim, xlabel, title, save_name):

    colors = sns.color_palette("CMRmap", 2)

    fig, ax = plt.subplots(figsize=(4.5, 4))

    ax.plot(exp[:, exp_col]/0.605, exp[:, 1],
            marker='o', markersize=3, mfc='none',
            linestyle='none',
            label='Minelli et al',
            color=colors[0])

    ax.plot(sim[:, sim_col]/0.6, sim[:, 0],
            linestyle='solid', marker='o',
            markersize=3,
            linewidth=1,
            label='Simulation',
            color=colors[1])

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"$y/D$")
    ax.set_title(title)

    ax.minorticks_on()
    ax.tick_params(direction='in', which='both', top=True, right=True)

    ax.grid(which='major', alpha=0.3)
    ax.grid(which='minor', linestyle='dotted', alpha=0.2)

    ax.legend(fontsize=9)

    plt.tight_layout()

    fig.savefig(output_dir / f"{save_name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / f"{save_name}.pdf", dpi=600)

    plt.close(fig)


# ======================
# GENERATE ALL PLOTS
# ======================

# x = 0.5D
make_plot(x0, sim_x0, 2, 5, [-0.5,1.5], [0.5,1.5], r"$U/U_\infty$", "x = 0.5D", "lines_x0_U")
make_plot(x0, sim_x0, 3, 6, [-0.3,0.3], [0.5,1.5], r"$V/U_\infty$", "x = 0.5D", "lines_x0_V")
make_plot(x0, sim_x0, 6, 9, [-0.15,0.15], [0.5,1.5], r"$\langle u'v'\rangle/U_\infty$", "x = 0.5D", "lines_x0_uv")

# x = 2D
make_plot(x1, sim_x1, 2, 5, [-0.5,1.5], [-1.5,1.5], r"$U/U_\infty$", "x = 2D", "lines_x1_U")
make_plot(x1, sim_x1, 3, 6, [-0.3,0.3], [-1.5,1.5], r"$V/U_\infty$", "x = 2D", "lines_x1_V")
make_plot(x1, sim_x1, 6, 9, [-0.15,0.15], [-1.5,1.5], r"$\langle u'v'\rangle/U_\infty$", "x = 2D", "lines_x1_uv")

# x = 3D
make_plot(x2, sim_x2, 2, 5, [-0.5,1.5], [-1.5,1.5], r"$U/U_\infty$", "x = 3D", "lines_x2_U")
make_plot(x2, sim_x2, 3, 6, [-0.3,0.3], [-1.5,1.5], r"$V/U_\infty$", "x = 3D", "lines_x2_V")
make_plot(x2, sim_x2, 6, 9, [-0.15,0.15], [-1.5,1.5], r"$\langle u'v'\rangle/U_\infty$", "x = 3D", "lines_x2_uv")

print("\nAll plots generated successfully.")

