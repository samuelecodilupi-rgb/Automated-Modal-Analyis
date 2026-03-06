# -*- coding: utf-8 -*-
"""
Created on Tue May 20 11:10:57 2025

Script to plot force and coefficients time series

@author: Samuele Codilupi
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scienceplots
import matplotlib as mpl

plt.style.use(['science'])

mpl.rcParams.update({
    "text.usetex": True,                 # Use LaTeX for all text
    "font.family": "serif",
    "font.serif": ["Times"],             # Times New Roman
    "mathtext.fontset": "custom",
    "mathtext.rm": "Times",
    "mathtext.it": "Times:italic",
    "mathtext.bf": "Times:bold",
    "axes.unicode_minus": False,
    "text.latex.preamble": r"""
        \usepackage{amsmath}
        \usepackage{newtxtext}
        \usepackage{newtxmath}
    """
})

# --------------------------------------------------
# CREATE OUTPUT DIRECTORY IF IT DOES NOT EXIST
# --------------------------------------------------

output_dir = os.path.join(os.getcwd(), "postImages")

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# --------------------------------------------------
# FUNCTION TO LOAD AND MERGE TIME FOLDERS
# --------------------------------------------------

def load_and_merge_dat_files(parent_folder, filename):
    base_path = os.path.join(os.getcwd(), parent_folder)

    # Keep only numeric time folders
    subfolders = []
    for f in os.listdir(base_path):
        full_path = os.path.join(base_path, f)
        if os.path.isdir(full_path):
            try:
                float(f)  # ensure numeric
                subfolders.append(f)
            except ValueError:
                continue

    # Sort numerically (OpenFOAM time order)
    subfolders.sort(key=lambda x: float(x))

    merged_data = []

    for folder in subfolders:
        file_path = os.path.join(base_path, folder, filename)

        if os.path.exists(file_path):
            data = np.loadtxt(file_path, comments="#")

            if merged_data:
                # Remove duplicate timestep between folders
                if np.isclose(merged_data[-1][-1, 0], data[0, 0]):
                    data = data[1:]

            merged_data.append(data)

    if not merged_data:
        raise FileNotFoundError(f"No {filename} files found in {parent_folder}")

    merged_array = np.vstack(merged_data)

    # Final safety: sort by time column
    merged_array = merged_array[np.argsort(merged_array[:, 0])]

    return merged_array

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

force = load_and_merge_dat_files("forces", "force.dat")
moment = load_and_merge_dat_files("forces", "moment.dat")
coeffs = load_and_merge_dat_files("forceCoeffs", "coefficient.dat")


# --------------------------------------------------
# COMPUTE PLOT RANGES
# --------------------------------------------------

t_min = 10**np.floor(np.log10(force[0,0]))
t_max = 10**np.ceil(np.log10(force[-1,0]))

t_min_coeffs = 10**np.floor(np.log10(coeffs[0,0]))
t_max_coeffs = 10**np.ceil(np.log10(coeffs[-1,0]))

max_drag = np.max(force[:,1])
max_lift = np.max(force[:,2])
max_sideforce = np.max(force[:,3])
max_force = np.max([max_drag, max_lift, max_sideforce])
plot_max = 10**np.ceil(np.log10(max_force))

min_drag = np.min(force[:,1])
min_lift = np.min(force[:,2])
min_sideforce = np.min(force[:,3])
min_force = np.min([min_drag, min_lift, min_sideforce])
plot_min = np.sign(min_force)*10**np.floor(np.log10(np.abs(min_force)))


# --------------------------------------------------
# PLOT FORCES
# --------------------------------------------------

colors = sns.color_palette("CMRmap", 3)

fig = plt.figure(figsize=(6.5, 4), dpi=100)  

plt.semilogy(force[:, 0], force[:, 1], linewidth=1, label='Drag', color=colors[0])
plt.semilogy(force[:, 0], force[:, 2], linewidth=1, label='Lift', color=colors[1])
plt.semilogy(force[:, 0], force[:, 3], linewidth=1, label='Sideforce', color=colors[2])

plt.xlim([t_min, 325])
plt.ylim([plot_min, plot_max])

plt.minorticks_on()
plt.tick_params(direction='in', right=True, top=True)
plt.tick_params(labelsize=10)
plt.tick_params(which='minor', length=2)
plt.tick_params(which='major', length=8)

plt.xlabel(r'Time (s)', fontsize=12)
plt.ylabel(r'Force (N)', fontsize=12)

plt.legend(loc='upper center',
           bbox_to_anchor=(0.5, 1.15),
           ncol=3,
           frameon=True,
           fontsize=12)

plt.grid(which='major', linestyle='-', alpha=0.3, lw=0.5)
plt.grid(which='minor', linestyle='dotted', alpha=0.2, lw=1)

plt.savefig(os.path.join(output_dir, "Forces.png"), dpi=300, bbox_inches="tight")
plt.savefig(os.path.join(output_dir, "Forces.pdf"), dpi=600)

plt.show()


# --------------------------------------------------
# PLOT COEFFICIENTS
# --------------------------------------------------

fig = plt.figure(figsize=(6.5, 4), dpi=100)  

plt.plot(coeffs[:, 0], coeffs[:, 1], linewidth=1.5, label=r'$C_{D}$', color=colors[0])
plt.plot(coeffs[:, 0], coeffs[:, 4], linewidth=1.5, label=r'$C_{L}$', color=colors[1])
#plt.plot(coeffs[:, 0], coeffs[:, 10], linewidth=1.5, label=r'$C_{S}$', color=colors[2])

plt.xlim([t_min_coeffs, 325])
plt.ylim([-3, 3])

from matplotlib.ticker import FuncFormatter

offset = t_min_coeffs   # the current starting value

plt.gca().xaxis.set_major_formatter(
    FuncFormatter(lambda x, pos: f'{x - offset:.0f}')
)

plt.minorticks_on()
plt.tick_params(direction='in', right=True, top=True)
plt.tick_params(labelsize=12)
plt.tick_params(which='minor', length=3)
plt.tick_params(which='major', length=8)

plt.xlabel(r'Time (s)', fontsize=14)
plt.ylabel(r'Force Coefficients', fontsize=14)

plt.legend(loc='upper center',
           bbox_to_anchor=(0.5, 1.15),
           ncol=3,
           frameon=True,
           fontsize=12)

plt.grid(which='major', linestyle='-', alpha=0.3, lw=0.5)
plt.grid(which='minor', linestyle='dotted', alpha=0.2, lw=1)

plt.tight_layout()

plt.savefig(os.path.join(output_dir, "Coeffs.png"), dpi=300, bbox_inches="tight")
plt.savefig(os.path.join(output_dir, "Coeffs.pdf"), dpi=600, bbox_inches="tight")

# Save plotted arrays for later reuse
np.savez(
    os.path.join(output_dir, "coeffs_plotted_arrays.npz"),
    time_Nat=coeffs[:, 0],
    CD_Nat=coeffs[:, 1],
    CL_Nat=coeffs[:, 4],
)

plt.show()

