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
import scienceplots

plt.style.use(['science'])
plt.rcParams.update({
    'font.size': 18,
    'font.family': 'Times New Roman',
    "text.usetex": True
})

# --------------------------------------------------
# MERGE TIME FOLDERS
# --------------------------------------------------

def load_and_merge(parent_folder, filename):
    base_path = os.path.join(os.getcwd(), parent_folder)

    # Keep only numeric time folders
    subfolders = []
    for f in os.listdir(base_path):
        full_path = os.path.join(base_path, f)
        if os.path.isdir(full_path):
            try:
                float(f)   # ensure it is a time folder
                subfolders.append(f)
            except ValueError:
                continue

    # Sort numerically (lower → higher)
    subfolders.sort(key=lambda x: float(x))

    merged = []

    for folder in subfolders:
        file_path = os.path.join(base_path, folder, filename)

        if os.path.exists(file_path):
            data = np.loadtxt(file_path, comments="#")

            if merged:
                # Remove duplicate timestep between consecutive folders
                if np.isclose(merged[-1][-1, 0], data[0, 0]):
                    data = data[1:]

            merged.append(data)

    if not merged:
        raise FileNotFoundError(f"No {filename} files found in {parent_folder}")

    merged_array = np.vstack(merged)

    # Final safety: sort by time column
    merged_array = merged_array[np.argsort(merged_array[:, 0])]

    return merged_array

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

coeffs = load_and_merge("forceCoeffs", "coefficient.dat")

# Optional (only if exists)
if os.path.exists("force"):
    forces = load_and_merge("force", "force.dat")
else:
    forces = None

time = coeffs[:,0]
Cd = coeffs[:,1]
Cl = coeffs[:,4]

# --------------------------------------------------
# STATISTICS (automatic steady-state trimming)
# --------------------------------------------------

row_start = int(len(time)*0.3)
row_end   = len(time)

mean_cd = np.round(np.mean(Cd[row_start:row_end]),3)
std_cd  = np.round(np.std(Cd[row_start:row_end]),3)
mean_cl = np.round(np.mean(Cl[row_start:row_end]),3)
std_cl  = np.round(np.std(Cl[row_start:row_end]),3)

print("Mean Cd:", mean_cd)
print("Std Cd :", std_cd)
print("Mean Cl:", mean_cl)
print("Std Cl :", std_cl)

# Write simple LaTeX table
table = f"""
\\begin{{tabular}}{{lcc}}
\\hline
 & Mean & Std \\\\
\\hline
$C_d$ & {mean_cd} & {std_cd} \\\\
$C_l$ & {mean_cl} & {std_cl} \\\\
\\hline
\\end{{tabular}}
"""

with open("table.txt","w") as f:
    f.write(table)


# --------------------------------------------------
# FFT
# --------------------------------------------------

def compute_fft(time, signal):
    dt = np.mean(np.diff(time))
    n = len(signal)
    freqs = np.fft.rfftfreq(n, dt)
    fft_vals = np.fft.rfft(signal - np.mean(signal))
    return freqs, np.abs(fft_vals)

freqs_cd, fft_cd = compute_fft(time, Cd)
freqs_cl, fft_cl = compute_fft(time, Cl)

St_cd = freqs_cd / 0.6
St_cl = freqs_cl / 0.6


# --------------------------------------------------
# OUTPUT FOLDER
# --------------------------------------------------

output_dir = "postImages"
os.makedirs(output_dir, exist_ok=True)


# --------------------------------------------------
# TIME HISTORY Cd
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(3.15,3.15))
ax.plot(time, Cd)
ax.set_xlabel("Time (s)")
ax.set_ylabel(r"$C_d$")
ax.grid(alpha=0.3)
fig.savefig(f"{output_dir}/Cd_time.png",dpi=600,bbox_inches="tight")
plt.show()


# --------------------------------------------------
# TIME HISTORY Cl
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(3.15,3.15))
ax.plot(time, Cl)
ax.set_xlabel("Time (s)")
ax.set_ylabel(r"$C_l$")
ax.grid(alpha=0.3)
fig.savefig(f"{output_dir}/Cl_time.png",dpi=600,bbox_inches="tight")
plt.show()


# --------------------------------------------------
# FFT Cd & Cl PLOTTING AND SAVING
# --------------------------------------------------

# Plotting Cd
fig, ax = plt.subplots(figsize=(3.15,3.15))
ax.plot(St_cd, fft_cd)
ax.set_xlim([0,2])
ax.set_xlabel(r"$St$")
ax.set_ylabel(r"FFT $C_d$")
ax.grid(alpha=0.3)
fig.savefig(f"{output_dir}/FFT_Cd.png", dpi=600, bbox_inches="tight")
plt.show()

# Plotting Cl
fig, ax = plt.subplots(figsize=(3.15,3.15))
ax.plot(St_cl, fft_cl)
ax.set_xlim([0,2])
ax.set_xlabel(r"$St$")
ax.set_ylabel(r"FFT $C_l$")
ax.grid(alpha=0.3)
fig.savefig(f"{output_dir}/FFT_Cl.png", dpi=600, bbox_inches="tight")
plt.show()

# --- SAVE ARRAYS FOR LATER USE ---
np.savez(
    os.path.join(output_dir, "fft_results.npz"),
    St_cd=St_cd,
    fft_cd=fft_cd,
    St_cl=St_cl,
    fft_cl=fft_cl
)


# --------------------------------------------------
# PLOT FFT - Cd & Cl together
# --------------------------------------------------

colors = sns.color_palette("plasma", 2)

fig, ax = plt.subplots(figsize=(3.15, 3.15), constrained_layout=True)

ax.plot(St_cd, fft_cd, linewidth=1, label='$C_D$', color=colors[0])
ax.plot(St_cl, fft_cl, linewidth=1, label='$C_L$', color=colors[1])

ax.set_xlim([0, 1])
ax.set_xlabel(r'$St$')
ax.set_ylabel(r'FFT Coefficient')

ax.legend(frameon=False)

ax.tick_params(direction='in', which='both')
ax.xaxis.set_ticks_position('both')
ax.yaxis.set_ticks_position('both')

fig.savefig(os.path.join(output_dir, "FFT_CdCl.png"), dpi=600, bbox_inches="tight")
fig.savefig(os.path.join(output_dir, "FFT_CdCl.pdf"), dpi=600)

plt.show()


# --------------------------------------------------
# PSD (log-log)
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(3.15, 3.15), constrained_layout=True)

ax.loglog(freqs_cd, fft_cd**2, label='$C_D$', color=colors[0])
ax.loglog(freqs_cl, fft_cl**2, label='$C_L$', color=colors[1])

ax.set_xlabel('Frequency (Hz)')
ax.set_ylabel('PSD')

ax.legend()

ax.tick_params(direction='in', which='both')
ax.xaxis.set_ticks_position('both')
ax.yaxis.set_ticks_position('both')

fig.savefig(os.path.join(output_dir, "PSD_CdCl.png"), dpi=600, bbox_inches="tight")
fig.savefig(os.path.join(output_dir, "PSD_CdCl.pdf"), dpi=600)

plt.show()


# --------------------------------------------------
# Drag & Lift (if force exists)
# --------------------------------------------------

if forces is not None:
    fig, ax = plt.subplots(figsize=(3.15,3.15))
    ax.plot(forces[:,0], forces[:,1])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Drag (N)")
    ax.grid(alpha=0.3)
    fig.savefig(f"{output_dir}/Drag_time.png",dpi=600,bbox_inches="tight")
    plt.show()

    fig, ax = plt.subplots(figsize=(3.15,3.15))
    ax.plot(forces[:,0], forces[:,2])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Lift (N)")
    ax.grid(alpha=0.3)
    fig.savefig(f"{output_dir}/Lift_time.png",dpi=600,bbox_inches="tight")
    plt.show()
