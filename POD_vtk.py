# -*- coding: utf-8 -*-
"""
Script to stack snapshots from OpenFOAM into a monolithic matrix for POD/DMD

@author: Rithvik Magal
"""

"""
Step 4: generate the first POD plots, starting from the npy files U, V, p, VortZ 
and save Phi, Psi, Sigma and t for U, V, p, and VortZ
"""

import matplotlib as mpl
import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np
import os
import pyvista as pv
from modulo_vki import ModuloVKI
from matplotlib.transforms import Bbox
import matplotlib.animation as animation
from PIL import Image
import seaborn as sns
from pathlib import Path
from mpl_toolkits.mplot3d import Axes3D

# -------------------------------------------------------------------
# Matplotlib / LaTeX settings
# -------------------------------------------------------------------
mpl.rcParams["text.usetex"] = True
plt.rcParams.update({'font.size': 18, 'font.family': 'Times New Roman', "text.usetex": True})

# -------------------------------------------------------------------
# Paths and folders
# -------------------------------------------------------------------
script_dir = Path(__file__).resolve().parent
base_path = script_dir
surfaces_dir = base_path / 'Output'

os.makedirs(base_path / 'Output', exist_ok=True)
os.makedirs(base_path / 'POD_Images', exist_ok=True)

# -------------------------------------------------------------------
# Constants
# -------------------------------------------------------------------
d = 1.0   # body diameter
Ub = 0.6  # free stream velocity

# -------------------------------------------------------------------
# Load data
# -------------------------------------------------------------------
data_U = np.load(base_path / 'U.npy')
data_V = np.load(base_path / 'V.npy')
data_p = np.load(base_path / 'p.npy')

rows, cols = data_U.shape
Snaps = cols

np.nan_to_num(data_U, copy=False)
np.nan_to_num(data_V, copy=False)
np.nan_to_num(data_p, copy=False)

# -------------------------------------------------------------------
# POD via ModuloVKI
# -------------------------------------------------------------------
U = ModuloVKI(data=data_U, n_Modes=Snaps)
V = ModuloVKI(data=data_V, n_Modes=Snaps)
p = ModuloVKI(data=data_p, n_Modes=Snaps)

Phi_U, Psi_U, Sigma_U = U.POD(mode='SVD')
Phi_V, Psi_V, Sigma_V = V.POD(mode='SVD')
Phi_p, Psi_p, Sigma_p = p.POD(mode='SVD')

# -------------------------------------------------------------------
# Helper: generate modes dictionary
# -------------------------------------------------------------------
def generate_modes(Phi, scale, n_modes=11):
    return {f"Mode{i}": Phi[:, i] * scale for i in range(n_modes)}

modes_U = generate_modes(Phi_U, d/Ub, n_modes=11)
modes_V = generate_modes(Phi_V, d/Ub, n_modes=11)
modes_p = generate_modes(Phi_p, d/Ub, n_modes=11)

# -------------------------------------------------------------------
# Load base VTK file and write modes
# -------------------------------------------------------------------
WhereWrite = base_path / 'Output'

WriteFile = pv.read(
    "/mnt/samueleCodilupi/squareCylinder_Coarse_Results/Natural/postProcessing/"
    "POD_vtk_probes/100.1/Whole_Domain_center_slice.vtp"
)

for name, arr in modes_U.items():
    WriteFile.point_data[f"{name}_U"] = arr

for name, arr in modes_V.items():
    WriteFile.point_data[f"{name}_V"] = arr

for name, arr in modes_p.items():
    WriteFile.point_data[f"{name}_p"] = arr

WriteFile.save(str(WhereWrite / 'Visualize_modes.vtp'))

# -------------------------------------------------------------------
# Temporal coefficients
# -------------------------------------------------------------------
a = Phi_U.T @ data_U  # shape: (n_modes, n_snapshots)

POD_t = a.copy()
np.save(base_path / "Output/POD_t.npy", POD_t)
np.save(base_path / "Output/POD_sigmaU.npy", Sigma_U)
np.save(base_path / "Output/POD_PsiU.npy", Psi_U)
np.save(base_path / "Output/POD_PhiU.npy", Phi_U)

np.save(base_path / "Output/POD_sigmaV.npy", Sigma_V)
np.save(base_path / "Output/POD_PsiV.npy", Psi_V)
np.save(base_path / "Output/POD_PhiV.npy", Phi_V)

np.save(base_path / "Output/POD_sigmap.npy", Sigma_p)
np.save(base_path / "Output/POD_Psip.npy", Psi_p)
np.save(base_path / "Output/POD_Phip.npy", Phi_p)

# -------------------------------------------------------------------
# Energy distributions (and save them)
# -------------------------------------------------------------------
Energy_U = Sigma_U / np.sum(Sigma_U)
Energy_V = Sigma_V / np.sum(Sigma_V)
Energy_p = Sigma_p / np.sum(Sigma_p)

np.save(base_path / "Output/Energy_U_Natural.npy", Energy_U)
np.save(base_path / "Output/Energy_V_Natural.npy", Energy_V)
np.save(base_path / "Output/Energy_p_Natural.npy", Energy_p)

# -------------------------------------------------------------------
# Helper: plot energy distributions
# -------------------------------------------------------------------
def plot_energy(E, Sigma, name, outdir):
    modes_lim = min(30, len(E))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Energy content
    axes[0].plot(E[:modes_lim],
                 marker='o', markerfacecolor='none',
                 markeredgecolor='k', ls='-', color='k')
    axes[0].set_xlabel('Modes')
    axes[0].set_ylabel('Energy Content')

    # Cumulative energy
    cumulative = np.cumsum(Sigma) / np.sum(Sigma)
    axes[1].plot(cumulative[:modes_lim],
                 marker='o', markerfacecolor='none',
                 markeredgecolor='k', ls='-', color='k')
    axes[1].set_xlabel('Modes')
    axes[1].set_ylabel('Cumulative Energy')

    fig.tight_layout()
    fig.savefig(outdir / f'energy_dist_{name}.png', dpi=300, bbox_inches="tight")
    fig.savefig(outdir / f'energy_dist_{name}.pdf', dpi=600)
    plt.close(fig)

img_dir = base_path / 'POD_Images'
plot_energy(Energy_U, Sigma_U, "U", img_dir)
plot_energy(Energy_V, Sigma_V, "V", img_dir)
plot_energy(Energy_p, Sigma_p, "p", img_dir)

# -------------------------------------------------------------------
# Temporal modes (0–5)
# -------------------------------------------------------------------
fig, axs = plt.subplots(3, 2, figsize=(15, 15))

for idx, Mode in enumerate(range(6)):
    ax = axs[idx // 2, idx % 2]
    ax.plot(a[Mode, :])
    ax.set_xlabel(r'$\bf Time Steps$')
    ax.set_ylabel(fr'$\bf Mode_{Mode}$')
    ax.xaxis.set_tick_params(direction='in', which='both')
    ax.yaxis.set_tick_params(direction='in', which='both')
    ax.xaxis.set_ticks_position('both')
    ax.yaxis.set_ticks_position('both')

fig.tight_layout()
fig.savefig(img_dir / 'temporal_modes_U.png', dpi=300, bbox_inches="tight")
fig.savefig(img_dir / 'temporal_modes_U.pdf', dpi=600)
plt.close(fig)

# -------------------------------------------------------------------
# FFT helper
# -------------------------------------------------------------------
dt = 0.1
fs = 1.0 / dt

def compute_fft(signal, dt_local=dt):
    N = len(signal)
    signal = signal - np.mean(signal)  # remove DC
    fft_vals = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(N, dt_local)
    amplitude = np.abs(fft_vals) * 2.0 / N
    return freqs, amplitude

# -------------------------------------------------------------------
# Individual FFT plots (Modes 0–10)
# -------------------------------------------------------------------
for Mode in range(11):
    freqs, amplitude = compute_fft(a[Mode, :], dt_local=dt)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.gca()
    ax.plot(freqs / 0.605, amplitude)
    ax.set_xlabel('St')
    ax.set_ylabel(f'FFT Mode {Mode}')
    ax.set_title(f'FFT of Mode {Mode}')
    ax.xaxis.set_tick_params(direction='in', which='both')
    ax.yaxis.set_tick_params(direction='in', which='both')
    ax.xaxis.set_ticks_position('both')
    ax.yaxis.set_ticks_position('both')
    ax.set_xlim(0, 2)

    fig.tight_layout()
    fig.savefig(img_dir / f'FFT_Mode_{Mode}.png', dpi=300, bbox_inches="tight")
    plt.close(fig)

# -------------------------------------------------------------------
# Mode pairs (1–2, 3–4, ..., 9–10): energy-weighted FFT
# -------------------------------------------------------------------
for Mode in range(1, 11, 2):
    if Mode + 1 >= a.shape[0]:
        break

    weighted_signal = a[Mode, :] * Energy_U[Mode] + a[Mode + 1, :] * Energy_U[Mode + 1]
    freqs_pair, amp_pair = compute_fft(weighted_signal, dt_local=dt)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.gca()
    ax.plot(freqs_pair / 0.605, amp_pair, linewidth=1.5,
            label=f'Pair {Mode}-{Mode+1}')
    ax.set_xlabel('St')
    ax.set_ylabel('')
    ax.set_title(f'Energy-weighted FFT of Pair {Mode}-{Mode+1}')
    ax.legend()
    ax.xaxis.set_tick_params(direction='in', which='both')
    ax.yaxis.set_tick_params(direction='in', which='both')
    ax.xaxis.set_ticks_position('both')
    ax.yaxis.set_ticks_position('both')
    ax.set_xlim(0, 2)

    fig.tight_layout()
    fig.savefig(img_dir / f'FFT_EnergyWeighted_Pair_{Mode}_{Mode+1}.png',
                dpi=300, bbox_inches="tight")
    plt.close(fig)

# -------------------------------------------------------------------
# PSD of all modes on one plot
# -------------------------------------------------------------------
fig = plt.figure(figsize=(10, 7))
ax = fig.gca()

for Mode in range(11):
    freqs, amplitude = compute_fft(a[Mode, :], dt_local=dt)
    St = freqs / 0.605
    PSD = amplitude**2

    valid = St > 0
    St_valid = St[valid]
    PSD_valid = PSD[valid]

    peak_index = np.argmax(PSD_valid)
    peak_St = St_valid[peak_index]
    peak_value = PSD_valid[peak_index]

    print(f"Mode {Mode}: Peak St = {peak_St:.4f}, PSD = {peak_value:.4e}")

    ax.plot(St, PSD, label=f'Mode {Mode}', alpha=0.8)

ax.set_xlabel('St')
ax.set_ylabel('PSD')
ax.set_title('PSD of All Modes')
ax.legend(ncol=2)
ax.xaxis.set_tick_params(direction='in', which='both')
ax.yaxis.set_tick_params(direction='in', which='both')
ax.xaxis.set_ticks_position('both')
ax.yaxis.set_ticks_position('both')
ax.set_xlim(0, 2)

fig.tight_layout()
fig.savefig(img_dir / 'PSD_All_Modes.png', dpi=300, bbox_inches="tight")
plt.close(fig)

# -------------------------------------------------------------------
# PSD of all mode pairs on one plot
# -------------------------------------------------------------------
fig = plt.figure(figsize=(10, 7))
ax = fig.gca()

# Original POD conjugate pairs
original_pairs = list(range(1, 11, 2))   # 1,3,5,7,9

# Additional pairs you want to include
extra_pairs = [2, 4]  # gives 2-3 and 4-5

# Combine them
all_pairs = original_pairs + extra_pairs

for Mode_pair in all_pairs:
    if Mode_pair + 1 >= a.shape[0]:
        continue

    weighted_signal = (
        a[Mode_pair, :] * Energy_U[Mode_pair] +
        a[Mode_pair + 1, :] * Energy_U[Mode_pair + 1]
    )

    freqs_pair, amp_pair = compute_fft(weighted_signal, dt_local=dt)

    # Optional: distinguish the extra pairs visually
    if Mode_pair in extra_pairs:
        ax.plot(freqs_pair / 0.605, amp_pair**2,
                linestyle='--',
                linewidth=2,
                label=f'Pair {Mode_pair}-{Mode_pair+1}')
    else:
        ax.plot(freqs_pair / 0.605, amp_pair**2,
                linewidth=1.5,
                alpha=0.8,
                label=f'Pair {Mode_pair}-{Mode_pair+1}')

ax.set_xlabel('St')
ax.set_ylabel('PSD')
ax.set_title('PSD of All Mode Pairs')
ax.legend(ncol=2)

ax.xaxis.set_tick_params(direction='in', which='both')
ax.yaxis.set_tick_params(direction='in', which='both')
ax.xaxis.set_ticks_position('both')
ax.yaxis.set_ticks_position('both')

ax.set_xlim(0, 2)
ax.set_ylim(0, 0.0005)

fig.tight_layout()
fig.savefig(img_dir / 'PSD_All_Modes_Pairs.png', dpi=300, bbox_inches="tight")
plt.close(fig)

# -------------------------------------------------------------------
# 3D trajectories of mode pairs
# -------------------------------------------------------------------
dt_traj = 0.15
time = np.linspace(0, cols * dt_traj, cols)

def plot_3d_trajectory(m1, m2, time, a, fname):
    fig = plt.figure(figsize=(7, 6), constrained_layout=True)
    ax = fig.add_subplot(111, projection='3d')

    ax.plot(a[m1, :], a[m2, :], time, color='black', lw=1.8)
    ax.set_xlabel(f'Mode {m1}', labelpad=15, fontsize=16)
    ax.set_ylabel(f'Mode {m2}', labelpad=15, fontsize=16)
    ax.set_zlabel('t', labelpad=10, fontsize=16)
    ax.view_init(elev=20., azim=-35)
    ax.grid(True)

    fig.savefig(fname, dpi=300, bbox_inches="tight")
    plt.close(fig)

mode_pairs = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10)]
for (m1, m2) in mode_pairs:
    fname = img_dir / f'Mode{m1}{m2}_3Dtrajectory.png'
    plot_3d_trajectory(m1, m2, time, a, fname)

# -------------------------------------------------------------------
# FFT + phase portrait for mode pairs
# -------------------------------------------------------------------
def compute_fft_time(time, signal):
    dt_local = np.mean(np.diff(time))
    n = len(signal)
    freqs = np.fft.rfftfreq(n, dt_local)
    fft_vals = np.fft.rfft(signal - np.mean(signal))
    magnitude = np.abs(fft_vals)
    return freqs, magnitude

def plot_pair(m1, m2, color1, color2, label1, label2, fname):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))

    freqs1, mag1 = compute_fft_time(time, a[m1, :])
    freqs2, mag2 = compute_fft_time(time, a[m2, :])

    axs[0].plot(freqs1 / 0.6, mag1, label=label1, color=color1)
    axs[0].plot(freqs2 / 0.6, mag2, label=label2, color=color2)
    axs[0].set_xlim([0, 0.5])
    axs[0].set_xlabel(r'$St$', fontsize=16)
    axs[0].set_ylabel('FFT', fontsize=16)
    axs[0].legend(loc='upper right', frameon=True)

    axs[1].plot(a[m1, :], a[m2, :], color='black')
    axs[1].set_xlabel(label1, fontsize=16)
    axs[1].set_ylabel(label2, fontsize=16)

    fig.tight_layout()
    fig.savefig(fname, dpi=600, bbox_inches="tight")
    plt.close(fig)

colors = sns.color_palette("plasma", 5)
for i, (m1, m2) in enumerate(mode_pairs):
    color1 = colors[i % len(colors)]
    color2 = colors[(i + 1) % len(colors)]
    label1 = f"Mode {m1}"
    label2 = f"Mode {m2}"
    fname = img_dir / f'Mode{m1}{m2}_FFT_Phase.png'
    plot_pair(m1, m2, color1, color2, label1, label2, fname)

#  # %% Nan's Sanity Check   

# root_dir = "./Output"

# for dirpath, _, filenames in os.walk(root_dir):
#     for filename in filenames:
#         if filename.endswith(".npy"):
#             full_path = os.path.join(dirpath, filename)
#             print(f"\nChecking file: {full_path}")

#             try:
#                 arr = np.load(full_path)
#             except Exception as e:
#                 print(f"  Could not load file: {e}")
#                 continue

#             # Check for NaNs
#             if np.isnan(arr).any():
#                 print("  NaNs found in this .npy file")
#             else:
#                 print("  No NaNs found")
