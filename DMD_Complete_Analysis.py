# -*- coding: utf-8 -*-
"""
Created on Wed Jan 28 12:00:59 2026

@author: Samuele
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import pyvista as pv
import os
from pathlib import Path
from modulo_vki import ModuloVKI

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 14
})

# ============================================================
# PATHS
# ============================================================
script_dir = Path("./")
FOLDER = script_dir
FOLDER_DMD_RESULTS = FOLDER / "DMD_Images"
FOLDER_OUTPUT = FOLDER / "Output"

os.makedirs(FOLDER_DMD_RESULTS, exist_ok=True)

mesh_path = FOLDER_OUTPUT / "Visualize_modes.vtp"

# ============================================================
# LOAD FLOW DATA
# ============================================================ 
U = np.load(FOLDER / "U.npy") 
V = np.load(FOLDER / "V.npy")
p = np.load(FOLDER / "p.npy")

rows, cols = U.shape
Snaps = cols

print(f"Loaded data with {rows} spatial points and {Snaps} snapshots")

# ============================================================
# COMPUTE DMD
# ============================================================
print("Computing DMD...")

mU = ModuloVKI(data=U, n_Modes=Snaps-1)
mV = ModuloVKI(data=V, n_Modes=Snaps-1)
mp = ModuloVKI(data=p, n_Modes=Snaps-1)

Phi_U, Lambda_U, freqs_U, a0_U = mU.DMD(False, F_S=10)
Phi_V, Lambda_V, freqs_V, a0_V = mV.DMD(False, F_S=10)
Phi_p, Lambda_p, freqs_p, a0_p = mp.DMD(False, F_S=10)

# ============================================================
# SAVE RAW DMD DATA
# ============================================================
np.save(FOLDER_DMD_RESULTS / "Phi_U.npy", Phi_U)
np.save(FOLDER_DMD_RESULTS / "Lambda_U.npy", Lambda_U)
np.save(FOLDER_DMD_RESULTS / "freqs_U.npy", freqs_U)
np.save(FOLDER_DMD_RESULTS / "a0_U.npy", a0_U)

# ============================================================
# DISCRETE SPECTRUM
# ============================================================
mu = Lambda_U
amps = np.abs(a0_U)

fig, ax = plt.subplots(figsize=(5,5))

vmin = 50
vmax = 100
# vmax = np.max(amps) 

sc = ax.scatter(np.real(mu), np.imag(mu),
                c=amps, cmap="Wistia",
                vmin=vmin, vmax=vmax,   # <-- HERE
                s=40, alpha=0.7,
                edgecolors=(0,0,0,0.3),
                linewidths=0.3)

theta = np.linspace(0, 2*np.pi, 400)
ax.plot(np.cos(theta), np.sin(theta), 'k--', lw=2)

ax.set_aspect('equal')
ax.set_xlim([-1.1,1.1])
ax.set_ylim([-1.1,1.1])
ax.set_xlabel(r'$\mu_r$')
ax.set_ylabel(r'$\mu_i$')
ax.grid(True, linestyle=':')

#cbar = plt.colorbar(sc)
cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label(r'$|a_0|$')

plt.tight_layout()
plt.savefig(FOLDER_DMD_RESULTS / "Discrete_spectrum.png", dpi=300)
plt.close()

# ============================================================
# CONTINUOUS SPECTRUM (HARD CLIPPED SAFE VERSION)
# ============================================================

dt = 0.1
eps = 1e-12

valid = (
    np.isfinite(Lambda_U) &
    (np.abs(Lambda_U) > eps) &
    (np.abs(Lambda_U) < 1/eps)
)

Lambda_clean = Lambda_U[valid]

omega = np.log(Lambda_clean) / dt
St_cont = np.imag(omega) / (2*np.pi) / 0.605
growth = np.real(omega)

# remove non finite
mask = np.isfinite(St_cont) & np.isfinite(growth)
St_cont = St_cont[mask]
growth = growth[mask]

# CLIP extreme values (this is critical)
St_cont = np.clip(St_cont, -10, 10)
growth  = np.clip(growth, -10, 10)

fig, ax = plt.subplots(figsize=(8,4))

sc = ax.scatter(
    St_cont,
    growth,
    c=growth,
    cmap="Wistia",
    s=40,
    alpha=0.7,                 # opacity control
    edgecolors=(0, 0, 0, 0.3), # marker edge color RGBA → black with 0.3 opacity
    #edgecolors="black",         # marker edge color
    linewidths=0.3              # marker edge width
)
                
ax.scatter(0, 0, c='k', s=40, zorder=5)

ax.set_xlim(-5, 5)
ax.set_ylim(-5, 5)

ax.set_xlabel(r'$St$')
ax.grid(True, linestyle=':')

cbar = fig.colorbar(sc, ax=ax, pad=0.02)
cbar.set_label(r'Growth rate $\Re(\omega)$', fontsize=14)

# Change limits graphically
sc.set_clim(-2, 1)      # ← set new limits here
cbar.update_normal(sc)  # ← refresh colorbar

plt.tight_layout()
plt.savefig(FOLDER_DMD_RESULTS / "Continuous_spectrum.png", dpi=300)
plt.close(fig)


# ============================================================
# TEMPORAL MODES
# ============================================================
#time = np.arange(cols) * dt
#omega = np.log(Lambda_U) / dt
#time_dynamics = a0_U[:, None] * np.exp(omega[:, None] * time)

#n_plot = min(6, time_dynamics.shape[0])
#fig, axs = plt.subplots((n_plot+1)//2, 2, figsize=(12,8))
#axs = np.atleast_2d(axs)

#colors = plt.cm.Wistia(np.linspace(0.3,0.9,n_plot))

#for k in range(n_plot):
#    ax = axs[k//2, k%2]
#    ax.plot(time[:1999], np.real(time_dynamics[k,:1999]),
#            color=colors[k], lw=2)
#    ax.set_title(f"Mode {k}")
#    ax.grid(True, linestyle=':')

#for j in range(n_plot, axs.size):
#    fig.delaxes(axs.flatten()[j])

#plt.tight_layout()
#plt.savefig(FOLDER_DMD_RESULTS / "Temporal_modes.png", dpi=300)
#plt.close()

# ============================================================
# AMPLITUDE VS ST (WITH SAME COLOR SCALE)
# ============================================================

St = freqs_U / 0.605
amps = np.abs(a0_U)

# ---------------------------
# PLOT
# ---------------------------
norm = plt.Normalize(vmin=amps.min(), vmax=amps.max())
colors = plt.cm.Wistia(norm(amps))

fig, ax = plt.subplots(figsize=(7,4))
ax.vlines(St, 0, amps, colors=colors, linewidth=2)

ax.set_xlabel(r'$St$', fontsize=16)
ax.set_ylabel(r'$|a_0|$', fontsize=16)
ax.set_xlim([0, 0.2])   
ax.grid(True, linestyle=':', linewidth=0.8)

import matplotlib.cm as cm
sm = cm.ScalarMappable(cmap="Wistia", norm=norm)
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax, pad=0.02)
cbar.set_label(r'$|a_0|$', fontsize=14)

plt.tight_layout()
plt.savefig(FOLDER_DMD_RESULTS / "Amplitude_vs_St_focus.png", dpi=300)
plt.close()

# ============================================================
# SELECT DOMINANT MODES
# ============================================================
#threshold = 60
#positive_modes = np.where(freqs_U > 0)[0]
#selected_modes = [m for m in positive_modes if amps[m] > threshold]

#rows_to_save = []
#for mode in selected_modes:
#    rows_to_save.append([
#        mode,
#        freqs_U[mode],
#        St[mode],
#        amps[mode]
#    ])

#rows_to_save = np.array(rows_to_save)

#summary_file = FOLDER_DMD_RESULTS / "DMD_Selected_Modes_Summary.dat"
#header = "ModeIndex Frequency[Hz] St ModeAmplitude"
#np.savetxt(summary_file, rows_to_save, header=header, fmt="%.8e")

#print(f"Saved {len(selected_modes)} dominant modes")

# ============================================================
# EXPORT MODES TO VTP (PYVISTA)
# ============================================================
print("\nLoading mesh...")
mesh = pv.read(mesh_path)
n_points = mesh.n_points

print(f"Mesh has {n_points} points")
print(f"Phi_U shape: {Phi_U.shape}")

if Phi_U.shape[0] != n_points:
    raise ValueError("Mismatch between mesh points and DMD spatial dimension!")

for mode in selected_modes:
    spatial_mode = Phi_U[:, mode].real
    array_name = f"Mode_{mode}_St{St[mode]:.3f}"
    mesh.point_data[array_name] = spatial_mode
    print(f"Added mode {mode}")

output_file = FOLDER_DMD_RESULTS / "DMD_Reconstructed_Modes.vtp"
mesh.save(output_file)

print(f"\nSaved reconstructed modes to:\n{output_file}")
print("\nAll computations completed successfully.")

