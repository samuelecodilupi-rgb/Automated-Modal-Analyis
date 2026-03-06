# -*- coding: utf-8 -*-
"""
Created on Wed Jan 28 12:00:59 2026

@author: Samuele
"""

import numpy as np
import matplotlib.pyplot as plt
import pyvista as pv
from pathlib import Path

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
# USER PARAMETERS
# ======================
dt = 0.1             # time step between snapshots

# ======================
# PATHS
# ======================
script_dir = Path(__file__).resolve().parent
output_dir = script_dir / "Output"

# ======================
# LOAD MESH
# ======================
mesh = pv.read(output_dir / "Visualize_modes.vtp")
coords = mesh.points

# ======================
# VARIABLES TO PROCESS
# ======================
variables = ["U", "V", "p"]

for var in variables:

    print(f"\nProcessing variable: {var}")

    # ----------------------
    # LOAD DATA
    # ----------------------
    data = np.load(script_dir / f"{var}.npy")
    n_points, n_snaps = data.shape

    print(f"Loaded {n_points} points and {n_snaps} snapshots")

    if coords.shape[0] != n_points:
        raise ValueError(f"Mesh points do NOT match {var} points!")

    # ----------------------
    # REMOVE MEAN
    # ----------------------
    fluct = data - data.mean(axis=1, keepdims=True)

    # ----------------------
    # FFT
    # ----------------------
    fft_vals = np.fft.rfft(fluct, axis=1)
    freqs = np.fft.rfftfreq(n_snaps, d=dt)
    amplitude = np.abs(fft_vals) / n_snaps

    # ----------------------
    # DOMAIN-AVERAGED SPECTRUM
    # ----------------------
    mean_amplitude_spectrum = amplitude.mean(axis=0)

    # Convert to Strouhal
    St = freqs / 0.605

    # Ignore zero frequency
    valid = St > 0
    St_valid = St[valid]
    spectrum_valid = mean_amplitude_spectrum[valid]

    # Find peak
    peak_index = np.argmax(spectrum_valid)
    target_St = St_valid[peak_index]
    target_freq = target_St * 0.605

    print(f"Peak Strouhal number ({var}): {target_St:.4f}")
    
    # ----------------------
    # PLOT
    # ----------------------
    plt.figure(figsize=(8, 5))

    plt.plot(St, mean_amplitude_spectrum, lw=2)

    plt.xlim([0, 3])

    plt.xlabel(r"$\mathrm{St}$")
    plt.ylabel(r"$\mathrm{Mean FFT Amplitude}$")
    plt.title(rf"Domain-Averaged FFT Spectrum ($\mathrm{{{var}}}$)")

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(output_dir / f"Domain_Averaged_FFT_Spectrum_{var}.png",
                dpi=300, bbox_inches="tight")

    plt.close()


    # ----------------------
    # EXTRACT SPATIAL FIELD AT TARGET FREQUENCY
    # ----------------------
    freq_idx = np.argmin(np.abs(freqs - target_freq))
    print(f"Using frequency ({var}): {freqs[freq_idx]:.4f} Hz")

    amplitude_field = amplitude[:, freq_idx]

    # ----------------------
    # SAVE VTP FILE WITH St IN NAME
    # ----------------------
    mesh_out = mesh.copy()
    mesh_out[f"FFT_Amplitude_{var}"] = amplitude_field

    # Store peak St and frequency in field data (metadata)
    mesh_out.field_data[f"Peak_St_{var}"] = np.array([target_St])
    mesh_out.field_data[f"Peak_Freq_{var}"] = np.array([target_freq])

    output_file = output_dir / f"FFT_Amplitude_Field_{var}_St_{target_St:.4f}.vtp"
    mesh_out.save(output_file)

    print(f"Saved FFT amplitude field to:\n{output_file}")
    
    # ----------------------
    # FIND HIGHEST PEAK AT St = 0.022
    # ----------------------

    St_min = 0.0219
    St_max = 0.0221
    U_inf = 0.605
    D = 1

    # Convert St range to frequency range
    freq_min = St_min * U_inf / D
    freq_max = St_max * U_inf / D

    # Identify frequencies inside band
    band_mask = (freqs >= freq_min) & (freqs <= freq_max)

    if not np.any(band_mask):
        print(f"No frequencies found in St range {St_min}-{St_max} for {var}")
    else:
        band_freqs = freqs[band_mask]
        band_amplitude = amplitude[:, band_mask]

        # Find global maximum amplitude inside band
        max_idx_flat = np.argmax(band_amplitude)
        spatial_idx, local_freq_idx = np.unravel_index(
            max_idx_flat, band_amplitude.shape
        )

        peak_freq_band = band_freqs[local_freq_idx]
        peak_St_band = peak_freq_band * D / U_inf

        print(f"Highest peak in St range {St_min}-{St_max} ({var}):")
        print(f"  Frequency: {peak_freq_band:.4f} Hz")
        print(f"  Strouhal:  {peak_St_band:.4f}")

        # Get corresponding global frequency index
        global_freq_idx = np.where(freqs == peak_freq_band)[0][0]

        # Extract spatial field at that frequency
        amplitude_field_band = amplitude[:, global_freq_idx]

        # Save VTP file
        mesh_out_band = mesh.copy()
        mesh_out_band[f"FFT_Amplitude_{var}_Peak_0.022"] = amplitude_field_band

        mesh_out_band.field_data[f"Peak_St_{var}_0.022"] = np.array([peak_St_band])
        mesh_out_band.field_data[f"Peak_Freq_{var}_0.022"] = np.array([peak_freq_band])

        output_file_band = output_dir / (
            f"FFT_Amplitude_Field_{var}_Peak_St_{peak_St_band:.4f}.vtp"
        )

        mesh_out_band.save(output_file_band)

        print(f"Saved band-peak FFT amplitude field to:\n{output_file_band}")


print("\nAll variables processed successfully.")

