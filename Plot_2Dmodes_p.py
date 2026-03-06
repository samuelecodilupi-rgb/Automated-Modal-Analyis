# -*- coding: utf-8 -*-
"""
Created on Fri Jul  4 12:36:18 2025

Script to plot 2D modes from vtp slice

@author: Rithvik Magal
"""

"""
Step 5: plot the 2D modes of p for creating videos
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors
import pyvista as pv
from pathlib import Path
from matplotlib.transforms import Bbox
import matplotlib as mpl
import subprocess
from matplotlib.patheffects import Stroke, Normal

# -------------------------------------------------
# Global matplotlib settings
# -------------------------------------------------
plt.rcParams.update({
    'font.size': 18,
    'font.family': 'sans-serif',
    "text.usetex": True})

def make_video_from_frames(folder, pattern, output_name, framerate=20):
    """
    Runs ffmpeg to convert image sequence into mp4.
    folder: directory containing frames
    pattern: filename pattern like 'frame_%04d.png'
    output_name: output mp4 filename
    """
    input_pattern = os.path.join(folder, pattern)
    output_path = os.path.join(folder, output_name)

    cmd = [
        "ffmpeg",
        "-y",  # overwrite without asking
        "-framerate", str(framerate),
        "-i", input_pattern,
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v", "libx264",
        "-profile:v", "high",
        "-level:v", "4.1",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        output_path,]

    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)

# -------------------------------------------------
# Load data
# -------------------------------------------------
script_dir = Path(__file__).resolve().parent
U_2D = pv.read(script_dir / "Output/Visualize_modes.vtp")
grid_2D = U_2D.points
grid_plot_2D = np.array([grid_2D[:, 0], grid_2D[:, 1]])

energy_U = np.load(script_dir / 'Output/POD_sigmap.npy')

# Temporal coefficients: shape (n_modes, n_snaps)
t = np.load('Output/POD_t.npy')
n_modes, n_snaps = t.shape

# Extract first 10 modes
n_plot_modes = 11
modes = [U_2D.point_data[f"Mode{i}_U"] for i in range(n_plot_modes)]

# -------------------------------------------------
# Colormap and contour settings
# -------------------------------------------------
cmap_goswami = matplotlib.colors.LinearSegmentedColormap.from_list("",
    ["cyan", "xkcd:azure", "blue", "xkcd:dark blue",
     "white", "xkcd:dark red", "red", "orange", "yellow"])
cmap_plot = cmap_goswami
steps_contour = 10
contour_alpha = 0.8

# Make matplotlib use LaTeX
plt.rcParams['text.usetex'] = True

def add_bold_contour_text(
    ax,
    x,
    y,
    text,
    fontsize=20,
    color="black",
    weight="bold",
    transform=None,
    stroke_width=3,
):
    """
    Adds bold text with a white contour for high legibility, rendered in LaTeX.

    
    Parameters:
    - ax : matplotlib.axes.Axes

    - x, y : coordinates
    - text : str, LaTeX-compatible
    - fontsize : int

    - color : str
    - weight : str
    - transform : transform

    - stroke_width : int, contour width
    """
    # Wrap the text in $...$ for math mode if not already
    if not (text.startswith("$") and text.endswith("$")):
        text = f"${text}$"

    txt = ax.text(
        x,
        y,
        text,
        fontsize=fontsize,
        color=color,
        weight=weight,
        transform=transform if transform is not None else ax.transData,
    )
    # Add white stroke for contour
    txt.set_path_effects([Stroke(linewidth=stroke_width, foreground="white"), Normal()])
    return txt

# -------------------------------------------------
# Style helper (basis: your last snippet)
# -------------------------------------------------
def apply_mode_plot_style(ax, grid_plot_2D, field,
                          cmap_plot=cmap_plot,
                          steps_contour=steps_contour,
                          contour_alpha=contour_alpha,
                          tick_labelsize=40,
                          xy_labelsize=50,
                          add_rect=True):
    vmin = np.min(field)
    vmax = np.max(field)

    # Filled contour
    ax.tricontourf(
        grid_plot_2D[0, :], grid_plot_2D[1, :], field,
        levels=1001,
        vmin=vmin,
        vmax=vmax,
        cmap=cmap_plot)

    # Contour lines only if field varies
    if vmin != vmax:
        ax.tricontour(
            grid_plot_2D[0, :], grid_plot_2D[1, :], field,
            levels=np.linspace(vmin, vmax, steps_contour),
            colors='k',
            linewidths=1,
            alpha=contour_alpha)

    # White rectangle overlay (as in your snippet)
    if add_rect:
        left, bottom, width, height = (0, -0.5, 1, 1)
        rect = plt.Rectangle((left, bottom), width, height,
                             facecolor="white", alpha=0.95, zorder=9999)
        ax.add_patch(rect)
        _ = Bbox.from_bounds(left, bottom, width, height)

    # Axis formatting
    ax.xaxis.set_tick_params(direction='in', which='both')
    ax.yaxis.set_tick_params(direction='in', which='both')
    ax.xaxis.set_ticks_position('both')
    ax.yaxis.set_ticks_position('both')

    # Tick spacing
    ax.set_yticks(np.arange(-1, 2, 1))
    ax.set_xticks(np.arange(0, 4, 1))

    # Tick size
    ax.tick_params(labelsize=tick_labelsize)

    # Aspect ratio
    ax.set_aspect('equal')

    # Labels
    ax.set_xlabel(r'$x/D$', fontsize=xy_labelsize)
    ax.set_ylabel(r'$y/D$', fontsize=xy_labelsize)
    
    #ax.set_xlabel('x/D', fontsize=xy_labelsize)
    #ax.set_ylabel('y/D', fontsize=xy_labelsize)

# -------------------------------------------------
# 1) Single snapshot for first 4 modes
# -------------------------------------------------
t0_index = 0
os.makedirs('POD_Images', exist_ok=True)

for mode_index in range(4):
    mode_data = modes[mode_index]
    snapshot_field = mode_data * t[mode_index, t0_index]

    fig, ax = plt.subplots(figsize=(14, 8), constrained_layout=True)
    apply_mode_plot_style(ax, grid_plot_2D, snapshot_field)

    add_bold_contour_text(
        ax,
        -0.4, 0.8,
        f"Mode {mode_index}",
        fontsize=30,
        stroke_width=3)

    fig.savefig(f'POD_Images/Mode2D_p_Mode{mode_index}.png', dpi=300)
    fig.savefig(f'POD_Images/Mode2D_p_Mode{mode_index}.pdf', dpi=600)
    plt.close(fig)

# -------------------------------------------------
# 2) Grid of 10 modes (same time index t0)
# -------------------------------------------------
fig, axs = plt.subplots(2, 5, figsize=(22, 8), constrained_layout=True)

for i, ax in enumerate(axs.flatten()):
    mode_data = modes[i]
    snapshot_field = mode_data * t[i, t0_index]

    apply_mode_plot_style(
        ax,
        grid_plot_2D,
        snapshot_field,
        tick_labelsize=20,
        xy_labelsize=24,
        add_rect=True)

    add_bold_contour_text(
        ax,
        -0.3, 1.1,
        f"Mode {i}",
        fontsize=18,
        transform=ax.transAxes,
        stroke_width=2.5)

fig.savefig('POD_Images/Mode2D_p_AllModes_t0.png', dpi=300)
fig.savefig('POD_Images/Mode2D_p_AllModes_t0.pdf', dpi=600)
plt.close(fig)

# -------------------------------------------------
# 3) All snapshots for each mode (for animation), where snapshot = Mode_i * t_i(t)
# -------------------------------------------------
base_anim_dir = 'POD_Anim_p'
os.makedirs(base_anim_dir, exist_ok=True)

for mode_index in range(n_plot_modes):
    mode_data = modes[mode_index]
    mode_dir = os.path.join(base_anim_dir, f"Mode{mode_index}")
    os.makedirs(mode_dir, exist_ok=True)

    print(f"Generating snapshots for Mode {mode_index}...")

    for frame in range(n_snaps):
        snapshot_field = mode_data * t[mode_index, frame]

        fig, ax = plt.subplots(figsize=(14, 8))
        apply_mode_plot_style(ax, grid_plot_2D, snapshot_field)

        add_bold_contour_text(
            ax,
            -0.4, 0.8,
            f"Mode {mode_index}",
            fontsize=30,
            stroke_width=3)

        fname = os.path.join(mode_dir, f"frame_{frame:04d}.png")
        fig.savefig(fname, dpi=300)
        plt.close(fig)

print("All snapshots generated for all modes.")

# --------------------------------------------
# Create videos for each individual mode
# --------------------------------------------
for mode_index in range(n_plot_modes):
    mode_dir = os.path.join(base_anim_dir, f"Mode{mode_index}")
    print(f"Creating video for Mode {mode_index}...")
    make_video_from_frames(
        folder=mode_dir,
        pattern="frame_%04d.png",
        output_name=f"Mode{mode_index}_20fps.mp4",
        framerate=20)
# %% 
# # ============================================================
# # === ANIMATE MODE PAIRS =====================================
# # ============================================================
mode_pairs = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10)]

for m1, m2 in mode_pairs:

    pair_dir = f'POD_Anim_p/ModePairs_{m1}_{m2}'
    os.makedirs(pair_dir, exist_ok=True)

    for anim_time in range(n_snaps):

        print(f"ModePairs_{m1}_{m2} — frame {anim_time+1}/{n_snaps}")

        fig, ax = plt.subplots(figsize=(14, 8))

        amp = (
            modes[m1] * t[m1, anim_time] * energy_U[m1]
            + modes[m2] * t[m2, anim_time] * energy_U[m2])

        ax.tricontourf(
            grid_plot_2D[0, :],
            grid_plot_2D[1, :],
            amp,
            vmin=np.min(amp),
            vmax=np.max(amp),
            cmap=cmap_goswami,
            levels=1001,
            extend='both')

        ax.tricontour(
            grid_plot_2D[0, :],
            grid_plot_2D[1, :],
            amp,
            levels=10,
            colors='k',
            linewidths=0.8,
            alpha=contour_alpha)

        rect = plt.Rectangle((0, -0.5), 1, 1,
                             facecolor="white", alpha=0.9)
        ax.add_patch(rect)

        ax.set_aspect('equal')
        ax.set_xlabel(r'$\bf x/d$')
        ax.set_ylabel(r'$\bf y/d$')

        add_bold_contour_text(
            ax,
            -0.4, 0.8,
            f"Mode Pair {m1}/{m2}",
            fontsize=20,
            stroke_width=3)

        fig.savefig(
            f'{pair_dir}/Pair_{m1}_{m2}_{anim_time:04d}.png',
            dpi=300,
            bbox_inches="tight")

        plt.close(fig)
        
        print("All mode pair frames generated.")

# --------------------------------------------
# Create videos for each mode pair
# --------------------------------------------
for m1, m2 in mode_pairs:
    pair_dir = f'POD_Anim_p/ModePairs_{m1}_{m2}'
    print(f"Creating video for Mode Pair {m1}/{m2}...")
    make_video_from_frames(
        folder=pair_dir,
        pattern=f"Pair_{m1}_{m2}_%04d.png",
        output_name=f"ModePair_{m1}_{m2}_20fps.mp4",
        framerate=20)

