# -*- coding: utf-8 -*-
"""
Created on Wed Jan 14 15:38:38 2026

@author: Samuele
"""

"""
Step 2: generate the slices starting from the volumes for every 
POD_vtk_probe of side, back and middle
"""

import pyvista as pv
import numpy as np
from pathlib import Path
import os

# -----------------------------------------
# Settings
# -----------------------------------------
target_z = 1.0
target_y = 0.0
target_x_1 = 1.5
target_x_2 = 2
target_x_3 = 2.5
tolerance = 1e-6

FILES = {
    "Back_Wake_area.vtu": ("Back_Wake_center_slice.vtp", "z"),
    "Side_Wake_area.vtu": ("Side_Wake_center_slice.vtp", "z"),
    "Whole_Domain.vtu":   ("Whole_Domain_center_slice.vtp", "z"),
    "Mid_Wake_area.vtu":  ("Mid_Wake_center_slice_y.vtp", "y"),
    "Treftz_area_1.vtu":  ("Treftz_plane_1.vtp", "x"),
    "Treftz_area_2.vtu":  ("Treftz_plane_2.vtp", "x"),
    "Treftz_area_3.vtu":  ("Treftz_plane_3.vtp", "x"),
}

# Map each Treftz file to its exact x location
TREFTZ_X_LOCATIONS = {
    "Treftz_area_1.vtu": target_x_1,
    "Treftz_area_2.vtu": target_x_2,
    "Treftz_area_3.vtu": target_x_3,
}
# -----------------------------------------

root = Path(".")   # run from parent directory

# -----------------------------------------
# Z-normal slice (your original function)
# -----------------------------------------
def slice_file_z_normal(input_vtu: Path, output_vtp: Path):
    print(f"  Processing Z-normal slice: {input_vtu.name}")

    mesh = pv.read(input_vtu)
    z_coords = mesh.points[:, 2]

    # Exclude points exactly at z=1
    mask = np.abs(z_coords - target_z) > tolerance
    valid_z = z_coords[mask]

    if len(valid_z) == 0:
        print("    No valid z-level near 1.0 found.")
        return

    snapped_z = valid_z[np.argmin(np.abs(valid_z - target_z))]
    print(f"    Snapped z-plane: {snapped_z}")

    slice_mesh = mesh.slice(
        normal="z",
        origin=(0, 0, snapped_z),
        generate_triangles=True
    )

    slice_mesh.save(output_vtp)
    print(f"    Saved: {output_vtp.name}")


# -----------------------------------------
# Y-normal slice
# -----------------------------------------
def slice_file_y_normal(input_vtu: Path, output_vtp: Path):
    print(f"  Processing Y-normal slice: {input_vtu.name}")

    mesh = pv.read(input_vtu)
    y_coords = mesh.points[:, 1]

    # Exclude points exactly at target_y
    mask = np.abs(y_coords - target_y) > tolerance
    valid_y = y_coords[mask]

    if len(valid_y) == 0:
        print("    No valid y-level near target.")
        return

    snapped_y = valid_y[np.argmin(np.abs(valid_y - target_y))]
    print(f"    Snapped y-plane: {snapped_y}")

    slice_mesh = mesh.slice(
        normal="y",
        origin=(0, snapped_y, 0),
        generate_triangles=True
    )

    slice_mesh.save(output_vtp)
    print(f"    Saved: {output_vtp.name}")

#%%

# -----------------------------------------
# X-normal slice (ONE exact plane per file)
# -----------------------------------------
def slice_file_x_normal(input_vtu: Path, output_vtp: Path, target_x: float):
    print(f"  Processing X-normal slice: {input_vtu.name}")
    print(f"    Requested x-plane: {target_x}")

    mesh = pv.read(input_vtu)

    # Unique sorted x positions (actual grid planes)
    x_planes = np.unique(mesh.points[:, 0])

    # Find closest plane
    snapped_x = x_planes[np.argmin(np.abs(x_planes - target_x))]

    print(f"    Snapped to nearest mesh plane: {snapped_x}")

    slice_mesh = mesh.slice(
        normal=(1, 0, 0),
        origin=(snapped_x, 0, 0),
        generate_triangles=True
    )

    if slice_mesh.n_points == 0:
        print("    Slice produced no geometry")
        return

    slice_mesh.save(output_vtp)
    print(f"    Saved snapped slice: {output_vtp.name}")

# -----------------------------------------
# Loop over all subfolders
# -----------------------------------------
for folder in root.iterdir():
    if not folder.is_dir():
        continue

    print(f"\nFolder: {folder}")

    for input_name, (output_name, direction) in FILES.items():
        input_path = folder / input_name
        if not input_path.exists():
            continue

        output_path = folder / output_name

        if direction == "z":
            slice_file_z_normal(input_path, output_path)

        elif direction == "y":
            slice_file_y_normal(input_path, output_path)

        elif direction == "x":
            target_x = TREFTZ_X_LOCATIONS[input_name]
            slice_file_x_normal(input_path, output_path, target_x)

        else:
            print(f"  Unknown slice direction '{direction}' for {input_name}")

# %% Nan's Sanity Check

# root_dir = "./"

# for dirpath, _, filenames in os.walk(root_dir):
#     for filename in filenames:
#         if filename.endswith(".vtp"):   # ← just change this
#             full_path = os.path.join(dirpath, filename)
#             print(f"\nChecking file: {full_path}")

#             try:
#                 mesh = pv.read(full_path)
#             except Exception as e:
#                 print(f"  Could not read file: {e}")
#                 continue

#             # Check coordinates
#             if np.isnan(mesh.points).any():
#                 print("  NaNs found in mesh.points")

#             # Check point data
#             for name, arr in mesh.point_data.items():
#                 if np.isnan(arr).any():
#                     print(f"  NaNs found in point_data['{name}']")

#             # Check cell data
#             for name, arr in mesh.cell_data.items():
#                 if np.isnan(arr).any():
#                     print(f"  NaNs found in cell_data['{name}']")
