# -*- coding: utf-8 -*-
"""
Created on Wed Jan 14 14:01:26 2026

@author: Samuele
"""

"""
Step 1: generate the volumes for every POD_vtk_probe
"""

import os
import pyvista as pv
import numpy as np

def extract_areas_vtu(vtp_path):
    # Read the mesh
    mesh = pv.read(vtp_path)

    # Convert to point data
    mesh = mesh.cell_data_to_point_data(pass_cell_data=False)
    
    # ---------------------------
    # WHOLE DOMAIN
    # ---------------------------
    whole_domain_ug = mesh.cast_to_unstructured_grid()

    # ---------------------------
    # BACK AREA (x:-0.5→end, y:-0.5→0.5, full Z)
    # ---------------------------
    back_bounds = [-0.5, 3.5, -0.5, 0.5, mesh.bounds[4], mesh.bounds[5]]
    back_area = mesh.clip_box(bounds=back_bounds, invert=False)

    # Ensure UnstructuredGrid for VTU
    back_area_ug = back_area.cast_to_unstructured_grid()

    # ---------------------------
    # SIDE AREA (x:0→0.5, y:0.5→0.8, full Z)
    # ---------------------------
    side_bounds = [0.0, 1, 0.5, 1, mesh.bounds[4], mesh.bounds[5]]
    side_area = mesh.clip_box(bounds=side_bounds, invert=False)

    side_area_ug = side_area.cast_to_unstructured_grid()
    
    # ---------------------------
    # MIDDLE AREA (x:0→1, y:-0.5→0.5, full Z)
    # ---------------------------
    mid_bounds = [-0.5, 1.5, -2, 2, mesh.bounds[4], mesh.bounds[5]]
    mid_area = mesh.clip_box(bounds=mid_bounds, invert=False)
    mid_area_ug = mid_area.cast_to_unstructured_grid()
    
    # ---------------------------
    # TREFTZ PLANE 1 (x:1→2 y:-1.5→1.5, full Z)
    # ---------------------------
    treftz1_bounds = [1, 2, -1, 1, mesh.bounds[4], mesh.bounds[5]]
    treftz1_area = mesh.clip_box(bounds=treftz1_bounds, invert=False)
    treftz1_area_ug = treftz1_area.cast_to_unstructured_grid()
    
    # ---------------------------
    # TREFTZ PLANE 2 (x:1.5→2.5 y:-1.5→1.5, full Z)
    # ---------------------------
    treftz2_bounds = [1.5, 2.5, -1.5, 1.5, mesh.bounds[4], mesh.bounds[5]]
    treftz2_area = mesh.clip_box(bounds=treftz2_bounds, invert=False)
    treftz2_area_ug = treftz2_area.cast_to_unstructured_grid()
    
    # ---------------------------
    # TREFTZ PLANE 3 (x:2→3 y:-1.5→1.5, full Z)
    # ---------------------------
    treftz3_bounds = [2, 3, -1.5, 1.5, mesh.bounds[4], mesh.bounds[5]]
    treftz3_area = mesh.clip_box(bounds=treftz3_bounds, invert=False)
    treftz3_area_ug = treftz3_area.cast_to_unstructured_grid()

    # ---------------------------
    # Save VTU files
    # ---------------------------
    base_dir = os.path.dirname(vtp_path)
    back_file = os.path.join(base_dir, "Back_Wake_area.vtu")
    side_file = os.path.join(base_dir, "Side_Wake_area.vtu")
    mid_file  = os.path.join(base_dir, "Mid_Wake_area.vtu")
    whole_file = os.path.join(base_dir, "Whole_Domain.vtu")
    
    treftz1_file = os.path.join(base_dir, "Treftz_area_1.vtu")
    treftz2_file = os.path.join(base_dir, "Treftz_area_2.vtu")
    treftz3_file = os.path.join(base_dir, "Treftz_area_3.vtu")

    back_area_ug.save(back_file)
    side_area_ug.save(side_file)
    mid_area_ug.save(mid_file)
    whole_domain_ug.save(whole_file)
    
    treftz1_area_ug.save(treftz1_file)
    treftz2_area_ug.save(treftz2_file)
    treftz3_area_ug.save(treftz3_file)

    print(f"Saved back area: {back_file} ({back_area_ug.n_points} points)")
    print(f"Saved side area: {side_file} ({side_area_ug.n_points} points)")
    print(f"Saved mid area:  {mid_file} ({mid_area_ug.n_points} points)")
    print(f"Saved whole domain: {whole_file} ({whole_domain_ug.n_points} points)")
    
    print(f"Saved Treftz Plane 1: {treftz1_file} ({treftz1_area_ug.n_points} points)")
    print(f"Saved Treftz Plane 2: {treftz2_file} ({treftz2_area_ug.n_points} points)")
    print(f"Saved Treftz Plane 3: {treftz3_file} ({treftz3_area_ug.n_points} points)")
    
# ---------------------------
# Process all folders with POD_vtk_probes.vtp
# ---------------------------
# def process_all_folders(root_dir="./"):
#     for dirpath, _, filenames in os.walk(root_dir):
#         if "POD_vtk_probes.vtp" in filenames:
#             vtp_file = os.path.join(dirpath, "POD_vtk_probes.vtp")
#             print(f"Processing: {vtp_file}")
#             extract_areas_vtu(vtp_file)

# ---------------------------
# Process folders (every 0.1s) with POD_vtk_probes.vtp
# ---------------------------
def process_all_folders(root_dir="./"):
    for dirpath, _, filenames in os.walk(root_dir):

        folder_name = os.path.basename(dirpath)

        try:
            val = float(folder_name)
        except ValueError:
            continue

        # Accept only multiples of 0.1 (reject e.g. 120.75)
        if not np.isclose(val * 10, round(val * 10)):
            continue

        if "POD_vtk_probes.vtp" in filenames:
            vtp_file = os.path.join(dirpath, "POD_vtk_probes.vtp")
            print(f"Processing: {vtp_file}")
            extract_areas_vtu(vtp_file)
    
# ---------------------------
# Main
# ---------------------------
if __name__ == "__main__":
    process_all_folders("./")
    
# %% Nan's Sanity Check

root_dir="./"

for dirpath, _, filenames in os.walk(root_dir):
    for filename in filenames:
        if filename.endswith(".vtu"):
            full_path = os.path.join(dirpath, filename)
            print(f"\nChecking file: {full_path}")

            try:
                mesh = pv.read(full_path)
            except Exception as e:
                print(f"  Could not read file: {e}")
                continue

            # Check mesh coordinates
            if np.isnan(mesh.points).any():
                print("  NaNs found in mesh.points")

            # Check point data arrays
            for name, arr in mesh.point_data.items():
                if np.isnan(arr).any():
                    print(f"  NaNs found in point_data['{name}']")

            # Check cell data arrays
            for name, arr in mesh.cell_data.items():
                if np.isnan(arr).any():
                    print(f"  NaNs found in cell_data['{name}']")

