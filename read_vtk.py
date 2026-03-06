"""
Created on Wed Jan 14 15:38:38 2026

@author: Samuele
"""

import matplotlib.pyplot as plt
import numpy as np
import os
import pyvista as pv

plt.rcParams.update({'font.size' : 18, 'font.family' : 'Times New Roman', "text.usetex": True})

# -----------------------------------------
# Path variables
# -----------------------------------------
Path = './POD_arrays/'
Surfaces = './'

# Ensure region folders exist
region_folders = {
    "Back_Wake_center_slice.vtp": Path + "Back/",
    "Side_Wake_center_slice.vtp": Path + "Side/",
    "Mid_Wake_center_slice_y.vtp": Path + "Mid/",
    "Whole_Domain_center_slice.vtp": Path + "Whole Domain/",
    "Treftz_plane_1.vtp": Path + "Trefftz Plane at 05D/",
    "Treftz_plane_2.vtp": Path + "Trefftz Plane at 1D/",
    "Treftz_plane_3.vtp": Path + "Trefftz Plane at 15D/"}

for folder in region_folders.values():
    os.makedirs(folder, exist_ok=True)

# -----------------------------------------
# List all snapshot folders
# -----------------------------------------
# Files = sorted(os.listdir(Surfaces))

def is_float(s):
    try:
        float(s)
        return True
    except ValueError:
        return False

Files = sorted(
    [f for f in os.listdir(Surfaces)
     if os.path.isdir(os.path.join(Surfaces, f)) and is_float(f)],
    key=lambda x: float(x))

print("Snapshot order:")
for f in Files:
    print(f)

# %%
# -----------------------------------------
# VTP files to read per snapshot
# -----------------------------------------
VTP_FILES = [
    "Back_Wake_center_slice.vtp",
    "Side_Wake_center_slice.vtp",
    "Mid_Wake_center_slice_y.vtp",
    "Whole_Domain_center_slice.vtp",
    "Treftz_plane_1.vtp",
    "Treftz_plane_2.vtp",
    "Treftz_plane_3.vtp"]

# # -----------------------------------------
# # Loop over snapshots
# # -----------------------------------------
# Snaps = len(Files)

# for region_vtp in VTP_FILES:

#     # Find first snapshot that contains this region file
#     first_file = None
#     for f in Files:
#         candidate = os.path.join(Surfaces, f, region_vtp)
#         if os.path.exists(candidate):
#             first_file = candidate
#             break

#     if first_file is None:
#         print(f"Skipping region {region_vtp} (file not found in any snapshot)")
#         continue

#     # Read first valid snapshot to get grid size
#     Data = pv.read(first_file)
#     grid = Data.points
#     rows = grid.shape[0]
    

#     # Lists that will contain ONLY valid snapshots
#     data_Vort_list = []
#     data_U_list    = []
#     data_V_list    = []
#     data_p_list    = []

#     # Loop over all snapshot folders in correct order
#     for f in Files:

#         vtp_path = os.path.join(Surfaces, f, region_vtp)

#         if not os.path.exists(vtp_path):
#             print(f"Missing: {vtp_path}")
#             continue  # skip this snapshot

#     data = pv.read(vtp_path)
        
#         # Extract fields
#     gradData = data.compute_derivative('U', vorticity=True)
#     vort = gradData.point_data['vorticity'][:, 2]
#     U_arr = data.point_data['U']
#     p_arr = data.point_data['p']
        
#     data_Vort_list=(vort)
#     data_U_list=(U_arr[:, 0])
#     data_V_list=(U_arr[:, 1])
#     data_p_list=(p_arr)

#     # Convert lists to arrays (no zero columns)
#     data_Vort = np.column_stack(data_Vort_list)
#     data_U    = np.column_stack(data_U_list)
#     data_V    = np.column_stack(data_V_list)
#     data_p    = np.column_stack(data_p_list)

#     # Save arrays
#     out_folder = region_folders[region_vtp]
#     np.save(os.path.join(out_folder, 'VortZ.npy'), data_Vort)
#     np.save(os.path.join(out_folder, 'U.npy'),     data_U)
#     np.save(os.path.join(out_folder, 'V.npy'),     data_V)
#     np.save(os.path.join(out_folder, 'p.npy'),     data_p)

#     print(f"Saved arrays for region {region_vtp} into {out_folder}")

# # -----------------------------------------
# # Determine grid size from first snapshot
# # -----------------------------------------
# Data = pv.read(os.path.join(Surfaces, Files[0], VTP_FILES[0]))
# grid = Data.points
# rows, columns = np.shape(grid)

Snaps = len(Files)

for region_vtp in VTP_FILES:
    
    # Find first snapshot that contains this region file
    first_file = None
    for f in Files:
         candidate = os.path.join(Surfaces, f, region_vtp)
         if os.path.exists(candidate):
             first_file = candidate
             break

    if first_file is None:
        print(f"Skipping region {region_vtp} (file not found in any snapshot)")
        continue

    # Read first valid snapshot to get grid size
    Data = pv.read(first_file)
    grid = Data.points
    rows = grid.shape[0]

    # first_file = os.path.join(Surfaces, Files[0], region_vtp)
    # Data = pv.read(first_file)
    # grid = Data.points
    # rows = grid.shape[0]

    # Use lists instead of preallocated arrays
    data_U_list = []
    data_V_list = []
    data_p_list = []

    print(f"\nProcessing region: {region_vtp}")

    for i in range(1, Snaps-1):

        vtp_path = os.path.join(Surfaces, Files[i], region_vtp)

        if not os.path.exists(vtp_path):
            print(f"  Skipping missing snapshot: {Files[i]}")
            continue

        data = pv.read(vtp_path)

        U_arr = data.point_data['U']
        p_arr = data.point_data['p']

        # Append valid snapshot columns
        data_U_list.append(U_arr[:, 0])
        data_V_list.append(U_arr[:, 1])
        data_p_list.append(p_arr)

    # Convert lists to arrays WITHOUT zero columns
    data_U = np.column_stack(data_U_list)
    data_V = np.column_stack(data_V_list)
    data_p = np.column_stack(data_p_list)

    print(f"data_U shape: {data_U.shape[0]} rows, {data_U.shape[1]} columns")
    print(f"data_V shape: {data_V.shape[0]} rows, {data_V.shape[1]} columns")
    print(f"data_p shape: {data_p.shape[0]} rows, {data_p.shape[1]} columns")

    # Save arrays
    out_folder = region_folders[region_vtp]
    np.save(os.path.join(out_folder, 'U.npy'), data_U)
    np.save(os.path.join(out_folder, 'V.npy'), data_V)
    np.save(os.path.join(out_folder, 'p.npy'), data_p)

    print(f"Saved arrays for region {region_vtp} into {out_folder}")

# -----------------------------------------
# Loop over snapshots
# -----------------------------------------
# Snaps = len(Files)

# for region_vtp in VTP_FILES:

#     # Read first snapshot of THIS region
#     first_file = os.path.join(Surfaces, Files[0], region_vtp)
#     Data = pv.read(first_file)
#     grid = Data.points
#     rows = grid.shape[0]

#     # Allocate arrays for THIS region
#     data_Vort = np.zeros((rows, Snaps-1))
#     data_U    = np.zeros((rows, Snaps-1))
#     data_V    = np.zeros((rows, Snaps-1))
#     data_p    = np.zeros((rows, Snaps-1))

#     for i in range(1,Snaps-1):

#         vtp_path = os.path.join(Surfaces, Files[i], region_vtp)

#         if not os.path.exists(vtp_path):
#             print(f"Missing: {vtp_path}")
#             continue

#         data = pv.read(vtp_path)

#         # Extract fields
#         # gradData = data.compute_derivative('U', vorticity=True)
#         # vort = gradData.point_data['vorticity'][:, 2]
#         U_arr = data.point_data['U']
#         p_arr = data.point_data['p']

#         # Store
#         # data_Vort[:, i] = vort
#         data_U[:, i]    = U_arr[:, 0]
#         data_V[:, i]    = U_arr[:, 1]
#         data_p[:, i]    = p_arr

#     # Save arrays for this region
#     out_folder = region_folders[region_vtp]

#     # np.save(os.path.join(out_folder, 'VortZ.npy'), data_Vort)
#     np.save(os.path.join(out_folder, 'U.npy'),     data_U)
#     np.save(os.path.join(out_folder, 'V.npy'),     data_V)
#     np.save(os.path.join(out_folder, 'p.npy'),     data_p)

#     print(f"Saved arrays for region {region_vtp} into {out_folder}")

 # %% Nan's Sanity Check   

root_dir = "POD_arrays/"

for dirpath, _, filenames in os.walk(root_dir):
    for filename in filenames:
        if filename.endswith(".npy"):
            full_path = os.path.join(dirpath, filename)
            print(f"\nChecking file: {full_path}")

            try:
                arr = np.load(full_path)
            except Exception as e:
                print(f"  Could not load file: {e}")
                continue

            # Check for NaNs
            if np.isnan(arr).any():
                print("  NaNs found in this .npy file")
            else:
                print("  No NaNs found")

