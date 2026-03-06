The process begins with volume extraction, where the first script is placed inside the POD_vtk_probes directory to read the full computational 
mesh for every snapshot. For each time step, specific spatial regions are isolated through geometric clipping, and each region is saved as 
an individual .vtu file inside its respective time step folder. The extracted regions include the whole domain, the back, side, and mid wakes, 
as well as three Trefftz planes at different streamwise positions. This step ensures that physically meaningful subdomains are available for 
independent analysis.

The second stage, slice generation, operates on the .vtu files created previously. For every region, the script located again inside 
POD_vtk_probes directory extracts a 2D slice from a prescribed plane—normal to either the x, y, or z direction—and the slice is snapped to 
the nearest mesh plane to maintain spatial consistency across snapshots. The resulting .vtp files provide clean, uniform 2D sections that 
serve as the spatial grids for subsequent modal decomposition.

Next, the snapshot matrix construction script assembles the data required for POD and DMD. All snapshot folders are sorted chronologically, 
each slice is read, and the velocity components Uand V, together with the pressure p, are extracted. These fields are arranged into matrices 
of size:

Spatial\ points\ \times Snapshots

and saved as U.npy, V.npy, and p.npy within region specific folders. These matrices form the core input for the modal analyses.

The POD analysis is then performed using Singular Value Decomposition. The script, located inside each region specific folders, loads the 
snapshot matrices, computes the spatial modes \Phi, the temporal coefficients, and the singular values, and evaluates the modal energy 
distribution. It also generates FFTs of the temporal coefficients, energy comparisons with a reference case, PSD plots, and 3D phase 
trajectories. The output includes both numerical data and .vtp files containing the spatial modes. This stage identifies the dominant 
coherent structures and quantifies their energetic importance.

A dedicated set of scripts handles 2D mode visualization, producing contour plots of the spatial modes, time resolved reconstructions, 
MP4 animations, and paired mode visualizations. Although U, V, and p are processed separately, they follow the same visualization framework,
enabling a clear physical interpretation of the spatial structures and their oscillatory dynamics.

The workflow continues with Dynamic Mode Decomposition, which complements POD by isolating modes based on their frequency and stability 
properties. The script computes DMD eigenvalues and modes, generates discrete and continuous spectra, evaluates growth rates and Strouhal 
numbers, and saves the dominant spatial modes as .vtp files. It also produces spectral plots and amplitude–frequency diagrams, offering a 
dynamic perspective on the flow structures.

Finally, the global frequency analysis script performs a domain averaged FFT for each variable. After removing the mean, the FFT is 
computed at every spatial point, and the resulting spectra are averaged across the domain. The dominant Strouhal number is identified, 
and the spatial amplitude field at the peak frequency is exported as a .vtp file. This final step provides a global frequency 
characterization of the flow and reveals the spatial distribution of the dominant oscillatory patterns.
