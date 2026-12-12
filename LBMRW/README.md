# LBMRW | Flow and tracer transport in porous media

**MultiscaleFlow-X** · Jiangjiang Wang and Sergio Torres

LBMRW computes steady flow through a pore geometry and tracks a pulse of passive tracers through the resulting velocity field. Each run produces a flow field, particle trajectories sampled at output times, and a record of each particle's passage through the porous core.

[Installation](#linux-installation) · [Build](#build) · [Short examples](#short-examples) · [Arguments](#command-line-and-units) · [Input files](#geometry-formats-and-runs) · [Results](#output-and-interpretation) · [Troubleshooting](#troubleshooting)

## Choose a program

| Source directory | Executable | Geometry and purpose |
| --- | --- | --- |
| [testMicroplastics](testMicroplastics/cuda_fpt_residence.cu) | `cuda_fpt_residence` | 2D cylinder arrays or other rectangular masks. Use this driver to compare ordered and disordered arrays or to vary the inlet velocity for a fixed geometry. |
| [testQSGS](testQSGS/cuda_qsgs_fpt.cu) | `cuda_qsgs_fpt` | 2D media prepared with the quartet structure generation set (QSGS) method. The driver checks the geometry, refinement and physical units before solving for flow. |
| [test3Dporous](test3Dporous/cuda_fpt_residence_3d.cu) | `cuda_fpt_residence_3d` | 3D voxel geometries, including sphere packings. The driver checks pore connectivity, supports two outlet reconstructions and can save the flow field alone. |

The two planar programs use the same D2Q9 lattice Boltzmann solver. The 3D program uses D3Q15. Both solvers use multiple relaxation times (MRT), a prescribed inlet velocity, an outlet density of 1 in lattice units, and periodic transverse boundaries. The particle solver combines advection with Brownian motion and reflects particles at solid surfaces. The directory name `testMicroplastics` is historical. Its tracers are passive points with no particle inertia or settling.

All three programs read an existing HDF5 geometry. The study inputs are available in the [v1.0.0 release](https://github.com/JJWang2020/MultiscaleFlow-X/releases/tag/v1.0.0). The [short examples](#short-examples) below create their own small inputs.

## Linux installation

Each process uses one NVIDIA GPU. Building requires CMake 3.24 or later, C and C++ compilers, a CUDA Toolkit with `nvcc`, and the HDF5 C and high-level (HL) libraries. Both C++ and CUDA sources use C++17. Serial HDF5 is sufficient. A parallel HDF5 installation also needs its matching MPI C development files. MechSys, MATLAB and Slurm are not build dependencies.

### Ubuntu 24.04 on x86-64

Install the compiler, build tools and HDF5 development files. The second command installs optional tools for the examples and for inspecting HDF5 files.

```bash
sudo apt update
sudo apt install build-essential cmake libhdf5-dev wget ca-certificates
sudo apt install hdf5-tools python3-numpy python3-h5py
```

Check the GPU with `nvidia-smi`. On a native Ubuntu workstation without a driver, follow the [Ubuntu driver instructions](https://ubuntu.com/server/docs/how-to/graphics/install-nvidia-drivers/). For a standard desktop installation, run `sudo apt install ubuntu-drivers-common` and `sudo ubuntu-drivers install`, then reboot. Under [WSL 2](https://docs.nvidia.com/cuda/wsl-user-guide/index.html), use the Windows NVIDIA driver and skip the Linux driver installation.

If `nvcc --version` already reports a toolkit compatible with your GPU and host compiler, proceed to the build. Otherwise, the following commands install CUDA 12.6 from the [NVIDIA Ubuntu repository](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-installation-guide-linux/index.html). This example targets native Ubuntu 24.04 and GPUs supported by that toolkit. For other distributions or newer GPUs, select the appropriate package from [NVIDIA](https://developer.nvidia.com/cuda-downloads).

```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update
sudo apt install cuda-toolkit-12-6
export PATH="/usr/local/cuda-12.6/bin:$PATH"
```

On a cluster, load the compiler, CUDA, CMake and HDF5 modules provided by the site. Check the tools in the same shell that will run CMake.

```bash
cmake --version
g++ --version
nvcc --version
h5cc -show
nvidia-smi --query-gpu=name,compute_cap --format=csv
```

## Build

Start in `MultiscaleFlow-X/LBMRW` and use Bash for the commands below. Each program has its own `CMakeLists.txt` and uses the adjacent `src` directory. Keep the four directories together. There is no top level CMake project or install step.

Set `ARCH` to the GPU compute capability without the decimal point. For example, use `86` for an RTX 3060 or A40 and `89` for an L40. The project defaults to `86;89` if the architecture flag is omitted. Select the architecture of the machines that will run the executable.

```bash
export LBMRW="$PWD"
ARCH=86
H5_PREFIX=/usr

for case_dir in testMicroplastics testQSGS test3Dporous
do
    cmake -S "$LBMRW/$case_dir" -B "$LBMRW/build/$case_dir" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
        -DFPT_HDF5_ROOT="$H5_PREFIX" || break
    cmake --build "$LBMRW/build/$case_dir" --parallel 4 || break
done

DISKS="$LBMRW/build/testMicroplastics/cuda_fpt_residence"
QSGS="$LBMRW/build/testQSGS/cuda_qsgs_fpt"
SPHERES="$LBMRW/build/test3Dporous/cuda_fpt_residence_3d"

"$DISKS" --features
"$QSGS" --features
"$SPHERES" --features
```

The last three commands print the features compiled into each executable and exit before allocating GPU memory. Keep these shell variables for the examples below. To build only one program, put just its directory name after `in` in the loop.

`H5_PREFIX=/usr` matches Ubuntu's `libhdf5-dev` layout. For a local HDF5 build, use its installation prefix, such as `/opt/hdf5`. CMake checks that the headers and both shared libraries link together. Omitting `-DFPT_HDF5_ROOT` allows discovery through `HDF5_ROOT`, `h5cc` or `h5pcc` and CMake's HDF5 module.

## Short examples

Use a new working directory for each run. The programs create files in the current directory and can overwrite files with the same prefix. The following Bash commands create two small geometries, a pair of disks and a single sphere. These examples check the flow solver, particle tracking and file output. They use shorter travel distances than the research cases.

```bash
unset FPT_RESUME_DIR FPT_RESUME_CHECK_ONLY FPT3D_FLOW_ONLY FPT3D_OUTLET_SCHEME
unset FPT_FLOW_OUTPUT_STEPS FPT_PARTICLE_OUTPUT_STEPS
work=$(mktemp -d "$HOME/lbmrw-demo.XXXXXX")
cd "$work"
python3 - <<'PY'
import h5py
import numpy as np

y, x = np.indices((24, 48))
solid = (x - 12)**2 + (y - 12)**2 <= 5**2
solid |= (x - 35)**2 + (y - 12)**2 <= 5**2
with h5py.File("two_disks.h5", "w") as f:
    f["SolidPoreData"] = np.column_stack(
        (x.ravel(), y.ravel(), solid.ravel())
    ).astype("int32")

z, y, x = np.indices((16, 16, 32))
solid = (x - 16)**2 + (y - 8)**2 + (z - 8)**2 <= 4**2
with h5py.File("one_sphere.h5", "w") as f:
    f["grid_data"] = solid.astype("uint8")
PY
```

The examples stop after at most 8,000 particle steps. Exit code `3` means that the prescribed limit was reached and the final records were saved. The commands below accept this status for these short runs only.

```bash
"$DISKS" two_disks.h5 0.1 0.0001 1000 0.001 0.0001 8000 disks \
    16 8 0 256 500 0 0 100000 10 || [ "$?" -eq 3 ]

"$SPHERES" one_sphere.h5 0.1 0.0001 1000 0.001 0.0001 8000 sphere \
    16 8 0 256 500 0 0 100000 8 || [ "$?" -eq 3 ]

tail -n 1 disks_flow_progress.csv
tail -n 1 sphere_flow_progress.csv
cat disks_residence_summary.csv sphere_residence_summary.csv
```

In each final flow row, `converged` and `is_final` should both be 1. Each transport summary should give `injected = 50500` and `right_exit + left_loss + pending = injected`. With particles still pending, `D_L_complete_m2_s` is `nan`. See [Output and interpretation](#output-and-interpretation) before using a dispersion estimate.

## Command line and units

All three executables take eight required arguments followed by nine optional arguments in the same order. To set a later argument, supply every preceding one.

```text
PROGRAM geometry.h5 nu_lattice Dm_lattice Pe lt_s_per_step Clength_m_per_lu
        max_tracking_steps output_prefix
        [inlet_buffer outlet_buffer device threads batch_steps
         trim_left trim_right flow_max_steps char_length_lu]
```

| Position | Argument | Meaning and default |
| --- | --- | --- |
| 1 | `geometry.h5` | Input file. See the geometry formats below. |
| 2 | `nu_lattice` | Kinematic viscosity in lattice units. |
| 3 | `Dm_lattice` | Molecular diffusivity in lattice units. |
| 4 | `Pe` | Péclet number based on inlet velocity and the reference length. |
| 5 | `lt_s_per_step` | Seconds per unit of lattice time, denoted by `lt`. |
| 6 | `Clength_m_per_lu` | Lattice spacing in metres, denoted by `dx`. |
| 7 | `max_tracking_steps` | Limit on particle integration steps. Use `0` to let the stopping rule determine the duration. |
| 8 | `output_prefix` | File stem such as `fpt`. Use a separate directory for each case. |
| 9–10 | `inlet_buffer`, `outlet_buffer` | Clear fluid layers added along x after trimming. Defaults are `50 10`. Tracking requires at least 11 inlet layers. |
| 11 | `device` | Logical CUDA device index, default `0`. With one visible GPU use `0`. |
| 12 | `threads` | CUDA threads per block, default `256`. Choose a multiple of 32 within the device limit. |
| 13 | `batch_steps` | Maximum tracking steps per host update, default `10000`. |
| 14–15 | `trim_left`, `trim_right` | Columns or planes removed along x. Defaults are `5 5` in 2D and `0 0` in 3D. Use `0 0` for an already cropped core. |
| 16 | `flow_max_steps` | Maximum number of lattice Boltzmann iterations, default `5000000`. |
| 17 | `char_length_lu` | Reference length for `Pe` in lattice spacings, default `20`. The prepared QSGS geometries require `40`. |

The inlet velocity is calculated from `Pe`. The conversion factors must be consistent with the lattice viscosity and diffusivity.

```text
u_in_lattice = Pe * Dm_lattice / char_length_lu
u_in [m/s]   = u_in_lattice * dx / lt
nu   [m²/s]  = nu_lattice * dx² / lt
Dm   [m²/s]  = Dm_lattice * dx² / lt
Lc   [m]     = char_length_lu * dx
Lx   [m]     = core_Nx * dx
```

`Lc` sets the inlet velocity. `Lx` is the distance across the trimmed core and excludes both buffers. The three `Pe = 100` examples below use `Lc = 2 mm`, `nu = 10^-6 m²/s` and `Dm = 10^-9 m²/s`. Halving the lattice spacing at fixed lattice viscosity divides `lt` by four and doubles the number of nodes per reference length.

## Geometry formats and runs

Download the [geometry archives for v1.0.0](https://github.com/JJWang2020/MultiscaleFlow-X/releases/tag/v1.0.0). Extract them from the `LBMRW/` directory so that the input files appear under `geometries/`. You can download just the geometry family required by your run.

```bash
# Run from LBMRW/
release=https://github.com/JJWang2020/MultiscaleFlow-X/releases/download/v1.0.0
for group in cylinder-arrays qsgs sphere-packings validation
do
    file="lbmrw-$group.tar.gz"
    curl -fLO "$release/$file" || break
    tar -xzf "$file" || break
done
```

The release includes SHA-256 checksums for both the archives and the individual HDF5 files.

After extraction, `geometries/` contains 269 HDF5 files. The original filenames and datasets are preserved. Use the paths below to select a geometry family and grid.

| Directory under `geometries/` | Files | Contents |
| --- | ---: | --- |
| `cylinder_arrays/refined_840` | 75 | 840 × 840 cylinder arrays at porosities 0.481, 0.596 and 0.648. Each porosity has one ordered array and eight realizations at each of three nonzero disorder levels. |
| `cylinder_arrays/original_420` | 75 | Original cylinder arrays with the same porosity and disorder labels. The files include five extra columns on each side of the 420 × 420 core. |
| [cylinder_arrays/long_10Lx](geometries/cylinder_arrays/long_10Lx/) | 75 | Stitched 4200 × 420 cores for the long-domain calculations. |
| `qsgs/core_800` | 15 | 800 × 800 cores at five porosities (0.45–0.65), with realizations in `S1`, `S2` and `S3`. |
| `qsgs/core_1600` | 5 | Larger 1600 × 1600 cores at the same five porosities, under `S1`. |
| `qsgs/source_400` | 15 | Original 400 × 400 masks for the 800 × 800 cores. Use `core_800` or `core_1600` with the current QSGS executable. |
| `sphere_packings/packing_touch` | 3 | Touching sphere packings at nominal porosities 0.40, 0.50 and 0.60. |
| `sphere_packings/earlier_packings` | 3 | Earlier sphere packings with labels 0.48, 0.60 and 0.65. |
| `validation/cylinder_grid_sensitivity` | 3 | Archived 420, 840 and 1260 grid inputs for the separate flow validation. The 1680 × 1680 geometry reported in the supplementary material was unavailable in the local archive. |

Run the commands below in Bash with the executable paths defined in [Build](#build). Use a fresh working directory for each run.

```bash
DATA="$LBMRW/geometries"
unset FPT_RESUME_DIR FPT_RESUME_CHECK_ONLY QSGS_CHECK_ONLY FPT3D_FLOW_ONLY
```

### 1. Cylinder arrays in 2D

The dataset `/SolidPoreData` contains one integer triple `(x, y, mark)` for every lattice site. Its shape is `(N, 3)` or `(3, N)`, with `N = Nx * Ny`. Coordinates start at zero. Use `0` for fluid and `1` for solid. The reader infers the dimensions from the largest coordinates and rejects missing or repeated sites.

For a refined 840 × 840 core with no buffer columns in the input, keep all columns and add 50 upstream and 10 downstream. The resulting flow grid is 900 × 840.

```bash
"$DISKS" "$DATA/cylinder_arrays/refined_840/Porosity0.481/Iv0.026/S1_P0.481_Iv0.026.h5" \
    0.0833 0.0000833 100 0.00020825 0.00005 0 array100 \
    50 10 0 256 10000 0 0 5000000 40
```

Only this driver can restart a saved particle calculation. The restart reader is specific to `Pe = 1`, `nu_lattice = 0.167` and `Dm_lattice = 0.000167` with the physical viscosity and diffusivity given above. Use the original input, conversion factors, geometry settings and filename prefix. From a new directory, set `FPT_RESUME_DIR` to the directory containing the converged flow and particle frames. Run the original command with `FPT_RESUME_CHECK_ONLY=1` to validate the files, then unset that flag and rerun to continue. A positive step limit must exceed the saved global step. The quiet intervals restart at the checkpoint.

### 2. Complex 2D media generated by QSGS

Use the same `/SolidPoreData` layout. The QSGS driver expects a square 800 × 800 or 1600 × 1600 core. Each cell in the source mask must occupy a uniform 2 × 2 block. A connected pore path must span the core from left to right through shared cell faces, with periodicity in y.

**Supply all 17 arguments.** The common 2D defaults would remove five columns at each end and use a reference length of 20. QSGS checks for zero trimming, `dx = 0.00005 m` and a reference length of 40 lattice spacings.

The reader also checks the following single value HDF5 datasets at the file root. Store the counts and flags as integers.

| Dataset | 800 × 800 core | 1600 × 1600 core |
| --- | --- | --- |
| `Nx`, `Ny` | 800 each | 1600 each |
| `source_Nx`, `source_Ny` | 400 each | 800 each |
| `refinement_factor`, `contains_buffers` | 2, 0 | 2, 0 |
| `core_length_m`, `core_height_m` | 0.04 each | 0.08 each |
| `Clength_m_per_lu`, `Pe_reference_length_lu` | 0.00005, 40 | 0.00005, 40 |
| `Porosity` | Fluid fraction of the mask | Fluid fraction of the mask |
| `domain_scale_factor` | Optional | 2 |
| `baseline_core_Nx`, `baseline_core_Ny` | Optional | 800 each |

The basename must follow the pattern shown below. The two decimal fractions after `_p` and `_vs` give the porosity and solid fraction. They must sum to one and agree with the mask. Check the input before committing GPU time.

```bash
mask="$DATA/qsgs/core_800/S1/2d_porousMedia_QSGS_periodic_smooth_p0.5500_vs0.4500.h5"
qargs=("$mask" 0.0833 0.0000833 100 0.00020825 0.00005 0 qsgs100
       50 10 0 256 10000 0 0 5000000 40)
QSGS_EXPECTED_CORE_NX=800 QSGS_CHECK_ONLY=1 "$QSGS" "${qargs[@]}"
```

After `GEOMETRY CHECK PASSED`, run the same case with tracking enabled.

```bash
QSGS_EXPECTED_CORE_NX=800 "$QSGS" "${qargs[@]}"
```

For a larger core change `800` to `1600` in both commands and replace `core_800` with `core_1600` in the path to `mask` before defining `qargs`. Both sizes use the same lattice spacing. The QSGS driver always starts a fresh pulse and rejects restart requests.

### 3. Sphere packings in 3D

The [3D reader](src/Geometry3D.h) accepts any of the following HDF5 datasets. The dimensions below follow the order seen by h5py.

| Dataset | Layout | Labels |
| --- | --- | --- |
| `/grid_data` | `uint8` array `(Nz, Ny, Nx)` | 0 pore, 1 solid |
| `/t0/channel0` | `uint8` array `(Nz, Ny, Nx)` | 2 pore, 1 solid |
| `/SolidPore3D` | `int32` records `(x, y, z, mark)` in `(N, 4)` or `(4, N)` | One record per solid voxel with mark 1. Append exactly one final extent record `(Nx-1, Ny-1, Nz-1, 0)`. |

Coordinates start at zero. If the sparse and dense representations coexist, the reader compares them voxel by voxel. It prefers `/t0/channel0` when both dense datasets exist. The pore space must connect the inlet and outlet through shared voxel faces with periodic boundaries in y and z.

The example below uses pressure reconstruction by nonequilibrium extrapolation (NEE), as in the sphere packing runs. First, an optional flow calculation checks convergence without injecting particles.

```bash
sargs=("$DATA/sphere_packings/packing_touch/porous_phi_0p50.h5" 0.0833 0.0000833 100 0.000833 0.0001 0
       sphere100 50 10 0 256 10000 0 0 5000000 20)
FPT3D_FLOW_ONLY=1 FPT3D_OUTLET_SCHEME=nee_pressure "$SPHERES" "${sargs[@]}"
```

The full run recomputes the flow and replaces any flow files with the same prefix. Use a separate directory to retain the first calculation.

```bash
FPT3D_OUTLET_SCHEME=nee_pressure "$SPHERES" "${sargs[@]}"
```

The default `FPT3D_OUTLET_SCHEME=auto` selects `local_density` for `Pe < 3000` and `nee_pressure` for `Pe >= 3000`. The 3D driver requires `0 < u_in_lattice < 0.1`. Check the maximum local velocity as well, particularly in narrow throats.

## Flow convergence and particle release

The flow solver checks the relative velocity residual against `1e-7`. It also samples permeability every 100 flow steps and requires five consecutive relative changes below `1e-3`. Tracking starts only when both conditions hold. A final flow file can also be written after the iteration limit is reached, so check `converged` in the flow progress file.

With the velocity field fixed, the driver releases a pulse at `x = inlet_buffer - 11`. With the default buffer the release position is `x = 39` and the porous core begins at `x = 50`. The driver samples transverse lattice positions uniformly along a line in 2D or across a plane in 3D. The random seed is `20261101`.

| Péclet number | Particles released | Default steps between particle frames |
| --- | ---: | ---: |
| `Pe <= 1` | 60,000 | 30,000,000 |
| `1 < Pe <= 10` | 55,000 | 200,000 |
| `10 < Pe <= 100` | 50,500 | 50,000 |
| `Pe > 100` | 50,500 | 10,000 |

The random walk uses a fixed time increment for each flow field. With `vmax` equal to the largest absolute velocity component at any fluid node, the increment in lattice time is `min(1, 0.2/vmax, 0.04/(2*Dm_lattice))`. The physical time per particle step is `dt_lattice * lt`.

### Output frequency and stopping rules

- `FPT_FLOW_OUTPUT_STEPS` defaults to 50,000 below `Pe = 1000` and 200,000 otherwise. In 2D this sets the interval between flow frames. In 3D it sets the progress reporting interval. The 3D solver writes full fields only at the initial and final steps.
- `FPT_PARTICLE_OUTPUT_STEPS` overrides the particle frame interval in the table. Both interval variables take positive integers.
- For `Pe > 1`, tracking stops when all particles have exited or when the pending fraction stays at or below 0.1% for five frame intervals or 0.5% for ten intervals without a new downstream exit. Each new downstream exit resets the corresponding clock. **Changing the particle frame interval also changes the observation time used by this rule.**
- For `Pe <= 1`, the driver waits for at least 30,000 downstream exits and then requires 30 million steps without another downstream exit. If the required number of exits is unreachable, set a positive step limit.
- A positive `max_tracking_steps` limits either rule. Reaching this limit first gives `emergency_cap_censored` and exit code `3`.

For diagnostic runs, the QSGS and 3D drivers support `QSGS_FLOW_DIAG_STEPS` and `FPT3D_FLOW_DIAG_STEPS` (default 1000). The corresponding `QSGS_FLOW_DIAG_STAGES` and `FPT3D_FLOW_DIAG_STAGES` flags enable checks at individual flow stages (default 1). Set `QSGS_CUDA_SYNC=1` or `FPT3D_CUDA_SYNC=1` to synchronize after each kernel when locating a CUDA error.

## Output and interpretation

For `output_prefix = fpt`, start with `fpt_residence_summary.csv`. Check `status`, `right_exit`, `left_loss` and `pending` before interpreting the time moments.

| File | Contents |
| --- | --- |
| `fpt_flow_progress.csv` | Iteration, physical time, velocity residual, permeability, relative change and convergence flag. |
| `fpt_tracking_progress.csv` | Exit counts, pending fraction, elapsed quiet intervals in steps and stop reason. |
| `fpt_flow_step_*.h5` | Velocity, density, solid mask, dimensions and unit conversions. `Velocity_0` stores consecutive x, y, z components in lattice units, with x varying fastest across sites. |
| `fpt_particles_step_*.h5` | Particle IDs, coordinates, exit flags, clocks and reflection state. |
| `fpt_residence_times.csv` | One row per injected particle, including losses and particles still in the domain. |
| `fpt_residence_summary.csv` | Counts, time moments, dispersion estimates and the final particle filename. |
| `fpt_metadata.txt` | Geometry, units, release position, time definitions and stopping conditions. |

Final HDF5 frames use `_final_step_` in place of `_step_`. The particle CSV uses `right_exit` for the first crossing of the downstream core face, `left_loss` for escape through the upstream end of the full domain, and `right_censored` for a particle still present when tracking stops. The corresponding HDF5 `exit_type` codes are 1, 2 and 0.

### Which time enters the dispersion estimate?

**Elapsed first passage time** (`FPT_elapsed_s`) starts at the first entry into the core and ends at the first downstream crossing. It includes time spent back in the inlet buffer after entry. **Core occupation time** (`core_occupation_s`) accumulates only the time inside the porous core. For example, a particle that spends 8 s inside the core and 2 s back in the buffer after first entry has an elapsed passage time of 10 s and an occupation time of 8 s.

The built-in summary uses elapsed first passage times for `right_exit` records. For a core length `Lx` in metres and elapsed times `T` in seconds, it calculates the apparent longitudinal dispersion coefficient as

```text
D_L = Lx² * sample_variance(T) / (2 * mean(T)³)
```

The variance uses `n - 1` in the denominator. The CSV reports `mean_T_lattice` and `var_T_lattice` in lattice units. Multiply them by `lt` and `lt²`, respectively, before using the expression above. To analyse core occupation instead, select `right_exit` rows and recompute the moments from `core_occupation_s`.

`D_L_provisional_m2_s` uses the available downstream crossings. `D_L_complete_m2_s` is populated only when `pending = 0`. Both estimates require at least two successful passages and a positive mean. A run that stops under a quiet interval rule can return zero with particles still pending.

## Troubleshooting

The short examples were also run under Ubuntu 22.04 on WSL 2 with an RTX 3060, CMake 3.31.6 and CUDA 11.5. That setup needed the GCC 10 C++ headers for `nvcc` and a shared CUDA runtime. If an older `nvlink` fails on an empty `librt.a` on x86-64 Ubuntu, check that `/usr/lib/x86_64-linux-gnu/librt.so.1` exists, then add `-DCMAKE_CUDA_RUNTIME_LIBRARY=Shared` and `-DCUDAToolkit_rt_LIBRARY:FILEPATH=/usr/lib/x86_64-linux-gnu/librt.so.1` to the configure command.


| Symptom | What to check |
| --- | --- |
| CMake reports a missing project file | Configure a driver directory with `-S`. If the shared source is elsewhere, point `-DLBMRW_ROOT` to the directory containing `src`. |
| `Unsupported gpu architecture` | Compare `nvcc --list-gpu-code` with the target GPU. Set `CMAKE_CUDA_ARCHITECTURES` explicitly and use a toolkit that supports that GPU. |
| `nvcc` fails inside a C++ standard library header | Check the CUDA and host compiler versions. Set `CC`, `CXX` and `CUDAHOSTCXX` to a compatible compiler pair before configuring a new build directory. |
| HDF5 compile or link check fails | Inspect the include and library paths printed by CMake. Check for `hdf5.h`, `hdf5_hl.h`, `libhdf5.so` and `libhdf5_hl.so` under one prefix. |
| QSGS geometry check fails | Inspect the dataset names with `h5dump -H`. Check the basename, mask porosity, replication, trimming, physical units and reference length. |
| No particle output | Check the last flow row, the flow iteration limit and the run log. Verify that `QSGS_CHECK_ONLY` and `FPT3D_FLOW_ONLY` are unset for a full run. |

The drivers return `1` for a caught exception and `2` for missing arguments. The return code is `0` on normal completion, including a successful geometry check or a run limited to the flow solver.

## License

Copyright © 2026 Jiangjiang Wang and Sergio Torres. The source code, documentation and research geometries are distributed under the [Creative Commons Attribution 4.0 International license](../LICENSE).
