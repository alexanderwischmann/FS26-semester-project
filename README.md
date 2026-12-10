# FS26 Semester Project Alexander Wischmann

This repository contains the code and data for the FS26 semester project "Semi-analytical modeling of relativistic space-charge effects in an accelerating electron bunch".

The `python/` folder contains the notebooks and scripts used to generate the report data and figures.

## Installation

From the repository root, create and activate the environment:

```bash
conda env create -f python/environment.yml
conda activate semester-project
```

## Generate data

Run the notebooks with this environment as the kernel and `python/` as the working directory:

- `3D_solve.ipynb`: run all cells twice, with `USE_SIMPLE_SETUP = True` and `False`. This writes the PIC CSVs and snapshots under `release_data/data/`.
- `analytic_solve.ipynb`: run all cells once. This writes the single-particle, Liouville, and envelope CSVs for both setups.
- `analytic_3d_simple_plus_perturbation.ipynb`: run all cells once. This writes the simple first- and second-order perturbation CSVs.

The complex longitudinal figure also reads the supplied `release_data/data/GH200_Drift-4-open-bins.stat`.

## Generate figures

From the repository root, run:

```bash
python python/release_data/make_report_figures.py
python python/release_data/plot_pic_snapshots.py
```

These write `complex_longitudinal_rms`, `simple_longitudinal_rms`, `simple_transverse_rms`, `complex_pic_snapshots_2x3`, and `simple_pic_snapshots_2x3` as PDF and SVG files in `python/release_data/figures/`.
