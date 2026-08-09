# Airport Landside QUBO-Inspired Dispatch Framework

Code and reproducibility package for:

**A QUBO-Inspired Computational Framework for Airport Landside Bottleneck Diagnosis and Dynamic Dispatch Optimization**

The repository implements a computational workflow for airport landside traffic-center analysis. It covers peak-period demand construction, passenger-vehicle-facility-road state propagation, bottleneck diagnosis, finite-action MPC dispatch, QUBO-inspired simulated annealing dispatch, robustness tests, and article figure generation.

## Repository Structure

```text
.
├── 01_prepare_inputs.py
├── 02_demand_generator.py
├── 03_state.py
├── 04_queue_network.py
├── 05_mpc_optimizer.py
├── 06_qubo_solver.py
├── 07_robustness.py
├── 08_bottleneck_analysis.py
├── generate_article_figures.py
├── run_pipeline.py
├── sj/
│   ├── airport_core_compare.csv
│   └── figures/
│       └── small processed topology and facility CSV files
├── outputs/
│   └── generated experiment outputs
└── figures/
    └── generated article figures
```

## Main Modules

- `01_prepare_inputs.py`: prepares airport-scale, facility, and topology inputs.
- `02_demand_generator.py`: constructs three-hour peak-period demand profiles.
- `03_state.py`: defines the passenger, vehicle, berth, storage, and road state model.
- `04_queue_network.py`: runs the no-dispatch baseline queue-network simulation.
- `05_mpc_optimizer.py`: runs finite-action rolling-horizon MPC dispatch.
- `06_qubo_solver.py`: runs QUBO-inspired simulated annealing dispatch.
- `07_robustness.py`: evaluates demand, supply, service, road-capacity, modal-share, and random-noise perturbations.
- `08_bottleneck_analysis.py`: computes bottleneck frequency, severity, shadow-price leverage, CSI, and standard traffic metrics.
- `generate_article_figures.py`: regenerates the manuscript figures from `outputs/`.

## Data Included

This package includes only lightweight processed input CSV files needed to run the scripts. Large raw map files, including `.osm.pbf`, shapefile archives, and original large zip files, are not included because they are not suitable for a normal GitHub repository.

The road-network inputs were derived from public OpenStreetMap/Geofabrik extracts. Airport throughput and facility inputs are represented as processed CSV/JSON-compatible assumptions in the included files.

## Installation

Python 3.10 or later is recommended.

```bash
pip install -r requirements.txt
```

The simulation scripts use only the Python standard library. `numpy` and `matplotlib` are required for figure generation.

## Reproducing the Workflow

To rerun the whole pipeline:

```bash
python run_pipeline.py
```

To run modules manually:

```bash
python 01_prepare_inputs.py
python 02_demand_generator.py
python 03_state.py
python 04_queue_network.py
python 05_mpc_optimizer.py
python 06_qubo_solver.py
python 07_robustness.py
python 08_bottleneck_analysis.py
python generate_article_figures.py
```

`07_robustness.py` may take longer than the other modules because it runs Monte Carlo perturbation experiments and repeatedly calls dispatch solvers.

## Outputs

The `outputs/` directory contains CSV and JSON results used by the article. The `figures/` directory contains PNG/PDF figure files generated from these outputs.

Key result files include:

- `04_queue_summary.csv`: no-dispatch baseline summaries.
- `05_mpc_summary.csv`: MPC dispatch summaries.
- `06_qubo_summary.csv`: QUBO-inspired simulated annealing summaries.
- `07_robustness_oat.csv`: one-factor-at-a-time robustness results.
- `07_robustness_monte_carlo.csv`: Monte Carlo robustness results.
- `08_bottleneck_frequency.csv`: bottleneck frequency and severity results.
- `08_csi_summary.csv`: composite congestion severity and criticality summaries.

## License

A license file is not included. Add an open-source license before publishing the repository if public reuse is intended.
