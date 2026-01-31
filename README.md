# 2026 MCM Problem A: Smart Battery Modeling - Reproduction Guide

## Quick Start

To ensure consistent results across all team members, please follow these strict steps:

### 1. Environment Setup
```bash
# Create a fresh virtual environment (Recommended: Python 3.9+)
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install strictly pinned dependencies
pip install -r requirements.txt
```

### 2. Configuration & Seeds
All physical parameters and random seeds are centralized in `config/config.yaml`.
**DO NOT hardcode parameters in your scripts!**

- Global Seed: `42` (Fixed in config)
- Battery Capacity: `2900 mAh` (Panasonic 18650PF)

### 3. Data Preprocessing (Automated)
Run the preprocessing pipeline to generate the physical lookup tables:
```bash
python scripts/preprocess.py
```
*Output*: Check `results/consistency_check.log`. The MD5 checksum of `processed_params.json` MUST match the team's shared hash.

### 4. Run Winning Pipeline
```bash
python experiments/run_final_simulation.py
python scripts/export_all_results.py
```
Output goes into `results/`.

---

## Project Structure
```
.
├── core/
│   └── torch_engine/
│       ├── battery_model_torch.py   # White-box electro-thermal 2RC model (GPU)
│       ├── ekf_torch.py             # EKF (optional) for SOC/Temp estimation
│       └── power_model_torch.py     # White-box smartphone power mapping (GPU)
├── experiments/
│   └── run_final_simulation.py      # Thermal + TTE + UQ + Sobol + recommendations
├── scripts/
│   ├── preprocess.py      # Data identification from Panasonic MAT files
│   └── export_all_results.py # Final CSV consolidation
├── results/               # All Plots (PNG), Audit Logs (TXT), and CSVs
├── docs/                               # Paper docs and contest materials
└── requirements.txt       # Pinned library versions
```

## Outputs (results/)

- `thermal_coupling.png`: self-heating under sustained load
- `tte_uncertainty.png`: uncertainty histogram for TTE
- `sobol_sensitivity.png`: global sensitivity indices
- `recommendations.csv`: ranked interventions and gains
- `final_report.json`: traceable numbers for paper tables/figures
- `final_experiment_results.csv`: consolidated CSV for write-up

## Collaboration Rules
1. **Never commit large data files** to Git. Use the shared drive link for `data/raw/`.
2. **Always run from root**: Do not `cd scripts` before running. Use `python scripts/xxx.py`.
3. **Reproducibility Check**: Before pushing code, ensure `preprocess.py` produces the exact same MD5 hash.
