# 2026 MCM Problem A: Smart Battery Modeling - Reproduction Guide

## 🚀 Quick Start (One-Click Reproduction)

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

### 4. Run Full Validation Suite
Execute the comprehensive validation and optimization experiments:
```bash
# Multi-scenario validation (GPS, Background, Streaming, etc.)
python run_p7_comprehensive.py

# Advanced Analysis (Aging, Uncertainty, Strategy, Generalization)
python run_p7_aging_impact.py
python run_p7_uncertainty.py
python run_p7_saving_strategy.py
python run_p7_generalization.py

# Export all data to CSV
python scripts/export_all_results.py
```
*Output*: Final consolidated data in `results/final_experiment_results.csv`.

---

## 📂 Project Structure
```
.
├── core/
│   ├── battery_model.py   # ECM + ODE Physics Engine (Includes Throttling & SoH)
│   └── ode_solver.py      # High-precision LSODA Solver
├── modules/
│   └── power_components.py # Hardware Modules (Screen, CPU, GPS, etc.)
├── ai/
│   └── pinn_model.py      # Physics-Informed Neural Network Logic
├── scripts/
│   ├── preprocess.py      # Data identification from Panasonic MAT files
│   └── export_all_results.py # Final CSV consolidation
├── results/               # All Plots (PNG), Audit Logs (TXT), and CSVs
├── 2026_MCM_Problem_A_Executive_Summary.md # Summary Sheet
└── requirements.txt       # Pinned library versions
```

## ⚠️ Collaboration Rules
1. **Never commit large data files** to Git. Use the shared drive link for `data/raw/`.
2. **Always run from root**: Do not `cd scripts` before running. Use `python scripts/xxx.py`.
3. **Reproducibility Check**: Before pushing code, ensure `preprocess.py` produces the exact same MD5 hash.
