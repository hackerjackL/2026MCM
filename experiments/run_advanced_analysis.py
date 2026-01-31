import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import json
from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol

# Set project root for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.torch_engine.battery_system import BatterySystem
from core.utils import load_config

def run_advanced_analysis():
    print("Starting Advanced Battery System Analysis (Sobol Global Sensitivity)...")
    
    config = load_config("config/config.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load preprocessed parameters
    params_path = "data/processed/params_2d_lookup.json"
    if not os.path.exists(params_path):
        print(f"Error: {params_path} not found. Run preprocessing first.")
        return
    
    with open(params_path, "r") as f:
        params_data = json.load(f)

    system = BatterySystem(params_data, config).to(device)

    # 1. Define Problem for Sobol Sensitivity
    # Parameters: Brightness, CPU Load, Signal strength, Temp Ambient, Cycle Count
    problem = {
        'num_vars': 5,
        'names': ['brightness', 'cpu_load', 'signal_dbm', 'temp_amb', 'cycles'],
        'bounds': [
            [0.1, 1.0],      # Brightness
            [0.0, 0.8],      # CPU Load
            [-110.0, -60.0], # Signal (dBm)
            [-10.0, 40.0],   # Ambient Temp (C)
            [0, 1000]        # Battery Cycles
        ]
    }

    # Generate samples
    param_values = sobol_sample.sample(problem, 256) # Total samples = N * (2D + 2)
    n_samples = param_values.shape[0]
    print(f"Generated {n_samples} samples for sensitivity analysis.")

    # Convert to Torch tensors for batch processing
    brightness = torch.tensor(param_values[:, 0], dtype=torch.float32, device=device)
    cpu_load = torch.tensor(param_values[:, 1], dtype=torch.float32, device=device)
    signal_dbm = torch.tensor(param_values[:, 2], dtype=torch.float32, device=device)
    temp_amb = torch.tensor(param_values[:, 3], dtype=torch.float32, device=device)
    cycles = torch.tensor(param_values[:, 4], dtype=torch.float32, device=device)

    # Initial state: Full charge (SOC=1.0, Vp1=0, Vp2=0, T=TempAmb)
    state_init = torch.zeros((n_samples, 4), device=device)
    state_init[:, 0] = 1.0
    state_init[:, 3] = temp_amb

    # Predict TTE
    activity_params = {
        "brightness": brightness,
        "cpu_load": cpu_load,
        "signal_dbm": signal_dbm
    }
    
    print("Running batch simulations on GPU...")
    with torch.no_grad():
        tte = system.predict_tte(state_init, activity_params, temp_amb, cycles=cycles)
    
    tte_np = tte.cpu().numpy()

    # Perform Sobol Analysis
    print("Analyzing sensitivity indices...")
    Si = sobol.analyze(problem, tte_np, print_to_console=True)

    # 2. Results Visualization
    output_dir = "results/analysis"
    os.makedirs(output_dir, exist_ok=True)

    # Plot Total-Order Sensitivity
    plt.figure(figsize=(10, 6))
    indices = Si['ST']
    errors = Si['ST_conf']
    plt.bar(problem['names'], indices, yerr=errors, color='skyblue', capsize=5)
    plt.ylabel('Total-Order Sobol Index')
    plt.title('Global Sensitivity of Battery Life (TTE)')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(output_dir, "sensitivity_sobol.png"))
    print(f"Sensitivity plot saved to {output_dir}/sensitivity_sobol.png")

    # 3. Recommendation Data Generation
    # Analyze Pareto front for brightness vs battery life
    print("Generating recommendation trade-offs...")
    b_range = torch.linspace(0.1, 1.0, 50, device=device)
    temp_fixed = torch.tensor([25.0], device=device).expand(50)
    cpu_fixed = torch.tensor([0.2], device=device).expand(50)
    sig_fixed = torch.tensor([-80.0], device=device).expand(50)
    
    state_rec = torch.zeros((50, 4), device=device)
    state_rec[:, 0] = 1.0
    state_rec[:, 3] = 25.0
    
    tte_rec = system.predict_tte(state_rec, {"brightness": b_range, "cpu_load": cpu_fixed, "signal_dbm": sig_fixed}, temp_fixed)
    
    plt.figure(figsize=(8, 5))
    plt.plot(b_range.cpu().numpy() * 100, tte_rec.cpu().numpy(), 'r-o', markersize=4)
    plt.xlabel('Screen Brightness (%)')
    plt.ylabel('Predicted Battery Life (Hours)')
    plt.title('Impact of Brightness on Battery Longevity')
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, "recommendation_brightness.png"))

    # Save quantitative results
    results = {
        "sobol_indices": {
            "names": problem['names'],
            "S1": Si['S1'].tolist(),
            "ST": Si['ST'].tolist(),
            "S1_conf": Si['S1_conf'].tolist(),
            "ST_conf": Si['ST_conf'].tolist()
        },
        "recommendations": {
            "brightness_pct": (b_range.cpu().numpy() * 100).tolist(),
            "tte_hours": tte_rec.cpu().numpy().tolist()
        }
    }
    
    with open(os.path.join(output_dir, "analysis_results.json"), "w") as f:
        json.dump(results, f, indent=4)

    print("Advanced analysis complete. All results saved in results/analysis/")

if __name__ == "__main__":
    run_advanced_analysis()
