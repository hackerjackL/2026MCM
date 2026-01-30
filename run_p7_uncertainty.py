import numpy as np
import matplotlib.pyplot as plt
from core.battery_model import BatteryModel
from core.ode_solver import BatterySimulation
import os

def run_uncertainty_quantification():
    print("Running Monte Carlo Uncertainty Quantification (P7)...")
    
    num_samples = 50
    tte_samples = []
    
    # Baseline scenario: Heavy Gaming
    def current_f(t): return 2.2
    def temp_f(t): return 25.0
    
    np.random.seed(42)
    
    for i in range(num_samples):
        # Vary capacity by +/- 5%
        capacity_var = 1.0 + np.random.normal(0, 0.03)
        # Vary Peukert k slightly
        k_var = 1.0 + np.random.normal(0, 0.01)
        
        model = BatteryModel()
        model.capacity_coulomb *= capacity_var
        model.peukert_k *= k_var
        
        sim = BatterySimulation(model)
        tte = sim.predict_tte(1.0, current_f, temp_f)
        tte_samples.append(tte / 3600)
        
        if (i+1) % 10 == 0:
            print(f"Sample {i+1}/{num_samples} complete...")

    # Plotting Histogram
    plt.figure(figsize=(10, 6))
    plt.hist(tte_samples, bins=15, color='skyblue', edgecolor='black', alpha=0.7)
    plt.axvline(np.mean(tte_samples), color='red', linestyle='dashed', linewidth=2, label=f'Mean: {np.mean(tte_samples):.2f}h')
    
    plt.xlabel("TTE (hours)")
    plt.ylabel("Frequency")
    plt.title("TTE Probability Distribution (Monte Carlo Simulation)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/p7_tte_uncertainty.png")
    
    print(f"\nUncertainty Results: Mean TTE = {np.mean(tte_samples):.2f}h, Std Dev = {np.std(tte_samples):.2f}h")
    print("Uncertainty plot saved to results/p7_tte_uncertainty.png")

if __name__ == "__main__":
    run_uncertainty_quantification()
