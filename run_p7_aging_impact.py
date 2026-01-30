import numpy as np
import matplotlib.pyplot as plt
from core.battery_model import BatteryModel
from core.ode_solver import BatterySimulation
from modules.power_components import PowerManager, ScreenModule, CPUModule, NetworkModule
import os

def run_aging_impact():
    print("Running Battery Aging (SoH) Impact Simulation (P7)...")
    
    soh_levels = [1.0, 0.9, 0.8]
    colors = ['green', 'orange', 'red']
    labels = ['New (100% SoH)', 'Light Aging (90% SoH)', 'Heavy Aging (80% SoH)']
    
    # Moderate usage scenario
    def current_f(t): return 1.5
    def temp_f(t): return 25.0
    
    plt.figure(figsize=(10, 6))
    results = []

    for soh, color, label in zip(soh_levels, colors, labels):
        model = BatteryModel(soh=soh)
        sim = BatterySimulation(model)
        
        res = sim.run_simulation((0, 15000), [1.0, 0.0], current_f, temp_f)
        
        plt.plot(res['t']/3600, res['soc'], color=color, label=label, linewidth=2)
        
        tte_h = res['tte']/3600 if res['tte'] else 0.0
        results.append(f"{label}: TTE = {tte_h:.2f} hours")

    plt.axhline(y=0, color='black', linestyle='--', alpha=0.3)
    plt.xlabel("Time (hours)")
    plt.ylabel("SOC")
    plt.title("Impact of Battery Aging (SoH) on TTE")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/p7_aging_impact.png")
    
    print("\n--- Aging Simulation Results ---")
    for r in results:
        print(r)
    print("Aging impact plot saved to results/p7_aging_impact.png")

if __name__ == "__main__":
    run_aging_impact()
