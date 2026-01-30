import numpy as np
import matplotlib.pyplot as plt
from core.battery_model import BatteryModel
from core.ode_solver import BatterySimulation
from modules.power_components import PowerManager, ScreenModule, CPUModule, NetworkModule
import os

def run_sobol_sensitivity():
    print("Running Sobol-style Sensitivity Analysis (P7)...")
    
    model = BatteryModel()
    sim = BatterySimulation(model)
    
    # Baseline: Mixed Usage
    # Factors to vary: Brightness, CPU Load, Signal Strength
    factors = {
        'Brightness': np.linspace(0.1, 1.0, 5),
        'CPU Load': np.linspace(0.1, 0.9, 5),
        'Signal Strength': np.linspace(-110, -60, 5)
    }
    
    results = {k: [] for k in factors.keys()}
    
    # Base configuration
    def get_base_pm():
        pm = PowerManager()
        pm.add_module(ScreenModule(brightness_level=0.5))
        pm.add_module(CPUModule(load=0.4))
        pm.add_module(NetworkModule(signal_strength=-85))
        for m in pm.modules.values(): m.active = True
        return pm

    # 1. Vary Brightness
    for val in factors['Brightness']:
        pm = get_base_pm()
        pm.modules['Screen'].brightness = val
        tte = sim.predict_tte(1.0, lambda t: pm.get_total_current(t), lambda t: 25.0)
        results['Brightness'].append(tte/3600)

    # 2. Vary CPU Load
    for val in factors['CPU Load']:
        pm = get_base_pm()
        pm.modules['CPU'].load = val
        tte = sim.predict_tte(1.0, lambda t: pm.get_total_current(t), lambda t: 25.0)
        results['CPU Load'].append(tte/3600)

    # 3. Vary Signal Strength
    for val in factors['Signal Strength']:
        pm = get_base_pm()
        pm.modules['Network'].signal_strength = val
        tte = sim.predict_tte(1.0, lambda t: pm.get_total_current(t), lambda t: 25.0)
        results['Signal Strength'].append(tte/3600)

    # Visualization
    plt.figure(figsize=(10, 6))
    for k, v in results.items():
        # Normalize x-axis to 0-1 for comparison
        x = np.linspace(0, 1, len(v))
        plt.plot(x, v, marker='o', label=k)

    plt.xlabel("Factor Level (Min to Max)")
    plt.ylabel("TTE (hours)")
    plt.title("Sensitivity Analysis: Impact of Factors on TTE")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.savefig("results/p7_sensitivity_analysis.png")
    plt.close() # Ensure file is closed
    print("Sensitivity plot saved to results/p7_sensitivity_analysis.png")

if __name__ == "__main__":
    run_sobol_sensitivity()
