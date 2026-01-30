import numpy as np
import matplotlib.pyplot as plt
from core.battery_model import BatteryModel
from core.ode_solver import BatterySimulation
import os

def run_generalization_study():
    print("Running Generalization Study (P7): Smartphone vs Tablet vs Smartwatch...")
    
    # Device Definitions
    devices = [
        {
            "name": "Smartphone (Standard)",
            "capacity_mah": 3350,
            "idle_current": 0.01,
            "usage_current": 1.5, # Moderate usage
            "color": "blue"
        },
        {
            "name": "Tablet (High Capacity)",
            "capacity_mah": 10000,
            "idle_current": 0.03, # Higher standby
            "usage_current": 4.0, # Large screen/CPU
            "color": "green"
        },
        {
            "name": "Smartwatch (Miniature)",
            "capacity_mah": 300,
            "idle_current": 0.002,
            "usage_current": 0.1, # Low power components
            "color": "red"
        }
    ]
    
    plt.figure(figsize=(10, 6))
    
    for dev in devices:
        # Create a modified model for the device
        # We assume the same cell chemistry (Panasonic 18650PF characteristics) 
        # but scaled by capacity.
        model = BatteryModel()
        # Scale capacity (reference is 3350mAh)
        scale = dev['capacity_mah'] / 3350.0
        model.capacity_coulomb *= scale
        
        sim = BatterySimulation(model)
        
        def current_f(t): return dev['usage_current']
        def temp_f(t): return 25.0
        
        res = sim.run_simulation((0, 360000), [1.0, 0.0], current_f, temp_f)
        
        plt.plot(res['t']/3600, res['soc'], color=dev['color'], label=dev['name'], linewidth=2)
        
        tte_h = res['tte']/3600 if res['tte'] else (res['t'][-1]/3600)
        print(f"{dev['name']}: Capacity = {dev['capacity_mah']}mAh, Usage = {dev['usage_current']}A, TTE = {tte_h:.2f}h")

    plt.axhline(y=0, color='black', linestyle='--', alpha=0.3)
    plt.xlabel("Time (hours)")
    plt.ylabel("SOC")
    plt.title("Generalization: Battery Decay Across Different Portable Devices")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/p7_generalization_study.png")
    print("Generalization study plot saved to results/p7_generalization_study.png")

if __name__ == "__main__":
    run_generalization_study()
