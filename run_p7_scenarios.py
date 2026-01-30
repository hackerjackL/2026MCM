import numpy as np
import matplotlib.pyplot as plt
from core.battery_model import BatteryModel
from core.ode_solver import BatterySimulation
from modules.power_components import PowerManager, ScreenModule, CPUModule, NetworkModule
import os

def run_full_scenario():
    print("Running Full Scenario Validation (P7)...")
    
    model = BatteryModel()
    sim = BatterySimulation(model)
    
    # Define Scenarios
    scenarios = [
        {
            "name": "Standby (Optimized)",
            "temp": 25,
            "setup": lambda pm: None, # All modules inactive
            "color": "green"
        },
        {
            "name": "Social Media (Medium Load)",
            "temp": 25,
            "setup": lambda pm: (
                setattr(pm.modules['Screen'], 'active', True),
                setattr(pm.modules['Screen'], 'brightness', 0.4),
                setattr(pm.modules['CPU'], 'active', True),
                setattr(pm.modules['CPU'], 'load', 0.3),
                setattr(pm.modules['Network'], 'active', True),
                setattr(pm.modules['Network'], 'signal_strength', -80)
            ),
            "color": "blue"
        },
        {
            "name": "Gaming (High Load + Weak Signal)",
            "temp": 15,
            "setup": lambda pm: (
                setattr(pm.modules['Screen'], 'active', True),
                setattr(pm.modules['Screen'], 'brightness', 0.9),
                setattr(pm.modules['CPU'], 'active', True),
                setattr(pm.modules['CPU'], 'load', 0.8),
                setattr(pm.modules['Network'], 'active', True),
                setattr(pm.modules['Network'], 'signal_strength', -105)
            ),
            "color": "red"
        }
    ]
    
    plt.figure(figsize=(12, 10))
    
    results_log = []

    for sc in scenarios:
        pm = PowerManager()
        pm.add_module(ScreenModule())
        pm.add_module(CPUModule())
        pm.add_module(NetworkModule())
        
        sc['setup'](pm)
        
        def current_f(t): return pm.get_total_current(t)
        def temp_f(t): return sc['temp']
        
        # Simulation
        res = sim.run_simulation((0, 36000), [1.0, 0.0], current_f, temp_f, dt=30)
        
        # Plotting
        plt.subplot(2, 1, 1)
        plt.plot(res['t']/3600, res['soc'], label=sc['name'], color=sc['color'], linewidth=2)
        
        plt.subplot(2, 1, 2)
        plt.plot(res['t']/3600, res['v_terminal'], label=sc['name'], color=sc['color'], linewidth=2)
        
        tte_h = res['tte']/3600 if res['tte'] else 10.0
        results_log.append(f"{sc['name']}: TTE = {tte_h:.2f} hours")

    # Formatting
    plt.subplot(2, 1, 1)
    plt.ylabel("SOC (State of Charge)")
    plt.title("Multi-Scenario SOC Decay (P7 Validation)")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.subplot(2, 1, 2)
    plt.ylabel("Terminal Voltage (V)")
    plt.xlabel("Time (hours)")
    plt.title("Multi-Scenario Voltage Curve")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/p7_scenario_validation.png")
    
    print("\n--- Simulation Results ---")
    for log in results_log:
        print(log)
    print("Full scenario plot saved to results/p7_scenario_validation.png")

if __name__ == "__main__":
    run_full_scenario()
