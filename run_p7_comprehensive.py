import numpy as np
import matplotlib.pyplot as plt
from core.battery_model import BatteryModel
from core.ode_solver import BatterySimulation
from modules.power_components import PowerManager, ScreenModule, CPUModule, NetworkModule, GPSModule, BackgroundModule, MultimediaModule
import os

def run_comprehensive_validation():
    print("Running Comprehensive Validation (P7 - All Factors)...")
    
    model = BatteryModel()
    sim = BatterySimulation(model)
    
    # 1. Multi-Scenario Simulation
    scenarios = [
        {
            "name": "Standard Standby",
            "temp": 25,
            "setup": lambda pm: (
                setattr(pm.modules['Background'], 'active', True),
                setattr(pm.modules['Background'], 'sync_frequency', 0.01)
            ),
            "color": "green"
        },
        {
            "name": "Background 'Storm' (High Sync)",
            "temp": 25,
            "setup": lambda pm: (
                setattr(pm.modules['Background'], 'active', True),
                setattr(pm.modules['Background'], 'sync_frequency', 0.5) # Very frequent wakeups
            ),
            "color": "cyan"
        },
        {
            "name": "Outdoor Navigation (GPS + Bright)",
            "temp": 20,
            "setup": lambda pm: (
                setattr(pm.modules['Screen'], 'active', True),
                setattr(pm.modules['Screen'], 'brightness', 0.9),
                setattr(pm.modules['GPS'], 'active', True),
                setattr(pm.modules['GPS'], 'sampling_rate', 1.0),
                setattr(pm.modules['Network'], 'active', True),
                setattr(pm.modules['Network'], 'signal_strength', -90)
            ),
            "color": "orange"
        },
        {
            "name": "Video Streaming (HD + WiFi)",
            "temp": 25,
            "setup": lambda pm: (
                setattr(pm.modules['Screen'], 'active', True),
                setattr(pm.modules['Screen'], 'brightness', 0.6),
                setattr(pm.modules['Network'], 'active', True),
                setattr(pm.modules['Network'], 'signal_strength', -65), # Good signal
                setattr(pm.modules['Multimedia'], 'active', True),
                setattr(pm.modules['Multimedia'], 'volume', 0.5),
                setattr(pm.modules['CPU'], 'active', True),
                setattr(pm.modules['CPU'], 'load', 0.3)
            ),
            "color": "deepskyblue"
        },
        {
            "name": "Heavy Gaming (Max Load + 5G)",
            "temp": 25,
            "setup": lambda pm: (
                setattr(pm.modules['Screen'], 'active', True),
                setattr(pm.modules['Screen'], 'brightness', 0.8),
                setattr(pm.modules['CPU'], 'active', True),
                setattr(pm.modules['CPU'], 'load', 0.95), # Near max load
                setattr(pm.modules['Network'], 'active', True),
                setattr(pm.modules['Network'], 'signal_strength', -100),
                setattr(pm.modules['Multimedia'], 'active', True),
                setattr(pm.modules['Multimedia'], 'volume', 0.8)
            ),
            "color": "red"
        },
        {
            "name": "Cold Emergency (-15°C + Weak Signal)",
            "temp": -15,
            "setup": lambda pm: (
                setattr(pm.modules['Screen'], 'active', True),
                setattr(pm.modules['Screen'], 'brightness', 0.3),
                setattr(pm.modules['Network'], 'active', True),
                setattr(pm.modules['Network'], 'signal_strength', -110), # Critical signal
                setattr(pm.modules['GPS'], 'active', True)
            ),
            "color": "darkblue"
        },
        {
            "name": "4K Video Recording (Thermal Peak)",
            "temp": 30,
            "setup": lambda pm: (
                setattr(pm.modules['Screen'], 'active', True),
                setattr(pm.modules['Screen'], 'brightness', 1.0),
                setattr(pm.modules['CPU'], 'active', True),
                setattr(pm.modules['CPU'], 'load', 0.9),
                setattr(pm.modules['Multimedia'], 'active', True),
                setattr(pm.modules['Multimedia'], 'camera_on', True)
            ),
            "color": "purple"
        },
        {
            "name": "Heatwave Gaming (50°C + Throttling)",
            "temp": 50,
            "setup": lambda pm: (
                setattr(pm.modules['Screen'], 'active', True),
                setattr(pm.modules['Screen'], 'brightness', 0.9),
                setattr(pm.modules['CPU'], 'active', True),
                setattr(pm.modules['CPU'], 'load', 0.9),
                setattr(pm.modules['Network'], 'active', True),
                setattr(pm.modules['Network'], 'signal_strength', -70)
            ),
            "color": "maroon"
        }
    ]
    
    plt.figure(figsize=(12, 10))
    results_log = []

    for sc in scenarios:
        pm = PowerManager()
        pm.add_module(ScreenModule())
        pm.add_module(CPUModule())
        pm.add_module(NetworkModule())
        pm.add_module(GPSModule())
        pm.add_module(BackgroundModule())
        pm.add_module(MultimediaModule())
        
        sc['setup'](pm)
        
        def current_f(t): return pm.get_total_current(t, temp=sc['temp'])
        def temp_f(t): return sc['temp']
        
        res = sim.run_simulation((0, 36000), [1.0, 0.0], current_f, temp_f, dt=30)
        
        plt.subplot(2, 1, 1)
        plt.plot(res['t']/3600, res['soc'], label=sc['name'], color=sc['color'], linewidth=2)
        plt.subplot(2, 1, 2)
        plt.plot(res['t']/3600, res['v_terminal'], label=sc['name'], color=sc['color'], linewidth=2)
        
        tte_h = res['tte']/3600 if res['tte'] else 10.0
        final_soc = res['soc'][-1]
        results_log.append(f"{sc['name']}: TTE = {tte_h:.2f} hours (Final SOC: {final_soc:.4f})")

    plt.subplot(2, 1, 1)
    plt.ylabel("SOC")
    plt.title("Comprehensive SOC Decay (All Modules)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 1, 2)
    plt.ylabel("Voltage (V)")
    plt.xlabel("Time (hours)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/p7_comprehensive_validation.png")
    
    # Save text results for audit
    with open("results/p7_comprehensive_audit.txt", "w", encoding="utf-8") as f:
        f.write("--- Comprehensive Results ---\n")
        for log in results_log:
            f.write(log + "\n")
    
    print("\n--- Comprehensive Results ---")
    for log in results_log: print(log)
    print("Full scenario plot saved to results/p7_comprehensive_validation.png")
    print("Audit log saved to results/p7_comprehensive_audit.txt")

if __name__ == "__main__":
    run_comprehensive_validation()
