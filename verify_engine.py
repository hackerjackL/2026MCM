import numpy as np
import matplotlib.pyplot as plt
from core.battery_model import BatteryModel
from core.ode_solver import BatterySimulation
import os

def main():
    print("Verifying Core Dynamic Engine...")
    
    # Initialize Model and Simulation
    model = BatteryModel()
    sim = BatterySimulation(model)
    
    # Test Scenarios
    # 1. Constant Discharge (1A) at 25degC
    # 2. Constant Discharge (1A) at -10degC (Cold environment)
    
    scenarios = [
        {"name": "Room Temp (25°C)", "temp": 25, "current": 1.0, "color": "blue"},
        {"name": "Cold Temp (-10°C)", "temp": -10, "current": 1.0, "color": "red"}
    ]
    
    plt.figure(figsize=(12, 8))
    
    for sc in scenarios:
        print(f"Running scenario: {sc['name']}")
        
        # Functions for current and temperature
        def current_f(t): return sc['current']
        def temp_f(t): return sc['temp']
        
        # Run Simulation
        res = sim.run_simulation((0, 15000), [1.0, 0.0], current_f, temp_f, dt=10)
        
        # Plotting SOC
        plt.subplot(2, 1, 1)
        plt.plot(res['t']/3600, res['soc'], label=sc['name'], color=sc['color'])
        plt.ylabel("SOC")
        plt.title("SOC Decay (Continuous Time ODE)")
        plt.grid(True)
        plt.legend()
        
        # Plotting Voltage
        plt.subplot(2, 1, 2)
        plt.plot(res['t']/3600, res['v_terminal'], label=sc['name'], color=sc['color'])
        plt.ylabel("Terminal Voltage (V)")
        plt.xlabel("Time (hours)")
        plt.title("Terminal Voltage Curve")
        plt.grid(True)
        plt.legend()
        
        print(f"  TTE: {res['tte']/3600:.2f} hours" if res['tte'] else "  TTE: Not reached")

    # Save verification plot
    os.makedirs("results", exist_ok=True)
    plt.tight_layout()
    plt.savefig("results/engine_verification_plot.png")
    print("Verification plot saved to results/engine_verification_plot.png")
    
if __name__ == "__main__":
    main()
