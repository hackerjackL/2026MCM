import numpy as np
import matplotlib.pyplot as plt
from core.battery_model import BatteryModel
from core.ode_solver import BatterySimulation
from modules.power_components import PowerManager, ScreenModule, CPUModule
import os

def run_assumption_battle():
    print("Running Assumption Battle (P7)...")
    
    # Baseline Scenario: Moderate usage in cold temp
    def current_f(t): return 1.2
    def temp_f(t): return 0.0 # 0 Celsius
    
    # 1. Mechanism Model (The ODE with everything)
    model_full = BatteryModel()
    sim_full = BatterySimulation(model_full)
    res_full = sim_full.run_simulation((0, 10000), [1.0, 0.0], current_f, temp_f)
    
    # 2. Simple Linear Model Assumption (Ignores Peukert and Temperature)
    # Ah = I * t -> t = Q / I
    q_nom = model_full.capacity_ah
    linear_tte = (q_nom / 1.2) * 3600
    linear_t = np.linspace(0, linear_tte, 100)
    linear_soc = 1.0 - (linear_t / linear_tte)
    
    # 3. Visualization
    plt.figure(figsize=(10, 6))
    plt.plot(res_full['t']/3600, res_full['soc'], 'b-', label='Physics-Informed ODE (Our Model)', linewidth=2)
    plt.plot(linear_t/3600, linear_soc, 'r--', label='Simple Linear Assumption', linewidth=2)
    
    plt.axvline(x=res_full['tte']/3600 if res_full['tte'] else 0, color='blue', linestyle=':', alpha=0.5)
    plt.axvline(x=linear_tte/3600, color='red', linestyle=':', alpha=0.5)
    
    plt.xlabel("Time (hours)")
    plt.ylabel("SOC")
    plt.title("Assumption Battle: Mechanism vs Linear Empirical")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/p7_assumption_battle.png")
    
    error = abs(linear_tte - res_full['tte']) / res_full['tte'] * 100 if res_full['tte'] else 0
    print(f"Mechanism TTE: {res_full['tte']/3600:.2f}h")
    print(f"Linear TTE: {linear_tte/3600:.2f}h")
    print(f"Prediction Error if using simple assumption: {error:.1f}%")

if __name__ == "__main__":
    run_assumption_battle()
