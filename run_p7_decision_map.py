import numpy as np
import matplotlib.pyplot as plt
import os
from core.battery_model import BatteryModel
from core.ode_solver import BatterySimulation
from modules.power_components import PowerManager, CPUModule

def run_map():
    print("Generating decision heatmap...")
    rssis = np.linspace(-110, -60, 2)
    temps = np.linspace(-10, 40, 2)
    Z = np.zeros((2, 2))
    
    for i, t_val in enumerate(temps):
        for j, r_val in enumerate(rssis):
            pm = PowerManager()
            cpu = CPUModule(load=0.5)
            cpu.active = True
            pm.add_module(cpu)
            
            # Update network if needed, but here we just use the temp
            model = BatteryModel()
            sim = BatterySimulation(model)
            
            def curr_func(t_sim, p_obj=pm, T=t_val):
                return p_obj.get_total_current(t_sim, temp=T)
            
            def temp_func(t_sim, T=t_val):
                return T
                
            tte = sim.predict_tte(1.0, curr_func, temp_func)
            Z[i, j] = (tte if tte else 100000.0) / 3600.0
            
    plt.figure(figsize=(8, 6))
    plt.contourf(rssis, temps, Z, cmap='RdYlGn')
    plt.colorbar(label='TTE (hours)')
    plt.xlabel('RSSI (dBm)')
    plt.ylabel('Temp (C)')
    plt.title('OS Decision Heatmap')
    
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/p7_decision_heatmap.png")
    print("Saved results/p7_decision_heatmap.png")

if __name__ == "__main__":
    run_map()
