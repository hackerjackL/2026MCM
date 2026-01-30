import numpy as np
import matplotlib.pyplot as plt
from core.battery_model import BatteryModel
from core.ode_solver import BatterySimulation
from modules.power_components import PowerManager, ScreenModule, CPUModule, NetworkModule, BackgroundModule
import os

def run_saving_strategy():
    print("Running Power Saving Strategy Quantification (P7)...")
    
    # Common scenario: High usage in warm environment (40C)
    temp_val = 40.0
    
    # 1. Standard Mode
    pm_std = PowerManager()
    pm_std.add_module(ScreenModule(brightness_level=0.8))
    pm_std.add_module(CPUModule(load=0.7))
    pm_std.add_module(BackgroundModule(sync_frequency=0.2))
    for m in pm_std.modules.values(): m.active = True
    pm_std.throttling_temp = 45.0 # High threshold
    
    # 2. Power Saving Mode
    pm_save = PowerManager()
    pm_save.add_module(ScreenModule(brightness_level=0.4)) # Reduced brightness
    pm_save.add_module(CPUModule(load=0.5)) # Reduced CPU load
    pm_save.add_module(BackgroundModule(sync_frequency=0.01)) # Minimized background sync
    for m in pm_save.modules.values(): m.active = True
    pm_save.throttling_temp = 38.0 # Aggressive throttling threshold
    
    model = BatteryModel()
    sim = BatterySimulation(model)
    
    def current_std(t): return pm_std.get_total_current(t, temp=temp_val)
    def current_save(t): return pm_save.get_total_current(t, temp=temp_val)
    def temp_f(t): return temp_val
    
    res_std = sim.run_simulation((0, 36000), [1.0, 0.0], current_std, temp_f)
    res_save = sim.run_simulation((0, 36000), [1.0, 0.0], current_save, temp_f)
    
    plt.figure(figsize=(10, 6))
    plt.plot(res_std['t']/3600, res_std['soc'], 'r-', label='Standard Mode', linewidth=2)
    plt.plot(res_save['t']/3600, res_save['soc'], 'g-', label='Power Saving Mode', linewidth=2)
    
    plt.xlabel("Time (hours)")
    plt.ylabel("SOC")
    plt.title("TTE Extension: Standard vs Power Saving Mode")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/p7_saving_strategy.png")
    
    tte_std = res_std['tte']/3600 if res_std['tte'] else 10.0
    tte_save = res_save['tte']/3600 if res_save['tte'] else 10.0
    improvement = (tte_save - tte_std) / tte_std * 100
    
    print(f"\nStandard Mode TTE: {tte_std:.2f}h")
    print(f"Power Saving Mode TTE: {tte_save:.2f}h")
    print(f"Battery Life Improvement: {improvement:.1f}%")
    print("Saving strategy plot saved to results/p7_saving_strategy.png")

if __name__ == "__main__":
    run_saving_strategy()
