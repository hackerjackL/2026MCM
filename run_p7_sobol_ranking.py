import numpy as np
import matplotlib.pyplot as plt
import os
from core.battery_model import BatteryModel
from core.ode_solver import BatterySimulation
from modules.power_components import PowerManager, ScreenModule, CPUModule, NetworkModule, GPSModule, BackgroundModule

def run_sobol():
    print("Ranking factors...")
    factors = [
        ("Screen", ScreenModule, "brightness", 0.1, 1.0),
        ("CPU", CPUModule, "load", 0.1, 1.0),
        ("Network", NetworkModule, "signal_strength", -110, -60),
        ("GPS", GPSModule, "sampling_rate", 0.0, 1.0)
    ]
    
    results = {}
    for name, cls, attr, low, high in factors:
        ttes = []
        for val in [low, high]:
            pm = PowerManager()
            mod = cls()
            mod.active = True
            setattr(mod, attr, val)
            pm.add_module(mod)
            
            sim = BatterySimulation(BatteryModel())
            tte = sim.predict_tte(1.0, lambda t, p=pm: p.get_total_current(t), lambda t: 25.0)
            ttes.append(tte if tte else 100000)
        results[name] = abs(ttes[1] - ttes[0]) / 3600

    names = list(results.keys())
    values = list(results.values())
    plt.figure()
    plt.barh(names, values)
    plt.savefig("results/p7_sobol_ranking.png")
    print("Saved results/p7_sobol_ranking.png")

if __name__ == "__main__":
    run_sobol()
