import numpy as np
import matplotlib.pyplot as plt
import os
import scipy.io
import pandas as pd
from core.battery_model import BatteryModel
from core.ode_solver import BatterySimulation

def run_udds_validation():
    print("Validating UDDS...")
    udds_file = "data/raw/松下数据集/Panasonic 18650PF Data/Panasonic 18650PF Data/25degC/Drive cycles/03-21-17_00.29 25degC_UDDS_Pan18650PF.mat"
    if not os.path.exists(udds_file):
        print("Data missing")
        return
    
    mat = scipy.io.loadmat(udds_file)
    meas = mat['meas'][0, 0]
    t_real = meas['Time'].flatten()
    i_real = meas['Current'].flatten()
    v_real = meas['Voltage'].flatten()
    
    t_real = t_real - t_real[0]
    
    model = BatteryModel()
    sim = BatterySimulation(model)
    
    from scipy.interpolate import interp1d
    i_interp = interp1d(t_real, i_real, fill_value="extrapolate")
    
    res = sim.run_simulation((0, t_real[-1]), [1.0, 0.0], lambda t: i_interp(t), lambda t: 25.0)
    
    plt.figure(figsize=(10, 6))
    plt.plot(t_real/60, v_real, 'k-', alpha=0.5, label='Real')
    plt.plot(res['t']/60, res['v_terminal'], 'r--', label='Model')
    plt.legend()
    plt.savefig("results/p7_udds_validation.png")
    print("Saved results/p7_udds_validation.png")

if __name__ == "__main__":
    run_udds_validation()
