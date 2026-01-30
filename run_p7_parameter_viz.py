import numpy as np
import matplotlib.pyplot as plt
from core.battery_model import BatteryModel
import os

def run_advanced_viz():
    print("Generating Advanced Parameter Surfaces (P7)...")
    
    model = BatteryModel()
    
    # Grid for visualization
    soc_range = np.linspace(0, 1, 50)
    temp_range = np.linspace(-20, 25, 50)
    
    SOC, TEMP = np.meshgrid(soc_range, temp_range)
    R0 = np.zeros_like(SOC)
    OCV = np.zeros_like(SOC)
    
    for i in range(len(temp_range)):
        for j in range(len(soc_range)):
            r0, rp, cp, ocv = model.get_params(soc_range[j], temp_range[i])
            R0[i, j] = r0
            OCV[i, j] = ocv
            
    # 1. R0 Surface
    fig = plt.figure(figsize=(12, 5))
    
    ax1 = fig.add_subplot(121, projection='3d')
    surf1 = ax1.plot_surface(SOC, TEMP, R0, cmap='viridis', edgecolor='none', alpha=0.8)
    ax1.set_xlabel('SOC')
    ax1.set_ylabel('Temp (C)')
    ax1.set_zlabel('R0 (Ohm)')
    ax1.set_title('Internal Resistance Surface R0(SOC, T)')
    fig.colorbar(surf1, ax=ax1, shrink=0.5, aspect=5)
    
    # 2. OCV Curve
    ax2 = fig.add_subplot(122)
    ax2.plot(soc_range, [model.f_ocv(s) for s in soc_range], 'b-', linewidth=2)
    ax2.set_xlabel('SOC')
    ax2.set_ylabel('Voltage (V)')
    ax2.set_title('Open Circuit Voltage Curve OCV(SOC)')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/p7_parameter_surfaces.png")
    print("Advanced parameter surfaces saved to results/p7_parameter_surfaces.png")

if __name__ == "__main__":
    run_advanced_viz()
