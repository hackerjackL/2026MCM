import numpy as np
import torch
import matplotlib.pyplot as plt
from ai.pinn_model import PINNTrainer
from core.battery_model import BatteryModel
from core.ode_solver import BatterySimulation
import os

def main():
    print("Starting PINN Training & Parameter Identification...")
    
    # 1. Generate Ground Truth & Noisy Data
    model = BatteryModel()
    sim = BatterySimulation(model)
    
    def current_f(t): return 1.5  # 1.5A constant discharge
    def temp_f(t): return 25.0
    
    # Generate clean simulation data
    res = sim.run_simulation((0, 5000), [1.0, 0.0], current_f, temp_f, dt=50)
    t_data = res['t']
    soc_clean = res['soc']
    
    # Add noise to simulate real-world sensor data
    np.random.seed(42)
    soc_noisy = soc_clean + np.random.normal(0, 0.01, size=soc_clean.shape)
    
    # 2. Train PINN
    trainer = PINNTrainer()
    # Peukert k from preprocessed params
    peukert_k = model.peukert_k
    
    print("Training PINN with Physics Constraints...")
    pinn_model, t_max = trainer.train(t_data, soc_noisy, current_val=1.5, peukert_k=peukert_k, epochs=3000)
    
    # 3. Predict with PINN
    t_test = torch.tensor(t_data / t_max, dtype=torch.float32).view(-1, 1)
    with torch.no_grad():
        soc_pinn = pinn_model(t_test).numpy().flatten()
    
    # 4. Visualization
    plt.figure(figsize=(10, 6))
    plt.scatter(t_data/3600, soc_noisy, color='gray', alpha=0.5, label='Noisy Sensor Data', s=10)
    plt.plot(t_data/3600, soc_clean, 'g--', label='Ground Truth (Physics)', linewidth=2)
    plt.plot(t_data/3600, soc_pinn, 'r-', label='PINN Refined Curve', linewidth=2)
    
    plt.xlabel("Time (hours)")
    plt.ylabel("SOC")
    plt.title("PINN: Physics-Informed SOC Refinement")
    plt.legend()
    plt.grid(True)
    
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/pinn_refinement_plot.png")
    print("PINN refinement plot saved to results/pinn_refinement_plot.png")
    
    # Calculate RMSE
    rmse_noisy = np.sqrt(np.mean((soc_noisy - soc_clean)**2))
    rmse_pinn = np.sqrt(np.mean((soc_pinn - soc_clean)**2))
    print(f"Initial Noisy RMSE: {rmse_noisy:.6f}")
    print(f"PINN Refined RMSE: {rmse_pinn:.6f}")
    print(f"Improvement: {(1 - rmse_pinn/rmse_noisy)*100:.2f}%")

if __name__ == "__main__":
    main()
