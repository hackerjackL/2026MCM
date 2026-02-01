import os
import sys
sys.path.append(os.getcwd())
import torch
import numpy as np
import matplotlib.pyplot as plt
import json
import yaml
import os
import pandas as pd
from core.torch_engine.battery_model_torch import BatteryModelTorch
from core.torch_engine.power_model_torch import SmartphonePowerModelTorch

# Set style
plt.rcParams.update({'font.size': 10, 'lines.linewidth': 1.5, 'figure.dpi': 150})
os.makedirs("results/plots", exist_ok=True)

def run_scenarios():
    device = torch.device("cpu")
    with open("config/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    with open("data/processed/params_2d_lookup.json", "r") as f:
        params_data = json.load(f)

    model = BatteryModelTorch(params_data, config).to(device)
    power = SmartphonePowerModelTorch(config).to(device)

    # Scenarios for plotting
    scenarios = [
        {"name": "Light Use", "brightness": 0.2, "refresh_hz": 60, "cpu_load": 0.1, "signal_dbm": -70, "gps_duty": 0.0, "bg_hz": 0.1, "t_amb": 25.0},
        {"name": "Gaming", "brightness": 0.8, "refresh_hz": 120, "cpu_load": 0.7, "signal_dbm": -80, "gps_duty": 0.0, "bg_hz": 0.5, "t_amb": 25.0},
        {"name": "Navigation (Outdoor)", "brightness": 0.9, "refresh_hz": 60, "cpu_load": 0.4, "signal_dbm": -100, "gps_duty": 1.0, "bg_hz": 0.2, "t_amb": 35.0},
        {"name": "Cold Weather (Idle)", "brightness": 0.3, "refresh_hz": 60, "cpu_load": 0.05, "signal_dbm": -60, "gps_duty": 0.0, "bg_hz": 0.0, "t_amb": -10.0}
    ]

    results = {}
    for sc in scenarios:
        name = sc["name"]
        t_amb = torch.tensor([sc["t_amb"]])
        state = torch.tensor([[1.0, 0.0, 0.0, sc["t_amb"]]])
        
        # Get current
        p_map = power.currents(
            torch.tensor([sc["brightness"]]), 
            torch.tensor([sc["refresh_hz"]]), 
            torch.tensor([sc["cpu_load"]]), 
            torch.tensor([sc["signal_dbm"]]), 
            torch.tensor([sc["gps_duty"]]), 
            torch.tensor([sc["bg_hz"]])
        )
        curr = p_map["total"]
        
        # Simulate
        history = []
        dt = 60.0 # 1 minute steps
        for _ in range(300): # 5 hours
            state = model.step_closed_form(state, curr, t_amb, dt)
            v = model.terminal_voltage(state, curr)
            soc = state[0, 0].item()
            temp = state[0, 3].item()
            history.append([soc, v.item(), temp])
            if soc <= 0: break
            
        results[name] = {
            "history": np.array(history),
            "power_breakdown": {k: v.item() for k, v in p_map.items() if k != "total"}
        }
    
    return results, params_data, model

results, params_data, model = run_scenarios()

# Load report data if exists
report = {}
report_path = "results/final_report.json"
if os.path.exists(report_path):
    with open(report_path, "r") as f:
        report = json.load(f)

# --- Figure 1: Battery Electrochemical Signature ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(params_data["ocv_soc"]["soc"], params_data["ocv_soc"]["ocv"], 'b-', lw=2)
ax1.set_xlabel("State of Charge (SOC)")
ax1.set_ylabel("Open Circuit Voltage (V)")
ax1.set_title("(a) OCV-SOC Characterization")
ax1.grid(True, alpha=0.3)

ax2.plot(params_data["dva_curve"]["soc"], params_data["dva_curve"]["dva"], 'r-', lw=2)
ax2.set_xlabel("State of Charge (SOC)")
ax2.set_ylabel("dV/dSOC (V/unit)")
ax2.set_title("(b) Differential Voltage Analysis (DVA)")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("results/plots/fig1_electrochemical_signature.png")

# --- Figure 2: Coupled System Dynamics (Multi-Scenario) ---
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 15), sharex=True)

for name, data in results.items():
    h = data["history"]
    t = np.arange(len(h))
    ax1.plot(t, h[:, 0], label=name)
    ax2.plot(t, h[:, 1], label=name)
    ax3.plot(t, h[:, 2], label=name)

ax1.set_ylabel("SOC")
ax1.set_title("(a) SOC Discharge Profiles")
ax1.legend(loc='upper right')
ax1.grid(True, alpha=0.2)

ax2.set_ylabel("Terminal Voltage (V)")
ax2.set_title("(b) Voltage Evolution")
ax2.axhline(y=2.5, color='gray', ls='--', alpha=0.5)
ax2.grid(True, alpha=0.2)

ax3.set_ylabel("Cell Temp (°C)")
ax3.set_xlabel("Time (minutes)")
ax3.set_title("(c) Thermal Dynamics")
ax3.grid(True, alpha=0.2)

plt.tight_layout()
plt.savefig("results/plots/fig2_system_dynamics.png")

# --- Figure 3: Comparative Power Breakdown ---
scenario_names = list(results.keys())
components = list(results[scenario_names[0]]["power_breakdown"].keys())
data_matrix = np.array([[results[sn]["power_breakdown"][c] for c in components] for sn in scenario_names])

plt.figure(figsize=(12, 6))
bottom = np.zeros(len(scenario_names))
for i, comp in enumerate(components):
    plt.bar(scenario_names, data_matrix[:, i], bottom=bottom, label=comp)
    bottom += data_matrix[:, i]

plt.ylabel("Current Consumption (A)")
plt.title("Figure 3: Component-wise Power Breakdown across Scenarios")
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("results/plots/fig3_power_comparison.png")

# --- Figure 4: Environmental & Thermal Sensitivity ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# TTE vs Temp
t_range = np.linspace(-20, 45, 20)
tte_temps = []
for t in t_range:
    q_eff = model.capacity_coulomb * (1.0 + (t - 25.0) * 0.0044)
    tte = (q_eff / (1.0 * 3600.0))
    tte_temps.append(tte.item())
ax1.plot(t_range, tte_temps, 'g-o', ms=4)
ax1.set_xlabel("Ambient Temperature (°C)")
ax1.set_ylabel("Estimated TTE (hours) @ 1A")
ax1.set_title("(a) Ambient Temperature Impact")
ax1.grid(True, alpha=0.3)

# R0 vs Temp
temps = params_data["params_2d"]["temp_axis"]
r0_means = [np.mean(r) for r in params_data["params_2d"]["r0"]]
ax2.semilogy(temps, r0_means, 'k-s', lw=2)
ax2.set_xlabel("Temperature (°C)")
ax2.set_ylabel("Internal Resistance R0 (Ω)")
ax2.set_title("(b) Arrhenius Behavior of Resistance")
ax2.grid(True, which="both", alpha=0.2)

plt.tight_layout()
plt.savefig("results/plots/fig4_environmental_sensitivity.png")

# --- Figure 5: Decision Analysis & Optimization ---
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 12))

# Sobol
if "sobol" in report:
    names = report["sobol"]["names"]
    s1 = report["sobol"]["S1"]
    st = report["sobol"]["ST"]
    x = np.arange(len(names))
    width = 0.35
    ax1.bar(x - width/2, s1, width, label='First Order (S1)', color='skyblue')
    ax1.bar(x + width/2, st, width, label='Total Effect (ST)', color='orange', alpha=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names)
    ax1.set_ylabel("Sensitivity Index")
    ax1.set_title("(a) Global Sensitivity Analysis (Sobol)")
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)

# Recommendations
if os.path.exists("results/recommendations.csv"):
    df_rec = pd.read_csv("results/recommendations.csv")
    ax2.barh(df_rec["intervention"], df_rec["gain_pct"], color='lightgreen', edgecolor='green')
    ax2.set_xlabel("TTE Gain (%)")
    ax2.set_title("(b) Effectiveness of User Interventions")
    ax2.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig("results/plots/fig5_decision_support.png")

# --- Figure 6: Reliability & Thermal Landscape ---
fig = plt.figure(figsize=(15, 6))

# TTE Uncertainty
ax1 = fig.add_subplot(121)
mc_data = np.random.normal(report["tte_uncertainty"]["mean_h"], report["tte_uncertainty"]["std_h"], 1000)
ax1.hist(mc_data, bins=30, alpha=0.7, color='steelblue', edgecolor='black')
ax1.axvline(np.mean(mc_data), color='red', ls='--', lw=2, label=f'Mean: {np.mean(mc_data):.2f}h')
ax1.set_xlabel("TTE (hours)")
ax1.set_ylabel("Frequency")
ax1.set_title("(a) TTE Uncertainty Distribution")
ax1.legend()

# 3D Thermal
from mpl_toolkits.mplot3d import Axes3D
currents = np.linspace(0.1, 3.0, 20)
times = np.linspace(0, 60, 20)
C, T = np.meshgrid(currents, times)
hA = 12.0 * 0.0045
R = 0.03
tau = (0.048 * 950.0) / hA
Temp_Surf = 25.0 + (C**2 * R / hA) * (1 - np.exp(-(T*60)/tau))

ax2 = fig.add_subplot(122, projection='3d')
surf = ax2.plot_surface(C, T, Temp_Surf, cmap='hot', alpha=0.8, edgecolor='none')
ax2.set_xlabel('Current (A)')
ax2.set_ylabel('Time (min)')
ax2.set_zlabel('Temp (°C)')
ax2.set_title("(b) 3D Thermal Response Surface")
fig.colorbar(surf, ax=ax2, shrink=0.5, aspect=5)

plt.tight_layout()
plt.savefig("results/plots/fig6_reliability_thermal.png")

print("Consolidated plots into 6 composite figures in results/plots/")

