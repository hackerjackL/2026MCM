import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import numpy as np
import matplotlib.pyplot as plt
from core.torch_engine.battery_model_torch import BatteryModelTorch
from core.torch_engine.ekf_torch import EKFEstimator
from core.torch_engine.power_model_torch import SmartphonePowerModelTorch
from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol
import json
import yaml
from tqdm import tqdm


def run_winning_simulation():
    print("==========================================================")
    print("2026 MCM Problem A: Winning Solution (Thermal-Coupled GPU)")
    print("==========================================================")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Compute Engine: {device}")
    
    # 1. Load Preprocessed Data
    with open("config/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    with open("data/processed/params_2d_lookup.json", "r") as f:
        params_data = json.load(f)
    
    # 2. Initialize Thermal-Coupled Model (Electro-Thermal 2RC)
    model = BatteryModelTorch(params_data, config).to(device)
    ekf = EKFEstimator(model).to(device)
    cutoff_v = float(config["battery"]["cutoff_voltage_v"])
    power = SmartphonePowerModelTorch(config).to(device)
    
    # ---------------------------------------------------------
    # PART A: Thermal Coupling Demonstration (Problem 1)
    # ---------------------------------------------------------
    print("\n--> Running Thermal Coupling Analysis...")
    batch_size = 3
    t_amb = torch.tensor([25.0, 25.0, 25.0], device=device, dtype=torch.float32)
    curr = torch.tensor([0.5, 1.5, 3.0], device=device, dtype=torch.float32)

    minutes = torch.arange(0.0, 180.0 + 1.0, 1.0, device=device)
    t_sec = minutes * 60.0

    # 获取初始电阻
    z_ref = torch.full((batch_size,), 0.8, device=device)
    t_ref = t_amb.clone()
    r0, rp1, cp1, rp2, cp2, _ = model.get_params(z_ref, t_ref)
    r_int = r0 + rp1 + rp2

    # 物理参数 (需与 BatteryModelTorch 一致)
    m_cell = 0.048
    cp_cell = 950.0
    h_conv = 12.0
    area_cell = 0.0045
    hA = h_conv * area_cell
    c_th = m_cell * cp_cell
    tau_th = c_th / hA

    # 动态热平衡预测
    t_ss = t_amb + (curr * curr) * r_int / hA
    a = torch.exp(-t_sec.unsqueeze(1) / tau_th)
    t_cell = t_ss.unsqueeze(0) + (t_amb.unsqueeze(0) - t_ss.unsqueeze(0)) * a
    t_hist = minutes.detach().cpu().numpy().tolist()
    temp_hist = t_cell.detach().cpu().numpy()
    
    plt.figure(figsize=(10, 6))
    plt.plot(t_hist, temp_hist[:, 0], 'b-', label='0.5A (Light Use)')
    plt.plot(t_hist, temp_hist[:, 1], 'g-', label='1.5A (Standard Use)')
    plt.plot(t_hist, temp_hist[:, 2], 'r-', label='3.0A (Heavy Use)')
    plt.axhline(y=45.0, color='gray', linestyle='--', label='Throttle Threshold')
    plt.xlabel("Time (min)")
    plt.ylabel("Cell Temperature (°C)")
    plt.title("Electro-Thermal Coupling: Self-Heating Dynamics")
    plt.legend()
    plt.grid(True, alpha=0.3)
    os.makedirs("results/figures", exist_ok=True)
    plt.savefig("results/figures/thermal_coupling_refined.png", dpi=300)
    print("Saved results/figures/thermal_coupling_refined.png")
    
    # ---------------------------------------------------------
    # PART B: TTE Scenarios + Uncertainty (Problem 2)
    # ---------------------------------------------------------
    print("\n--> Running TTE Scenarios & Uncertainty...")

    scenarios = [
        {
            "name": "Standby",
            "t_amb": 25.0,
            "brightness": 0.15,
            "refresh_hz": 60.0,
            "cpu_load": 0.08,
            "signal_dbm": -75.0,
            "gps_duty": 0.0,
            "bg_hz": 0.02,
        },
        {
            "name": "Video+WiFi",
            "t_amb": 25.0,
            "brightness": 0.60,
            "refresh_hz": 60.0,
            "cpu_load": 0.35,
            "signal_dbm": -65.0,
            "gps_duty": 0.0,
            "bg_hz": 0.05,
        },
        {
            "name": "Gaming+WeakSignal",
            "t_amb": 25.0,
            "brightness": 0.85,
            "refresh_hz": 120.0,
            "cpu_load": 0.90,
            "signal_dbm": -105.0,
            "gps_duty": 0.0,
            "bg_hz": 0.05,
        },
        {
            "name": "Cold+Nav+WeakSignal",
            "t_amb": -10.0,
            "brightness": 0.75,
            "refresh_hz": 60.0,
            "cpu_load": 0.35,
            "signal_dbm": -110.0,
            "gps_duty": 1.0,
            "bg_hz": 0.10,
        },
        {
            "name": "Heavy Use Baseline",
            "t_amb": 25.0,
            "brightness": 0.8,
            "refresh_hz": 120.0,
            "cpu_load": 0.6,
            "signal_dbm": -100.0,
            "gps_duty": 1.0,
            "bg_hz": 0.5,
        }
    ]

    def estimate_tte_closed_form(curr_a_list, t_amb_list, z0=1.0):
        curr = torch.tensor(curr_a_list, device=device, dtype=torch.float32)
        t_amb = torch.tensor(t_amb_list, device=device, dtype=torch.float32)
        batch = curr.numel()

        soc_axis_ocv = torch.linspace(0.0, 1.0, model.ocv_map.numel(), device=device)
        ocv_axis = model.ocv_map

        m_cell = 0.048
        cp_cell = 950.0
        h_conv = 12.0
        area_cell = 0.0045
        tau_th = (m_cell * cp_cell) / (h_conv * area_cell)

        t_est = t_amb.clone()
        z_cut = torch.zeros(batch, device=device)
        tte_s = torch.zeros(batch, device=device)

        with torch.no_grad():
            for _ in range(2):
                z_ref = torch.full((batch,), 0.5, device=device)
                state_ref = torch.stack([z_ref, torch.zeros(batch, device=device), torch.zeros(batch, device=device), t_est], dim=1)
                r0, rp1, cp1, rp2, cp2, ocv_ref = model.get_params(state_ref[:, 0], state_ref[:, 3])
                r_series = r0 + rp1 + rp2

                v_target = torch.tensor(cutoff_v, device=device, dtype=torch.float32) + curr * r_series

                ocv_min = ocv_axis[0]
                ocv_max = ocv_axis[-1]
                v_target = torch.clamp(v_target, min(ocv_min.item()), max(ocv_max.item()))

                idx = torch.searchsorted(ocv_axis, v_target, right=True) - 1
                idx = torch.clamp(idx, 0, ocv_axis.numel() - 2)
                x0 = ocv_axis[idx]
                x1 = ocv_axis[idx + 1]
                y0 = soc_axis_ocv[idx]
                y1 = soc_axis_ocv[idx + 1]
                w = (v_target - x0) / (x1 - x0 + 1e-12)
                z_cut = y0 + w * (y1 - y0)
                z_cut = torch.clamp(z_cut, 0.0, 1.0)

                i_abs = torch.clamp(torch.abs(curr), 1e-12, 1e12)
                i_term = torch.pow(i_abs, model.peukert_k) / torch.pow(torch.tensor(model.i_ref, device=device), model.peukert_k - 1.0)

                temp_corr = 1.0 + (t_est - 25.0) * 0.0044
                temp_corr = torch.clamp(temp_corr, 0.7, 1.05)
                q_eff = model.capacity_coulomb * temp_corr

                dz = torch.clamp(torch.tensor(z0, device=device) - z_cut, 0.0, 1.0)
                tte_s = dz * q_eff / i_term

                t_ss = t_amb + (curr * curr) * r_series / (h_conv * area_cell)
                alpha = 1.0 - torch.exp(-tte_s / tau_th)
                t_end = t_amb + (t_ss - t_amb) * alpha
                t_est = 0.5 * (t_amb + t_end)

        return (tte_s / 3600.0).detach().cpu().numpy()

    def estimate_tte_from_usage_batch(scenarios_list, z0=1.0):
        t_amb = torch.tensor([sc["t_amb"] for sc in scenarios_list], device=device, dtype=torch.float32)
        b = torch.tensor([sc["brightness"] for sc in scenarios_list], device=device, dtype=torch.float32)
        rr = torch.tensor([sc["refresh_hz"] for sc in scenarios_list], device=device, dtype=torch.float32)
        cpu = torch.tensor([sc["cpu_load"] for sc in scenarios_list], device=device, dtype=torch.float32)
        sig = torch.tensor([sc["signal_dbm"] for sc in scenarios_list], device=device, dtype=torch.float32)
        gps = torch.tensor([sc["gps_duty"] for sc in scenarios_list], device=device, dtype=torch.float32)
        bg = torch.tensor([sc["bg_hz"] for sc in scenarios_list], device=device, dtype=torch.float32)

        comp = power.currents(b, rr, cpu, sig, gps, bg)
        curr = comp["total"]

        soc_axis_ocv = torch.linspace(0.0, 1.0, model.ocv_map.numel(), device=device)
        ocv_axis = model.ocv_map

        m_cell = 0.048
        cp_cell = 950.0
        h_conv = 12.0
        area_cell = 0.0045
        hA = h_conv * area_cell
        tau_th = (m_cell * cp_cell) / hA

        t_est = t_amb.clone()
        z_cut = torch.zeros_like(curr)
        tte_s = torch.zeros_like(curr)

        with torch.no_grad():
            for _ in range(2):
                z_ref = torch.full_like(curr, 0.5)
                r0, rp1, cp1, rp2, cp2, _ = model.get_params(z_ref, t_est)
                r_series = r0 + rp1 + rp2

                v_target = torch.tensor(cutoff_v, device=device, dtype=torch.float32) + curr * r_series
                v_min = float(torch.min(ocv_axis).item())
                v_max = float(torch.max(ocv_axis).item())
                v_target = torch.clamp(v_target, min=v_min, max=v_max)

                idx = torch.searchsorted(ocv_axis, v_target, right=True) - 1
                idx = torch.clamp(idx, 0, ocv_axis.numel() - 2)
                x0 = ocv_axis[idx]
                x1 = ocv_axis[idx + 1]
                y0 = soc_axis_ocv[idx]
                y1 = soc_axis_ocv[idx + 1]
                w = (v_target - x0) / (x1 - x0 + 1e-12)
                z_cut = torch.clamp(y0 + w * (y1 - y0), 0.0, 1.0)

                i_abs = torch.clamp(torch.abs(curr), 1e-12, 1e12)
                i_term = torch.pow(i_abs, model.peukert_k) / torch.pow(torch.tensor(model.i_ref, device=device), model.peukert_k - 1.0)

                temp_corr = 1.0 + (t_est - 25.0) * 0.0044
                temp_corr = torch.clamp(temp_corr, 0.7, 1.05)
                q_eff = model.capacity_coulomb * temp_corr

                dz = torch.clamp(torch.tensor(z0, device=device) - z_cut, 0.0, 1.0)
                tte_s = dz * q_eff / i_term

                t_ss = t_amb + (curr * curr) * r_series / hA
                alpha = 1.0 - torch.exp(-tte_s / tau_th)
                t_end = t_amb + (t_ss - t_amb) * alpha
                t_est = 0.5 * (t_amb + t_end)

        return comp, curr, tte_s

    scenario_results = []
    comp, curr, tte_s = estimate_tte_from_usage_batch(scenarios)
    tte_h = (tte_s / 3600.0).detach().cpu().numpy()
    curr_cpu = comp["cpu"].detach().cpu().numpy()
    curr_scr = comp["screen"].detach().cpu().numpy()
    curr_net = comp["network"].detach().cpu().numpy()
    curr_gps = comp["gps"].detach().cpu().numpy()
    curr_bg = comp["background"].detach().cpu().numpy()
    curr_tot = comp["total"].detach().cpu().numpy()

    for i, sc in enumerate(scenarios):
        scenario_results.append(
            {
                "name": sc["name"],
                "t_amb_c": sc["t_amb"],
                "tte_hours": float(tte_h[i]),
                "current_a_total": float(curr_tot[i]),
                "current_a_screen": float(curr_scr[i]),
                "current_a_cpu": float(curr_cpu[i]),
                "current_a_network": float(curr_net[i]),
                "current_a_gps": float(curr_gps[i]),
                "current_a_background": float(curr_bg[i]),
                "inputs": {k: sc[k] for k in ["brightness", "refresh_hz", "cpu_load", "signal_dbm", "gps_duty", "bg_hz"]},
            }
        )

    mc_n = 4096
    mc_t_amb = 25.0
    rng = np.random.default_rng(42)
    cap_scale = rng.normal(1.0, 0.03, size=mc_n).astype(np.float32)
    r_scale = rng.normal(1.0, 0.05, size=mc_n).astype(np.float32)
    cap_scale_t = torch.tensor(cap_scale, device=device)
    r_scale_t = torch.tensor(r_scale, device=device)

    base_i = float(np.median([r["current_a_total"] for r in scenario_results]))
    i_abs = torch.pow(torch.tensor(abs(base_i), device=device), model.peukert_k) / torch.pow(torch.tensor(model.i_ref, device=device), model.peukert_k - 1.0)
    q_eff = model.capacity_coulomb * cap_scale_t
    tte_sec = q_eff / (i_abs * r_scale_t)
    tte_mc = (tte_sec / 3600.0).detach().cpu().numpy()

    plt.figure(figsize=(10, 6))
    plt.hist(tte_mc, bins=30, color='steelblue', alpha=0.8, edgecolor='black')
    plt.xlabel("TTE (hours)")
    plt.ylabel("Frequency")
    plt.title("Uncertainty Quantification: Monte Carlo TTE Distribution")
    plt.grid(True, alpha=0.3)
    plt.savefig("results/tte_uncertainty.png")
    print("Saved results/tte_uncertainty.png")

    # ---------------------------------------------------------
    # PART B: Global Sensitivity Analysis (Sobol) (Problem 3)
    # ---------------------------------------------------------
    print("\n--> Running Sobol Global Sensitivity Analysis (GPU)...")
    
    problem = {
        'num_vars': 5,
        'names': ['brightness', 'cpu_load', 'signal_dbm', 'gps_duty', 'bg_hz'],
        'bounds': [[0.05, 1.0], [0.05, 1.0], [-120, -55], [0.0, 1.0], [0.0, 0.5]]
    }
    
    sobol_n = int(config.get("analysis", {}).get("sobol_n", 512))
    # 使用最新的 sobol.sample 接口
    param_values = sobol_sample.sample(problem, sobol_n)
    N_samples = param_values.shape[0]
    
    # Batch processing on GPU
    # Split into chunks to avoid OOM if N is huge
    chunk_size = 2048
    Y_results = []
    
    print(f"Processing {N_samples} scenarios...")
    
    for i in tqdm(range(0, N_samples, chunk_size)):
        chunk = param_values[i:i+chunk_size]
        
        chunk_torch = torch.tensor(chunk, dtype=torch.float32, device=device)
        b = chunk_torch[:, 0]
        cpu = chunk_torch[:, 1]
        sig = chunk_torch[:, 2]
        gps = chunk_torch[:, 3]
        bg = chunk_torch[:, 4]
        rr = torch.full_like(b, 60.0)

        curr_map = power.currents(b, rr, cpu, sig, gps, bg)
        total_current = curr_map["total"]

        i_abs = torch.clamp(torch.abs(total_current), 1e-12, 1e12)
        i_term = torch.pow(i_abs, model.peukert_k) / torch.pow(torch.tensor(model.i_ref, device=device), model.peukert_k - 1.0)

        q_eff = model.capacity_coulomb
        tte_hours = (q_eff / i_term) / 3600.0
        Y_results.append(tte_hours.detach().cpu().numpy())
        
    Y = np.concatenate(Y_results)
    
    # Sobol Analysis
    Si = sobol.analyze(problem, Y, print_to_console=False)
    
    # Plotting
    plt.figure(figsize=(10, 6))
    plt.bar(problem['names'], Si['S1'], yerr=Si['S1_conf'], alpha=0.6, label='First Order (S1)')
    plt.bar(problem['names'], Si['ST'], yerr=Si['ST_conf'], alpha=0.6, label='Total Effect (ST)', color='orange')
    plt.ylabel("Sensitivity Index")
    plt.title("Global Sensitivity: What Kills the Battery?")
    plt.legend()
    plt.savefig("results/sobol_sensitivity.png")
    print("Saved results/sobol_sensitivity.png")

    print("\n--> Generating Recommendations (Problem 4)...")
    # 建立一个“全开启”的基准场景用于展示优化效果
    baseline = {
        "name": "Heavy Use Baseline",
        "t_amb": 25.0,
        "brightness": 0.8,
        "refresh_hz": 120.0,
        "cpu_load": 0.6,
        "signal_dbm": -100.0,
        "gps_duty": 1.0,
        "bg_hz": 0.5,
    }
    interventions = [
        ("Reduce Brightness", {**baseline, "brightness": 0.2}),
        ("Reduce Refresh Rate", {**baseline, "refresh_hz": 60.0}),
        ("Airplane Mode (No Network)", {**baseline, "signal_dbm": -50.0}),
        ("Disable GPS", {**baseline, "gps_duty": 0.0}),
        ("Limit Background", {**baseline, "bg_hz": 0.0}),
    ]

    base_comp, base_i, base_tte_s = estimate_tte_from_usage_batch([baseline])
    base_tte_h = float((base_tte_s / 3600.0).detach().cpu().numpy()[0])

    rec_rows = []
    for name, sc in interventions:
        _, _, tte_s_i = estimate_tte_from_usage_batch([sc])
        tte_h_i = float((tte_s_i / 3600.0).detach().cpu().numpy()[0])
        gain = (tte_h_i - base_tte_h) / max(base_tte_h, 1e-9)
        rec_rows.append({"intervention": name, "tte_hours": tte_h_i, "gain_pct": 100.0 * gain})

    import pandas as pd
    os.makedirs("results", exist_ok=True)
    pd.DataFrame(rec_rows).sort_values("gain_pct", ascending=False).to_csv("results/recommendations.csv", index=False)
    print("Saved results/recommendations.csv")

    report = {
        "device": str(device),
        "thermal_coupling": {
            "t_minutes": t_hist,
            "t_cell_c": temp_hist.tolist(),
            "curr_a": [0.5, 3.0],
            "t_amb_c": [25.0, 25.0]
        },
        "tte_scenarios": scenario_results,
        "tte_uncertainty": {
            "mc_n": int(mc_n),
            "t_amb_c": float(mc_t_amb),
            "mean_h": float(np.mean(tte_mc)),
            "std_h": float(np.std(tte_mc))
        },
        "recommendations": rec_rows,
        "sobol": {
            "names": problem["names"],
            "S1": Si["S1"].tolist(),
            "S1_conf": Si["S1_conf"].tolist(),
            "ST": Si["ST"].tolist(),
            "ST_conf": Si["ST_conf"].tolist()
        }
    }
    with open("results/final_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("Saved results/final_report.json")
    
    print("\n--- Winning Analysis Complete ---")
    print("Please refer to 'results/' for all generated assets.")

if __name__ == "__main__":
    run_winning_simulation()
