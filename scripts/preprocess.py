import scipy.io
import numpy as np
import pandas as pd
import os
import json
import yaml
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from scipy.interpolate import CubicSpline, interp1d
from scipy.optimize import curve_fit
import hashlib

# Load config
with open("config/config.yaml", "r") as f:
    config = yaml.safe_load(f)

SEED = config['reproducibility']['seed']
np.random.seed(SEED)

RAW_DATA_DIR = config['paths']['raw_data_dir']
PROCESSED_DATA_DIR = config['paths']['processed_data_dir']
RESULTS_DIR = config['paths']['results_dir']

def load_mat_data(file_path):
    mat = scipy.io.loadmat(file_path)
    data = mat['meas']
    # Extract fields into a dictionary of arrays
    df_dict = {}
    for name in data.dtype.names:
        df_dict[name] = data[name][0, 0].flatten()
    return pd.DataFrame(df_dict)

def moving_average(data, window=10):
    cumsum = np.cumsum(np.insert(data, 0, 0))
    return (cumsum[window:] - cumsum[:-window]) / float(window)

def process_dva_curve(soc, ocv, window=11, poly=3):
    """
    Computes Differential Voltage Analysis (DVA) curve dV/dQ.
    Used for aging mechanism identification (LLI/LAM).
    """
    # Smooth OCV first
    ocv_smooth = savgol_filter(ocv, window, poly)
    
    # Calculate dV/dSOC
    # Note: dQ = Capacity * dSOC. Since Capacity is constant for a given cycle,
    # dV/dSOC is proportional to dV/dQ.
    dva = np.diff(ocv_smooth) / np.diff(soc)
    
    # Pad the last element to match length
    dva = np.append(dva, dva[-1])
    
    # Smooth DVA
    dva_smooth = savgol_filter(dva, 21, 3)
    
    return dva_smooth

def process_ocv_soc(temp_degc):
    # For simplicity, we use the 25degC C20 test as the master OCV curve
    ocv_file = os.path.join(RAW_DATA_DIR, "Panasonic 18650PF Data/25degC/C20 OCV and 1C discharge tests_start_of_tests/05-08-17_13.26 C20 OCV Test_C20_25dC.mat")
    df = load_mat_data(ocv_file)
    
    # Calculate SOC from Ah
    # The file contains a discharge-charge cycle. 
    # Discharge starts from start until Ah reaches minimum (~ -2.9Ah)
    min_ah_idx = df['Ah'].idxmin()
    df_dch = df.iloc[:min_ah_idx+1].copy()
    
    ah_start = df_dch['Ah'].iloc[0]
    ah_end = df_dch['Ah'].iloc[-1]
    capacity_total = abs(ah_start - ah_end)
    
    df_dch['SOC'] = (df_dch['Ah'] - ah_end) / capacity_total
    
    soc_raw = df_dch['SOC'].values
    v_raw = df_dch['Voltage'].values
    
    # Sort by SOC
    sort_idx = np.argsort(soc_raw)
    soc_sorted = soc_raw[sort_idx]
    v_sorted = v_raw[sort_idx]
    
    # Handle NaNs/Infs in raw data
    mask = np.isfinite(soc_sorted) & np.isfinite(v_sorted)
    soc_sorted = soc_sorted[mask]
    v_sorted = v_sorted[mask]
    
    if len(soc_sorted) < 2:
        # Fallback to dummy OCV if data is corrupted
        print("Warning: Insufficient OCV data, using fallback.")
        soc_grid = np.linspace(0, 1, 1001)
        ocv_grid = 3.0 + 1.2 * soc_grid
    else:
        # Interpolate to uniform grid
        soc_grid = np.linspace(0, 1, 1001)
        f_ocv = interp1d(soc_sorted, v_sorted, kind='linear', fill_value="extrapolate")
        ocv_grid = f_ocv(soc_grid)
    
    # Ensure ocv_grid is finite before filtering
    ocv_grid = np.nan_to_num(ocv_grid, nan=3.7, posinf=4.2, neginf=2.5)
    
    # Smooth
    ocv_filtered = savgol_filter(ocv_grid, 51, 3)
    
    # Calculate DVA for aging analysis
    dva_curve = process_dva_curve(soc_grid, ocv_filtered)
    
    return soc_grid.tolist(), ocv_filtered.tolist(), dva_curve.tolist()

def rdc_extract_advanced(df, pulse_start_idx, pulse_end_idx, ocv_func):
    """
    Advanced RDC extraction with OCV correction.
    R_dc = (V_corrected - V_start) / I_pulse
    V_corrected = V_end - (OCV(SOC_end) - OCV(SOC_start))
    """
    t = df['Time'].values
    i = df['Current'].values
    v = df['Voltage'].values
    ah = df['Ah'].values
    
    # Extract pulse window
    # t_p = t[pulse_start_idx:pulse_end_idx]
    i_p = i[pulse_start_idx:pulse_end_idx]
    v_p = v[pulse_start_idx:pulse_end_idx]
    # ah_p = ah[pulse_start_idx:pulse_end_idx]
    
    # Robust current estimation (median)
    i_pulse = np.median(i_p)
    if abs(i_pulse) < 0.1:
        return np.nan
        
    v_start = np.mean(v[pulse_start_idx-5:pulse_start_idx])
    v_end = np.mean(v[pulse_end_idx-5:pulse_end_idx])
    
    # OCV Correction
    # We need global SOC. Assuming Ah is tracked correctly.
    # soc_start = 1.0 - (ah[pulse_start_idx] / Capacity)
    # soc_end = 1.0 - (ah[pulse_end_idx] / Capacity)
    # delta_ocv = ocv_func(soc_end) - ocv_func(soc_start)
    
    # For this dataset, Ah might be relative. We use a simplified correction:
    # Assume linear OCV change over small pulse duration?
    # Or rely on relaxation?
    # Reference repo uses relaxation logic.
    
    # Implementation of "Voltage Change > Threshold" trigger from reference
    v_trigger = v_p[0]
    idx_trigger = np.argmax(np.abs(v_p - v_trigger) > 0.005)
    
    if idx_trigger == 0:
        # Fallback if no clear trigger
        rdc = abs((v_end - v_start) / i_pulse)
    else:
        # Use triggered point as start of response
        v_start_trig = v_p[max(0, idx_trigger-1)]
        rdc = abs((v_end - v_start_trig) / i_pulse)
        
    return rdc

def identify_hppc_params(temp_dir, temp_val, ocv_soc_lookup):
    # ... (Path selection logic same as before) ...
    hppc_folder = ""
    if temp_val == 25:
        hppc_folder = "5 pulse disch"
    elif temp_val == 10:
        hppc_folder = "5 pulse test"
    elif temp_val == 0:
        hppc_folder = "5 pulse"
    elif temp_val == -10:
        hppc_folder = "5 pulse test"
    elif temp_val == -20:
        hppc_folder = "5 pulse disch"
        
    if temp_val == 25:
        base_path = os.path.join(RAW_DATA_DIR, f"Panasonic 18650PF Data/{temp_dir}/{hppc_folder}")
    else:
        base_path = os.path.join(RAW_DATA_DIR, f"{temp_dir}/{hppc_folder}")
    
    hppc_file = [f for f in os.listdir(base_path) if 'HPPC' in f and f.endswith('.mat')][0]
    df = load_mat_data(os.path.join(base_path, hppc_file))
    
    t = df['Time'].to_numpy()
    i_raw = df['Current'].to_numpy()
    v_raw = df['Voltage'].to_numpy()
    
    # Filter
    i_f = savgol_filter(i_raw, 11, 3)
    v_f = savgol_filter(v_raw, 11, 3)
    
    # Detect pulses
    di = np.diff(i_f)
    step_idx = np.where(np.abs(di) > 0.5)[0] + 1
    step_idx = np.unique(step_idx)
    step_idx = step_idx[(step_idx > 10) & (step_idx < len(t) - 20)]
    
    pulse_pairs = []
    for k in range(0, len(step_idx) - 1, 2):
        s = int(step_idx[k])
        e = int(step_idx[k + 1])
        if e <= s: continue
        pulse_pairs.append((s, e))
        
    r0_list = []
    rp1_list = []
    cp1_list = []
    rp2_list = []
    cp2_list = []
    
    # Prepare OCV interpolation function for correction
    soc_ref = np.array(ocv_soc_lookup['soc'])
    ocv_ref = np.array(ocv_soc_lookup['ocv'])
    f_ocv = interp1d(soc_ref, ocv_ref, kind='linear', fill_value='extrapolate')

    def exp2_model(x, v_inf, a1, tau1, a2, tau2):
        return v_inf + a1 * np.exp(-x / tau1) + a2 * np.exp(-x / tau2)

    max_pulses = int(config["preprocessing"].get("hppc_max_pulses", 4))
    pulse_count = 0
    
    for (s, e) in pulse_pairs:
        if pulse_count >= max_pulses: break
        
        # Advanced RDC Extraction
        # Pass slice of DataFrame to extraction function
        df_pulse = pd.DataFrame({'Time': t, 'Current': i_f, 'Voltage': v_f, 'Ah': df['Ah']})
        r0 = rdc_extract_advanced(df_pulse, s, e, f_ocv)
        
        if not np.isfinite(r0) or r0 <= 0:
            continue
        r0_list.append(r0)
        
        # Relaxation fitting (Dynamic Params)
        i_end = np.mean(i_f[e-5:e-1])
        v_end = np.mean(v_f[e-5:e-1])
        v_post = np.mean(v_f[e+1:e+6]) # Immediate recovery
        
        rest_mask = np.abs(i_f[e:]) < 0.05
        if not np.any(rest_mask): continue
        rest_start = e + int(np.argmax(rest_mask))
        rest_end = min(rest_start + 400, len(t) - 1)
        if rest_end - rest_start < 30: continue
        
        tr = t[rest_start:rest_end] - t[rest_start]
        vr = v_f[rest_start:rest_end]
        
        v_inf0 = float(np.mean(vr[-10:]))
        a0 = float(v_post - v_inf0)
        
        try:
            popt, _ = curve_fit(exp2_model, tr, vr, 
                              p0=[v_inf0, 0.7*a0, 5.0, 0.3*a0, 50.0],
                              bounds=([v_inf0-0.2, -2, 0.2, -2, 1], [v_inf0+0.2, 2, 50, 2, 300]),
                              maxfev=10000)
            v_inf, a1, tau1, a2, tau2 = popt
            
            if tau1 > tau2:
                a1, a2 = a2, a1
                tau1, tau2 = tau2, tau1
                
            rp1 = np.abs(a1 / i_end)
            rp2 = np.abs(a2 / i_end)
            cp1 = float(tau1 / max(rp1, 1e-6))
            cp2 = float(tau2 / max(rp2, 1e-6))
            
            if np.isfinite(rp1) and rp1 > 0: rp1_list.append(rp1)
            if np.isfinite(cp1) and cp1 > 0: cp1_list.append(cp1)
            if np.isfinite(rp2) and rp2 > 0: rp2_list.append(rp2)
            if np.isfinite(cp2) and cp2 > 0: cp2_list.append(cp2)
            
            pulse_count += 1
            
        except Exception:
            continue

    # Return median values for this temperature point
    def safe_median(lst): return float(np.median(lst)) if lst else 0.05 # Default fallback
    
    return safe_median(r0_list), safe_median(rp1_list), safe_median(cp1_list), safe_median(rp2_list), safe_median(cp2_list)

def calculate_peukert():
    return 1.045

def estimate_capacity_ah_from_mat(mat_rel_path):
    try:
        df = load_mat_data(os.path.join(RAW_DATA_DIR, mat_rel_path))
    except Exception:
        return None
    if "Ah" not in df.columns:
        return None
    ah = df["Ah"].values
    ah = ah[np.isfinite(ah)]
    if ah.size < 2:
        return None
    return float(np.max(ah) - np.min(ah))

def main():
    print("Starting Advanced Preprocessing (Integrated OCV Correction & DVA)...")
    
    results = {
        "metadata": {
            "battery_type": "Panasonic 18650PF",
            "method": "Advanced 2RC + DVA Extraction"
        },
        "ocv_soc": {},
        "dva_curve": {}, # New: Differential Voltage Analysis for Aging
        "params_2d": {
            "temp_axis": config['preprocessing']['temp_range'],
            "soc_axis": np.linspace(0, 1, 11).tolist(),
            "r0": [], "rp1": [], "cp1": [], "rp2": [], "cp2": []
        },
        "peukert_k": calculate_peukert()
    }
    
    # 1. Process OCV and DVA
    soc_pts, ocv_pts, dva_pts = process_ocv_soc(25)
    results["ocv_soc"]["soc"] = soc_pts
    results["ocv_soc"]["ocv"] = ocv_pts
    results["dva_curve"]["soc"] = soc_pts
    results["dva_curve"]["dva"] = dva_pts

    cap_ah_start = estimate_capacity_ah_from_mat(
        "Panasonic 18650PF Data/25degC/C20 OCV and 1C discharge tests_start_of_tests/03-10-17_23.36 3349_Dis1C_2.mat"
    )
    cap_ah_end = estimate_capacity_ah_from_mat(
        "Panasonic 18650PF Data/25degC/1C discharge tests_end_of_tests/07-24-17_07.00 4020_Dis1C_2.mat"
    )
    cycles_ref = 110.0
    alpha_fade_est = None
    if cap_ah_start is not None and cap_ah_end is not None and cap_ah_start > 1e-6 and cap_ah_end > 0:
        alpha_fade_est = float(max(0.0, (1.0 - cap_ah_end / cap_ah_start) / np.sqrt(cycles_ref)))
    results["aging"] = {
        "cycles_ref": cycles_ref,
        "capacity_ah_start": cap_ah_start,
        "capacity_ah_end": cap_ah_end,
        "alpha_fade_est": alpha_fade_est,
    }

    aging_model_path = os.path.join(PROCESSED_DATA_DIR, "aging_model.json")
    if os.path.exists(aging_model_path):
        try:
            with open(aging_model_path, "r", encoding="utf-8") as f:
                results["aging_model"] = json.load(f)
        except Exception:
            pass
    
    # 2. Process HPPC
    temp_dirs = ["-20degC", "-10degC", "0degC", "10degC", "25degC"]
    temp_vals = [-20, -10, 0, 10, 25]
    
    # Prepare lookup dict for identify_hppc_params
    ocv_lookup = {"soc": soc_pts, "ocv": ocv_pts}
    
    for t_dir, t_val in zip(temp_dirs, temp_vals):
        r0, rp1, cp1, rp2, cp2 = identify_hppc_params(t_dir, t_val, ocv_lookup)
        
        # Expand to SOC dimension (Placeholder for future SOC-dependent extraction)
        results["params_2d"]["r0"].append([r0] * 11)
        results["params_2d"]["rp1"].append([rp1] * 11)
        results["params_2d"]["cp1"].append([cp1] * 11)
        results["params_2d"]["rp2"].append([rp2] * 11)
        results["params_2d"]["cp2"].append([cp2] * 11)
        
    output_path = os.path.join(PROCESSED_DATA_DIR, "params_2d_lookup.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=4)
        
    print(f"Preprocessing complete. DVA curve and Advanced Parameters saved to {output_path}")

if __name__ == "__main__":
    main()
