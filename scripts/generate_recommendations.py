import json
import os
import numpy as np

def generate_recommendations():
    """
    Translates sensitivity analysis results into actionable user advice.
    """
    results_path = "results/analysis/analysis_results.json"
    if not os.path.exists(results_path):
        return "Analysis results not found. Please run experiments/run_advanced_analysis.py first."

    with open(results_path, "r") as f:
        data = json.load(f)

    indices = data["sobol_indices"]
    st = dict(zip(indices["names"], indices["ST"]))
    
    # Sort factors by importance
    sorted_factors = sorted(st.items(), key=lambda x: x[1], reverse=True)
    
    report = []
    report.append("# 2026 MCM Problem A: Smartphone Battery Optimization Report")
    report.append("\n## 1. Key Drivers of Battery Drain (Global Sensitivity)")
    report.append("Our Sobol sensitivity analysis identifies the following factors as primary contributors to battery depletion:")
    
    for factor, score in sorted_factors:
        impact = "High" if score > 0.3 else "Medium" if score > 0.1 else "Low"
        description = {
            "brightness": "Screen illumination power draw.",
            "cpu_load": "Computational intensity and associated thermal heat generation.",
            "signal_dbm": "Network search and transmission power in low-signal areas.",
            "temp_amb": "Electrochemical efficiency loss and thermal management overhead.",
            "cycles": "Long-term capacity fade and internal resistance growth."
        }.get(factor, "")
        report.append(f"- **{factor.replace('_', ' ').title()}** (Impact: {impact}, Index: {score:.3f}): {description}")

    report.append("\n## 2. Practical Recommendations for Users")
    
    # Quantitative advice based on brightness analysis
    b_data = data["recommendations"]
    max_life = max(b_data["tte_hours"])
    min_life = min(b_data["tte_hours"])
    savings = (max_life - min_life) / min_life * 100
    
    report.append(f"### A. Screen Management")
    report.append(f"- **Reduce Brightness**: Reducing brightness from 100% to 20% can extend battery life by approximately **{savings:.1f}%** under typical loads.")
    report.append("- **Adaptive Refresh Rate**: Enable 'Auto' or 60Hz mode to minimize GPU/Display driver overhead.")

    report.append("\n### B. Environmental Awareness")
    report.append("- **Temperature Management**: Avoid extreme temperatures. High temperatures accelerate chemical degradation (aging), while low temperatures increase internal resistance, leading to larger voltage drops and earlier shutdown.")
    if st.get("temp_amb", 0) > 0.1:
        report.append("- **Thermal Optimization**: Our model shows that ambient temperature significantly impacts efficiency. Keep the device between 15°C and 35°C for optimal performance.")

    report.append("\n### C. Connectivity and Background")
    report.append("- **Background Task Throttling**: Limit high-frequency background updates (bg_hz) when the battery is low.")
    if st.get("signal_dbm", 0) > 0.15:
        report.append("- **Network Mode**: In weak signal areas (<-100 dBm), switch to Airplane Mode or Wi-Fi to prevent the modem from entering high-power search states.")

    report.append("\n## 3. Aging Diagnostics (DVA)")
    params_path = "data/processed/params_2d_lookup.json"
    if os.path.exists(params_path):
        with open(params_path, "r") as f:
            params = json.load(f)
        dva = None
        soc = None
        if isinstance(params.get("dva_curve", None), dict):
            soc = params["dva_curve"].get("soc", None)
            dva = params["dva_curve"].get("dva", None)
        if soc is not None and dva is not None and len(soc) == len(dva) and len(soc) > 50:
            soc_arr = np.asarray(soc, dtype=float)
            dva_arr = np.asarray(dva, dtype=float)
            # Find local maxima in dV/dSOC
            from scipy.signal import find_peaks
            peak_indices, _ = find_peaks(dva_arr, height=np.mean(dva_arr))
            if len(peak_indices) > 0:
                # Sort peaks by height
                peak_indices = peak_indices[np.argsort(dva_arr[peak_indices])][::-1]
                peaks = [float(soc_arr[i]) * 100 for i in peak_indices[:3]]
                report.append("Differential Voltage Analysis (dV/dSOC) peaks provide a fingerprint of electrode processes.")
                report.append(f"- Identified major |dV/dSOC| peaks at SOC: {', '.join([f'{p:.1f}%' for p in peaks])}")
                report.append("- Shift in these peaks over time indicates Loss of Active Material (LAM) or Lithium Inventory (LLI).")
            else:
                report.append("- DVA peaks were too smooth to identify specific peaks; likely indicative of a healthy, uniform electrode state.")
        else:
            report.append("DVA data found but could not be parsed reliably; skip mechanism attribution.")
    else:
        report.append("DVA data not found (missing data/processed/params_2d_lookup.json).")

    report.append("\n## 4. OS-Level Power Saving Strategies")
    report.append("- **Predictive SOC Management**: Use the 2RC Electro-thermal model to dynamically adjust CPU clock speeds based on real-time internal battery temperature, not just surface temperature.")
    report.append("- **Background Throttling**: Implement a frequency-based background task scheduler (bg_hz) that scales with current SOC levels.")
    report.append("- **Smart Thermal Throttling**: Instead of abrupt shutdowns, use the model to predict TTE and gradually reduce power consumption to meet a target 'last-until-home' time.")

    report.append("\n## 5. Model Strengths and Limitations")
    report.append("### Strengths")
    report.append("- **Physical Grounding**: Uses a 2RC equivalent circuit model coupled with thermal dynamics, rather than black-box regression.")
    report.append("- **Multi-Dimensional**: Accounts for aging, temperature, and diverse hardware loads.")
    report.append("- **GPU Accelerated**: Capable of running thousands of Sobol scenarios in seconds for robust sensitivity analysis.")
    report.append("### Limitations")
    report.append("- **Hardware Specificity**: Power coefficients for CPU/Display are based on generalized smartphone specs and may require per-device calibration.")
    report.append("- **Aging Data Scope**: While using the Multi-Stage dataset, the specific chemistry (NMC/LFP) may vary from the user's actual device.")

    report.append("\n---")
    report.append("*Report generated automatically by the MCM-2026 Battery Analysis Engine.*")

    output_path = "results/recommendation_report.md"
    with open(output_path, "w") as f:
        f.write("\n".join(report))
    
    return f"Recommendation report saved to {output_path}"

if __name__ == "__main__":
    print(generate_recommendations())
