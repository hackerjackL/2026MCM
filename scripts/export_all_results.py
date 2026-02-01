import pandas as pd
import os
import json

def export_results():
    print("Consolidating all experiment results into final CSV...")
    
    records = []

    report_path = "results/final_report.json"
    if not os.path.exists(report_path):
        raise FileNotFoundError("results/final_report.json not found. Run the pipeline first.")

    with open(report_path, "r", encoding="utf-8") as f:
        report = json.load(f)

    for sc in report.get("tte_scenarios", []):
        records.append({
            "Category": "TTE Scenario",
            "Experiment": sc.get("name", ""),
            "Metric": "TTE (hours)",
            "Value": sc.get("tte_hours", None)
        })
        records.append({
            "Category": "TTE Scenario",
            "Experiment": sc.get("name", ""),
            "Metric": "Current (A)",
            "Value": sc.get("current_a_total", sc.get("i_a", None))
        })
        records.append({
            "Category": "TTE Scenario",
            "Experiment": sc.get("name", ""),
            "Metric": "Ambient Temp (C)",
            "Value": sc.get("t_amb_c", None)
        })

    uq = report.get("tte_uncertainty", {})
    records.append({"Category": "Uncertainty", "Experiment": "Monte Carlo", "Metric": "Mean TTE (hours)", "Value": uq.get("mean_h", None)})
    records.append({"Category": "Uncertainty", "Experiment": "Monte Carlo", "Metric": "Std TTE (hours)", "Value": uq.get("std_h", None)})
    records.append({"Category": "Uncertainty", "Experiment": "Monte Carlo", "Metric": "Samples", "Value": uq.get("mc_n", None)})

    sob = report.get("sobol", {})
    names = sob.get("names", [])
    s1 = sob.get("S1", [])
    st = sob.get("ST", [])
    for i, name in enumerate(names):
        records.append({"Category": "Sensitivity", "Experiment": name, "Metric": "Sobol S1", "Value": s1[i] if i < len(s1) else None})
        records.append({"Category": "Sensitivity", "Experiment": name, "Metric": "Sobol ST", "Value": st[i] if i < len(st) else None})
    
    df = pd.DataFrame(records)
    output_path = "results/final_experiment_results.csv"
    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"Final results exported to {output_path}")

if __name__ == "__main__":
    export_results()
