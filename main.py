import os
import subprocess

def run_all():
    print("==================================================")
    print("2026 MCM Problem A: Automated Simulation Pipeline")
    print("==================================================\n")
    
    scripts = [
        "scripts/preprocess.py",
        "train_pinn.py",
        "run_p7_comprehensive.py",
        "run_p7_validation_udds.py",
        "run_p7_sobol_ranking.py",
        "run_p7_aging_impact.py",
        "run_p7_uncertainty.py",
        "run_p7_saving_strategy.py",
        "run_p7_generalization.py",
        "run_p7_decision_map.py",
        "run_p7_parameter_viz.py",
        "run_p7_assumption_test.py",
        "scripts/export_all_results.py"
    ]
    
    for script in scripts:
        print(f"--> Executing {script}...")
        try:
            # Use python to run
            subprocess.run(["python", script], check=True)
        except Exception as e:
            print(f"Error executing {script}: {e}")
            
    print("\n==================================================")
    print("Pipeline Complete! All assets saved to results/")
    print("==================================================")

if __name__ == "__main__":
    run_all()
