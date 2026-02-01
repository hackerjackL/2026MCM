import os
import sys
import subprocess
import time

def run_command(command, description):
    print(f"\n>>> {description}...")
    start_time = time.time()
    try:
        # Using sys.executable to ensure we use the same environment
        result = subprocess.run([sys.executable] + command, check=True, capture_output=True, text=True)
        print(result.stdout)
        elapsed = time.time() - start_time
        print(f"--- Completed in {elapsed:.2f}s ---")
    except subprocess.CalledProcessError as e:
        print(f"!!! Error during {description}:")
        print(e.stderr)
        sys.exit(1)

def main():
    print("====================================================")
    print("   2026 MCM Problem A: Winning Battery Pipeline    ")
    print("====================================================")
    
    # 1. Environment Setup
    project_root = os.path.dirname(os.path.abspath(__file__))
    os.environ["PYTHONPATH"] = project_root
    
    # Create necessary directories
    os.makedirs("results/analysis", exist_ok=True)
    os.makedirs("results/figures", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    
    # 2. Aging Dataset Feature Table + Aging Model Fit
    # Optimization: Using parallel processing for feature extraction
    run_command(
        ["scripts/prepare_aging_features.py", "--zip_limit", "0"],
        "Preparing Aging Dataset Feature Table (Multi-Stage, Full Scale)"
    )
    run_command(
        ["scripts/train_aging_models.py"],
        "Fitting Aging Model from Multi-Stage Feature Table"
    )

    # 3. Data Preprocessing (White-box Parameter Identification)
    run_command(
        ["scripts/preprocess.py"], 
        "Extracting Physical Parameters from Panasonic 18650PF Dataset"
    )

    # 4. Advanced Analysis (Sobol Sensitivity & GPU Simulation)
    run_command(
        ["experiments/run_advanced_analysis.py"], 
        "Running Global Sensitivity Analysis (GPU Accelerated)"
    )

    # 4. Visualization (Generating 20+ Paper-Quality Figures)
    run_command(
        ["scripts/plot_all_figures.py"], 
        "Generating Comprehensive Visualizations for Report"
    )

    # 5. Recommendation Generation
    run_command(
        ["scripts/generate_recommendations.py"], 
        "Generating Scientist-Level Recommendation Report"
    )

    print("\n" + "="*52)
    print("PIPELINE COMPLETE: All requirements addressed.")
    print("1. Model: 2RC Electro-thermal ODE in core/torch_engine/")
    print("2. TTE: Batch predictions in results/analysis/")
    print("3. Sensitivity: Sobol indices in results/analysis/")
    print("4. Recommendations: Detailed report in results/recommendation_report.md")
    print("="*52)

if __name__ == "__main__":
    main()
