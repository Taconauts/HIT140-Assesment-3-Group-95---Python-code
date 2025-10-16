# Class: HIT140
# Assesment: 3 - Investegation B
# Group 95 - Author : Nicholas Vecera Student ID: S383647

# Package installation check & Main Controller - Runs The data Pipeline
# - Runs the full workflow for HIT140 Assessment 3 – Investigation B.
# - Automatically installs required Python packages if missing.
# Flow:
# 1. Load & Merge Data
# 2. Analyse Merged Data
# 3. Generate & Visualise Data
# 4. Output and Save results

import importlib
import subprocess
import sys
import os

# Package Installation Check  
# Makes sure all required packages are installed to run the analysis
# Checks for required libraries and installs any missing ones.

def install_packages():
    required = ["pandas", "scipy", "statsmodels", "matplotlib", "seaborn"]
    for pkg in required:
        try:
            importlib.import_module(pkg)
        except ImportError:
            print(f"[Setup] Installing missing package: {pkg} ...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])

# Main imports after ensuring packages are installed
from models.data_loader import DataLoader
from models.analyser import Analyser
from models.visualiser import Visualiser
from models.report_writer import ReportWriter

def main():
    print("\nHIT140 Assessment 3 - Investigation B: Seasonal Behaviour\n")

    # - Step 1 – Load and merge both datasets
    loader = DataLoader("dataset1.csv", "dataset2.csv")
    merged_data = loader.load_and_merge()

    # - Step 2 – Run full statistical analysis
    analyser = Analyser(merged_data)
    summary_text = analyser.run_full_analysis()

    # - Step 3 – Generate and save visual outputs
    visualiser = Visualiser(merged_data)
    visualiser.generate_plots()

    # - Step 4 – Save printed results to a text file
    writer = ReportWriter(summary_text)
    writer.save_summary()

    print("\n Analysis complete > outputs stored in /output.\n")

if __name__ == "__main__":
    main()