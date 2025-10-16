import pandas as pd
import os

# ++       ++
# DATA LOADER
# ++       ++
# - Loads, cleans, and merges both datasets ready for analysis.

class DataLoader:
    def __init__(self, dataset1_path, dataset2_path):
        self.dataset1_path = dataset1_path
        self.dataset2_path = dataset2_path

    # ++     ++
    # LOAD DATA
    # ++     ++
    def load_and_merge(self):
        print("[DataLoader] Loading and merging datasets...")

        # - Read both CSVs into DataFrames
        d1 = pd.read_csv(self.dataset1_path)
        d2 = pd.read_csv(self.dataset2_path)

        # - Standardise column names (lowercase, trimmed)
        d1.columns = d1.columns.str.strip().str.lower()
        d2.columns = d2.columns.str.strip().str.lower()

        # - Map numeric seasons to readable labels
        season_map = {0: "winter", 1: "spring", 2: "summer", 3: "autumn"}
        if "season" in d1.columns:
            d1["season_label"] = d1["season"].map(season_map)
        else:
            d1["season_label"] = "unknown"

        # - Merge datasets on shared 'month' column
        merged = pd.merge(d1, d2, on=["month"], how="inner")

        print(f"[DataLoader] Merge successful > {merged.shape[0]} rows × {merged.shape[1]} columns.")
        return merged
