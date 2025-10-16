import os
import matplotlib.pyplot as plt
import seaborn as sns

# ++            ++
# VISUALISER CLASS
# ++            ++
# - Creates and saves clear visual graphs for the report.

class Visualiser:
    def __init__(self, merged_df):
        self.data = merged_df
        self.output_dir = "output"
        os.makedirs(self.output_dir, exist_ok=True)
        sns.set_style("whitegrid")

    # ++        ++
    # CREATE PLOTS
    # ++        ++
    def generate_plots(self):
        print("[Visualiser] Generating charts...")

        # - Bar chart – average risk per season #
        plt.figure()
        sns.barplot(x="season_label", y="risk", data=self.data, ci=95)
        plt.title("Risk-taking by Season")
        plt.xlabel("Season")
        plt.ylabel("Average Risk Rate")
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "risk_by_season.png"))
        plt.close()

        # - Scatter – rat activity vs bat landings
        plt.figure()
        sns.scatterplot(x="rat_minutes", y="bat_landing_number", hue="season_label", data=self.data)
        plt.title("Rat Activity vs Bat Landings (by Season)")
        plt.xlabel("Rat Minutes (per 30 min)")
        plt.ylabel("Bat Landings")
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "rats_vs_bats.png"))
        plt.close()

        # - Scatter – food pressure vs risk
        if "food_pressure" in self.data.columns:
            plt.figure()
            sns.scatterplot(x="food_pressure", y="risk", hue="season_label", data=self.data)
            plt.title("Food Pressure vs Risk-taking")
            plt.xlabel("Food Pressure Index")
            plt.ylabel("Risk (0 = avoid, 1 = take)")
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, "foodpressure_vs_risk.png"))
            plt.close()

        print("[Visualiser] Charts saved to /output.")
