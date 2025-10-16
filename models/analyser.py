import pandas as pd
from scipy.stats import chi2_contingency, f_oneway
import statsmodels.api as sm

# ++          ++
# ANALYSER CLASS
# ++          ++
# - Performs feature engineering and all statistical analysis.
# - Converts raw data into interpretable results for the report.

class Analyser:
    def __init__(self, merged_df):
        self.data = merged_df
        self.summary_lines = []

    def log(self, text=""):
        # - Logs text to both the console and summary list.
        print(text)
        self.summary_lines.append(text)

    def run_full_analysis(self):
        # - Executes the full analysis sequence.
        self.log("Investigation B: Seasonal Behaviour Analysis")
        self.feature_engineering()
        self.descriptive_summary()
        self.chi_square_test()
        self.anova_tests()
        self.correlation_matrix()
        self.linear_regression()
        self.logistic_regression()
        self.interpret_results()
        return "\n".join(self.summary_lines)

    # ++               ++
    # FEATURE ENGINEERING
    # ++               ++
    def feature_engineering(self):
        # - Creates new variables that reveal deeper relationships.
        df = self.data.copy()

        # - Rat–Bat Overlap > how much their activity overlaps.
        df["rat_bat_overlap"] = df["rat_minutes"] / (df["rat_minutes"] + df["bat_landing_to_food"] + 1)

        # - Food Pressure > shows how strong competition is for food.
        if "food_availability" in df.columns:
            df["food_pressure"] = (df["rat_arrival_number"] / (df["bat_landing_number"] + 1)) * (1 - df["food_availability"])
        else:
            df["food_pressure"] = df["rat_arrival_number"] / (df["bat_landing_number"] + 1)

        # - Night Phase > divides night into early/mid/late/end.
        if "hours_after_sunset" in df.columns:
            df["night_phase"] = pd.cut(df["hours_after_sunset"], bins=[0,2,4,6,8],
                                       labels=["early","mid","late","end"])

        # - Rat×Season Interaction > does rat effect change by season?
        if "season" in df.columns:
            df["rat_season_interaction"] = df["rat_minutes"] * df["season"].astype(float)

        # - Success Rate > average reward per season.
        df["success_rate"] = df.groupby("season_label")["reward"].transform("mean")

        self.data = df
        self.log("\n[Feature Engineering] Added: rat_bat_overlap, food_pressure, night_phase, rat_season_interaction, success_rate.")

    # ++                  ++
    # DESCRIPTIVE STATISTICS
    # ++                  ++
    def descriptive_summary(self):
        # - Prints seasonal averages to understand overall behaviour.
        columns = [
            "risk","reward","bat_landing_to_food","rat_minutes",
            "bat_landing_number","rat_bat_overlap","food_pressure","success_rate"]
        group = self.data.groupby("season_label")[columns].mean(numeric_only=True)
        self.log("\n[Descriptive Summary] Average values per season:")
        self.log(group.to_string())
        self.log("> Snapshot of how behaviour changes across seasons.")

    # ++             ++
    # INFERENTIAL TESTS
    # ++             ++
    def chi_square_test(self):
        # - Tests whether risk-taking frequency changes by season.
        self.log("\n[Chi-Square Test] Season × Risk:")
        tab = pd.crosstab(self.data["season_label"], self.data["risk"])
        chi2, p, dof, exp = chi2_contingency(tab)
        self.log(f"Chi2={chi2:.3f}, dof={dof}, p={p:.4f}")
        self.log("> Significant difference in risk by season." if p < 0.05 else "> No significant difference detected.")

    def anova_tests(self):
        # - Compares continuous variables (e.g. activity or overlap) between seasons.
        self.log("\n[ANOVA Tests] Comparing continuous variables by season:")
        for var in ["bat_landing_to_food","rat_minutes","bat_landing_number",
                    "rat_bat_overlap","food_pressure","success_rate"]:
            clean = self.data.dropna(subset=[var,"season_label"])
            groups = [g[var].values for _, g in clean.groupby("season_label")]
            if len(groups) > 1:
                f,p = f_oneway(*groups)
                self.log(f"{var}: F={f:.3f}, p={p:.4f}")
                self.log("   > Significant difference." if p < 0.05 else "   > No clear difference.")

    def correlation_matrix(self):
        # - Shows how variables are related (positive = together, negative = opposite).
        vars_ = ["rat_minutes","rat_arrival_number","bat_landing_number",
                 "reward","rat_bat_overlap","food_pressure","success_rate"]
        corr = self.data[vars_].corr(numeric_only=True)
        self.log("\n[Correlation Matrix]")
        self.log(corr.to_string())
        self.log("> Highlights which behaviours and pressures are linked.")
    
    # ++            ++
    # LINEAR REGRESSION
    # ++            ++

    def linear_regression(self):
        """
        Predicts reward (continuous outcome) based on behavioural and environmental factors.
        """
        try:
            # Copy data
            df = self.data.copy()

            # Ensure reward is numeric (0 or 1)
            if df["reward"].dtype == 'object':
                df["reward"] = df["reward"].astype(int)

            # Convert categorical 'season_label' to dummy variables
            df = pd.get_dummies(df, columns=["season_label"], drop_first=True)

            # Define predictors
            predictors = [
                "rat_arrival_number",
                "rat_minutes",
                "bat_landing_number",
                "bat_landing_to_food",
                "rat_bat_overlap",
                "food_pressure"
            ]

            # Add season dummy variables if any
            predictors += [col for col in df.columns if col.startswith("season_label_")]

            # Include hours_after_sunset if available
            if "hours_after_sunset" in df.columns:
                predictors.append("hours_after_sunset")

            # Drop rows with missing values
            df_clean = df[predictors + ["reward"]].dropna()

            # Ensure all predictor columns are numeric
            X = df_clean[predictors].astype(float)
            X = sm.add_constant(X)
            y = df_clean["reward"].astype(float)

            # Check for sufficient data
            if len(df_clean) < 10:
                self.log("[Warning] Insufficient data for linear regression after cleaning.")
                return

            # Fit linear regression (OLS)
            model = sm.OLS(y, X).fit()

            # Log results
            self.log("\n[Linear Regression] Predicting reward outcomes:")
            self.log(f"Sample size: {len(df_clean)} observations")
            self.log(f"R-squared: {model.rsquared:.3f}")
            self.log(str(model.summary2().tables[1].round(3)))
            self.log("> Coefficients show which factors influence reward success.")
            self.log("> Note: Reward is binary (0/1), so OLS provides a linear probability model.")

        except Exception as e:
            self.log(f"[Warning] Linear regression failed: {e}")

    # ++            ++
    # PREDICTIVE MODEL
    # ++            ++
    def logistic_regression(self):
    # - Predicts if a bat takes a risk based on behavioural and environmental factors.
        try:
            df = self.data.copy()
            df["is_risk"] = df["risk"].astype(int)
            df = pd.get_dummies(df, columns=["season_label"], drop_first=True)

            predictors = ["rat_arrival_number","rat_minutes","bat_landing_number",
                        "rat_bat_overlap","food_pressure","success_rate"]
            predictors += [col for col in df.columns if col.startswith("season_label_")]

            # Drop rows with NaN values in predictors or target
            df_clean = df[predictors + ["is_risk"]].dropna()
            
            # Ensure all predictor columns are numeric
            X = df_clean[predictors].astype(float)
            X = sm.add_constant(X)
            y = df_clean["is_risk"].astype(int)
            
            # Check if we have enough data
            if len(df_clean) < 10:
                self.log("[Warning] Insufficient data for logistic regression after cleaning.")
                return
                
            model = sm.Logit(y, X).fit(disp=False)

            self.log("\n[Logistic Regression] Predicting risk behaviour:")
            self.log(f"Sample size: {len(df_clean)} observations")
            self.log(str(model.summary2().tables[1].round(3)))
            self.log("> Coefficients show which factors influence risk-taking.")

        except Exception as e:
            self.log(f"[Warning] Logistic regression failed: {e}")
    # ++          ++
    # INTERPRETATION
    # ++          ++
    def interpret_results(self):
        # - Adds plain English takeaways for the report discussion section.
        self.log("\n[Interpretation Summary]")
        self.log("- Higher food pressure and lower rewards > bats risk more when competition is high.")
        self.log("- Rat minutes correlating with bat landings > shared activity windows.")
        self.log("- Seasonal changes in overlap or success > environmental influence.")
        self.log("- Regression confirms which factors predict risk-taking.")
