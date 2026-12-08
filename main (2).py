"""
=====================================================================================
 A Data-Driven Analysis of Irrigated and Rainfed Palay in Philippine Provinces, 2015 to 2025
 PIPELINE: cleaning -> transformation -> analysis & visualization
=====================================================================================

PART 1  Data cleaning     : types, categories, duplicates, invalid values, missing values,
                            rows with an exact 0, outliers, blank/0.00 columns
PART 2  Transformation    : Total_Production_mt, Total_Area_ha, Yield_Total_t_ha,
                            Yield_Irrigated_t_ha, Yield_Rainfed_t_ha, Irrigation_Share_pct
PART 3  Analysis + figures: one block per research question, numbered exactly as in the paper
                            (RQ1 -> Method 1 -> Result 1 -> Conclusion 1, and so on)

    RQ1  Changes in production, area harvested and yield; provinces with the highest and
         lowest yields                                            Figures 1-2
    RQ2  Irrigated vs rainfed yield (paired t-test, Cohen's dz)   Figure 3
    RQ3  Yield vs irrigation share (Pearson r, regression,
         share classes, correlation matrix)                       Figures 4-5
    RQ4  Prediction accuracy vs previous-year baseline (annual 2023-2025),
         predictor contribution, and a first-semester 2026 check  Figures 6-8

Input file (same folder as this script):
    Data.xlsx               sheet "Clean_Data": tidy annual province-year table, PSA 2015-2025 (RQ1-RQ4)
                            sheet "RQ4_Sem1_2015_2026": first-semester (Jan-Jun) data, 2026 preliminary (RQ4 only)

Output files:
    Data_transformed.xlsx   cleaned + transformed data, cleaning report       (Parts 1-2)
    figures/Figure_XX_*.png 8 figures used in Results and Discussion          (Part 3)
    Analysis_Results.xlsx   numbers behind each figure, tests, captions       (Part 3)

Run:  python main.py
Requires: pandas, numpy, openpyxl, matplotlib, scipy, scikit-learn
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from openpyxl.styles import Font
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ------------------------------------------------------------------ SETTINGS
TIDY_FILE = "Data.xlsx"                  # input tidy table
SHEET_NAME = "Clean_Data"
OUTPUT_FILE = "Data_transformed.xlsx"    # output of Parts 1-2
RESULTS_FILE = "Analysis_Results.xlsx"   # output of Part 3
OUT_DIR = "figures"

CAT_COLS = ["Province", "Region"]
KEY_COLS = ["Province", "Region", "Year"]
NUM_COLS = ["Prod_Irrigated_mt", "Prod_Rainfed_mt", "Area_Irrigated_ha", "Area_Rainfed_ha"]
YEAR_MIN, YEAR_MAX = 2015, 2025          # study period
OUTLIER_IQR_K = 3.0
DROP_ROWS_WITH_ANY_ZERO = True           # drop any row that has an exact 0 in ANY numeric column
TRAIN_YEARS = range(2016, 2023)          # 2016-2022 (2015 has no previous-year yield)
TEST_YEARS = range(2023, 2026)           # 2023-2025 validation
SEED = 42

report = []                              # cleaning log -> "Cleaning_Report" sheet


def log(step, detail):
    report.append((step, detail))
    print(f"[{step}] {detail}")


def fp(p):
    """Format p-values for reporting (APA style)."""
    return "< .001" if p < 0.001 else f"{p:.3f}".lstrip("0")


# =====================================================================================
# PART 1 + 2. DATA CLEANING AND DATA TRANSFORMATION  (starts from Data.xlsx)
# =====================================================================================
if not os.path.exists(TIDY_FILE):
    sys.exit(f"Put {TIDY_FILE} (sheet '{SHEET_NAME}') in this folder.")

df = pd.read_excel(TIDY_FILE, sheet_name=SHEET_NAME)
log("Load", f"{df.shape[0]} rows x {df.shape[1]} columns from {TIDY_FILE}")

# 2. DATA TYPES
df.columns = df.columns.str.strip()
for c in NUM_COLS:
    # handles stray text such as "..", "-", "N/A", "1,234"
    df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", "", regex=False), errors="coerce")
df["Year"] = pd.to_numeric(df["Year"], errors="coerce").astype("Int64")
log("Data types", "Numeric columns -> float, Year -> integer, unparseable text -> blank")

# 3. STANDARDIZE CATEGORIES
for c in CAT_COLS:
    df[c] = (df[c].astype(str)
                  .str.replace(r"\s+", " ", regex=True)
                  .str.strip()
                  .replace({"nan": np.nan, "": np.nan}))
df["Region"] = df["Region"].str.upper()


# Only fix case when the whole province name is ALL CAPS or all lower; leave proper names alone
def fix_case(s):
    if isinstance(s, str) and (s.isupper() or s.islower()):
        return s.title().replace(" Del ", " del ")
    return s

df["Province"] = df["Province"].map(fix_case)
log("Standardize", f"{df['Province'].nunique()} provinces, {df['Region'].nunique()} regions after trimming/case fix")

# 4. DUPLICATES
n0 = len(df)
df = df.drop_duplicates()
n_exact = n0 - len(df)
n1 = len(df)
df = df.drop_duplicates(subset=KEY_COLS, keep="first")
n_key = n1 - len(df)
log("Duplicates", f"removed {n_exact} exact duplicates and {n_key} repeated province-region-year records")

# 5. INVALID VALUES
bad_year = df["Year"].isna() | ~df["Year"].between(YEAR_MIN, YEAR_MAX)
neg = (df[NUM_COLS] < 0).any(axis=1)
missing_key = df[CAT_COLS].isna().any(axis=1)
inconsistent = (
    ((df["Prod_Irrigated_mt"] > 0) & (df["Area_Irrigated_ha"] == 0)) |
    ((df["Prod_Rainfed_mt"] > 0) & (df["Area_Rainfed_ha"] == 0)) |
    ((df["Area_Irrigated_ha"] > 0) & (df["Prod_Irrigated_mt"] == 0)) |
    ((df["Area_Rainfed_ha"] > 0) & (df["Prod_Rainfed_mt"] == 0))
)
invalid = bad_year | neg | missing_key
log("Invalid", f"{bad_year.sum()} bad years, {neg.sum()} negative values, "
               f"{missing_key.sum()} rows missing province/region -> removed")
log("Invalid", f"{(inconsistent & ~invalid).sum()} rows with production/area mismatch (kept, listed in sheet)")
mismatch_rows = df[inconsistent & ~invalid].copy()
df = df[~invalid].copy()

# 6. MISSING VALUES
before = df[NUM_COLS].isna().sum().sum()
all_blank = df[NUM_COLS].isna().all(axis=1)
df = df[~all_blank]
log("Missing", f"{before} blank numeric cells; dropped {all_blank.sum()} rows with no data at all")
# Remaining blanks are NOT filled: a missing measurement is not the same as zero production.
log("Missing", f"{df[NUM_COLS].isna().sum().sum()} blank cells left as-is (not imputed)")

# 6b. DROP ROWS WITH AN EXACT 0 IN ANY NUMERIC COLUMN
if DROP_ROWS_WITH_ANY_ZERO:
    has_zero = (df[NUM_COLS] == 0).any(axis=1)
    zero_rows = df[has_zero].copy()
    df = df[~has_zero]
    log("Zero values", f"dropped {has_zero.sum()} rows that have an exact 0 in any numeric column")
else:
    zero_rows = df.iloc[0:0].copy()


# 7. OUTLIERS (judged within each province, since provinces differ hugely in size)
def iqr_outliers(s, k=OUTLIER_IQR_K):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return (s < q1 - k * iqr) | (s > q3 + k * iqr)


flags = pd.DataFrame({c: df.groupby("Province")[c].transform(iqr_outliers) for c in NUM_COLS})
df["Outlier_Flag"] = flags.any(axis=1)
outlier_rows = df[df["Outlier_Flag"]]
log("Outliers", f"{len(outlier_rows)} rows flagged ({OUTLIER_IQR_K} x IQR within province); kept, see Outlier_Flag")

# 8. DROP COLUMNS THAT ARE ALL BLANK / 0.00
dropped_cols = [c for c in NUM_COLS if (df[c].fillna(0) == 0).all()]
df = df.drop(columns=dropped_cols)
log("Drop columns", f"all blank/0.00 columns dropped: {dropped_cols if dropped_cols else 'none'}")


# 9. DATA TRANSFORMATION (new indicator columns, per province-region-year)
#    Total_Production_mt  = Prod_Irrigated_mt + Prod_Rainfed_mt
#    Total_Area_ha        = Area_Irrigated_ha + Area_Rainfed_ha
#    Yield_Total_t_ha     = Total_Production_mt / Total_Area_ha
#    Yield_Irrigated_t_ha = Prod_Irrigated_mt / Area_Irrigated_ha
#    Yield_Rainfed_t_ha   = Prod_Rainfed_mt / Area_Rainfed_ha
#    Irrigation_Share_pct = Area_Irrigated_ha / Total_Area_ha * 100
def safe_div(num, den):
    """Division that returns blank (NaN) instead of inf when the denominator is 0/blank."""
    return num / den.where(den > 0)


df["Total_Production_mt"] = df["Prod_Irrigated_mt"] + df["Prod_Rainfed_mt"]
df["Total_Area_ha"] = df["Area_Irrigated_ha"] + df["Area_Rainfed_ha"]
df["Yield_Total_t_ha"] = safe_div(df["Total_Production_mt"], df["Total_Area_ha"])
df["Yield_Irrigated_t_ha"] = safe_div(df["Prod_Irrigated_mt"], df["Area_Irrigated_ha"])
df["Yield_Rainfed_t_ha"] = safe_div(df["Prod_Rainfed_mt"], df["Area_Rainfed_ha"])
df["Irrigation_Share_pct"] = safe_div(df["Area_Irrigated_ha"], df["Total_Area_ha"]) * 100

NEW_COLS = ["Total_Production_mt", "Total_Area_ha", "Yield_Total_t_ha",
            "Yield_Irrigated_t_ha", "Yield_Rainfed_t_ha", "Irrigation_Share_pct"]
raw_cols = [c for c in NUM_COLS if c in df.columns]
df = df[KEY_COLS + raw_cols + NEW_COLS + ["Outlier_Flag"]]
log("Transformation", f"added {len(NEW_COLS)} columns: {', '.join(NEW_COLS)}")
log("Transformation", f"{df[NEW_COLS].isna().sum().sum()} blank results (division by zero area)")

# quick sanity checks on the new columns
checks = pd.DataFrame({
    "Min": df[NEW_COLS].min(), "Median": df[NEW_COLS].median(),
    "Mean": df[NEW_COLS].mean(), "Max": df[NEW_COLS].max()}).round(2)
checks.insert(0, "Column", checks.index)
summary = pd.DataFrame({
    "Item": ["Records (province-year rows)", "Provinces", "Regions", "Years covered"],
    "Value": [len(df), df["Province"].nunique(), df["Region"].nunique(),
              f"{df['Year'].min()} - {df['Year'].max()}"]})
formulas = pd.DataFrame({
    "Column": NEW_COLS,
    "Formula": ["Prod_Irrigated_mt + Prod_Rainfed_mt",
                "Area_Irrigated_ha + Area_Rainfed_ha",
                "Total_Production_mt / Total_Area_ha",
                "Prod_Irrigated_mt / Area_Irrigated_ha",
                "Prod_Rainfed_mt / Area_Rainfed_ha",
                "Area_Irrigated_ha / Total_Area_ha x 100"],
    "Unit": ["metric tons", "hectares", "t/ha", "t/ha", "t/ha", "% of harvested area"]})
print(checks.to_string(index=False))

# 10. SAVE
df = df.sort_values(KEY_COLS).reset_index(drop=True)
with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as xw:
    df.to_excel(xw, sheet_name="Transformed_Data", index=False)
    pd.DataFrame(report, columns=["Step", "Detail"]).to_excel(xw, sheet_name="Cleaning_Report", index=False)
    summary.to_excel(xw, sheet_name="Transformation_Summary", index=False)
    formulas.to_excel(xw, sheet_name="Formulas", index=False)
    checks.to_excel(xw, sheet_name="Sanity_Checks", index=False)
    outlier_rows.to_excel(xw, sheet_name="Outliers", index=False)
    mismatch_rows.to_excel(xw, sheet_name="Prod_Area_Mismatch", index=False)
    zero_rows.to_excel(xw, sheet_name="Dropped_Zero_Rows", index=False)
    for ws in xw.book.worksheets:
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = min(
                max(len(str(c.value)) if c.value is not None else 0 for c in col) + 2, 60)
        ws.freeze_panes = "A2"
    ws = xw.book["Transformed_Data"]
    for row in ws.iter_rows(min_row=2):
        for c in row[3:11]:
            c.number_format = "#,##0.00"
        row[2].number_format = "0"

print(f"\nDone. Final shape: {df.shape}. Saved to {OUTPUT_FILE}")


# =====================================================================================
# PART 3. ANALYSIS AND VISUALIZATION  (one block per research question, as in the paper)
#   RQ1  Method 1  Fig 1-2  trends 2015-2025, ranking of provinces by mean yield
#   RQ2  Method 2  Fig 3    paired t-test, Cohen's dz, boxplots
#   RQ3  Method 3  Fig 4-5  Pearson r, regression, share classes, correlation matrix
#   RQ4  Method 4  Fig 6-7  linear regression / random forest vs previous-year baseline,
#                           permutation importance and standardized coefficients
# =====================================================================================
os.makedirs(OUT_DIR, exist_ok=True)
# ------------------------------------------------------------------ STYLE
BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#4D4D4D"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "axes.labelsize": 9, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "grid.linewidth": 0.6, "legend.frameon": False, "figure.dpi": 100,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})
SOURCE = "Source: Philippine Statistics Authority (PSA), annual palay data, 2015-2025; author's computation."

# Region names are only used to label the province ranking table.
REGION_MAP = {
    "CORDILLERA ADMINISTRATIVE REGION (CAR)": "CAR", "REGION I (ILOCOS REGION)": "Region I (Ilocos)",
    "REGION II (CAGAYAN VALLEY)": "Region II (Cagayan Valley)",
    "REGION III (CENTRAL LUZON)": "Region III (Central Luzon)",
    "REGION IV-A (CALABARZON)": "Region IV-A (CALABARZON)", "MIMAROPA REGION": "MIMAROPA",
    "REGION V (BICOL REGION)": "Region V (Bicol)", "REGION VI (WESTERN VISAYAS)": "Region VI (Western Visayas)",
    "NEGROS ISLAND REGION": "Negros Island Region", "REGION VII (CENTRAL VISAYAS)": "Region VII (Central Visayas)",
    "REGION VIII (EASTERN VISAYAS)": "Region VIII (Eastern Visayas)",
    "REGION IX (ZAMBOANGA PENINSULA)": "Region IX (Zamboanga Pen.)",
    "REGION X (NORTHERN MINDANAO)": "Region X (Northern Mindanao)", "REGION XI (DAVAO REGION)": "Region XI (Davao)",
    "REGION XII (SOCCSKSARGEN)": "Region XII (SOCCSKSARGEN)", "REGION XIII (CARAGA)": "Region XIII (CARAGA)",
    "BANGSAMORO AUTONOMOUS REGION IN MUSLIM MINDANAO (BARMM)": "BARMM"}

captions = {}   # figure number -> (file, caption)


def save(fig, num, name, caption, note=None):
    """Add source note, save PNG, remember the caption."""
    fig.text(0.0, -0.01, (note + "\n" if note else "") + SOURCE, fontsize=6.8, color="#555555",
             ha="left", va="top")
    path = os.path.join(OUT_DIR, f"Figure_{num:02d}_{name}.png")
    fig.savefig(path)
    plt.close(fig)
    captions[num] = (os.path.basename(path), caption)
    print("saved", path)


# ------------------------------------------------------------------ LOAD
df = pd.read_excel(OUTPUT_FILE, sheet_name="Transformed_Data")   # transformed data saved in Part 2
df["Region_Std"] = df["Region"].map(REGION_MAP)
# Each province keeps its most recent region (Negros provinces moved to the Negros Island Region in 2024).
df["Region_Now"] = df["Province"].map(df.sort_values("Year").groupby("Province")["Region_Std"].last())
N_REC, N_PROV = len(df), df["Province"].nunique()
print(f"{N_REC} province-year records, {N_PROV} provinces")

# Method 1(a): only provinces with data in all 11 years are used for the yearly trends
n_years = df["Year"].nunique()
yrs_per_prov = df.groupby("Province")["Year"].nunique()
balanced = yrs_per_prov[yrs_per_prov == n_years].index
bal = df[df["Province"].isin(balanced)].copy()
print(f"balanced panel: {len(balanced)} provinces, {len(bal)} records")

results = {}   # sheet name -> DataFrame


def agg_yield(g):
    """Production-weighted indicators for a group of rows (total production / total area)."""
    return pd.Series({
        "Prod_Irrigated_mt": g.Prod_Irrigated_mt.sum(), "Prod_Rainfed_mt": g.Prod_Rainfed_mt.sum(),
        "Area_Irrigated_ha": g.Area_Irrigated_ha.sum(), "Area_Rainfed_ha": g.Area_Rainfed_ha.sum(),
        "Total_Production_mt": g.Total_Production_mt.sum(), "Total_Area_ha": g.Total_Area_ha.sum(),
        "Yield_Total": g.Total_Production_mt.sum() / g.Total_Area_ha.sum(),
        "Yield_Irrigated": g.Prod_Irrigated_mt.sum() / g.Area_Irrigated_ha.sum(),
        "Yield_Rainfed": g.Prod_Rainfed_mt.sum() / g.Area_Rainfed_ha.sum()})


def group_agg(frame, by):
    out = pd.DataFrame({k: agg_yield(g) for k, g in frame.groupby(by)}).T
    out.index.names = [by] if isinstance(by, str) else list(by)
    return out


# =====================================================================================
# RQ1 / OBJECTIVE 1 / METHOD 1 / RESULT 1 / CONCLUSION 1
# =====================================================================================
# ---- Method 1(a): yearly totals, percent change 2015-2025, irrigated share of production
nat = group_agg(bal, "Year")
nat["Irrigation_Share_pct"] = nat.Area_Irrigated_ha / nat.Total_Area_ha * 100
nat["Irrigated_Share_of_Production_pct"] = nat.Prod_Irrigated_mt / nat.Total_Production_mt * 100
results["RQ1_National_Trend"] = nat.round(3).reset_index()

first, last = nat.iloc[0], nat.iloc[-1]
chg_rows = []
for label, col in [("Total production (mt)", "Total_Production_mt"), ("Total area harvested (ha)", "Total_Area_ha"),
                   ("Total yield (t/ha)", "Yield_Total"), ("Irrigated area (ha)", "Area_Irrigated_ha"),
                   ("Rainfed area (ha)", "Area_Rainfed_ha"), ("Irrigated yield (t/ha)", "Yield_Irrigated"),
                   ("Rainfed yield (t/ha)", "Yield_Rainfed")]:
    chg_rows.append([label, first[col], last[col], (last[col] / first[col] - 1) * 100])
chg_rows.append(["Irrigated-rainfed yield gap (t/ha)", first.Yield_Irrigated - first.Yield_Rainfed,
                 last.Yield_Irrigated - last.Yield_Rainfed, np.nan])
results["RQ1_Change_2015_2025"] = pd.DataFrame(
    chg_rows, columns=["Indicator", "2015", "2025", "Percent_change"]).round(3)
print("\n[RQ1] Change 2015-2025 (balanced panel)\n", results["RQ1_Change_2015_2025"].to_string(index=False))
print("Irrigated share of production, min-max (%):",
      round(nat.Irrigated_Share_of_Production_pct.min(), 1), "-", round(nat.Irrigated_Share_of_Production_pct.max(), 1))

# ---- Figure 1: national trends by ecosystem
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), sharex=True)
panels = [("Production (million t)", "Prod", 1e6), ("Area harvested (million ha)", "Area", 1e6),
          ("Yield (t/ha)", "Yield", 1)]
for ax, (title, key, div) in zip(axes, panels):
    if key == "Yield":
        ci, cr, ct = nat.Yield_Irrigated, nat.Yield_Rainfed, nat.Yield_Total
    else:
        suffix = "mt" if key == "Prod" else "ha"
        ci, cr = nat[f"{key}_Irrigated_{suffix}"], nat[f"{key}_Rainfed_{suffix}"]
        ct = nat["Total_Production_mt" if key == "Prod" else "Total_Area_ha"]
    ax.plot(nat.index, ci / div, color=BLUE, marker="o", ms=3, lw=1.6, label="Irrigated")
    ax.plot(nat.index, cr / div, color=ORANGE, marker="s", ms=3, lw=1.6, label="Rainfed")
    ax.plot(nat.index, ct / div, color=GREY, marker="^", ms=3, lw=1.6, ls="--", label="Total")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([2015, 2018, 2021, 2025])
    ax.set_ylim(bottom=0)
axes[2].legend(fontsize=7.5, loc="lower center", ncol=1)
fig.suptitle("Palay production, area harvested and yield, 2015-2025", fontweight="bold", y=1.03, fontsize=10.5)
fig.tight_layout()
save(fig, 1, "National_Trends",
     "Figure 1. Palay production, area harvested and yield by ecosystem, 2015-2025",
     f"Based on the {len(balanced)} provinces with complete data for all {n_years} years.")

# ---- Method 1(b): mean yield per province (total production / total area), at least 5 years, ranked
prov = (group_agg(df, "Province")
        .join(df.groupby("Province").agg(Years=("Year", "nunique"), Region=("Region_Now", "last"))))
prov = prov[prov.Years >= 5].sort_values("Yield_Total", ascending=False)
prov["Rank"] = np.arange(1, len(prov) + 1)
results["RQ1_Province_Yield_Rank"] = prov[["Rank", "Region", "Years", "Total_Production_mt", "Total_Area_ha",
                                           "Yield_Total", "Yield_Irrigated", "Yield_Rainfed"]].round(3).reset_index()
top, bottom = prov.head(10), prov.tail(10).sort_values("Yield_Total", ascending=False)
sel = pd.concat([top, bottom])
overall_mean = df.Total_Production_mt.sum() / df.Total_Area_ha.sum()
results["RQ1_Ranking_Summary"] = pd.DataFrame({
    "Item": ["Provinces ranked (>= 5 years)", "Overall mean yield (t/ha)", "Highest province",
             "Highest yield (t/ha)", "Lowest province", "Lowest yield (t/ha)", "Highest / lowest ratio",
             "Range (t/ha)", "Tenth-highest province", "Tenth-highest yield (t/ha)",
             "Smallest gap of the 10 lowest below the overall mean (t/ha)"],
    "Value": [len(prov), round(overall_mean, 3), prov.index[0], round(prov.Yield_Total.iloc[0], 3),
              prov.index[-1], round(prov.Yield_Total.iloc[-1], 3),
              round(prov.Yield_Total.iloc[0] / prov.Yield_Total.iloc[-1], 2),
              round(prov.Yield_Total.iloc[0] - prov.Yield_Total.iloc[-1], 3),
              top.index[-1], round(top.Yield_Total.iloc[-1], 3),
              round(overall_mean - bottom.Yield_Total.max(), 3)]})
print("\n[RQ1] Ranking summary\n", results["RQ1_Ranking_Summary"].to_string(index=False))

# ---- Figure 2: highest and lowest yield provinces
fig, ax = plt.subplots(figsize=(6.4, 5.3))
colors = [BLUE] * 10 + [ORANGE] * 10
ypos = list(range(10)) + list(range(11, 21))
ax.barh(ypos, sel.Yield_Total, color=colors, height=0.72)
ax.set_yticks(ypos)
ax.set_yticklabels(sel.index)
ax.invert_yaxis()
for y, v in zip(ypos, sel.Yield_Total):
    ax.text(v + 0.04, y, f"{v:.2f}", va="center", fontsize=7)
ax.axvline(overall_mean, color=GREY, ls="--", lw=1)
ax.text(overall_mean + 0.03, 10.0, f"Overall mean\n{overall_mean:.2f} t/ha", fontsize=7, color=GREY, va="center")
ax.set_xlabel("Mean total palay yield, 2015-2025 (t/ha)")
ax.set_title("Provinces with the highest and lowest palay yield")
ax.grid(axis="y", visible=False)
ax.set_xlim(0, sel.Yield_Total.max() * 1.1)
ax.legend(handles=[Patch(color=BLUE, label="10 highest"), Patch(color=ORANGE, label="10 lowest")],
          loc="lower right", fontsize=8)
save(fig, 2, "Highest_Lowest_Yield_Provinces",
     "Figure 2. Ten provinces with the highest and lowest mean palay yield, 2015-2025",
     "Yield = total production / total area harvested over the years available; provinces with at least 5 years of data.")

# =====================================================================================
# RQ2 / OBJECTIVE 2 / METHOD 2 / RESULT 2 / CONCLUSION 2
#   Paired-samples t-test (irrigated vs rainfed yield, same province and year),
#   Cohen's dz, boxplots. All available province-year records are used.
# =====================================================================================
long = pd.concat([
    df[["Province", "Year"]].assign(Ecosystem="Irrigated", Yield=df.Yield_Irrigated_t_ha),
    df[["Province", "Year"]].assign(Ecosystem="Rainfed", Yield=df.Yield_Rainfed_t_ha)])

diff = df.Yield_Irrigated_t_ha - df.Yield_Rainfed_t_ha
t_stat, t_p = stats.ttest_rel(df.Yield_Irrigated_t_ha, df.Yield_Rainfed_t_ha)
ci = stats.t.interval(0.95, len(diff) - 1, loc=diff.mean(), scale=stats.sem(diff))
dz = diff.mean() / diff.std(ddof=1)
dz_label = "large" if abs(dz) >= 0.8 else "medium" if abs(dz) >= 0.5 else "small" if abs(dz) >= 0.2 else "negligible"
results["RQ2_Paired_t_test"] = pd.DataFrame([[
    f"t({len(diff) - 1}) = {t_stat:.2f}", fp(t_p), round(diff.mean(), 3), f"{ci[0]:.2f} to {ci[1]:.2f}",
    round(dz, 2), dz_label, len(diff)]],
    columns=["Statistic", "p-value", "Mean_difference_t_ha", "95pct_CI", "Cohens_dz", "Effect_size", "Pairs"])
results["RQ2_Descriptives"] = long.groupby("Ecosystem").Yield.describe().round(3).reset_index()
print("\n[RQ2] Paired t-test\n", results["RQ2_Paired_t_test"].to_string(index=False))

# ---- Figure 3: boxplot irrigated vs rainfed (medians, interquartile ranges, means)
fig, ax = plt.subplots(figsize=(4.6, 4.2))
data = [long[long.Ecosystem == e].Yield for e in ["Irrigated", "Rainfed"]]
bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                medianprops=dict(color="black", lw=1.5))
for patch, c in zip(bp["boxes"], [BLUE, ORANGE]):
    patch.set_facecolor(c)
    patch.set_alpha(0.55)
rng = np.random.default_rng(SEED)
for i, (d, c) in enumerate(zip(data, [BLUE, ORANGE]), 1):
    ax.scatter(rng.normal(i, 0.07, len(d)), d, s=5, color=c, alpha=0.35, zorder=3)
    ax.scatter(i, d.mean(), marker="D", s=30, color="white", edgecolor="black", zorder=4)
    ax.text(i + 0.32, d.mean(), f"mean {d.mean():.2f}", fontsize=7.5, va="center")
ax.set_xticklabels(["Irrigated palay", "Rainfed palay"])
ax.set_ylabel("Yield (t/ha)")
ax.set_title("Yield: irrigated vs rainfed palay")
p_txt = "p < .001" if t_p < 0.001 else f"p = {fp(t_p)}"
ax.text(0.5, 0.97, f"Paired t-test: t = {t_stat:.1f}, {p_txt}\nMean difference = {diff.mean():.2f} t/ha",
        transform=ax.transAxes, ha="center", va="top", fontsize=7.5,
        bbox=dict(fc="white", ec="#BBBBBB", boxstyle="round"))
ax.set_ylim(bottom=0)
ax.grid(axis="x", visible=False)
save(fig, 3, "Irrigated_vs_Rainfed_Yield",
     "Figure 3. Distribution of irrigated and rainfed palay yield across province-years, 2015-2025",
     f"Each dot is one province-year (n = {len(df)}); diamond = mean; box = interquartile range.")

# =====================================================================================
# RQ3 / OBJECTIVE 3 / METHOD 3 / RESULT 3 / CONCLUSION 3
#   Pearson r, simple linear regression (slope per 10 points, R2), slope vs the slope expected
#   from the irrigated-rainfed gap alone, four irrigation-share classes, correlation matrix.
# =====================================================================================
x, yv = df.Irrigation_Share_pct, df.Yield_Total_t_ha
r_p, p_p3 = stats.pearsonr(x, yv)
lr = stats.linregress(x, yv)
rise_fitted = lr.slope * 100                 # change in yield across the full 0 to 100 percent range
rise_expected = diff.mean()                  # if composition were the only mechanism, the rise = mean gap
results["RQ3_Correlation_Regression"] = pd.DataFrame([
    [f"Pearson r (province-year, n = {len(df)})", round(r_p, 3), fp(p_p3), f"R2 = {r_p ** 2:.3f}"],
    ["Regression slope (t/ha per +10 percentage points)", round(lr.slope * 10, 3), fp(lr.pvalue),
     f"intercept = {lr.intercept:.2f}; share of variation explained = {lr.rvalue ** 2 * 100:.1f}%"],
    ["Fitted rise across 0-100% irrigation share (t/ha)", round(rise_fitted, 2), "",
     "slope x 100"],
    ["Rise expected from the irrigated-rainfed gap alone (t/ha)", round(rise_expected, 2), "",
     "mean paired gap (composition effect only)"]],
    columns=["Statistic", "Value", "p-value", "Note"])
print("\n[RQ3] Correlation and regression\n", results["RQ3_Correlation_Regression"].to_string(index=False))

bins = [0, 25, 50, 75, 100.01]
labels = ["< 25%", "25-50%", "50-75%", ">= 75%"]
df["Share_Class"] = pd.cut(df.Irrigation_Share_pct, bins=bins, labels=labels, right=False)
cls = (df.groupby("Share_Class", observed=True).Yield_Total_t_ha
         .agg(["count", "median", "mean", "std", "min", "max"]).round(3))
results["RQ3_Share_Classes"] = cls.reset_index()
print("\n[RQ3] Share classes\n", cls.to_string())

# ---- Figure 4: scatter + share classes
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.6), gridspec_kw={"width_ratios": [1.5, 1]})
ax1.scatter(x, yv, s=9, alpha=0.4, color=BLUE, edgecolor="none")
xs = np.linspace(x.min(), x.max(), 50)
ax1.plot(xs, lr.intercept + lr.slope * xs, color=ORANGE, lw=2)
ax1.set_xlabel("Irrigation share of harvested area (%)")
ax1.set_ylabel("Total palay yield (t/ha)")
ax1.set_title("Yield vs irrigation share")
p_txt3 = "p < .001" if p_p3 < 0.001 else f"p = {fp(p_p3)}"
ax1.text(0.03, 0.96, f"Pearson r = {r_p:.2f} ({p_txt3})\nR² = {r_p ** 2:.2f}; n = {len(df)}",
         transform=ax1.transAxes, va="top", fontsize=7.5, bbox=dict(fc="white", ec="#BBBBBB", boxstyle="round"))
data = [g.Yield_Total_t_ha.values for _, g in df.groupby("Share_Class", observed=True)]
bp = ax2.boxplot(data, patch_artist=True, showfliers=False, medianprops=dict(color="black", lw=1.3))
for patch, c in zip(bp["boxes"], plt.cm.Blues(np.linspace(0.3, 0.85, 4))):
    patch.set_facecolor(c)
ax2.set_xticklabels([f"{l}\n(n={len(d)})" for l, d in zip(labels, data)], fontsize=7.5)
ax2.set_xlabel("Irrigation share class")
ax2.set_ylabel("Total palay yield (t/ha)")
ax2.set_title("Yield by share class")
ax2.grid(axis="x", visible=False)
fig.tight_layout()
save(fig, 4, "Yield_vs_Irrigation_Share",
     "Figure 4. Relationship between total palay yield and irrigation share of harvested area",
     "Left: each dot is one province-year with a linear trend line. Right: yield distribution by irrigation-share class.")

# ---- Figure 5: correlation matrix (records with a previous-year value)
lag = df[["Province", "Year", "Yield_Total_t_ha"]].copy()
lag["Year"] += 1
lag = lag.rename(columns={"Yield_Total_t_ha": "Prev_Year_Yield"})
mod = df.merge(lag, on=["Province", "Year"], how="left")
corr_cols = {"Yield_Total_t_ha": "Total yield", "Yield_Irrigated_t_ha": "Irrigated yield",
             "Yield_Rainfed_t_ha": "Rainfed yield", "Irrigation_Share_pct": "Irrigation share",
             "Total_Area_ha": "Area harvested", "Prev_Year_Yield": "Previous-year yield"}
cm_data = mod[list(corr_cols)].dropna()
cm = cm_data.corr(method="pearson")
cm.index = cm.columns = list(corr_cols.values())
results["RQ3_Correlation_Matrix"] = cm.round(3).reset_index()
print(f"\n[RQ3] Correlation matrix (n = {len(cm_data)})\n", cm.round(2).to_string())
fig, ax = plt.subplots(figsize=(5.8, 4.9))
im = ax.imshow(cm.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(cm)))
ax.set_xticklabels([c.replace(" ", "\n", 1) for c in cm.columns], fontsize=8)
ax.set_yticks(range(len(cm)))
ax.set_yticklabels(cm.index)
ax.grid(False)
for i in range(len(cm)):
    for j in range(len(cm)):
        ax.text(j, i, f"{cm.values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(cm.values[i, j]) > 0.55 else "#222222")
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cb.set_label("Pearson correlation")
ax.set_title("Correlation matrix of yield indicators and predictors")
save(fig, 5, "Correlation_Matrix",
     "Figure 5. Pearson correlation matrix of yield, irrigation share, area harvested and previous-year yield",
     f"Province-year records with a previous-year value (n = {len(cm_data)}).")

# =====================================================================================
# RQ4 / OBJECTIVE 4 / METHOD 4 / RESULT 4 / CONCLUSION 4
#   (a) accuracy: linear regression and random forest vs previous-year baseline,
#       trained 2016-2022, validated 2023-2025
#   (b) contribution of the predictors: permutation importance (random forest, 50 repeats)
#       and standardized coefficients (linear regression)
# =====================================================================================
FEATURES = ["Irrigation_Share_pct", "Total_Area_ha", "Prev_Year_Yield"]
FEAT_LABEL = {"Irrigation_Share_pct": "Irrigation share", "Total_Area_ha": "Area harvested",
              "Prev_Year_Yield": "Previous-year yield"}
TARGET = "Yield_Total_t_ha"
md = mod.dropna(subset=FEATURES + [TARGET])          # 2015 drops out: no previous-year value
train, test = md[md.Year.isin(TRAIN_YEARS)], md[md.Year.isin(TEST_YEARS)]
Xtr, ytr, Xte, yte = train[FEATURES], train[TARGET], test[FEATURES], test[TARGET]

scaler = StandardScaler().fit(Xtr)
linreg = LinearRegression().fit(scaler.transform(Xtr), ytr)
rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
preds = {"Baseline (previous-year yield)": Xte["Prev_Year_Yield"].values,
         "Linear regression": linreg.predict(scaler.transform(Xte)),
         "Random forest": rf.predict(Xte)}
metrics = pd.DataFrame(
    [[name, r2_score(yte, p), mean_absolute_error(yte, p), np.sqrt(mean_squared_error(yte, p))]
     for name, p in preds.items()], columns=["Model", "R2", "MAE", "RMSE"])
results["RQ4_Model_Metrics"] = metrics.round(4)            # = Table 3 in the paper
results["RQ4_Split_Info"] = pd.DataFrame({
    "Set": ["Training", "Validation"], "Years": ["2016-2022", "2023-2025"],
    "Records": [len(train), len(test)], "Provinces": [train.Province.nunique(), test.Province.nunique()]})
print("\n[RQ4] Accuracy on 2023-2025 (Table 3)\n", metrics.round(4).to_string(index=False))

perm = permutation_importance(rf, Xte, yte, n_repeats=50, random_state=SEED, scoring="neg_root_mean_squared_error")
imp = pd.DataFrame({"Predictor": [FEAT_LABEL[f] for f in FEATURES],
                    "RF_permutation_importance_RMSE": perm.importances_mean,
                    "RF_perm_std": perm.importances_std,
                    "LR_standardized_coef": linreg.coef_})
results["RQ4_Predictor_Importance"] = imp.round(4)
results["RQ4_Test_Predictions"] = test[["Province", "Region_Now", "Year", TARGET]].assign(
    Baseline=preds["Baseline (previous-year yield)"], LinearReg=preds["Linear regression"],
    RandomForest=preds["Random forest"]).round(3)
print("\n[RQ4] Predictor contribution\n", imp.round(4).to_string(index=False))

# ---- Figure 6: actual vs predicted
mcol = [GREY, ORANGE, BLUE]
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), sharex=True, sharey=True)
lim = [min(yte.min(), min(p.min() for p in preds.values())) - 0.2,
       max(yte.max(), max(p.max() for p in preds.values())) + 0.2]
for ax, (name, p), c in zip(axes, preds.items(), mcol):
    ax.scatter(yte, p, s=9, alpha=0.5, color=c, edgecolor="none")
    ax.plot(lim, lim, color="black", lw=1, ls="--")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_title(name.replace(" (previous-year yield)", ""), fontsize=8.5)
    ax.text(0.04, 0.95, f"R² = {r2_score(yte, p):.2f}", transform=ax.transAxes, va="top", fontsize=7.5)
    ax.set_xlabel("Actual yield (t/ha)")
axes[0].set_ylabel("Predicted yield (t/ha)")
fig.suptitle("Actual vs predicted provincial yield, 2023-2025", fontweight="bold", y=1.03, fontsize=10.5)
fig.tight_layout()
save(fig, 6, "Actual_vs_Predicted",
     "Figure 6. Actual versus predicted provincial palay yield on the validation set, 2023-2025",
     "Dashed line = perfect prediction (predicted = actual).")

# ---- Figure 7: predictor importance
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
imp_s = imp.sort_values("RF_permutation_importance_RMSE")
ax1.barh(imp_s.Predictor, imp_s.RF_permutation_importance_RMSE, xerr=imp_s.RF_perm_std, color=BLUE, height=0.55,
         error_kw=dict(lw=0.8, capsize=2))
ax1.set_xlabel("Increase in RMSE when predictor is shuffled (t/ha)")
ax1.set_title("Random forest: permutation importance", fontsize=9)
ax1.grid(axis="y", visible=False)
imp_l = imp.sort_values("LR_standardized_coef")
ax2.barh(imp_l.Predictor, imp_l.LR_standardized_coef,
         color=[ORANGE if v >= 0 else "#CC3311" for v in imp_l.LR_standardized_coef], height=0.55)
ax2.axvline(0, color="black", lw=0.8)
ax2.set_xlabel("Standardized coefficient (t/ha per 1 SD)")
ax2.set_title("Linear regression: coefficients", fontsize=9)
ax2.set_yticklabels([])
ax2.grid(axis="y", visible=False)
fig.tight_layout()
save(fig, 7, "Predictor_Importance",
     "Figure 7. Relative influence of irrigation share, area harvested and previous-year yield on predicted provincial yield",
     "Left: drop in random-forest accuracy on 2023-2025 data when a predictor is randomly shuffled (50 repeats). Right: standardized linear-regression coefficients.")

# =====================================================================================
# RQ4 (continued)  Method 4(c): does a model beat the previous-year baseline?  (annual, 2023-2025)
#   Paired Wilcoxon signed-rank test on the absolute errors of each model versus the baseline.
# =====================================================================================
def compare_to_baseline(y_true, pred_dict, label):
    base_err = np.abs(y_true.values - pred_dict["Baseline (previous-year yield)"])
    rows = []
    for name, p in pred_dict.items():
        if name.startswith("Baseline"):
            continue
        err = np.abs(y_true.values - p)
        w_stat, w_p = stats.wilcoxon(err, base_err)
        rows.append([label, name, err.mean(), base_err.mean(), err.mean() - base_err.mean(),
                     (err < base_err).mean() * 100, w_stat, w_p])
    return pd.DataFrame(rows, columns=["Evaluation", "Model", "MAE_model", "MAE_baseline", "MAE_diff_model_minus_baseline",
                                       "Pct_records_model_closer", "Wilcoxon_W", "Wilcoxon_p"])


wil_annual = compare_to_baseline(yte, preds, "Annual 2023-2025")
results["RQ4_Wilcoxon_Annual"] = wil_annual.round(4)
print("\n[RQ4] Model vs baseline, paired Wilcoxon on absolute errors (annual 2023-2025)\n", wil_annual.round(4).to_string(index=False))

# =====================================================================================
# RQ4 Method 4(d): FIRST-SEMESTER CHECK  (Semester 1 = January-June; 2026 is PRELIMINARY)
#   Full-year 2026 is not yet published, so the latest available data (first semester 2026) are used
#   as an additional out-of-sample check. First-semester data are seasonal and NOT comparable with
#   annual data, so separate models are fitted on first-semester history only (sheet RQ4_Sem1_2015_2026).
#   - the "drop rows with an exact 0" rule is NOT applied: a zero rainfed value in Semester 1 is seasonal
#   - provinces with no harvested area (Total area = 0, e.g. Sulu, Tawi-Tawi) and provinces without a
#     previous-year value (e.g. Bacolod City, Butuan City, Puerto Princesa City) cannot be evaluated
#   (a) fit 2016-2022, validate 2023-2025   (b) refit 2016-2025, test 2026 Semester 1
# =====================================================================================
S1_SHEET = "RQ4_Sem1_2015_2026"
s1 = pd.read_excel(TIDY_FILE, sheet_name=S1_SHEET)
s1 = s1.dropna(subset=NUM_COLS + ["Province", "Year"])
s1["Total_Area_ha"] = s1.Area_Irrigated_ha + s1.Area_Rainfed_ha
s1["Total_Production_mt"] = s1.Prod_Irrigated_mt + s1.Prod_Rainfed_mt
n_s1_raw = len(s1)
s1 = s1[s1.Total_Area_ha > 0].copy()
s1["Yield_Total_t_ha"] = s1.Total_Production_mt / s1.Total_Area_ha
s1["Irrigation_Share_pct"] = s1.Area_Irrigated_ha / s1.Total_Area_ha * 100
lag1 = s1[["Province", "Year", "Yield_Total_t_ha"]].copy()
lag1["Year"] += 1
s1m = s1.merge(lag1.rename(columns={"Yield_Total_t_ha": "Prev_Year_Yield"}), on=["Province", "Year"], how="left")
s1m = s1m.dropna(subset=FEATURES + [TARGET])
n_noprev_2026 = int(((s1.Year == 2026) & ~s1.Province.isin(s1m[s1m.Year == 2026].Province)).sum())


def fit_eval(train_years, test_years, label):
    tr, te = s1m[s1m.Year.isin(train_years)], s1m[s1m.Year.isin(test_years)]
    sc = StandardScaler().fit(tr[FEATURES])
    lr_ = LinearRegression().fit(sc.transform(tr[FEATURES]), tr[TARGET])
    rf_ = RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=SEED, n_jobs=-1).fit(tr[FEATURES], tr[TARGET])
    pr = {"Baseline (previous-year yield)": te["Prev_Year_Yield"].values,
          "Linear regression": lr_.predict(sc.transform(te[FEATURES])), "Random forest": rf_.predict(te[FEATURES])}
    yt = te[TARGET]
    met = pd.DataFrame([[label, n, r2_score(yt, p), mean_absolute_error(yt, p), np.sqrt(mean_squared_error(yt, p))]
                        for n, p in pr.items()], columns=["Evaluation", "Model", "R2", "MAE", "RMSE"])
    pm = permutation_importance(rf_, te[FEATURES], yt, n_repeats=50, random_state=SEED,
                                scoring="neg_root_mean_squared_error")
    im = pd.DataFrame({"Evaluation": label, "Predictor": [FEAT_LABEL[f] for f in FEATURES],
                       "RF_permutation_importance_RMSE": pm.importances_mean, "RF_perm_std": pm.importances_std,
                       "LR_standardized_coef": lr_.coef_})
    return tr, te, pr, met, im


tr_a, te_a, pr_a, met_a, imp_a = fit_eval(range(2016, 2023), range(2023, 2026), "Semester 1, 2023-2025 (fit 2016-2022)")
tr_b, te_b, pr_b, met_b, imp_b = fit_eval(range(2016, 2026), [2026], "Semester 1 2026, preliminary (fit 2016-2025)")
s1_metrics = pd.concat([met_a, met_b])
results["RQ4_S1_Model_Metrics"] = s1_metrics.round(4)
results["RQ4_S1_Split_Info"] = pd.DataFrame({
    "Set": ["S1 training 2016-2022", "S1 validation 2023-2025", "S1 refit training 2016-2025", "S1 test 2026 (preliminary)"],
    "Records": [len(tr_a), len(te_a), len(tr_b), len(te_b)],
    "Provinces": [tr_a.Province.nunique(), te_a.Province.nunique(), tr_b.Province.nunique(), te_b.Province.nunique()],
    "Note": ["", "", "", f"{n_s1_raw - len(s1)} S1 records (all years) had zero harvested area and were excluded; "
                         f"{n_noprev_2026} 2026 area(s) had no previous-year value"]})
results["RQ4_S1_Predictor_Importance"] = pd.concat([imp_a, imp_b]).round(4)
results["RQ4_S1_Wilcoxon"] = pd.concat([compare_to_baseline(te_a[TARGET], pr_a, "Semester 1, 2023-2025"),
                                        compare_to_baseline(te_b[TARGET], pr_b, "Semester 1 2026")]).round(4)
results["RQ4_S1_2026_Predictions"] = te_b[["Province", "Year", TARGET]].assign(
    Baseline=pr_b["Baseline (previous-year yield)"], LinearReg=pr_b["Linear regression"],
    RandomForest=pr_b["Random forest"]).round(3)
print("\n[RQ4] First-semester check\n", s1_metrics.round(4).to_string(index=False))
print(results["RQ4_S1_Split_Info"].to_string(index=False))
print(results["RQ4_S1_Wilcoxon"].to_string(index=False))
print(results["RQ4_S1_Predictor_Importance"].to_string(index=False))

# ---- Figure 8: actual vs predicted, first semester 2026 (preliminary)
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), sharex=True, sharey=True)
yt2 = te_b[TARGET]
lim = [min(yt2.min(), min(p.min() for p in pr_b.values())) - 0.2, max(yt2.max(), max(p.max() for p in pr_b.values())) + 0.2]
for ax, (name, p), c in zip(axes, pr_b.items(), mcol):
    ax.scatter(yt2, p, s=11, alpha=0.55, color=c, edgecolor="none")
    ax.plot(lim, lim, color="black", lw=1, ls="--")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_title(name.replace(" (previous-year yield)", ""), fontsize=8.5)
    ax.text(0.04, 0.95, f"R² = {r2_score(yt2, p):.2f}", transform=ax.transAxes, va="top", fontsize=7.5)
    ax.set_xlabel("Actual yield (t/ha)")
axes[0].set_ylabel("Predicted yield (t/ha)")
fig.suptitle("Actual vs predicted provincial yield, first semester 2026 (preliminary)", fontweight="bold", y=1.03, fontsize=10.5)
fig.tight_layout()
save(fig, 8, "Semester1_2026_Check",
     "Figure 8. Actual versus predicted provincial palay yield, first semester 2026 (preliminary)",
     "Dashed line = perfect prediction. Semester 1 = January-June; models fitted on first-semester data, 2016-2025.")

# ==================================================================  SAVE RESULTS
data_summary = pd.DataFrame({
    "Item": ["Province-year records (wide)", "Ecosystem-level records (irrigated + rainfed)", "Provinces / cities",
             "Regions (2025 boundaries)", "Years", "Balanced-panel provinces (all 11 years)",
             "Training records (2016-2022)", "Validation records (2023-2025)"],
    "Value": [N_REC, N_REC * 2, N_PROV, df.Region_Now.nunique(), "2015-2025", len(balanced), len(train), len(test)]})
results = {"Data_Summary": data_summary, **results}
results["Figure_Captions"] = pd.DataFrame([(n, f, c) for n, (f, c) in sorted(captions.items())],
                                          columns=["Figure", "File", "Caption"])

with pd.ExcelWriter(RESULTS_FILE, engine="openpyxl") as xw:
    for sheet, d in results.items():
        d.to_excel(xw, sheet_name=sheet[:31], index=False)
        ws = xw.sheets[sheet[:31]]
        for c in ws[1]:
            c.font = Font(bold=True)
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = min(
                max(len(str(c.value)) if c.value is not None else 0 for c in col) + 2, 70)
        ws.freeze_panes = "A2"

print(f"\nDone. {len(captions)} figures in '{OUT_DIR}/', numbers in {RESULTS_FILE}")
