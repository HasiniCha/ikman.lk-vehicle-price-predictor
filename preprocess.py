"""
============================================================
  ikman.lk Vehicle Dataset — Preprocessing Script
  Project  : Vehicle Price Prediction (Regression)
  Model    : CatBoost (trained in train.py)
  Dataset  : vehicles_v3_20260222_032313.csv  (1981 records)
  Author   : [Your Name]
============================================================

WHAT THIS SCRIPT DOES:
  1. Load the raw CSV
  2. Drop useless columns (url, scraped_at, title, fuel_type, transmission)
  3. Clean price (remove extreme outliers)
  4. Clean year → derive vehicle age
  5. Fix engine_cc (liter values stored as CC, missing Three-Wheelers)
  6. Clean mileage (fill 3 missing values, cap outliers)
  7. Encode district → region groups
  8. Save cleaned dataset + train/val/test splits
  9. Print summary report + generate EDA plots
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import os
import warnings
warnings.filterwarnings("ignore")


os.makedirs("outputs", exist_ok=True)
os.makedirs("outputs/plots", exist_ok=True)


def load_data(path="vehicles_v3_20260222_032313.csv"):
    df = pd.read_csv(path)
    print(f"[LOAD]  Raw shape : {df.shape}")
    return df



def drop_useless(df):
    """
    Remove columns that carry no predictive value:
    - title       : free-text listing title, too noisy
    - url         : scraper artifact
    - scraped_at  : scraping timestamp, not a vehicle feature
    - fuel_type   : 100% 'unknown' in this dataset
    - transmission: 100% 'unknown' in this dataset
    """
    drop_cols = ["title", "url", "scraped_at", "fuel_type", "transmission"]
    df = df.drop(columns=drop_cols)
    print(f"[DROP]  Removed columns: {drop_cols}")
    print(f"[DROP]  Remaining columns: {list(df.columns)}")
    return df


def clean_price(df):
    """
    price_lkr is already numeric (int64).
    Remove statistical outliers using 1st–99th percentile.
    Log-transform is applied during model training (not here).
    """
    before = len(df)

    # Remove zero or negative prices
    df = df[df["price_lkr"] > 0]

    # Remove extreme outliers (bottom 1% and top 1%)
    low  = df["price_lkr"].quantile(0.01)
    high = df["price_lkr"].quantile(0.99)
    df = df[(df["price_lkr"] >= low) & (df["price_lkr"] <= high)]

    print(f"[PRICE] Rows after outlier removal : {len(df)} (removed {before - len(df)})")
    print(f"[PRICE] Range : Rs. {df['price_lkr'].min():,.0f}  –  Rs. {df['price_lkr'].max():,.0f}")
    print(f"[PRICE] Median: Rs. {df['price_lkr'].median():,.0f}")
    return df


def clean_year(df):
    """
    year is already int64, range 1980–2026.
    Derive 'age' = 2026 - year (more intuitive for the model).
    """
    CURRENT_YEAR = 2026
    df = df[(df["year"] >= 1980) & (df["year"] <= CURRENT_YEAR)]
    df["age"] = CURRENT_YEAR - df["year"]
    print(f"[YEAR]  Year range : {df['year'].min()} – {df['year'].max()}")
    print(f"[YEAR]  Age  range : {df['age'].min()} – {df['age'].max()} years")
    return df



def fix_engine_cc(df):
    """
    The engine_cc column has two problems:

    Problem 1 — Liter values stored as small numbers:
        Values like 1.0, 2.0, 3.0 are clearly engine LITRES not CC.
        Real CC for vans/trucks: 660cc – 4000cc.
        Threshold: if engine_cc < 20, multiply by 1000 to convert L → CC.

    Problem 2 — All Three-Wheelers are missing (665 NaN values):
        Three-wheelers in Sri Lanka are almost exclusively
        Bajaj RE / TVS King with 175cc–225cc engines.
        Fill with the median CC of known three-wheeler-sized engines (200cc).
        We also create a flag: engine_cc_imputed = 1 if filled, 0 if original.
    """
    # Fix liter → CC conversion
    mask_litre = df["engine_cc"] < 20
    df.loc[mask_litre, "engine_cc"] = df.loc[mask_litre, "engine_cc"] * 1000
    converted = mask_litre.sum()
    print(f"[ENG_CC] Converted {converted} litre values → CC (multiply × 1000)")

    # Flag missing values before imputation
    df["engine_cc_imputed"] = df["engine_cc"].isnull().astype(int)

    # Fill Three-Wheeler missing values with 200cc (standard bajaj auto)
    three_w_mask = (df["vehicle_type"] == "Three-Wheeler") & (df["engine_cc"].isnull())
    df.loc[three_w_mask, "engine_cc"] = 200.0

    # Fill any remaining nulls (should be 0 after above) with overall median
    remaining_null = df["engine_cc"].isnull().sum()
    if remaining_null > 0:
        median_cc = df["engine_cc"].median()
        df["engine_cc"] = df["engine_cc"].fillna(median_cc)
        print(f"[ENG_CC] Filled {remaining_null} remaining nulls with median ({median_cc:.0f}cc)")

    print(f"[ENG_CC] Final engine_cc range : {df['engine_cc'].min():.0f}cc – {df['engine_cc'].max():.0f}cc")
    print(f"[ENG_CC] Imputed rows          : {df['engine_cc_imputed'].sum()}")
    return df



def clean_mileage(df):
    """
    mileage_km has 3 missing values → fill with median by vehicle_type.
    Cap extreme outliers: >900,000 km is unrealistic, but 900k max in data is ok.
    Brand new vehicles may have 0 km — keep as is.
    """
    # Fill 3 missing values with median per vehicle type
    null_mask = df["mileage_km"].isnull()
    if null_mask.sum() > 0:
        type_medians = df.groupby("vehicle_type")["mileage_km"].median()
        for vtype, median_val in type_medians.items():
            mask = null_mask & (df["vehicle_type"] == vtype)
            df.loc[mask, "mileage_km"] = median_val
        print(f"[MILEAGE] Filled {null_mask.sum()} nulls with vehicle-type median")

    # Cap at 99th percentile to reduce outlier influence
    cap = df["mileage_km"].quantile(0.99)
    over_cap = (df["mileage_km"] > cap).sum()
    df["mileage_km"] = df["mileage_km"].clip(upper=cap)
    print(f"[MILEAGE] Capped {over_cap} values above 99th percentile ({cap:,.0f} km)")
    print(f"[MILEAGE] Range : {df['mileage_km'].min():,.0f} – {df['mileage_km'].max():,.0f} km")
    return df


def encode_district(df):
    """
    25 districts → 4 region groups.
    Reduces cardinality while preserving geographic signal.
    CatBoost can handle categorical strings natively so we keep as string.
    """
    region_map = {
        # Western Province (highest economic activity, highest prices)
        "Colombo"    : "Western",
        "Gampaha"    : "Western",
        "Kalutara"   : "Western",
        # Central
        "Kandy"      : "Central",
        "Matale"     : "Central",
        "NuwaraEliya": "Central",
        # Southern
        "Galle"      : "Southern",
        "Matara"     : "Southern",
        "Hambantota" : "Southern",
        # Northern
        "Jaffna"     : "Northern",
        "Kilinochchi": "Northern",
        "Mannar"     : "Northern",
        "Vavuniya"   : "Northern",
        "Mullaitivu" : "Northern",
        # Eastern
        "Trincomalee": "Eastern",
        "Batticaloa" : "Eastern",
        "Ampara"     : "Eastern",
        # North-Western
        "Kurunegala" : "North_Western",
        "Puttalam"   : "North_Western",
        # North-Central
        "Anuradhapura": "North_Central",
        "Polonnaruwa" : "North_Central",
        # Uva
        "Badulla"    : "Uva",
        "Monaragala" : "Uva",
        # Sabaragamuwa
        "Ratnapura"  : "Sabaragamuwa",
        "Kegalle"    : "Sabaragamuwa",
    }

    df["region"] = df["district"].map(region_map).fillna("Other")
    print(f"[REGION] District → Region mapping applied")
    print(f"[REGION] Region distribution:\n{df['region'].value_counts().to_string()}")
    return df




def select_features(df):
    """
    Final features for CatBoost:

    Numerical  : year, age, engine_cc, mileage_km, engine_cc_imputed
    Categorical : vehicle_type, brand, condition, region
    Target     : price_lkr

    Drop: district (replaced by region)
    """
    features = [
        # Numerical
        "year", "age", "engine_cc", "mileage_km", "engine_cc_imputed",
        # Categorical (CatBoost handles strings natively — no one-hot needed)
        "vehicle_type", "brand", "condition", "region",
        # Target
        "price_lkr"
    ]
    df = df[features].copy()
    print(f"\n[FEATURES] Final dataset shape : {df.shape}")
    print(f"[FEATURES] Columns : {list(df.columns)}")
    return df



def split_data(df):
    """
    Split strategy: 70% train / 15% validation / 15% test
    - Stratify by vehicle_type to ensure balanced category representation
    - Random state fixed for reproducibility
    """
    from sklearn.model_selection import train_test_split

    X = df.drop(columns=["price_lkr"])
    y = df["price_lkr"]


    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=X["vehicle_type"]
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=X_temp["vehicle_type"]
    )

    print(f"\n[SPLIT]  Train : {len(X_train)} rows ({len(X_train)/len(df)*100:.1f}%)")
    print(f"[SPLIT]  Val   : {len(X_val)} rows ({len(X_val)/len(df)*100:.1f}%)")
    print(f"[SPLIT]  Test  : {len(X_test)} rows ({len(X_test)/len(df)*100:.1f}%)")

    return X_train, X_val, X_test, y_train, y_val, y_test



def generate_eda_plots(df):
    """Generate and save EDA visualizations for the report."""
    sns.set_style("whitegrid")
    plt.rcParams["font.family"] = "DejaVu Sans"

    #  Plot 1: Price Distribution 
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(df["price_lkr"] / 1e6, bins=40, color="#2196F3", edgecolor="white")
    axes[0].set_title("Price Distribution (LKR)")
    axes[0].set_xlabel("Price (Millions LKR)")
    axes[0].set_ylabel("Count")

    axes[1].hist(np.log1p(df["price_lkr"]), bins=40, color="#4CAF50", edgecolor="white")
    axes[1].set_title("Log-Price Distribution (used in training)")
    axes[1].set_xlabel("log(Price + 1)")
    axes[1].set_ylabel("Count")

    plt.tight_layout()
    plt.savefig("outputs/plots/01_price_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[PLOT]  Saved: 01_price_distribution.png")

    #  Plot 2: Price by Vehicle Type 
    fig, ax = plt.subplots(figsize=(8, 5))
    order = df.groupby("vehicle_type")["price_lkr"].median().sort_values(ascending=False).index
    sns.boxplot(data=df, x="vehicle_type", y="price_lkr", order=order,
                palette=["#FF7043", "#42A5F5", "#66BB6A"], ax=ax)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"Rs.{x/1e6:.1f}M"))
    ax.set_title("Price by Vehicle Type")
    ax.set_xlabel("")
    ax.set_ylabel("Price (LKR)")
    plt.tight_layout()
    plt.savefig("outputs/plots/02_price_by_vehicle_type.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[PLOT]  Saved: 02_price_by_vehicle_type.png")

    #  Plot 3: Price vs Age 
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"Van": "#42A5F5", "Lorry/Truck": "#FF7043", "Three-Wheeler": "#66BB6A"}
    for vtype, grp in df.groupby("vehicle_type"):
        ax.scatter(grp["age"], grp["price_lkr"] / 1e6,
                   alpha=0.3, s=15, label=vtype, color=colors.get(vtype, "grey"))
    ax.set_title("Price vs Vehicle Age")
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Price (Millions LKR)")
    ax.legend()
    plt.tight_layout()
    plt.savefig("outputs/plots/03_price_vs_age.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[PLOT]  Saved: 03_price_vs_age.png")

    #  Plot 4: Price by Top 8 Brands 
    top_brands = df["brand"].value_counts().head(8).index
    df_top = df[df["brand"].isin(top_brands)]
    brand_order = df_top.groupby("brand")["price_lkr"].median().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=df_top, x="brand", y="price_lkr", order=brand_order,
                palette="Set2", ax=ax)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"Rs.{x/1e6:.1f}M"))
    ax.set_title("Price by Top 8 Brands")
    ax.set_xlabel("")
    ax.set_ylabel("Price (LKR)")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig("outputs/plots/04_price_by_brand.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[PLOT]  Saved: 04_price_by_brand.png")

    #  Plot 5: Price vs Mileage 
    fig, ax = plt.subplots(figsize=(8, 5))
    for vtype, grp in df.groupby("vehicle_type"):
        ax.scatter(grp["mileage_km"] / 1000, grp["price_lkr"] / 1e6,
                   alpha=0.3, s=15, label=vtype, color=colors.get(vtype, "grey"))
    ax.set_title("Price vs Mileage")
    ax.set_xlabel("Mileage (× 1000 km)")
    ax.set_ylabel("Price (Millions LKR)")
    ax.legend()
    plt.tight_layout()
    plt.savefig("outputs/plots/05_price_vs_mileage.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[PLOT]  Saved: 05_price_vs_mileage.png")

    #  Plot 6: Condition & Region Distributions 
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    cond_counts = df["condition"].value_counts()
    axes[0].bar(cond_counts.index, cond_counts.values,
                color=["#EF5350", "#42A5F5", "#66BB6A"])
    axes[0].set_title("Condition Distribution")
    axes[0].set_ylabel("Count")

    region_counts = df["region"].value_counts()
    axes[1].barh(region_counts.index, region_counts.values, color="#7E57C2")
    axes[1].set_title("Region Distribution")
    axes[1].set_xlabel("Count")
    plt.tight_layout()
    plt.savefig("outputs/plots/06_condition_region.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[PLOT]  Saved: 06_condition_region.png")

    #  Plot 7: Correlation Heatmap (numeric only) 
    num_cols = ["price_lkr", "age", "mileage_km", "engine_cc", "year"]
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                square=True, linewidths=0.5, ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("outputs/plots/07_correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[PLOT]  Saved: 07_correlation_heatmap.png")



def save_outputs(df_clean, X_train, X_val, X_test, y_train, y_val, y_test):
    import pickle

    # Save full cleaned dataset
    df_clean.to_csv("outputs/vehicles_clean.csv", index=False)
    print("\n[SAVE]  outputs/vehicles_clean.csv")

    # Save splits as pickle for train.py
    splits = {
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_train": y_train, "y_val": y_val, "y_test": y_test,
    }
    with open("outputs/data_splits.pkl", "wb") as f:
        pickle.dump(splits, f)
    print("[SAVE]  outputs/data_splits.pkl")

    # Save column info for app.py
    cat_features  = ["vehicle_type", "brand", "condition", "region"]
    num_features  = ["year", "age", "engine_cc", "mileage_km", "engine_cc_imputed"]
    feature_info  = {"categorical": cat_features, "numerical": num_features}
    with open("outputs/feature_info.pkl", "wb") as f:
        pickle.dump(feature_info, f)
    print("[SAVE]  outputs/feature_info.pkl")



def print_summary(df):
    print("\n" + "=" * 60)
    print("  PREPROCESSING SUMMARY")
    print("=" * 60)
    print(f"  Final records   : {len(df)}")
    print(f"  Features        : {df.shape[1] - 1}  (excluding target)")
    print(f"  Target variable : price_lkr")
    print(f"  Price range     : Rs. {df['price_lkr'].min():,.0f} – Rs. {df['price_lkr'].max():,.0f}")
    print(f"  Missing values  : {df.isnull().sum().sum()}")
    print()
    print("  Vehicle Type breakdown:")
    for vtype, cnt in df["vehicle_type"].value_counts().items():
        print(f"    {vtype:<20} {cnt:>4}  ({cnt/len(df)*100:.1f}%)")
    print()
    print("  Condition breakdown:")
    for cond, cnt in df["condition"].value_counts().items():
        print(f"    {cond:<20} {cnt:>4}  ({cnt/len(df)*100:.1f}%)")
    print()
    print("  Categorical features (CatBoost handles natively):")
    print("    vehicle_type, brand, condition, region")
    print()
    print("  Numerical features:")
    print("    year, age, engine_cc, mileage_km, engine_cc_imputed")
    print()
    print("  EDA plots saved to: outputs/plots/")
    print("  Clean CSV saved to: outputs/vehicles_clean.csv")
    print("  Data splits saved : outputs/data_splits.pkl")
    print("=" * 60)
    print("  ✓ Ready for train.py")
    print("=" * 60)



if __name__ == "__main__":
    import sys

    # Allow custom path: python preprocess.py path/to/file.csv
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "vehicles_v3_20260222_032313.csv"

    print("=" * 60)
    print("  Vehicle Price Prediction — Preprocessing")
    print("=" * 60)

    df = load_data(csv_path)
    inspect_cols = df.columns.tolist()

    df = drop_useless(df)
    df = clean_price(df)
    df = clean_year(df)
    df = fix_engine_cc(df)
    df = clean_mileage(df)
    df = encode_district(df)
    df = select_features(df)

    # EDA Plots
    print("\n[PLOTS] Generating EDA plots...")
    generate_eda_plots(df)

    # Train / Val / Test Split
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    # Save everything
    save_outputs(df, X_train, X_val, X_test, y_train, y_val, y_test)

    # Summary
    print_summary(df)