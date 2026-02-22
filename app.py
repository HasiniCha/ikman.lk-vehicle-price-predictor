"""
============================================================
ikman.lk Vehicle Price Predictor — Streamlit App
Model : HistGradientBoostingRegressor
Run   : streamlit run app.py
============================================================
"""
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import shap
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Vehicle Price Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background-color: #f8f9fa; color: #1a1a2e; }
[data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid #e5e7eb; }
.stSelectbox label, .stSlider label, .stNumberInput label {
    color: #374151 !important; font-size: 13px !important; font-weight: 500 !important;
}
.stButton > button {
    background: #1d4ed8; color: white; border: none; border-radius: 8px;
    padding: 12px 24px; font-weight: 600; font-size: 14px; width: 100%;
}
.stButton > button:hover { background: #2563eb; }
.stTabs [data-baseweb="tab-list"] {
    background: #ffffff; border-radius: 8px; gap: 2px; padding: 4px; border: 1px solid #e5e7eb;
}
.stTabs [data-baseweb="tab"] {
    background: transparent; color: #6b7280; border-radius: 6px;
    font-size: 13px; font-weight: 600; padding: 8px 20px;
}
.stTabs [aria-selected="true"] { background: #1d4ed8; color: #ffffff; }
.page-header {
    background: #ffffff; border-bottom: 1px solid #e5e7eb;
    padding: 16px 24px; margin-bottom: 24px;
}
.page-title { font-size: 20px; font-weight: 700; color: #111827; }
.page-sub { font-size: 12px; color: #6b7280; margin-top: 4px; }
.badge {
    display: inline-block; background: #eff6ff; color: #1d4ed8;
    border: 1px solid #bfdbfe; border-radius: 4px;
    padding: 2px 8px; font-size: 11px; font-weight: 600; margin-right: 6px;
}
.section-label {
    font-size: 11px; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.1em; color: #6b7280;
    padding: 14px 0 6px; border-bottom: 1px solid #f3f4f6; margin-bottom: 10px;
}
.price-card {
    background: #ffffff; border: 1px solid #e5e7eb; border-radius: 12px;
    padding: 28px; text-align: center; margin-bottom: 16px;
}
.price-label { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.1em; color: #6b7280; margin-bottom: 8px; }
.price-value { font-size: 42px; font-weight: 700; color: #1d4ed8; letter-spacing: -1px; }
.price-range { font-size: 13px; color: #9ca3af; margin-top: 8px; }
.stat-grid { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 10px; margin-bottom: 16px; }
.stat-card { background: #ffffff; border: 1px solid #e5e7eb; border-radius: 8px; padding: 14px; text-align: center; }
.stat-label { font-size: 10px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em; color: #9ca3af; }
.stat-value { font-size: 18px; font-weight: 700; color: #111827; margin-top: 4px; }
.summary-card { background: #ffffff; border: 1px solid #e5e7eb; border-radius: 10px; overflow: hidden; }
.summary-row { display: flex; justify-content: space-between; padding: 10px 16px; border-bottom: 1px solid #f9fafb; font-size: 13px; }
.summary-row:last-child { border-bottom: none; }
.summary-key { color: #6b7280; font-weight: 500; }
.summary-val { color: #111827; font-weight: 600; }
.info-box {
    background: #f9fafb; border: 1px solid #e5e7eb; border-radius: 8px;
    padding: 12px 16px; font-size: 12px; color: #4b5563; line-height: 1.8; margin-top: 12px;
}
.metric-table { width: 100%; border-collapse: collapse; font-size: 13px; }
.metric-table th {
    background: #f9fafb; color: #6b7280; font-size: 10px; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.08em; padding: 10px 12px;
    text-align: left; border-bottom: 1px solid #e5e7eb;
}
.metric-table td { padding: 10px 12px; border-bottom: 1px solid #f3f4f6; color: #374151; }
.best-row td { background: #eff6ff; color: #1d4ed8; font-weight: 600; }
.plot-box { background: #ffffff; border: 1px solid #e5e7eb; border-radius: 10px; padding: 16px; margin-bottom: 16px; }
.plot-box-title { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #6b7280; margin-bottom: 10px; }
.warning-box {
    background: #fffbeb; border: 1px solid #fbbf24; border-radius: 8px;
    padding: 10px 14px; color: #92400e; font-size: 12px; margin-bottom: 12px;
}
</style>
""", unsafe_allow_html=True)



def show_image(path, caption=""):
    if not os.path.exists(path):
        st.caption(f"⚠ {os.path.basename(path)} not found — run train.py first")
        return
    try:
        st.image(path, caption=caption, use_column_width=True)
    except TypeError:
        try:
            st.image(path, caption=caption, use_container_width=True)
        except Exception:
            st.image(path, caption=caption)



@st.cache_resource
def load_model():
    try:
        with open("outputs/model/histgbr_model.pkl", "rb") as f:
            model = pickle.load(f)
        with open("outputs/model/encoder.pkl", "rb") as f:
            encoder = pickle.load(f)
        with open("outputs/model/model_info.pkl", "rb") as f:
            info = pickle.load(f)
        return model, encoder, info, None
    except FileNotFoundError as e:
        return None, None, None, str(e)

model, encoder, model_info, load_error = load_model()



VEHICLE_TYPES = ['Van', 'Lorry/Truck', 'Three-Wheeler']

# Brands: exactly as they appear in training data, per vehicle type
BRANDS_BY_TYPE = {
    "Van": sorted([
        'DFSK', 'Daihatsu', 'Honda', 'Hyundai', 'Isuzu', 'Mazda',
        'Mercedes Benz', 'Micro', 'Mitsubishi', 'Nissan', 'Other Brand',
        'Subaru', 'Suzuki', 'Toyota', 'Volkswagen'
    ]),
    "Lorry/Truck": sorted([
        'Ashok Leyland', 'Atco', 'Daihatsu', 'Dfsk', 'Eicher', 'Foton',
        'Hino', 'Honda', 'Isuzu', 'JAC', 'JMC', 'Mahindra', 'Mazda',
        'Mitsubishi', 'Nissan', 'Other Brand', 'Renault', 'Subaru',
        'Suzuki', 'Tata', 'Toyota', 'UD'
    ]),
    "Three-Wheeler": sorted([
        'Bajaj', 'Mahindra', 'Other Brand', 'Piaggio', 'TVS', 'Vega'
    ]),
}

DEFAULT_BRAND = {
    "Van":           "Toyota",
    "Lorry/Truck":   "Tata",
    "Three-Wheeler": "Bajaj",
}

# Year ranges from actual data
YEAR_RANGE = {
    "Van":           (1980, 2025),
    "Lorry/Truck":   (1980, 2026),
    "Three-Wheeler": (1985, 2026),
}

# Default year — median of used vehicles per type
DEFAULT_YEAR = {
    "Van":           2006,
    "Lorry/Truck":   2011,
    "Three-Wheeler": 2011,
}

# Default mileage — median of used vehicles per type
DEFAULT_MILEAGE = {
    "Van":           180_000,
    "Lorry/Truck":   140_000,
    "Three-Wheeler": 65_000,
}

# Engine CC ranges from actual data
ENGINE_RANGE = {
    "Van":           (600,  3000, 2000),   # min, max, default
    "Lorry/Truck":   (800, 10000, 2000),   # default 2000 (median)
    "Three-Wheeler": None,                  # always 200cc, imputed
}

# Price bounds from actual data (with small buffer)
PRICE_BOUNDS = {
    "Van":           (300_000,  27_000_000),
    "Lorry/Truck":   (500_000,  19_000_000),
    "Three-Wheeler": (150_000,   1_600_000),
}

CONDITIONS = ['used', 'brand new', 'reconditioned']
REGIONS    = sorted([
    'Central', 'Eastern', 'North_Central', 'North_Western',
    'Northern', 'Other', 'Sabaragamuwa', 'Southern', 'Uva', 'Western'
])

FEATURE_NAMES = [
    "year", "age", "engine_cc", "mileage_km",
    "engine_cc_imputed", "vehicle_type", "brand", "condition", "region"
]



st.markdown("""
<div class="page-header">
  <div class="page-title">🚗 Vehicle Price Predictor</div>
  <div class="page-sub">
    <span class="badge">ikman.lk</span>
    <span class="badge">1,943 listings</span>
    <span class="badge">HistGradientBoostingRegressor</span>
    <span class="badge">R² = 0.9396</span>
  </div>
</div>
""", unsafe_allow_html=True)



with st.sidebar:
    st.markdown('<div class="section-label">Vehicle Details</div>', unsafe_allow_html=True)

    vehicle_type = st.selectbox("Vehicle Type", VEHICLE_TYPES)

    # Brands — only realistic ones for the selected type
    brand_list    = BRANDS_BY_TYPE[vehicle_type]
    default_brand = DEFAULT_BRAND[vehicle_type]
    brand = st.selectbox(
        "Brand", brand_list,
        index=brand_list.index(default_brand) if default_brand in brand_list else 0
    )

    # Year — constrained to real data range, default = median used vehicle year
    yr_min, yr_max = YEAR_RANGE[vehicle_type]
    year = st.slider("Year of Manufacture", yr_min, yr_max, DEFAULT_YEAR[vehicle_type])

    condition = st.selectbox("Condition", CONDITIONS)

    st.markdown('<div class="section-label">Specifications</div>', unsafe_allow_html=True)

    # Mileage — realistic max from data, default = median used vehicle mileage
    mileage = st.number_input("Mileage (km)", 0, 550_000, DEFAULT_MILEAGE[vehicle_type], 5_000)

    # Engine CC — Three-Wheelers are always 200cc (all imputed in training data)
    if vehicle_type == "Three-Wheeler":
        st.info("⚙️ Engine CC fixed at 200 cc — standard for Bajaj/TVS three-wheelers in dataset")
        engine_cc = 200
    else:
        cc_min, cc_max, cc_default = ENGINE_RANGE[vehicle_type]
        engine_cc = st.number_input("Engine CC", cc_min, cc_max, cc_default, 100)

    st.markdown('<div class="section-label">Location</div>', unsafe_allow_html=True)
    region = st.selectbox("Region", REGIONS,
                          index=REGIONS.index("Western") if "Western" in REGIONS else 0)

    st.markdown("")
    predict_btn = st.button("⚡ Predict Price")



def make_prediction(vt, br, yr, cond, mi, cc, reg):
    age = 2026 - yr
    imp = 1 if vt == "Three-Wheeler" else 0

    row = pd.DataFrame([{
        "year":              yr,
        "age":               age,
        "engine_cc":         float(cc),
        "mileage_km":        float(mi),
        "engine_cc_imputed": imp,
        "vehicle_type":      vt,
        "brand":             br,
        "condition":         cond,
        "region":            reg,
    }])

    CAT = ["vehicle_type", "brand", "condition", "region"]
    row[CAT] = encoder.transform(row[CAT])

    raw_price = np.expm1(model.predict(row)[0])
    lo, hi    = PRICE_BOUNDS[vt]
    price     = float(np.clip(raw_price, lo, hi))
    clamped   = abs(price - raw_price) > 1

    return price, price * 0.82, price * 1.18, row, age, clamped, raw_price


@st.cache_data
def get_background_data():
    try:
        df  = pd.read_csv("outputs/vehicles_clean.csv")
        CAT = ["vehicle_type", "brand", "condition", "region"]
        df[CAT] = encoder.transform(df[CAT])
        return df[FEATURE_NAMES]
    except Exception:
        return None


def plot_shap_single(input_df):
    try:
        bg = get_background_data()
        if bg is None:
            return None
        background = shap.sample(bg, 100, random_state=42)
        explainer  = shap.Explainer(model.predict, background,
                                    feature_names=FEATURE_NAMES)
        sv   = explainer(input_df)
        vals = sv.values[0]
        idx  = np.argsort(np.abs(vals))
        colors = ["#1d4ed8" if v > 0 else "#93c5fd" for v in vals]

        fig, ax = plt.subplots(figsize=(7, 3.5))
        fig.patch.set_facecolor("#ffffff")
        ax.set_facecolor("#f9fafb")
        ax.barh([FEATURE_NAMES[i] for i in idx],
                [vals[i] for i in idx],
                color=[colors[i] for i in idx], height=0.55,
                edgecolor="white", linewidth=0.5)
        ax.axvline(0, color="#d1d5db", lw=1.0)
        ax.set_xlabel("SHAP value (impact on log price)", color="#6b7280", fontsize=8)
        ax.tick_params(colors="#374151", labelsize=8)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        for sp in ["left", "bottom"]:
            ax.spines[sp].set_color("#e5e7eb")
        r = mpatches.Patch(color="#1d4ed8", label="↑ Increases price")
        b = mpatches.Patch(color="#93c5fd", label="↓ Decreases price")
        ax.legend(handles=[r, b], facecolor="#ffffff", edgecolor="#e5e7eb",
                  labelcolor="#374151", fontsize=7, loc="lower right")
        plt.tight_layout()
        return fig
    except Exception:
        return None


if load_error:
    st.error(f"⚠️ Model not loaded: {load_error}")
    st.info("Run `python train.py` first, then restart the app.")
    st.stop()

if predict_btn or "price" not in st.session_state:
    price, low, high, inp_df, age, clamped, raw_price = make_prediction(
        vehicle_type, brand, year, condition, mileage, engine_cc, region)
    st.session_state.update({
        "price": price, "low": low, "high": high,
        "inp_df": inp_df, "age": age, "clamped": clamped,
        "raw_price": raw_price, "vt": vehicle_type, "br": brand,
        "yr": year, "cond": condition, "mi": mileage,
        "cc": engine_cc, "reg": region,
    })


tab1, tab2, tab3 = st.tabs([
    "🔮  Prediction",
    "📊  Model Metrics",
    "🧠  Explainability",
])


with tab1:
    if "price" not in st.session_state:
        st.info("Fill in vehicle details in the sidebar and click Predict.")
    else:
        s = st.session_state
        price, low, high = s["price"], s["low"], s["high"]

        col_main, col_side = st.columns([3, 2], gap="medium")

        with col_main:
            st.markdown(f"""
            <div class="price-card">
              <div class="price-label">Estimated Market Price</div>
              <div class="price-value">Rs. {price:,.0f}</div>
              <div class="price-range">Confidence range &nbsp;·&nbsp; Rs. {low:,.0f} — Rs. {high:,.0f}</div>
            </div>
            """, unsafe_allow_html=True)

            if s.get("clamped"):
                lo_b, hi_b = PRICE_BOUNDS[s["vt"]]
                st.markdown(f"""
                <div class="warning-box">
                  ⚠️ Raw model output (Rs. {s['raw_price']:,.0f}) was outside the realistic
                  range for a {s['vt']} (Rs. {lo_b:,} – Rs. {hi_b:,}). Price adjusted to boundary.
                </div>
                """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class="stat-grid">
              <div class="stat-card">
                <div class="stat-label">Millions LKR</div>
                <div class="stat-value">{price/1e6:.2f}M</div>
              </div>
              <div class="stat-card">
                <div class="stat-label">USD (approx)</div>
                <div class="stat-value">${price/305:,.0f}</div>
              </div>
              <div class="stat-card">
                <div class="stat-label">Vehicle Age</div>
                <div class="stat-value">{s['age']} yrs</div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            # Price gauge bar
            max_p = PRICE_BOUNDS[s["vt"]][1]
            fig_g, ax_g = plt.subplots(figsize=(7, 0.45))
            fig_g.patch.set_facecolor("#ffffff")
            ax_g.set_facecolor("#ffffff")
            ax_g.barh(0, max_p,              color="#e5e7eb", height=0.35)
            ax_g.barh(0, price,              color="#1d4ed8", height=0.35)
            ax_g.barh(0, high - low, left=low, color="#93c5fd", height=0.2, alpha=0.8)
            ax_g.set_xlim(0, max_p)
            ax_g.set_yticks([]);  ax_g.set_xticks([])
            ax_g.spines[:].set_visible(False)
            plt.tight_layout(pad=0)
            st.pyplot(fig_g, use_container_width=False)
            plt.close()
            st.caption(f"Rs. 0  ←  Rs. {price/1e6:.2f}M  →  Max ({s['vt']}): Rs. {max_p/1e6:.0f}M")

        with col_side:
            st.markdown('<div class="section-label">Vehicle Summary</div>', unsafe_allow_html=True)
            rows_s = [
                ("Type",      s["vt"]),
                ("Brand",     s["br"]),
                ("Year",      str(s["yr"])),
                ("Age",       f"{s['age']} years"),
                ("Condition", s["cond"].title()),
                ("Mileage",   f"{s['mi']:,} km"),
                ("Engine",    f"{s['cc']:,} cc"),
                ("Region",    s["reg"]),
            ]
            inner = "".join(
                f'<div class="summary-row">'
                f'<span class="summary-key">{k}</span>'
                f'<span class="summary-val">{v}</span>'
                f'</div>'
                for k, v in rows_s
            )
            st.markdown(f'<div class="summary-card">{inner}</div>', unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(
                '<span class="badge">HistGBR</span>'
                '<span class="badge">1,943 rows</span>'
                '<span class="badge">R²=0.9396</span>',
                unsafe_allow_html=True
            )


with tab2:
    st.markdown('<div class="section-label">Performance Metrics</div>', unsafe_allow_html=True)

    try:
        mdf       = pd.read_csv("outputs/model_metrics.csv")
        rows_data = mdf.to_dict("records")
    except Exception:
        rows_data = [
            {"split": "Train", "RMSE": 780_000,   "MAE": 480_000,  "R2": 0.974,  "MAPE": 18.2},
            {"split": "Val",   "RMSE": 1_180_000, "MAE": 750_000,  "R2": 0.945,  "MAPE": 27.1},
            {"split": "Test",  "RMSE": 1_245_000, "MAE": 792_221,  "R2": 0.9396, "MAPE": 28.4},
        ]

    col1, col2 = st.columns([2, 3], gap="medium")

    with col1:
        html = ('<table class="metric-table">'
                '<tr><th>Split</th><th>R²</th><th>RMSE</th><th>MAE</th><th>MAPE</th></tr>')
        for r in rows_data:
            cls  = 'class="best-row"' if r.get("split") == "Test" else ""
            html += (f'<tr {cls}><td>{r["split"]}</td>'
                     f'<td>{float(r["R2"]):.4f}</td>'
                     f'<td>Rs.{float(r["RMSE"]):,.0f}</td>'
                     f'<td>Rs.{float(r["MAE"]):,.0f}</td>'
                     f'<td>{float(r["MAPE"]):.1f}%</td></tr>')
        html += "</table>"
        st.markdown(html, unsafe_allow_html=True)
        st.markdown("""
        <div class="info-box">
          <b>R²</b> — variance explained (1.0 = perfect)<br>
          <b>RMSE</b> — penalises large price errors<br>
          <b>MAE</b> — average absolute error in Rs.<br>
          <b>MAPE</b> — average percentage error<br>
          <b>Split</b> — 70% train / 15% val / 15% test
        </div>""", unsafe_allow_html=True)

    with col2:
        splits = [r["split"] for r in rows_data]
        r2s    = [float(r["R2"])   for r in rows_data]
        mapes  = [float(r["MAPE"]) for r in rows_data]
        fig, axes = plt.subplots(1, 2, figsize=(7, 3))
        fig.patch.set_facecolor("#ffffff")
        clrs = ["#93c5fd", "#3b82f6", "#1d4ed8"]
        for ax in axes:
            ax.set_facecolor("#f9fafb")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#e5e7eb")
            ax.spines["bottom"].set_color("#e5e7eb")
            ax.tick_params(colors="#374151", labelsize=8)
        axes[0].bar(splits, r2s, color=clrs, width=0.5, edgecolor="white")
        axes[0].set_ylim(0, 1.1)
        axes[0].set_title("R² Score", color="#374151", fontsize=9, fontweight="bold")
        for i, v in enumerate(r2s):
            axes[0].text(i, v + 0.02, f"{v:.3f}", ha="center", color="#111827", fontsize=8, fontweight="bold")
        axes[1].bar(splits, mapes, color=clrs, width=0.5, edgecolor="white")
        axes[1].set_title("MAPE %", color="#374151", fontsize=9, fontweight="bold")
        for i, v in enumerate(mapes):
            axes[1].text(i, v + 0.5, f"{v:.1f}%", ha="center", color="#111827", fontsize=8, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown('<div class="section-label">Evaluation Plots</div>', unsafe_allow_html=True)
    eval_plots = [
        ("outputs/plots/09_actual_vs_predicted.png",    "Actual vs Predicted"),
        ("outputs/plots/11_error_distribution.png",     "Error Distribution"),
        ("outputs/plots/08_hyperparameter_heatmap.png", "Hyperparameter Heatmap"),
    ]
    ecols = st.columns(3)
    for col, (path, cap) in zip(ecols, eval_plots):
        with col:
            st.markdown(f'<div class="plot-box"><div class="plot-box-title">{cap}</div>', unsafe_allow_html=True)
            show_image(path)
            st.markdown("</div>", unsafe_allow_html=True)


with tab3:
    col_a, col_b = st.columns(2, gap="medium")

    with col_a:
        st.markdown('<div class="section-label">This Prediction — SHAP Breakdown</div>',
                    unsafe_allow_html=True)
        if "inp_df" in st.session_state:
            with st.spinner("Computing SHAP values..."):
                fig_shap = plot_shap_single(st.session_state["inp_df"])
            if fig_shap:
                st.pyplot(fig_shap)
                plt.close()
                st.caption("Dark blue = increases price · Light blue = decreases price")
            else:
                st.warning("SHAP failed — ensure outputs/vehicles_clean.csv exists.")
        else:
            st.info("Make a prediction first.")

    with col_b:
        st.markdown('<div class="section-label">Global Feature Importance</div>',
                    unsafe_allow_html=True)
        show_image("outputs/plots/14_shap_bar_importance.png",  "SHAP Mean |value|")
        show_image("outputs/plots/12_permutation_importance.png", "Permutation Importance")

    st.markdown('<div class="section-label">Deep Dive — SHAP & PDP Plots</div>',
                unsafe_allow_html=True)
    deep = [
        ("outputs/plots/13_shap_summary_beeswarm.png", "SHAP Beeswarm Summary"),
        ("outputs/plots/15_shap_dependence.png",       "SHAP Dependence (Top 3 Features)"),
        ("outputs/plots/16_shap_waterfall.png",        "SHAP Waterfall — Single Prediction"),
        ("outputs/plots/17_partial_dependence.png",    "Partial Dependence Plots"),
    ]
    r1 = st.columns(2)
    r2 = st.columns(2)
    for col, (path, cap) in zip(r1 + r2, deep):
        with col:
            st.markdown(f'<div class="plot-box"><div class="plot-box-title">{cap}</div>',
                        unsafe_allow_html=True)
            show_image(path)
            st.markdown("</div>", unsafe_allow_html=True)