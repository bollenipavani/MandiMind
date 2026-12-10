import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import requests
from datetime import date, timedelta
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.retrain_model import retrain_if_new_data

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="MandiMind | Market Intelligence",
    page_icon="🍅",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
    .stApp {
        background-color: #f5f8f5;
    }

    [data-testid="stSidebar"] {
        background-color: #12372a;
    }

    [data-testid="stSidebar"] * {
        color: white;
    }

    .main-title {
        font-size: 38px;
        font-weight: 800;
        color: #12372a;
        margin-bottom: 0;
    }

    .subtitle {
        color: #64756b;
        font-size: 16px;
        margin-bottom: 25px;
    }

    .section-title {
        color: #12372a;
        font-size: 23px;
        font-weight: 700;
        margin-top: 15px;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #e2ebe3;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    }

    div[data-testid="stMetricLabel"] {
        color: #64756b;
    }

    div[data-testid="stMetricValue"] {
        color: #12372a;
        font-weight: 700;
    }

    .info-card {
        background-color: #e8f3eb;
        padding: 18px;
        border-radius: 12px;
        border-left: 5px solid #24834b;
        color: #244b34;
        margin-bottom: 15px;
    }

    .prediction-card {
        background-color: #12372a;
        color: white;
        padding: 25px;
        border-radius: 15px;
        text-align: center;
    }

    .prediction-price {
        font-size: 36px;
        font-weight: 800;
        color: #a8e6b5;
    }

    div.stButton > button {
        background-color: #198754;
        color: white;
        border-radius: 9px;
        border: none;
        padding: 10px 22px;
        font-weight: 600;
    }

    div.stButton > button:hover {
        background-color: #126b40;
        color: white;
    }

    h1, h2, h3 {
        color: #12372a;
    }
</style>
""", unsafe_allow_html=True)





# ---------------- LOAD + UPDATE DATA ----------------

API_MARKET_MAPPING = {
    "Adilabad (Rythu Bazar)": "Adilabad(Rythu Bazar)",
    "Bowenpally APMC": "Bowenpally",
    "Chevella APMC": "Chevella",
    "Gudimalkapur APMC": "Gudimalkapur",
    "Kalwakurthy APMC": "Kalwakurthy",
    "Kukatpally,RBZ": "Kukatpally(Rythu Bazar)",
    "L B Nagar APMC": "L B Nagar",
    "Mahabubnagar(Rythu Bazar)": "Mahabubnagar(Rythu Bazar)",
    "Mahboob Manison APMC": "Mahboob Manison",
    "Miryalguda(Rythu Bazar)": "Miryalguda(Rythu Bazar)",
    "Pavilion Ground,Khammam,RBZ": "Pavilion Ground,Khammam,RBZ",
    "RYTHU BAZAR ERRAGADDA": "Erragadda(Rythu Bazar)",
    "RYTHU BAZAR MEHDIPATNAM": "Mehndipatnam(Rythu Bazar)",
    "Sangareddy APMC": "Sangareddy",
    "Shadnagar APMC": "Shadnagar",
    "Shankarapally APMC": "Shankarapally",
    "Vantamamidi APMC": "Vantamamidi",
    "Venkateswarnagar APMC": "Venkateswarnagar",
    "Warangal APMC": "Warangal",
    "Sattupalli (Ramalayam),RBZ": "Sattupalli (ramalayam),RBZ",
    "Ibrahimpatnam APMC": "Ibrahimputnam",
}


@st.cache_data(ttl=3600)
def load_data():

    # Load historical data
    historical_files = [
        "data/tomato_2023.csv",
        "data/tomato_2024.csv",
        "data/tomato_2025.csv"
    ]

    historical = pd.concat(
        [pd.read_csv(file) for file in historical_files],
        ignore_index=True
    )

    historical["t"] = pd.to_datetime(
        historical["t"], errors="coerce"
    )

    historical = historical.dropna(
        subset=["t", "market_name", "variety", "p_modal"]
    )

    historical["_source"] = "Historical"
    historical["_priority"] = 0

    # Fetch recent API data
    api_records = []
    api_errors = 0

    url = "https://api.dharun.dev/v1/mandi"

    for days_ago in range(30):

        requested_date = date.today() - timedelta(days=days_ago)

        params = {
            "commodity": "Tomato",
            "state": "Telangana",
            "date": requested_date.isoformat(),
            "limit": 1000
        }

        try:
            response = requests.get(
                url,
                params=params,
                timeout=15
            )
            response.raise_for_status()

            records = response.json().get("data", [])
            api_records.extend(records)

        except requests.RequestException:
            api_errors += 1

    api = pd.DataFrame(api_records)

    if not api.empty:

        api = api.rename(columns={
            "date": "t",
            "market": "market_name",
            "min_price": "p_min",
            "max_price": "p_max",
            "modal_price": "p_modal",
            "state": "state_name",
            "district": "district_name",
            "commodity": "cmdty"
        })

        api["market_name"] = api["market_name"].replace(
            API_MARKET_MAPPING
        )

        api["t"] = pd.to_datetime(
            api["t"], errors="coerce"
        )

        api["variety"] = api["variety"].fillna("Unknown")

        # Add historical columns missing from API
        for column in historical.columns:
            if column not in api.columns:
                api[column] = pd.NA

        api["_source"] = "Recent API"
        api["_priority"] = 1

       # Keep each column only once
        columns = list(dict.fromkeys(
           list(historical.columns) + ["_source", "_priority"]
        ))

        for column in columns:
            if column not in api.columns:
                api[column] = pd.NA

        api = api[columns]
        historical = historical[columns]

        combined = pd.concat(
            [historical, api],
            ignore_index=True
        )

    else:
        combined = historical.copy()

    # Convert price columns to numeric
    for column in ["p_min", "p_max", "p_modal"]:
        combined[column] = pd.to_numeric(
            combined[column], errors="coerce"
        )

    # Remove rows without a usable modal price
    combined = combined.dropna(
        subset=["t", "market_name", "variety", "p_modal"]
    )

    # Remove exact duplicates
    combined = combined.drop_duplicates()

    # Prefer API records when the same market/date/variety
    # exists in both datasets
    combined = combined.sort_values("_priority")

    combined = combined.drop_duplicates(
        subset=["market_name", "t", "variety"],
        keep="last"
    )

    combined = combined.sort_values("t")

    # Keep only the latest two years for analytics
    today = pd.Timestamp.today().normalize()
    start_date = today - pd.DateOffset(years=2)

    recent_data = combined[
        (combined["t"] >= start_date) &
        (combined["t"] <= today)
    ].copy()

    recent_data = recent_data.sort_values("t")

    latest_api_date = None

    if not api.empty and "t" in api.columns:
        valid_api_dates = pd.to_datetime(
            api["t"], errors="coerce"
        ).dropna()

        if not valid_api_dates.empty:
            latest_api_date = valid_api_dates.max()

    api_status = (
        "success" if not api.empty
        else "unavailable"
    )

    return recent_data, api_status, latest_api_date, api_errors,combined


df, api_status, latest_api_date, api_errors, training_data = load_data()

retrained, results, best_name = retrain_if_new_data(training_data)

if retrained:
    st.success(f"Model automatically retrained! Selected model: {best_name}")

model = joblib.load("src/linear_model.pkl")
# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.title("🍅 MandiMind")

    st.caption("AGRICULTURAL MARKET INTELLIGENCE")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Market Explorer",
            "Price Prediction",
            "Model Performance"
        ]
    )

    st.divider()

    st.caption("DATASET PERIOD")
   
    st.write("Rolling latest 2 years")

    if latest_api_date is not None:
        st.caption(
        f"Latest API observation: {latest_api_date.date()}"
        )

    st.caption("POWERED BY")
    st.write("Python | Pandas | Scikit-learn | Streamlit")


# ---------------- HEADER ----------------

st.markdown(
    '<div class="main-title">MandiMind</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Understand agricultural markets through data and machine learning.'
    '</div>',
    unsafe_allow_html=True
)
if api_status == "success":
    st.success("Recent mandi data fetched successfully.")
else:
    st.warning(
        "Recent mandi data could not be fetched. "
        "Price predictions will be unavailable."
    )

# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    st.markdown(
        '<div class="section-title">Market Overview</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Records",
        f"{len(df):,}"
    )

    col2.metric(
        "Markets Covered",
        df['market_name'].nunique()
    )

    col3.metric(
        "Average Modal Price",
        f"₹{df['p_modal'].mean():,.2f}"
    )

    st.divider()

    left, right = st.columns([1.5, 1])

    with left:
        st.subheader("Average Price by Market")

        market_avg = (
            df.groupby('market_name')['p_modal']
            .mean()
            .sort_values()
        )

        st.bar_chart(
            market_avg,
            horizontal=True
        )

    with right:
        st.subheader("Price Distribution")

        fig, ax = plt.subplots(figsize=(6, 4))

        ax.hist(
            df['p_modal'],
            bins=20
        )

        ax.set_xlabel("Modal Price")
        ax.set_ylabel("Frequency")
        ax.set_title("Distribution of Prices")

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.divider()

    st.subheader("Recent Dataset Records")
    st.dataframe(
        df.sort_values('t', ascending=False).head(10),
        use_container_width=True
    )


# ---------------- MARKET EXPLORER ----------------

elif page == "Market Explorer":

    st.subheader("Explore Agricultural Markets")

    markets = sorted(df['market_name'].unique())

    selected_market = st.selectbox(
        "Choose a Market",
        markets
    )

    market_data = df[
        df['market_name'] == selected_market
    ].copy()

    varieties = sorted(
        market_data['variety'].dropna().unique()
    )

    selected_variety = st.selectbox(
        "Choose a Variety",
        varieties
    )

    selected_data = market_data[
        market_data['variety'] == selected_variety
    ].sort_values('t')

    col1, col2, col3 = st.columns(3)

    col1.metric("Market", selected_market)
    col2.metric("Variety", selected_variety)
    col3.metric(
        "Average Modal Price",
        f"₹{selected_data['p_modal'].mean():,.2f}"
    )

    st.divider()

    st.subheader("Historical Price Trend")

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.scatter(
        selected_data['t'],
        selected_data['p_modal'],
        s=25,
        label="Observed Prices"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Modal Price")
    ax.set_title(
        f"{selected_market} - {selected_variety}"
    )

    ax.grid(alpha=0.2)
    fig.autofmt_xdate()
    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Market Records")

    st.dataframe(
        selected_data,
        use_container_width=True
    )


# ---------------- PRICE PREDICTION ----------------


elif page == "Price Prediction":

    st.subheader("Tomato Price Prediction")

    markets = sorted(df["market_name"].unique())

    selected_market = st.selectbox(
        "Select Market",
        markets,
        key="prediction_market"
    )

    market_data = df[
        df["market_name"] == selected_market
    ].copy()

    varieties = sorted(
        market_data["variety"].dropna().unique()
    )

    selected_variety = st.selectbox(
        "Select Variety",
        varieties,
        key="prediction_variety"
    )

    history = market_data[
        market_data["variety"] == selected_variety
    ].sort_values("t")

    # Check API data for this exact market and variety
    api_history = history[
        history["_source"] == "Recent API"
    ].copy()

    today = pd.Timestamp.today().normalize()

    if api_history.empty:

        st.warning(
            "Recent data is unavailable for this market "
            "and variety. Price prediction cannot be generated."
        )

    else:

        latest_api_date = api_history["t"].max()
        days_old = (today - latest_api_date.normalize()).days

        st.write(
            f"Latest API observation: {latest_api_date.date()}"
        )

        if days_old !=0:

           
            st.warning(
                 "Today's market data is unavailable. "
                 "Tomorrow's price prediction cannot be generated."
            )

        else:

            # Use observations only up to the latest API date
            history = history[
                history["t"] <= latest_api_date
            ].sort_values("t")

            if len(history) < 5:

                st.warning(
                    "Not enough observations to generate an estimate."
                )

            else:

                st.success(
                    "Recent API data is available for this market and variety."
                )

                if st.button("Generate Price Estimate"):

                    prices = history["p_modal"].tail(5).to_numpy()

                    next_date = latest_api_date + pd.Timedelta(days=1)

                    input_data = pd.DataFrame([{
                        "year": next_date.year,
                        "month": next_date.month,
                        "day": next_date.day,
                        "day_of_week": next_date.dayofweek,
                        "lag_1": prices[-1],
                        "lag_2": prices[-2],
                        "lag_3": prices[-3],
                        "rolling_avg_3": prices[-3:].mean(),
                        "rolling_avg_5": prices.mean()
                    }])

                    prediction = model.predict(input_data)[0]

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Estimated Modal Price",
                        f"₹{prediction:,.2f}"
                    )

                    col2.metric(
                        "Prediction Date",
                        str(next_date.date())
                    )

                    st.subheader("Recent Price History")

                    st.dataframe(
                        history[["t", "p_modal"]].tail(5),
                        use_container_width=True
                    )

    st.caption(
        "Estimates are experimental model outputs, not confirmed mandi prices."
    )
# ---------------- MODEL PERFORMANCE ----------------

elif page == "Model Performance":

    st.subheader("Machine Learning Model Evaluation")

    import json
    import os

    metrics_path = "src/model_metrics.json"

    if os.path.exists(metrics_path):

        with open(metrics_path, "r") as file:
            metrics = json.load(file)

        results = metrics["results"]
        best_name = metrics["best_model"]

        performance = pd.DataFrame([
            {
                "Model": name,
                "MAE": values["MAE"],
                "RMSE": values["RMSE"]
            }
            for name, values in results.items()
        ])

        st.write("Comparison of all three models:")
        st.dataframe(
            performance,
            hide_index=True,
            use_container_width=True
        )

        st.success(f"Selected Model: {best_name}")

        st.subheader("MAE Comparison")
        st.bar_chart(performance.set_index("Model")[["MAE"]])

        st.subheader("RMSE Comparison")
        st.bar_chart(performance.set_index("Model")[["RMSE"]])

        st.caption(f"Last trained: {metrics['training_date']}")

    else:
        st.info("Model evaluation metrics are not available yet.")

    st.caption(
        "Lower MAE and RMSE indicate lower prediction errors. "
        "These scores describe the test set, not guaranteed future performance."
    )