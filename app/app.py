import streamlit as st
import pandas as pd

import matplotlib.pyplot as plt
import joblib

# Page configuration
st.set_page_config(
    page_title="MandiMind",
    page_icon="🍅",
    layout="wide"
)

# Dashboard title
st.title("🍅 MandiMind")
st.subheader("Agricultural Market Price Analysis and Prediction")

st.write(
    "Explore historical tomato prices across markets "
    "and understand price trends."
)
df1 = pd.read_csv("data/tomato_2023.csv")
df2 = pd.read_csv("data/tomato_2024.csv")
df3 = pd.read_csv("data/tomato_2025.csv")

df = pd.concat([df1, df2, df3], ignore_index=True)

df = df.drop_duplicates()
df = df.dropna(subset=['p_min', 'p_max'])
df['t'] = pd.to_datetime(df['t'])

st.write("Dataset Preview")
st.dataframe(df.head())
st.subheader("Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Records", len(df))
col2.metric("Total Markets", df['market_name'].nunique())
col3.metric("Average Modal Price", round(df['p_modal'].mean(), 2))
st.subheader("Explore Market Prices")

markets = sorted(df['market_name'].unique())

selected_market = st.selectbox(
    "Select a Market",
    markets
)

market_data = df[df['market_name'] == selected_market]

st.write("Selected Market:", selected_market)
st.dataframe(market_data.head())
st.subheader("Tomato Price Trend")

market_data = market_data.sort_values('t')

fig, ax = plt.subplots(figsize=(12, 5))

ax.scatter(
    market_data['t'],
    market_data['p_modal'],
    label='Observed Prices'
)

ax.set_xlabel("Date")
ax.set_ylabel("Modal Price")
ax.set_title(f"Price Trend - {selected_market}")

plt.xticks(rotation=45)
plt.tight_layout()

st.pyplot(fig)
st.subheader("Average Price by Market")

market_avg = (
    df.groupby('market_name')['p_modal']
    .mean()
    .sort_values(ascending=True)
)

st.bar_chart(market_avg, horizontal=True)
st.subheader("Model Performance")

col1, col2 = st.columns(2)

col1.metric("Linear Regression MAE", round(251.35, 2))
col2.metric("Linear Regression RMSE", round(321.53, 2))
model = joblib.load("src/linear_model.pkl")
warangal_model = df[
    df['market_name'] == 'Warangal'
].copy()

warangal_model = warangal_model.sort_values('t')

warangal_model['year'] = warangal_model['t'].dt.year
warangal_model['month'] = warangal_model['t'].dt.month
warangal_model['day'] = warangal_model['t'].dt.day
warangal_model['day_of_week'] = warangal_model['t'].dt.dayofweek

group = warangal_model.groupby(['market_name', 'variety'])

warangal_model['lag_1'] = group['p_modal'].shift(1)
warangal_model['lag_2'] = group['p_modal'].shift(2)
warangal_model['lag_3'] = group['p_modal'].shift(3)

warangal_model['rolling_avg_3'] = group['p_modal'].transform(
    lambda x: x.shift(1).rolling(3).mean()
)

warangal_model['rolling_avg_5'] = group['p_modal'].transform(
    lambda x: x.shift(1).rolling(5).mean()
)

warangal_model = warangal_model.dropna(
    subset=['lag_1', 'lag_2', 'lag_3',
            'rolling_avg_3', 'rolling_avg_5']
)
st.subheader("Tomato Price Prediction")

st.write("Predict the next calendar day's price for Warangal.")

if st.button("Predict Price"):

    history = warangal_model.sort_values('t')

    # Get the latest 5 observed prices
    prices = history['p_modal'].tail(5).to_numpy()

    # Calculate the next date
    next_date = history['t'].iloc[-1] + pd.Timedelta(days=1)

    # Prepare input features
    input_data = pd.DataFrame([{
        'year': next_date.year,
        'month': next_date.month,
        'day': next_date.day,
        'day_of_week': next_date.dayofweek,
        'lag_1': prices[-1],
        'lag_2': prices[-2],
        'lag_3': prices[-3],
        'rolling_avg_3': prices[-3:].mean(),
        'rolling_avg_5': prices.mean()
    }])

    prediction = model.predict(input_data)[0]

    st.success(
        f"Predicted price for {next_date.date()}: ₹{prediction:.2f}"
    )