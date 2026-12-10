import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.linear_model import LinearRegression
# Load datasets
df1 = pd.read_csv("data/tomato_2023.csv")
df2 = pd.read_csv("data/tomato_2024.csv")
df3 = pd.read_csv("data/tomato_2025.csv")

# Combine datasets
df = pd.concat([df1, df2, df3], ignore_index=True)

# Display basic information
print("Dataset shape:", df.shape)

print("\nColumn names:")
print(df.columns)

print("\nFirst five rows:")
print(df.head())

print("\nDataset information:")
print(df.info())
# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Check duplicate rows
print("\nDuplicate rows:")
print(df.duplicated().sum())

# Check dataset statistics
print("\nStatistical summary:")
print(df.describe())
# Display rows containing missing values
missing_rows = df[df.isnull().any(axis=1)]

print("Rows with missing values:")
print(missing_rows)
# Display duplicate rows
duplicates = df[df.duplicated(keep=False)]

print("Total duplicate records:", len(duplicates))
print(duplicates.head(10))
df = df.drop_duplicates()

print("Shape after removing duplicates:", df.shape)
print("Remaining duplicates:", df.duplicated().sum())
# Remove rows with missing values
df = df.dropna(subset=['p_min', 'p_max','p_modal'])

print("Shape:", df.shape)
print("Missing values:")
print(df.isnull().sum())
# Convert date column to datetime
df['t'] = pd.to_datetime(df['t'])

print(df['t'].dtype)
print(df['t'].head())
print("Final dataset shape:", df.shape)

print("Missing values:", df.isnull().sum().sum())

print("Duplicate rows:", df.duplicated().sum())

print("Date data type:", df['t'].dtype)

print("Date range:")
print(df['t'].min(), "to", df['t'].max())
# Check negative prices
print(df[['p_min', 'p_max', 'p_modal']].lt(0).sum())

# Check whether minimum price is greater than maximum price
print(df[df['p_min'] > df['p_max']])

# Check whether modal price is outside the min-max range
print(df[
    (df['p_modal'] < df['p_min']) |
    (df['p_modal'] > df['p_max'])
])
print(sorted(df['market_name'].unique()))
print(sorted(df['variety'].unique()))
print(df['market_name'].value_counts())
print(df['variety'].value_counts())
print(df.groupby('market_name')['variety'].nunique().sort_values(ascending=False))
print(
    df[df['market_name'].isin(['Shadnagar', 'Mehndipatnam(Rythu Bazar)'])]
    [['market_name', 'variety']]
    .drop_duplicates()
    .sort_values('market_name')
)
print(df[['p_min','p_max','p_modal']].describe())
plt.hist(df['p_modal'], bins=20)
plt.xlabel('Modal Price')
plt.ylabel('Frequency')
plt.title('Distribution of Tomato Modal Prices')
plt.show()
market_prices = df.groupby('market_name')['p_modal'].mean()

market_prices = market_prices.sort_values(ascending=False)

print(market_prices)
plt.figure(figsize=(12, 6))

market_prices.plot(kind='bar')

plt.xlabel('Market')
plt.ylabel('Average Modal Price')
plt.title('Average Tomato Price Across Markets')
plt.xticks(rotation=90)

plt.tight_layout()
plt.show()
daily_prices = df.groupby('t')['p_modal'].mean()

print(daily_prices.head())
plt.figure(figsize=(12, 6))

daily_prices.plot()

plt.xlabel('Date')
plt.ylabel('Average Modal Price')
plt.title('Tomato Price Trend Over Time')
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()
print("First date:", df['t'].min())
print("Last date:", df['t'].max())

print("Number of unique dates:", df['t'].nunique())

all_dates = pd.date_range(
    start=df['t'].min(),
    end=df['t'].max(),
    freq='D'
)

missing_dates = all_dates.difference(df['t'].unique())

print("Missing dates:", len(missing_dates))
print(missing_dates[:20])
daily_prices_complete = daily_prices.reindex(all_dates)

plt.figure(figsize=(12, 6))

daily_prices_complete.plot()

plt.xlabel('Date')
plt.ylabel('Average Modal Price')
plt.title('Daily Tomato Price Trend')
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()
market_coverage = df.groupby('market_name')['t'].nunique()

print(market_coverage.sort_values(ascending=False))
warangal = df[df['market_name'] == 'Warangal']

print(warangal[['t', 'p_modal']].head(10))
print("\nTotal observations:", len(warangal))
print("Unique dates:", warangal['t'].nunique())
warangal = warangal.sort_values('t')

date_gaps = warangal['t'].diff().dt.days

print(date_gaps.value_counts().sort_index())
gaps = warangal.loc[
    date_gaps > 10, ['t', 'p_modal']
].copy()

gaps['gap_days'] = date_gaps[date_gaps > 10]

print(gaps)
df['year'] = df['t'].dt.year
df['month'] = df['t'].dt.month
df['day'] = df['t'].dt.day
df['day_of_week'] = df['t'].dt.dayofweek

print(df[['t', 'year', 'month', 'day', 'day_of_week']].head())
warangal = df[df['market_name'] == 'Warangal'].copy()

warangal = warangal.sort_values('t')

warangal['previous_price'] = warangal['p_modal'].shift(1)

print(warangal[['t', 'p_modal', 'previous_price']].head(10))
warangal['previous_price_2'] = warangal['p_modal'].shift(2)

print(
    warangal[
        ['t', 'p_modal', 'previous_price', 'previous_price_2']
    ].head(10)
)
warangal['previous_price_3'] = warangal['p_modal'].shift(3)

print(
    warangal[
        ['t', 'p_modal', 'previous_price',
         'previous_price_2', 'previous_price_3']
    ].head(10)
)
warangal['rolling_avg_3'] = (
    warangal['p_modal']
    .shift(1)
    .rolling(window=3)
    .mean()
)

print(
    warangal[
        ['t', 'p_modal', 'previous_price', 'rolling_avg_3']
    ].head(10)
)
warangal['rolling_avg_5'] = (
    warangal['p_modal']
    .shift(1)
    .rolling(window=5)
    .mean()
)

print(warangal[['t', 'p_modal', 'rolling_avg_3', 'rolling_avg_5']].head(12))
duplicate_market_dates = df.duplicated(
    subset=['market_name', 't'],
    keep=False
)

print("Rows with repeated market-date combinations:",
      duplicate_market_dates.sum())

print(
    df.loc[
        duplicate_market_dates,
        ['t', 'market_name', 'variety', 'p_modal']
    ].head(15)
)
df = df.sort_values(
    ['market_name', 'variety', 't']
).copy()
group = df.groupby(['market_name', 'variety'])

df['lag_1'] = group['p_modal'].shift(1)
df['lag_2'] = group['p_modal'].shift(2)
df['lag_3'] = group['p_modal'].shift(3)
df['rolling_avg_3'] = group['p_modal'].transform(
    lambda x: x.shift(1).rolling(3).mean()
)

df['rolling_avg_5'] = group['p_modal'].transform(
    lambda x: x.shift(1).rolling(5).mean()
)
print(
    df[
        ['market_name', 'variety', 't', 'p_modal',
         'lag_1', 'lag_2', 'lag_3',
         'rolling_avg_3', 'rolling_avg_5']
    ].head(15)
)
print(df[
    ['lag_1', 'lag_2', 'lag_3',
     'rolling_avg_3', 'rolling_avg_5']
].isnull().sum())
print("Original rows:", len(df))

df_model = df.dropna(
    subset=['lag_1', 'lag_2', 'lag_3',
            'rolling_avg_3', 'rolling_avg_5']
)

print("Rows after removing NaN:", len(df_model))
print(
    df_model.groupby('market_name').size().sort_values(ascending=False)
)
warangal_model = df_model[
    df_model['market_name'] == 'Warangal'
].copy()

print(warangal_model.shape)
print(warangal_model['variety'].value_counts())
features = [
    'year',
    'month',
    'day',
    'day_of_week',
    'lag_1',
    'lag_2',
    'lag_3',
    'rolling_avg_3',
    'rolling_avg_5'
]

X = warangal_model[features]
y = warangal_model['p_modal']

print(X.head())
print(y.head())
warangal_model = warangal_model.sort_values('t')

X = warangal_model[features]
y = warangal_model['p_modal']
split = int(len(warangal_model) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

print(X_train.shape, X_test.shape)
print(y_train.shape, y_test.shape)
from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train, y_train)
y_pred = model.predict(X_test)
# Baseline prediction: previous 5-price average
baseline_pred = X_test['rolling_avg_5']

# Evaluate baseline
baseline_mae = mean_absolute_error(y_test, baseline_pred)
baseline_rmse = mean_squared_error(
    y_test, baseline_pred
) ** 0.5

print("Baseline MAE:", baseline_mae)
print("Baseline RMSE:", baseline_rmse)

# Compare with Linear Regression
print("Linear Regression MAE:", mean_absolute_error(y_test, y_pred))
print("Linear Regression RMSE:", mean_squared_error(y_test, y_pred) ** 0.5)
print(y_pred[:10])
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

mae = mean_absolute_error(y_test, y_pred)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("MAE:", mae)
print("RMSE:", rmse)
from sklearn.ensemble import RandomForestRegressor

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_mae = mean_absolute_error(y_test, rf_pred)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))

print("Random Forest MAE:", rf_mae)
print("Random Forest RMSE:", rf_rmse)
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 5))

plt.plot(y_test.values, label='Actual Price')
plt.plot(y_pred, label='Predicted Price')

plt.xlabel('Test Observations')
plt.ylabel('Modal Price')
plt.title('Actual vs Predicted Tomato Prices - Warangal')

plt.legend()
plt.show()
plt.figure(figsize=(12, 5))

plt.plot(
    warangal_model['t'].iloc[split:],
    y_test.values,
    label='Actual Price'
)

plt.plot(
    warangal_model['t'].iloc[split:],
    y_pred,
    label='Predicted Price'
)

plt.xlabel('Date')
plt.ylabel('Modal Price')
plt.title('Actual vs Predicted Tomato Prices - Warangal')

plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()
import joblib

joblib.dump(model, "src/linear_model.pkl")

print("Model saved successfully!")
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
# ==========================================
# COMBINED MODEL: FAIR MODEL COMPARISON
# ==========================================


from sklearn.ensemble import RandomForestRegressor


# Prepare combined dataset
df_model = df.sort_values(
    ['market_name', 'variety', 't']
).copy()

group = df_model.groupby(['market_name', 'variety'])

# Lag features
df_model['lag_1'] = group['p_modal'].shift(1)
df_model['lag_2'] = group['p_modal'].shift(2)
df_model['lag_3'] = group['p_modal'].shift(3)

df_model['rolling_avg_3'] = group['p_modal'].transform(
    lambda x: x.shift(1).rolling(3).mean()
)

df_model['rolling_avg_5'] = group['p_modal'].transform(
    lambda x: x.shift(1).rolling(5).mean()
)

df_model = df_model.dropna(
    subset=[
        'lag_1', 'lag_2', 'lag_3',
        'rolling_avg_3', 'rolling_avg_5'
    ]
)

# Date features
df_model['year'] = df_model['t'].dt.year
df_model['month'] = df_model['t'].dt.month
df_model['day'] = df_model['t'].dt.day
df_model['day_of_week'] = df_model['t'].dt.dayofweek

features = [
    'year', 'month', 'day', 'day_of_week',
    'lag_1', 'lag_2', 'lag_3',
    'rolling_avg_3', 'rolling_avg_5'
]

# Chronological train-test split
df_model = df_model.sort_values('t')

unique_dates = sorted(df_model['t'].unique())
split_date = unique_dates[int(len(unique_dates) * 0.8)]

train_data = df_model[df_model['t'] < split_date]
test_data = df_model[df_model['t'] >= split_date]

X_train = train_data[features]
X_test = test_data[features]

y_train = train_data['p_modal']
y_test = test_data['p_modal']

print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Split date:", split_date)

# Model 1: Baseline
baseline_pred = X_test['rolling_avg_5']

baseline_mae = mean_absolute_error(y_test, baseline_pred)
baseline_rmse = mean_squared_error(
    y_test, baseline_pred
) ** 0.5

# Model 2: Linear Regression
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

lr_pred = lr_model.predict(X_test)

lr_mae = mean_absolute_error(y_test, lr_pred)
lr_rmse = mean_squared_error(y_test, lr_pred) ** 0.5

# Model 3: Random Forest
rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_mae = mean_absolute_error(y_test, rf_pred)
rf_rmse = mean_squared_error(y_test, rf_pred) ** 0.5

# Compare all models
print("\n========== MODEL COMPARISON ==========")

print("\nBaseline:")
print("MAE:", baseline_mae)
print("RMSE:", baseline_rmse)

print("\nLinear Regression:")
print("MAE:", lr_mae)
print("RMSE:", lr_rmse)

print("\nRandom Forest:")
print("MAE:", rf_mae)
print("RMSE:", rf_rmse)

# Save Linear Regression for now
joblib.dump(lr_model, "src/linear_model.pkl")

print("\nLinear Regression model saved successfully!")