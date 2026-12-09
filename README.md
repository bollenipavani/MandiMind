🍅 MandiMind – Tomato Mandi Price Analysis & Prediction

Overview

MandiMind is a data analysis and machine learning project that explores historical tomato market prices across 30 markets in Telangana. It includes data preprocessing, exploratory data analysis, feature engineering, machine learning model evaluation, and an interactive Streamlit dashboard.

The project also provides an experimental next-calendar-day tomato price estimate for the Warangal market using a Linear Regression model.

Features

- Analysis of historical tomato prices across 30 Telangana markets.
- Data cleaning and preprocessing using Pandas.
- Exploratory data analysis and visualizations.
- Lag-based and rolling-average feature engineering.
- Comparison of Linear Regression and Random Forest models.
- Interactive dashboard built using Streamlit.
- Experimental next-calendar-day price estimation for Warangal.

Dataset

- Source: CEDA Agri-Market Data Portal.
- Commodity: Tomato.
- Region: Telangana.
- Period: 2023–2025.
- Original combined records: 3,000.
- Records after preprocessing: 2,951.

Data Preprocessing

- Removed duplicate records.
- Handled missing values in price columns.
- Converted date values into datetime format.
- Checked price consistency.
- Created date-based features.

Feature Engineering

The following features were created:

- Year, month, day, and day of the week.
- Previous observation prices (lag 1, lag 2, lag 3).
- Rolling average of the previous 3 and 5 observations.

Rolling features use previous observations to avoid including the current target price.

Machine Learning Models

Two regression models were trained and evaluated:

Model| MAE| RMSE
Linear Regression| 251.35| 321.53
Random Forest| 267.38| 380.82

Linear Regression performed better on the particular chronological test split used in this project.

Tech Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit
- Joblib

Project Structure

MandiMind/
├── data/
│   ├── tomato_2023.csv
│   ├── tomato_2024.csv
│   └── tomato_2025.csv
|
├── src/
│   ├── explore.py
│   └── linear_model.pkl
├── app/
│   └── app.py
├── requirements.txt
└── README.md

How to Run

1. Clone the repository:

git clone <your-repository-url>

2. Navigate to the project folder:

cd MandiMind

3. Install dependencies:

pip install -r requirements.txt

4. Run the Streamlit application:

streamlit run app/app.py

Limitations

- The dataset contains irregular observation dates and missing calendar dates.
- The prediction is an experimental estimate, not a live market price.
- The model is currently developed for the Warangal market.
- Evaluation results are based on a single chronological train-test split.
- Sudden market fluctuations may not be captured accurately.

Future Improvements

- Explore additional machine learning models.
- Improve forecasting with more consistent historical data.
- Extend prediction functionality to more markets.
- Add updated data and improve dashboard functionality.