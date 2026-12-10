🍅 MandiMind – Tomato Mandi Price Analysis & Prediction

«An interactive tomato mandi price analytics and machine learning dashboard built using Python, Pandas, Scikit-learn, and Streamlit.»

MandiMind is a data-driven project designed to explore recent tomato market prices across Telangana. It combines automatically fetched mandi prices, data preprocessing, interactive visualizations, machine learning model evaluation, and experimental next-day price estimation.

The platform helps users explore market-wise and variety-wise price patterns, analyze recent market observations, compare machine learning models, and obtain estimated tomato prices for supported markets.

---

🚀 Live Demo

🌐 Live Website: https://mandimind-maybe.streamlit.app

---

🌟 Highlights

- 🍅 Tomato mandi price analysis across Telangana markets
- 🔄 Automatic fetching of recent mandi prices through an API
- 📊 Interactive analytics dashboard
- 🌍 Market-wise and variety-wise price exploration
- 🤖 Machine learning model comparison
- 🔮 Experimental next-day price estimation
- 📉 Model performance evaluation using MAE and RMSE
- 🖥️ Interactive Streamlit interface

---

✨ Features

📊 Market Analytics Dashboard

- Overview of recent tomato mandi prices
- Total records and markets covered
- Average modal price analysis
- Market-wise average price visualization
- Modal price distribution
- Latest market observations

---

🌍 Market Explorer

Explore tomato prices across different markets and varieties.

- Select a market
- Select a tomato variety
- View average modal prices
- Analyze recent price variations
- Explore market-specific records

---

🔄 Automatic Data Updates

- Fetches recent tomato mandi data through an API
- Retrieves data for the latest 30 days
- Integrates new API observations with the existing dataset
- Standardizes market names
- Removes duplicate market-date-variety records
- Maintains an updated dataset for dashboard analytics

---

🤖 Machine Learning

MandiMind evaluates multiple regression models to identify the best-performing model for tomato price estimation.

Models include:

- Baseline Model
- Linear Regression
- Random Forest Regressor

Model evaluation uses:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

The model with the lowest MAE is selected, with RMSE used as a secondary criterion.

---

🔮 Price Prediction

- Estimates the next calendar day's tomato modal price.
- Uses the latest five available observations.
- Considers market and variety selections.
- Requires a current-day API observation for the selected market and variety.
- Displays an estimated price along with recent price observations.

Predictions are experimental estimates and should not be treated as confirmed market prices.

---

📈 Model Performance

- Compare Baseline, Linear Regression, and Random Forest.
- View MAE and RMSE values.
- Identify the selected best-performing model.
- Explore model evaluation results through charts and tables.

---

📚 Data Sources

Recent Data

- Mandi API
- Automatically fetches recent tomato market observations.
- Commodity: Tomato
- Region: Telangana

The application processes and combines available API observations to maintain its updated dataset.

---

🛠 Tech Stack

Programming Language

- Python

Data Processing

- Pandas
- NumPy

Machine Learning

- Scikit-learn
- Joblib

Data Visualization

- Matplotlib
- Streamlit visualizations

API Integration

- Requests

Deployment

- Streamlit Community Cloud

---


Project Structure

\- MandiMind/

* app/

    * `app.py`

* data/

    * `tomato_updated.csv`

* screenshots/

    * `dashboard_1.png`

    * `dashboard_2.png`

    * `dashboard_3.png`

    * `market_explorer_1.png`

    * `market_explorer_2.png`

    * `model_performance_1.png`

    * `model_performance_2.png`

    * `model_performance_3.png`

    * `price_prediction.png`

* src/

    * `__init__.py`

    * `linear_model.pkl`

    * `model_data_hash.txt`

    * `model_metrics.json`

    * `retrain_model.py`

    * `update_data.py`

* `.gitignore`

* `market_mapping.py`

* `requirements.txt`

* `README.md`


---

📸 Screenshots

📊 Dashboard

"Dashboard" (screenshots/dashboard_1.png)

"Dashboard Analytics" (screenshots/dashboard_2.png)

"Dashboard Records" (screenshots/dashboard_3.png)

---

🌍 Market Explorer

"Market Explorer" (screenshots/market_explorer_1.png)

"Market Analysis" (screenshots/market_explorer_2.png)

---

🤖 Model Performance

"Model Performance" (screenshots/model_performance_1.png)

"Model Comparison" (screenshots/model_performance_2.png)

"Model Evaluation" (screenshots/model_performance_3.png)

---

🔮 Price Prediction

"Price Prediction" (screenshots/price_prediction.png)

---

⚙️ Installation

Clone the repository

git clone https://github.com/bollenipavani/MandiMind.git

Move into the project directory

cd MandiMind

Install dependencies

pip install -r requirements.txt

Run the Streamlit application

streamlit run app/app.py

Open the local URL displayed in your terminal to access the dashboard.

---

📡 Major Modules

📊 Dashboard

Explore recent tomato mandi prices through interactive analytics and visualizations.

🌍 Market Explorer

Analyze tomato prices based on selected markets and varieties.

🔄 Data Updater

Fetch recent market observations through the Mandi API and update the dataset.

🤖 Model Training

Train and evaluate regression models using available price observations and engineered features.

🔮 Price Prediction

Generate experimental next-calendar-day modal price estimates using recent observations.

📈 Model Performance

Compare regression models using MAE and RMSE and view the selected model's performance.

---

🎯 Future Improvements

- Extend prediction support to more markets and varieties.
- Improve forecasting accuracy with additional observations.
- Explore advanced machine learning and time-series forecasting models.
- Implement scheduled model retraining.
- Integrate additional agricultural data sources.
- Improve dashboard design and user experience.
- Add more interactive analytics and comparison features.

---

👩‍💻 Author

Pavani Bolleni

B.Tech – Computer Science and Engineering

GitHub: "bollenipavani" (https://github.com/bollenipavani)

Project Repository: "MandiMind" (https://github.com/bollenipavani/MandiMind)

---

⭐ If you like this project

Give this repository a ⭐ on GitHub!