import requests
import pandas as pd
from datetime import date, timedelta

url = "https://api.dharun.dev/v1/mandi"

all_records = []

for i in range(30):
    requested_date = date.today() - timedelta(days=i)

    params = {
        "commodity": "Tomato",
        "state": "Telangana",
        "date": requested_date.isoformat(),
        "limit": 1000
    }

    try:
        response = requests.get(url, params=params, timeout=20)
        response.raise_for_status()

        records = response.json().get("data", [])
        all_records.extend(records)

        print(requested_date, ":", len(records), "records")

    except requests.RequestException as error:
        print("Request failed for", requested_date, error)

df = pd.DataFrame(all_records)

if not df.empty:
    df = df.drop_duplicates()

    print("\nTotal records:", len(df))
    print("Unique markets:", df["market"].nunique())

    print("\nMarkets found:")
    print(sorted(df["market"].unique()))

    print("\nLatest available date:", df["date"].max())

    df.to_csv("telangana_tomato_latest.csv", index=False)
    print("\nSaved to telangana_tomato_latest.csv")
else:
    print("\nNo records found.")
    # Load historical data
old = pd.concat([
    pd.read_csv("data/tomato_2023.csv"),
    pd.read_csv("data/tomato_2024.csv"),
    pd.read_csv("data/tomato_2025.csv")
], ignore_index=True)

old_markets = sorted(old["market_name"].dropna().unique())
new_markets = sorted(df["market"].dropna().unique())

print("\n--- HISTORICAL MARKETS ---")
for market in old_markets:
    print(market)

print("\n--- API MARKETS ---")
for market in new_markets:
    print(market)
from market_mapping import market_mapping

df["historical_market_name"] = df["market"].map(market_mapping)

print("\n--- MARKET MAPPING RESULTS ---")

for _, row in df[["market", "historical_market_name"]].drop_duplicates().iterrows():
    print(row["market"], " ---> ", row["historical_market_name"])

unmapped = df[df["historical_market_name"].isna()]["market"].unique()

print("\nUnmapped API markets:")
print(unmapped)
print("\nIbrahimpatnam API records:")
print(
    df[df["market"] == "Ibrahimpatnam APMC"][
        ["market", "district", "date", "variety"]
    ]
)