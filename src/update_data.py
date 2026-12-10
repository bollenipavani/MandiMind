import requests
import pandas as pd
from datetime import date, timedelta
from pathlib import Path
import sys

# Project paths
ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from market_mapping import market_mapping

API_URL = "https://api.dharun.dev/v1/mandi"

DATA_DIR = ROOT / "data"
API_FILE = ROOT / "telangana_tomato_latest.csv"
UPDATED_FILE = DATA_DIR / "tomato_updated.csv"


def update_data():

    all_records = []

    # 1. Fetch latest 30 days from API
    for i in range(30):

        requested_date = date.today() - timedelta(days=i)

        params = {
            "commodity": "Tomato",
            "state": "Telangana",
            "date": requested_date.isoformat(),
            "limit": 1000
        }

        try:
            response = requests.get(
                API_URL,
                params=params,
                timeout=20
            )

            response.raise_for_status()

            records = response.json().get("data", [])
            all_records.extend(records)

            print(requested_date, ":", len(records), "records")

        except requests.RequestException as error:
            print("Request failed:", requested_date, error)

    if not all_records:
        print("No new API records. Existing dataset is unchanged.")
        return False

    # 2. Convert API records to DataFrame
    new = pd.DataFrame(all_records).drop_duplicates()

    new.to_csv(API_FILE, index=False)

    # 3. Standardize column names
    new = new.rename(columns={
        "date": "t",
        "market": "market_name",
        "min_price": "p_min",
        "max_price": "p_max",
        "modal_price": "p_modal",
        "state": "state_name",
        "district": "district_name",
        "commodity": "cmdty"
    })

    new["market_name"] = new["market_name"].map(
        lambda name: market_mapping.get(name, name)
    )

    if "variety" not in new.columns:
        new["variety"] = "Unknown"
    else:
        new["variety"] = new["variety"].fillna("Unknown")

    new["t"] = pd.to_datetime(new["t"], errors="coerce")

    for col in ["p_min", "p_max", "p_modal"]:
        new[col] = pd.to_numeric(new[col], errors="coerce")

    new = new.dropna(
        subset=["t", "market_name", "variety", "p_modal"]
    )

    if new.empty:
        print("No valid API records found. Existing dataset is unchanged.")
        return False

    # 4. Load previously stored API-only data
    if UPDATED_FILE.exists():
        previous = pd.read_csv(UPDATED_FILE)
        previous["t"] = pd.to_datetime(
            previous["t"], errors="coerce"
        )
    else:
        previous = pd.DataFrame(columns=new.columns)

    # 5. Combine API records only
    combined = pd.concat(
        [previous, new],
        ignore_index=True
    )

    # 6. Keep latest 30 calendar days
    today = pd.Timestamp.today().normalize()
    start_date = today - pd.Timedelta(days=29)

    combined = combined[
        (combined["t"] >= start_date) &
        (combined["t"] <= today)
    ].copy()

    # 7. Remove duplicates
    combined = combined.drop_duplicates(
        subset=["market_name", "t", "variety"],
        keep="last"
    )

    combined = combined.sort_values(
        ["t", "market_name"]
    ).reset_index(drop=True)

    # 8. Save updated dataset
    combined.to_csv(UPDATED_FILE, index=False)

    print("\nAPI-only dataset updated successfully!")
    print("Total records:", len(combined))
    print("Unique markets:", combined["market_name"].nunique())
    print("Latest observation:", combined["t"].max())

    return True


if __name__ == "__main__":
    update_data()