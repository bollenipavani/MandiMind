import pandas as pd
from pathlib import Path
from market_mapping import market_mapping
print("RUNNING NEW API-ONLY MERGE SCRIPT")
# File paths
data_folder = Path("data")
updated_file = data_folder / "tomato_updated.csv"
api_file = Path("telangana_tomato_latest.csv")

# 1. Load latest API data
new = pd.read_csv(api_file)

# 2. Standardize API columns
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

# 3. Standardize market names
new["market_name"] = new["market_name"].map(
    lambda name: market_mapping.get(name, name)
)

# 4. Handle missing variety
if "variety" not in new.columns:
    new["variety"] = "Unknown"
else:
    new["variety"] = new["variety"].fillna("Unknown")

# 5. Convert dates and prices
new["t"] = pd.to_datetime(new["t"], errors="coerce")

for col in ["p_min", "p_max", "p_modal"]:
    new[col] = pd.to_numeric(new[col], errors="coerce")

# Remove invalid records
new = new.dropna(
    subset=["t", "market_name", "variety", "p_modal"]
)

# 6. Load previously stored API data
if updated_file.exists():
    previous = pd.read_csv(updated_file)
    previous["t"] = pd.to_datetime(
        previous["t"], errors="coerce"
    )
else:
    previous = pd.DataFrame(columns=new.columns)

# 7. Combine only API records
combined = pd.concat(
    [previous, new],
    ignore_index=True
)

# 8. Keep only the latest 30 calendar days
today = pd.Timestamp.today().normalize()
start_date = today - pd.Timedelta(days=29)

combined = combined[
    (combined["t"] >= start_date) &
    (combined["t"] <= today)
].copy()

# 9. Remove duplicate market-date-variety records
combined = combined.drop_duplicates(
    subset=["market_name", "t", "variety"],
    keep="last"
)

# 10. Sort and save
combined = combined.sort_values(
    ["t", "market_name"]
).reset_index(drop=True)

combined.to_csv(updated_file, index=False)

# 11. Validation
print("\nAPI-only dataset updated successfully!")
print("Date range:", start_date.date(), "to", today.date())
print("Total records:", len(combined))
print("Unique markets:", combined["market_name"].nunique())
print("Earliest observation:", combined["t"].min())
print("Latest observation:", combined["t"].max())

print("\nRecords by date:")
print(combined["t"].dt.date.value_counts().sort_index())

print("\nDuplicate records:",
      combined.duplicated(
          subset=["market_name", "t", "variety"]
      ).sum())

print("\nSaved to:", updated_file)