import pandas as pd
from pathlib import Path

# Load historical data
data_folder = Path("data")

old = pd.concat([
    pd.read_csv(data_folder / "tomato_2023.csv"),
    pd.read_csv(data_folder / "tomato_2024.csv"),
    pd.read_csv(data_folder / "tomato_2025.csv")
], ignore_index=True)

# Load latest API data
new = pd.read_csv("telangana_tomato_latest.csv")

# Standardize API columns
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

# Map API market names
from market_mapping import market_mapping

new["market_name"] = new["market_name"].map(
    lambda name: market_mapping.get(name, name)
)

# Add columns that exist in historical data
for column in old.columns:
    if column not in new.columns:
        new[column] = pd.NA

# Keep only historical columns and same order
new = new[old.columns]

# Convert dates
old["t"] = pd.to_datetime(old["t"])
new["t"] = pd.to_datetime(new["t"])

# Combine without modifying original files
combined = pd.concat([old, new], ignore_index=True)

# Remove exact duplicate rows
combined = combined.drop_duplicates()

# Save separately
combined.to_csv("data/tomato_updated.csv", index=False)

print("Historical rows:", len(old))
print("New API rows:", len(new))
print("Combined rows:", len(combined))
print("Unique markets:", combined["market_name"].nunique())
print("Latest date:", combined["t"].max())
print("Saved to data/tomato_updated.csv")
# Validate merged dataset
check = pd.read_csv("data/tomato_updated.csv")

print("\nMissing values:")
print(check.isnull().sum())

print("\nDuplicate market-date-variety records:")
duplicates = check.duplicated(
    subset=["market_name", "t", "variety"],
    keep=False
)

print("Duplicate rows:", duplicates.sum())

print("\nRecords by year:")
print(pd.to_datetime(check["t"]).dt.year.value_counts().sort_index())

print("\nLatest 10 records:")
print(check.sort_values("t", ascending=False).head(10))
# Inspect duplicate market-date-variety records
check = pd.read_csv("data/tomato_updated.csv")

duplicates = check[
    check.duplicated(
        subset=["market_name", "t", "variety"],
        keep=False
    )
].sort_values(["market_name", "t", "variety"])

print("\nDuplicate records:")
print(duplicates.to_string(index=False))
old_2025 = pd.read_csv("data/tomato_2025.csv")

check_rows = old_2025[
    (old_2025["market_name"] == "Mehndipatnam(Rythu Bazar)") &
    (old_2025["t"].isin(["2025-08-16", "2025-09-15"])) &
    (old_2025["variety"] == "Deshi")
]

print(check_rows.to_string(index=False))