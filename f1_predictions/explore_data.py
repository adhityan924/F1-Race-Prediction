import fastf1
import pandas as pd
import numpy as np

# Enable FastF1 caching
fastf1.Cache.enable_cache("f1_predictions/f1_cache")


def explore_f1_data():
    """Explore and display the structure of F1 data"""
    print("🏎️ F1 DATA EXPLORATION")
    print("=" * 50)

    # Load FastF1 2024 Australian GP race session
    print("\n📥 Loading 2024 Australian GP Race Data...")
    session_2024 = fastf1.get_session(2024, 3, "R")
    session_2024.load()

    # Extract lap times
    laps_2024 = session_2024.laps[["Driver", "LapTime"]].copy()
    laps_2024.dropna(subset=["LapTime"], inplace=True)
    laps_2024["LapTime (s)"] = laps_2024["LapTime"].dt.total_seconds()

    print("\n📊 2024 LAP DATA STRUCTURE:")
    print("-" * 30)
    print(f"Data Shape: {laps_2024.shape}")
    print(f"Columns: {list(laps_2024.columns)}")
    print(f"Data Types:\n{laps_2024.dtypes}")

    print("\n🔍 SAMPLE 2024 LAP DATA:")
    print(laps_2024.head(10))

    print("\n📈 2024 LAP TIME STATISTICS:")
    print(laps_2024['LapTime (s)'].describe())

    print("\n👥 UNIQUE DRIVERS IN 2024 DATA:")
    print(f"Total drivers: {laps_2024['Driver'].nunique()}")
    print(f"Driver codes: {sorted(laps_2024['Driver'].unique())}")

    print("\n📊 LAP COUNT PER DRIVER:")
    lap_counts = laps_2024['Driver'].value_counts().sort_index()
    print(lap_counts)

    # 2025 Qualifying Data
    print("\n\n📥 2025 QUALIFYING DATA:")
    print("-" * 30)
    qualifying_2025 = pd.DataFrame({
        "Driver": ["Lando Norris", "Oscar Piastri", "Max Verstappen", "George Russell", "Yuki Tsunoda",
                   "Alexander Albon", "Charles Leclerc", "Lewis Hamilton", "Pierre Gasly", "Carlos Sainz", "Fernando Alonso", "Lance Stroll"],
        "QualifyingTime (s)": [75.096, 75.180, 75.481, 75.546, 75.670,
                               75.737, 75.755, 75.973, 75.980, 76.062, 76.4, 76.5]
    })

    print(f"Data Shape: {qualifying_2025.shape}")
    print(f"Columns: {list(qualifying_2025.columns)}")
    print("\n🔍 2025 QUALIFYING DATA:")
    print(qualifying_2025)

    print("\n📈 2025 QUALIFYING TIME STATISTICS:")
    print(qualifying_2025['QualifyingTime (s)'].describe())

    # Driver mapping
    print("\n\n🗺️ DRIVER NAME MAPPING:")
    print("-" * 30)
    driver_mapping = {
        "Lando Norris": "NOR", "Oscar Piastri": "PIA", "Max Verstappen": "VER", "George Russell": "RUS",
        "Yuki Tsunoda": "TSU", "Alexander Albon": "ALB", "Charles Leclerc": "LEC", "Lewis Hamilton": "HAM",
        "Pierre Gasly": "GAS", "Carlos Sainz": "SAI", "Lance Stroll": "STR", "Fernando Alonso": "ALO"
    }

    qualifying_2025["DriverCode"] = qualifying_2025["Driver"].map(
        driver_mapping)
    print(qualifying_2025[['Driver', 'DriverCode', 'QualifyingTime (s)']])

    # Merge data
    print("\n\n🔗 MERGED DATA ANALYSIS:")
    print("-" * 30)
    merged_data = qualifying_2025.merge(
        laps_2024, left_on="DriverCode", right_on="Driver")

    print(f"Merged Data Shape: {merged_data.shape}")
    print(f"Columns: {list(merged_data.columns)}")

    print("\n🔍 SAMPLE MERGED DATA:")
    print(merged_data.head())

    print("\n📊 DRIVERS IN BOTH DATASETS:")
    common_drivers = set(qualifying_2025['DriverCode']) & set(
        laps_2024['Driver'])
    missing_from_2024 = set(
        qualifying_2025['DriverCode']) - set(laps_2024['Driver'])
    missing_from_2025 = set(
        laps_2024['Driver']) - set(qualifying_2025['DriverCode'])

    print(f"Common drivers ({len(common_drivers)}): {sorted(common_drivers)}")
    print(
        f"Missing from 2024 data ({len(missing_from_2024)}): {sorted(missing_from_2024)}")
    print(
        f"Missing from 2025 data ({len(missing_from_2025)}): {sorted(missing_from_2025)}")

    # Statistical analysis
    print("\n\n📈 STATISTICAL ANALYSIS:")
    print("-" * 30)

    # Average lap times per driver from 2024
    driver_avg_2024 = laps_2024.groupby('Driver')['LapTime (s)'].agg([
        'mean', 'std', 'count']).round(3)
    driver_avg_2024.columns = ['Avg_LapTime', 'Std_LapTime', 'Lap_Count']
    print("\n2024 DRIVER PERFORMANCE SUMMARY:")
    print(driver_avg_2024)

    # Comparison between qualifying and average lap times
    comparison = qualifying_2025.merge(
        driver_avg_2024, left_on='DriverCode', right_index=True, how='inner')
    comparison['Time_Difference'] = comparison['Avg_LapTime'] - \
        comparison['QualifyingTime (s)']

    print("\n⚖️ QUALIFYING vs 2024 AVERAGE COMPARISON:")
    print(comparison[['Driver', 'QualifyingTime (s)',
          'Avg_LapTime', 'Time_Difference']].round(3))

    print("\n\n✅ DATA EXPLORATION COMPLETE!")
    print("=" * 50)


if __name__ == "__main__":
    explore_f1_data()
