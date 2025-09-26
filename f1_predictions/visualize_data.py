import fastf1
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# Set style for better looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Enable FastF1 caching
fastf1.Cache.enable_cache("f1_predictions/f1_cache")


def load_and_prepare_data():
    """Load and prepare the F1 data for visualization"""
    # Load FastF1 2024 Australian GP race session
    session_2024 = fastf1.get_session(2024, 3, "R")
    session_2024.load()

    # Extract lap times
    laps_2024 = session_2024.laps[["Driver", "LapTime"]].copy()
    laps_2024.dropna(subset=["LapTime"], inplace=True)
    laps_2024["LapTime (s)"] = laps_2024["LapTime"].dt.total_seconds()

    # 2025 Qualifying Data
    qualifying_2025 = pd.DataFrame({
        "Driver": ["Lando Norris", "Oscar Piastri", "Max Verstappen", "George Russell", "Yuki Tsunoda",
                   "Alexander Albon", "Charles Leclerc", "Lewis Hamilton", "Pierre Gasly", "Carlos Sainz", "Fernando Alonso", "Lance Stroll"],
        "QualifyingTime (s)": [75.096, 75.180, 75.481, 75.546, 75.670,
                               75.737, 75.755, 75.973, 75.980, 76.062, 76.4, 76.5]
    })

    # Map full names to FastF1 3-letter codes
    driver_mapping = {
        "Lando Norris": "NOR", "Oscar Piastri": "PIA", "Max Verstappen": "VER", "George Russell": "RUS",
        "Yuki Tsunoda": "TSU", "Alexander Albon": "ALB", "Charles Leclerc": "LEC", "Lewis Hamilton": "HAM",
        "Pierre Gasly": "GAS", "Carlos Sainz": "SAI", "Lance Stroll": "STR", "Fernando Alonso": "ALO"
    }

    qualifying_2025["DriverCode"] = qualifying_2025["Driver"].map(
        driver_mapping)

    # Merge 2025 Qualifying Data with 2024 Race Data
    merged_data = qualifying_2025.merge(
        laps_2024, left_on="DriverCode", right_on="Driver")

    return laps_2024, qualifying_2025, merged_data


def train_model_and_predict(merged_data, qualifying_2025):
    """Train the model and make predictions"""
    X = merged_data[["QualifyingTime (s)"]]
    y = merged_data["LapTime (s)"]

    # Train Gradient Boosting Model
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=39)
    model = GradientBoostingRegressor(
        n_estimators=100, learning_rate=0.1, random_state=39)
    model.fit(X_train, y_train)

    # Predict using 2025 qualifying times
    predicted_lap_times = model.predict(
        qualifying_2025[["QualifyingTime (s)"]])
    qualifying_2025_pred = qualifying_2025.copy()
    qualifying_2025_pred["PredictedRaceTime (s)"] = predicted_lap_times
    qualifying_2025_pred = qualifying_2025_pred.sort_values(
        by="PredictedRaceTime (s)")

    # Model evaluation
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)

    return model, qualifying_2025_pred, mae, X_test, y_test, y_pred


def create_visualizations(laps_2024, qualifying_2025, qualifying_2025_pred, mae):
    """Create comprehensive visualizations"""

    # Create a figure with multiple subplots
    fig = plt.figure(figsize=(20, 15))

    # 1. 2025 Qualifying Times Bar Chart
    plt.subplot(2, 3, 1)
    qualifying_sorted = qualifying_2025.sort_values('QualifyingTime (s)')
    bars1 = plt.bar(range(len(qualifying_sorted)), qualifying_sorted['QualifyingTime (s)'],
                    color=plt.cm.Set3(np.linspace(0, 1, len(qualifying_sorted))))
    plt.xlabel('Driver Position')
    plt.ylabel('Qualifying Time (seconds)')
    plt.title('2025 Qualifying Times (Australian GP)')
    plt.xticks(range(len(qualifying_sorted)),
               qualifying_sorted['Driver'], rotation=45, ha='right')

    # Add value labels on bars
    for i, bar in enumerate(bars1):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                 f'{height:.3f}', ha='center', va='bottom', fontsize=8)

    # 2. Predicted Race Times Bar Chart
    plt.subplot(2, 3, 2)
    bars2 = plt.bar(range(len(qualifying_2025_pred)), qualifying_2025_pred['PredictedRaceTime (s)'],
                    color=plt.cm.Set2(np.linspace(0, 1, len(qualifying_2025_pred))))
    plt.xlabel('Predicted Position')
    plt.ylabel('Predicted Race Time (seconds)')
    plt.title('2025 Predicted Race Times (Australian GP)')
    plt.xticks(range(len(qualifying_2025_pred)),
               qualifying_2025_pred['Driver'], rotation=45, ha='right')

    # Add value labels on bars
    for i, bar in enumerate(bars2):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                 f'{height:.2f}', ha='center', va='bottom', fontsize=8)

    # 3. Qualifying vs Predicted Race Time Scatter
    plt.subplot(2, 3, 3)
    plt.scatter(qualifying_2025_pred['QualifyingTime (s)'], qualifying_2025_pred['PredictedRaceTime (s)'],
                c=range(len(qualifying_2025_pred)), cmap='viridis', s=100, alpha=0.7)
    plt.xlabel('Qualifying Time (seconds)')
    plt.ylabel('Predicted Race Time (seconds)')
    plt.title('Qualifying vs Predicted Race Time')

    # Add driver labels
    for i, row in qualifying_2025_pred.iterrows():
        plt.annotate(row['DriverCode'],
                     (row['QualifyingTime (s)'], row['PredictedRaceTime (s)']),
                     xytext=(5, 5), textcoords='offset points', fontsize=8)

    # Add trend line
    z = np.polyfit(qualifying_2025_pred['QualifyingTime (s)'],
                   qualifying_2025_pred['PredictedRaceTime (s)'], 1)
    p = np.poly1d(z)
    plt.plot(qualifying_2025_pred['QualifyingTime (s)'], p(qualifying_2025_pred['QualifyingTime (s)']),
             "r--", alpha=0.8, linewidth=2)

    # 4. 2024 Lap Time Distribution
    plt.subplot(2, 3, 4)
    plt.hist(laps_2024['LapTime (s)'], bins=30, alpha=0.7,
             color='skyblue', edgecolor='black')
    plt.xlabel('Lap Time (seconds)')
    plt.ylabel('Frequency')
    plt.title('2024 Australian GP Lap Time Distribution')
    plt.axvline(laps_2024['LapTime (s)'].mean(), color='red', linestyle='--',
                label=f'Mean: {laps_2024["LapTime (s)"].mean():.2f}s')
    plt.legend()

    # 5. Driver Performance Comparison (Qualifying vs Historical)
    plt.subplot(2, 3, 5)
    # Calculate average lap times for each driver from 2024 data
    driver_avg_2024 = laps_2024.groupby(
        'Driver')['LapTime (s)'].mean().reset_index()

    # Merge with 2025 data for comparison
    comparison_data = qualifying_2025.merge(
        driver_avg_2024, left_on='DriverCode', right_on='Driver', how='inner')

    x_pos = np.arange(len(comparison_data))
    width = 0.35

    plt.bar(x_pos - width/2, comparison_data['QualifyingTime (s)'], width,
            label='2025 Qualifying', alpha=0.8, color='lightcoral')
    plt.bar(x_pos + width/2, comparison_data['LapTime (s)'], width,
            label='2024 Avg Lap Time', alpha=0.8, color='lightblue')

    plt.xlabel('Driver')
    plt.ylabel('Time (seconds)')
    plt.title('2025 Qualifying vs 2024 Average Lap Times')
    plt.xticks(x_pos, comparison_data['DriverCode'], rotation=45)
    plt.legend()

    # 6. Model Performance Summary
    plt.subplot(2, 3, 6)
    plt.text(0.1, 0.8, f'Model Performance Summary', fontsize=16,
             fontweight='bold', transform=plt.gca().transAxes)
    plt.text(0.1, 0.6, f'Mean Absolute Error: {mae:.3f} seconds',
             fontsize=12, transform=plt.gca().transAxes)
    plt.text(0.1, 0.5, f'Number of Drivers: {len(qualifying_2025_pred)}',
             fontsize=12, transform=plt.gca().transAxes)
    plt.text(0.1, 0.4, f'Training Data: 2024 Australian GP',
             fontsize=12, transform=plt.gca().transAxes)
    plt.text(0.1, 0.3, f'Prediction Target: 2025 Australian GP',
             fontsize=12, transform=plt.gca().transAxes)

    # Predicted winner
    winner = qualifying_2025_pred.iloc[0]
    plt.text(0.1, 0.1, f'🏆 Predicted Winner: {winner["Driver"]}', fontsize=14,
             fontweight='bold', color='gold', transform=plt.gca().transAxes)

    plt.axis('off')

    plt.tight_layout()
    plt.savefig('/Users/adhityanarvind/CascadeProjects/F1 Prediction/f1_predictions/f1_prediction_analysis.png',
                dpi=300, bbox_inches='tight')
    print("📊 Visualization saved as 'f1_prediction_analysis.png'")
    # plt.show()  # Commented out for terminal execution


def print_detailed_results(qualifying_2025_pred, mae):
    """Print detailed results"""
    print("\n" + "="*60)
    print("🏎️  F1 2025 AUSTRALIAN GP PREDICTION RESULTS  🏎️")
    print("="*60)

    print(f"\n📊 Model Performance:")
    print(f"   Mean Absolute Error: {mae:.3f} seconds")

    print(f"\n🏁 Predicted Race Results:")
    print("-" * 50)
    for idx, row in qualifying_2025_pred.iterrows():
        position = qualifying_2025_pred.index.get_loc(idx) + 1
        print(
            f"   {position:2d}. {row['Driver']:<15} - {row['PredictedRaceTime (s)']:6.3f}s")

    print(f"\n🥇 Predicted Winner: {qualifying_2025_pred.iloc[0]['Driver']}")
    print(f"🥈 Predicted 2nd: {qualifying_2025_pred.iloc[1]['Driver']}")
    print(f"🥉 Predicted 3rd: {qualifying_2025_pred.iloc[2]['Driver']}")

    print("\n" + "="*60)


def main():
    """Main function to run the complete analysis"""
    print("Loading F1 data...")
    laps_2024, qualifying_2025, merged_data = load_and_prepare_data()

    print("Training model and making predictions...")
    model, qualifying_2025_pred, mae, X_test, y_test, y_pred = train_model_and_predict(
        merged_data, qualifying_2025)

    print("Creating visualizations...")
    create_visualizations(laps_2024, qualifying_2025,
                          qualifying_2025_pred, mae)

    print_detailed_results(qualifying_2025_pred, mae)


if __name__ == "__main__":
    main()
