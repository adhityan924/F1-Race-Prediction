"""
F1 Prediction Model v1 - Australian Grand Prix 2025
====================================================

Basic F1 race prediction model using qualifying times to predict race outcomes.
This is the foundation model that demonstrates the core prediction approach.

Author: F1 Prediction Team
Model: Gradient Boosting Regressor
Features: Qualifying times
Target: Race lap times
"""

import fastf1
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

# Enable FastF1 caching for improved performance
fastf1.Cache.enable_cache("f1_cache")

def load_historical_data():
    """Load and process 2024 Australian GP race data."""
    print("📥 Loading 2024 Australian GP race data...")
    session_2024 = fastf1.get_session(2024, 3, "R")
    session_2024.load()
    
    # Extract and clean lap times
    laps_2024 = session_2024.laps[["Driver", "LapTime"]].copy()
    laps_2024.dropna(subset=["LapTime"], inplace=True)
    laps_2024["LapTime (s)"] = laps_2024["LapTime"].dt.total_seconds()
    
    print(f"✅ Loaded {len(laps_2024)} lap records from 2024 season")
    return laps_2024


def get_2025_qualifying_data():
    """Get 2025 Australian GP qualifying data."""
    print("📊 Loading 2025 Australian GP qualifying data...")
    
    qualifying_2025 = pd.DataFrame({
        "Driver": [
            "Lando Norris", "Oscar Piastri", "Max Verstappen", "George Russell", 
            "Yuki Tsunoda", "Alexander Albon", "Charles Leclerc", "Lewis Hamilton", 
            "Pierre Gasly", "Carlos Sainz", "Fernando Alonso", "Lance Stroll"
        ],
        "QualifyingTime (s)": [
            75.096, 75.180, 75.481, 75.546, 75.670, 75.737, 
            75.755, 75.973, 75.980, 76.062, 76.4, 76.5
        ]
    })
    
    print(f"✅ Loaded qualifying data for {len(qualifying_2025)} drivers")
    return qualifying_2025


# Load data
laps_2024 = load_historical_data()
qualifying_2025 = get_2025_qualifying_data()

def prepare_driver_mapping():
    """Create mapping from full driver names to FastF1 3-letter codes."""
    return {
        "Lando Norris": "NOR", "Oscar Piastri": "PIA", "Max Verstappen": "VER", 
        "George Russell": "RUS", "Yuki Tsunoda": "TSU", "Alexander Albon": "ALB", 
        "Charles Leclerc": "LEC", "Lewis Hamilton": "HAM", "Pierre Gasly": "GAS", 
        "Carlos Sainz": "SAI", "Lance Stroll": "STR", "Fernando Alonso": "ALO"
    }


def prepare_training_data(qualifying_2025, laps_2024):
    """Prepare and merge data for model training."""
    print("🔗 Preparing training data...")
    
    # Map driver names to codes
    driver_mapping = prepare_driver_mapping()
    qualifying_2025["DriverCode"] = qualifying_2025["Driver"].map(driver_mapping)
    
    # Merge qualifying and historical data
    merged_data = qualifying_2025.merge(laps_2024, left_on="DriverCode", right_on="Driver")
    
    if merged_data.empty:
        raise ValueError("❌ Dataset is empty after preprocessing. Check data sources!")
    
    print(f"✅ Prepared training data for {len(merged_data)} drivers")
    return merged_data


def train_prediction_model(merged_data):
    """Train the Gradient Boosting model."""
    print("🤖 Training prediction model...")
    
    # Prepare features and target
    X = merged_data[["QualifyingTime (s)"]]
    y = merged_data["LapTime (s)"]
    
    # Split data for training and validation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=39
    )
    
    # Train Gradient Boosting Model
    model = GradientBoostingRegressor(
        n_estimators=100, 
        learning_rate=0.1, 
        random_state=39
    )
    model.fit(X_train, y_train)
    
    # Evaluate model performance
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    
    print(f"✅ Model trained successfully (MAE: {mae:.2f} seconds)")
    return model, mae


def make_predictions(model, qualifying_2025):
    """Generate race predictions for 2025."""
    print("🔮 Making race predictions...")
    
    # Predict race times
    predicted_lap_times = model.predict(qualifying_2025[["QualifyingTime (s)"]])
    qualifying_2025["PredictedRaceTime (s)"] = predicted_lap_times
    
    # Rank drivers by predicted performance
    results = qualifying_2025.sort_values(by="PredictedRaceTime (s)")
    
    print("✅ Predictions generated successfully")
    return results


def display_results(results, mae):
    """Display prediction results in a formatted way."""
    print("\n" + "="*60)
    print("🏁 2025 AUSTRALIAN GRAND PRIX PREDICTIONS 🏁")
    print("="*60)
    
    print(f"\n📊 Model Performance:")
    print(f"   Mean Absolute Error: {mae:.3f} seconds")
    
    print(f"\n🏆 Predicted Race Results:")
    print("-" * 50)
    for idx, (_, row) in enumerate(results.iterrows()):
        position = idx + 1
        print(f"   {position:2d}. {row['Driver']:<15} - {row['PredictedRaceTime (s)']:6.3f}s")
    
    print(f"\n🥇 Predicted Winner: {results.iloc[0]['Driver']}")
    print(f"🥈 Predicted 2nd: {results.iloc[1]['Driver']}")
    print(f"🥉 Predicted 3rd: {results.iloc[2]['Driver']}")
    print("\n" + "="*60)


def main():
    """Main execution function."""
    print("🏎️ F1 Prediction Model v1 - Australian GP 2025")
    print("="*50)
    
    try:
        # Prepare data
        merged_data = prepare_training_data(qualifying_2025, laps_2024)
        
        # Train model
        model, mae = train_prediction_model(merged_data)
        
        # Make predictions
        results = make_predictions(model, qualifying_2025.copy())
        
        # Display results
        display_results(results, mae)
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return False
    
    return True


if __name__ == "__main__":
    main()
