import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_sample_data(n_samples=1000):
    """
    Generate sample air quality data for testing purposes
    """
    np.random.seed(42)
    random.seed(42)
    
    # Generate datetime index
    start_date = datetime(2023, 1, 1)
    dates = [start_date + timedelta(hours=i) for i in range(n_samples)]
    
    # Generate correlated sensor data with realistic relationships
    base_temp = 20 + 10 * np.sin(np.arange(n_samples) * 2 * np.pi / (24 * 365)) + np.random.normal(0, 2, n_samples)
    base_humidity = 50 + 20 * np.cos(np.arange(n_samples) * 2 * np.pi / (24 * 365)) + np.random.normal(0, 5, n_samples)
    
    # Generate realistic pollutant data with seasonal patterns and correlations
    co_base = 2.0 + 0.5 * np.sin(np.arange(n_samples) * 2 * np.pi / (24 * 30))  # Monthly pattern
    no2_base = 80 + 20 * np.sin(np.arange(n_samples) * 2 * np.pi / (24 * 7))   # Weekly pattern
    c6h6_base = 8 + 2 * np.cos(np.arange(n_samples) * 2 * np.pi / (24 * 365))  # Yearly pattern
    
    sample_data = pd.DataFrame({
        'DateTime': dates,
        'CO(GT)': np.maximum(0.1, co_base + np.random.normal(0, 0.5, n_samples)),
        'PT08.S1(CO)': 1000 + 300 * np.random.normal(0, 1, n_samples) + 100 * co_base,
        'NMHC(GT)': np.maximum(10, 150 + 50 * np.random.normal(0, 1, n_samples)),
        'C6H6(GT)': np.maximum(0.1, c6h6_base + np.random.normal(0, 1, n_samples)),
        'PT08.S2(NMHC)': 800 + 200 * np.random.normal(0, 1, n_samples),
        'NOx(GT)': np.maximum(10, 200 + 100 * np.random.normal(0, 1, n_samples)),
        'PT08.S3(NOx)': 700 + 300 * np.random.normal(0, 1, n_samples) + 50 * no2_base,
        'NO2(GT)': np.maximum(1, no2_base + np.random.normal(0, 10, n_samples)),
        'PT08.S4(NO2)': 1200 + 400 * np.random.normal(0, 1, n_samples) + 80 * no2_base,
        'PT08.S5(O3)': 900 + 300 * np.random.normal(0, 1, n_samples),
        'T': base_temp,
        'RH': np.clip(base_humidity, 0, 100),
        'AH': np.maximum(0.1, 1.2 + 0.5 * np.random.normal(0, 1, n_samples) + 0.02 * base_temp)
    })
    
    # Add some missing values to simulate real data
    missing_indices = np.random.choice(n_samples, size=int(0.05 * n_samples), replace=False)
    missing_columns = np.random.choice(sample_data.columns[1:], size=len(missing_indices))
    
    for idx, col in zip(missing_indices, missing_columns):
        sample_data.loc[idx, col] = -200.0  # Missing value indicator
    
    return sample_data

def calculate_aqi_category(co, no2, c6h6):
    """
    Calculate AQI category based on pollutant concentrations
    Simplified version for demonstration
    """
    # Simple thresholds (these should be based on actual AQI standards)
    if co <= 2 and no2 <= 50 and c6h6 <= 5:
        return 'Good'
    elif co <= 4 and no2 <= 100 and c6h6 <= 10:
        return 'Moderate'
    else:
        return 'Unhealthy'

def get_feature_descriptions():
    """
    Get descriptions of air quality features
    """
    descriptions = {
        'CO(GT)': 'Carbon Monoxide concentration (mg/m³)',
        'PT08.S1(CO)': 'Tin Oxide CO sensor response',
        'NMHC(GT)': 'Non Metanic Hydrocarbons concentration (microg/m³)',
        'C6H6(GT)': 'Benzene concentration (microg/m³)',
        'PT08.S2(NMHC)': 'Titania NMHC sensor response',
        'NOx(GT)': 'Nitrogen Oxides concentration (ppb)',
        'PT08.S3(NOx)': 'Tungsten Oxide NOx sensor response',
        'NO2(GT)': 'Nitrogen Dioxide concentration (microg/m³)',
        'PT08.S4(NO2)': 'Tungsten Oxide NO2 sensor response',
        'PT08.S5(O3)': 'Indium Oxide O3 sensor response',
        'T': 'Temperature (°C)',
        'RH': 'Relative Humidity (%)',
        'AH': 'Absolute Humidity',
        'AQI_Category': 'Air Quality Index Category (Good/Moderate/Unhealthy)'
    }
    return descriptions

def validate_input_data(data, required_columns):
    """
    Validate input data for prediction
    """
    missing_columns = [col for col in required_columns if col not in data.columns]
    
    if missing_columns:
        return False, f"Missing columns: {missing_columns}"
    
    # Check for non-numeric values
    for col in required_columns:
        if not pd.api.types.is_numeric_dtype(data[col]):
            return False, f"Column {col} contains non-numeric values"
    
    # Check for reasonable ranges
    ranges = {
        'T': (-50, 60),
        'RH': (0, 100),
        'AH': (0, 10),
        'CO(GT)': (0, 50),
        'NO2(GT)': (0, 500),
        'C6H6(GT)': (0, 100)
    }
    
    for col, (min_val, max_val) in ranges.items():
        if col in data.columns:
            if data[col].min() < min_val or data[col].max() > max_val:
                return False, f"Column {col} values outside reasonable range [{min_val}, {max_val}]"
    
    return True, "Data validation passed"

def format_prediction_results(predictions, model_name, target):
    """
    Format prediction results for display
    """
    if isinstance(predictions, np.ndarray):
        predictions = predictions.tolist()
    
    return {
        'model': model_name,
        'target': target,
        'predictions': predictions,
        'mean_prediction': np.mean(predictions),
        'std_prediction': np.std(predictions),
        'min_prediction': np.min(predictions),
        'max_prediction': np.max(predictions)
    }
