import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, precision_recall_fscore_support
from xgboost import XGBRegressor, XGBClassifier
import time
import warnings
warnings.filterwarnings('ignore')

from data_processor import DataProcessor

class AirQualityModels:
    def __init__(self):
        self.data_processor = DataProcessor()
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.trained_models = {}
        
    def train_regression_model(self, data, target_column, model_name, test_size=0.2):
        """
        Train regression model for pollutant concentration prediction
        """
        # Prepare data
        X, y, feature_columns = self.data_processor.prepare_features_and_target(data, target_column)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Select and train model
        start_time = time.time()
        
        if model_name == "Linear Regression":
            model = LinearRegression()
        elif model_name == "Random Forest":
            model = RandomForestRegressor(n_estimators=100, random_state=42)
        elif model_name == "Gradient Boosting":
            model = XGBRegressor(n_estimators=100, random_state=42)
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        model.fit(X_train_scaled, y_train)
        training_time = time.time() - start_time
        
        # Make predictions
        y_pred = model.predict(X_test_scaled)
        
        # Calculate metrics
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        # Store model and results
        model_key = f"{model_name}_{target_column}"
        self.trained_models[model_key] = {
            'model': model,
            'scaler': self.scaler,
            'features': feature_columns,
            'target': target_column
        }
        
        return {
            'model': model,
            'features': feature_columns,
            'r2_score': r2,
            'rmse': rmse,
            'training_time': training_time,
            'predictions': y_pred,
            'actual': y_test
        }
    
    def train_classification_model(self, data, model_name, test_size=0.2):
        """
        Train classification model for Air Quality Index prediction
        """
        target_column = 'AQI_Category'
        
        if target_column not in data.columns:
            raise ValueError("AQI_Category column not found in data")
        
        # Prepare data
        X, y, feature_columns = self.data_processor.prepare_features_and_target(data, target_column)
        
        # Encode target labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=test_size, random_state=42, stratify=y_encoded
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Select and train model
        start_time = time.time()
        
        if model_name == "Logistic Regression":
            model = LogisticRegression(random_state=42, max_iter=1000)
        elif model_name == "Decision Tree":
            model = DecisionTreeClassifier(random_state=42)
        elif model_name == "SVM":
            model = SVC(random_state=42, probability=True)
        elif model_name == "Random Forest":
            model = RandomForestClassifier(n_estimators=100, random_state=42)
        elif model_name == "Gradient Boosting":
            model = XGBClassifier(n_estimators=100, random_state=42)
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        model.fit(X_train_scaled, y_train)
        training_time = time.time() - start_time
        
        # Make predictions
        y_pred = model.predict(X_test_scaled)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
        
        # Store model and results
        model_key = f"{model_name}_classification"
        self.trained_models[model_key] = {
            'model': model,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'features': feature_columns,
            'target': target_column
        }
        
        return {
            'model': model,
            'features': feature_columns,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'training_time': training_time,
            'predictions': y_pred,
            'actual': y_test,
            'label_encoder': self.label_encoder
        }
    
    def predict_pollutant_concentration(self, model_key, input_data):
        """
        Predict pollutant concentration using trained model
        """
        if model_key not in self.trained_models:
            raise ValueError(f"Model {model_key} not found")
        
        model_info = self.trained_models[model_key]
        model = model_info['model']
        features = model_info['features']
        
        # Prepare input data
        input_scaled = model_info['scaler'].transform(input_data[features])
        
        # Make prediction
        prediction = model.predict(input_scaled)
        
        return prediction
    
    def predict_air_quality_category(self, model_key, input_data):
        """
        Predict air quality category using trained model
        """
        if model_key not in self.trained_models:
            raise ValueError(f"Model {model_key} not found")
        
        model_info = self.trained_models[model_key]
        model = model_info['model']
        features = model_info['features']
        
        # Prepare input data
        input_scaled = model_info['scaler'].transform(input_data[features])
        
        # Make prediction
        prediction_encoded = model.predict(input_scaled)
        prediction_proba = model.predict_proba(input_scaled)
        
        # Decode prediction
        prediction = model_info['label_encoder'].inverse_transform(prediction_encoded)
        
        return prediction, prediction_proba
    
    def get_model_info(self, model_key):
        """
        Get information about a trained model
        """
        if model_key not in self.trained_models:
            return None
        
        return self.trained_models[model_key]
    
    def list_trained_models(self):
        """
        List all trained models
        """
        return list(self.trained_models.keys())
