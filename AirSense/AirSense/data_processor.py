import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')


class DataProcessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.imputer = SimpleImputer(strategy='median')
        
    def preprocess_data(self, data):
        """
        Preprocess the Air Quality UCI dataset
        Ensures pollutant columns are preserved and cleaned.
        """
        df = data.copy()

        # Expected pollutant/environment columns
        expected_columns = [
            'CO(GT)', 'PT08.S1(CO)', 'NMHC(GT)', 'C6H6(GT)', 'PT08.S2(NMHC)',
            'NOx(GT)', 'PT08.S3(NOx)', 'NO2(GT)', 'PT08.S4(NO2)', 'PT08.S5(O3)',
            'T', 'RH', 'AH'
        ]

        # Create DateTime if Date & Time columns exist
        if 'Date' in df.columns and 'Time' in df.columns:
            try:
                df['DateTime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'])
                df = df.drop(['Date', 'Time'], axis=1)
            except Exception:
                pass

        # Replace dataset-specific missing values
        df = df.replace(-200.0, np.nan).replace(-200, np.nan)

        # Ensure pollutants are numeric
        for col in expected_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')

        # Impute missing values for numeric columns
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        if 'DateTime' in numeric_columns:
            numeric_columns.remove('DateTime')
        if len(numeric_columns) > 0:
            imputed = self.imputer.fit_transform(df[numeric_columns])
            # Ensure column count matches
            imputed_df = pd.DataFrame(imputed, columns=numeric_columns[:imputed.shape[1]], index=df.index)
            df[numeric_columns[:imputed.shape[1]]] = imputed_df

        # Add AQI category if key pollutants exist
        if all(col in df.columns for col in ['CO(GT)', 'NO2(GT)', 'C6H6(GT)']):
            df['AQI_Category'] = df.apply(self._calculate_aqi_category, axis=1)

        # Keep only useful columns (pollutants, DateTime, AQI_Category)
        keep_cols = [c for c in expected_columns if c in df.columns]
        if 'DateTime' in df.columns:
            keep_cols.append('DateTime')
        if 'AQI_Category' in df.columns:
            keep_cols.append('AQI_Category')
        df = df[keep_cols]

        return df
    
    def _calculate_aqi_category(self, row):
        """
        Simple AQI category calculation for demonstration.
        """
        co = row.get('CO(GT)', 0)
        no2 = row.get('NO2(GT)', 0)
        c6h6 = row.get('C6H6(GT)', 0)

        if co <= 2 and no2 <= 50 and c6h6 <= 5:
            return 'Good'
        elif co <= 4 and no2 <= 100 and c6h6 <= 10:
            return 'Moderate'
        else:
            return 'Unhealthy'
    
    def get_data_quality_summary(self, df):
        """
        Generate data quality summary
        """
        return {
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'missing_values': df.isnull().sum().sum(),
            'duplicate_rows': df.duplicated().sum(),
            'numeric_columns': len(df.select_dtypes(include=[np.number]).columns),
            'categorical_columns': len(df.select_dtypes(include=['object']).columns)
        }
    
    def prepare_features_and_target(self, df, target_column, feature_columns=None):
        """
        Prepare features (X) and target (y) for ML
        """
        if feature_columns is None:
            feature_columns = [col for col in df.select_dtypes(include=[np.number]).columns 
                               if col != target_column]
        
        X = df[feature_columns].copy()
        y = df[target_column].copy()
        
        # Handle missing values
        X = X.fillna(X.median())
        y = y.fillna(y.median() if y.dtype in ['int64', 'float64'] else y.mode()[0])
        
        return X, y, feature_columns
    
    def normalize_features(self, X_train, X_test=None):
        """
        Normalize features using StandardScaler
        """
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
        
        if X_test is not None:
            X_test_scaled = self.scaler.transform(X_test)
            X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
            return X_train_scaled, X_test_scaled
        
        return X_train_scaled
