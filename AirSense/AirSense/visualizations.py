import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

class AirQualityVisualizer:
    def __init__(self):
        self.color_palette = px.colors.qualitative.Set3
        
    def plot_pollutant_trends(self, data, pollutants):
        """
        Plot time series trends of selected pollutants
        """
        fig = make_subplots(
            rows=len(pollutants), 
            cols=1,
            subplot_titles=[f"{pollutant} Concentration Over Time" for pollutant in pollutants],
            vertical_spacing=0.08
        )
        
        # Create a time index if not present
        if 'DateTime' not in data.columns:
            data['DateTime'] = pd.date_range(start='2023-01-01', periods=len(data), freq='H')
        
        for i, pollutant in enumerate(pollutants):
            if pollutant in data.columns:
                fig.add_trace(
                    go.Scatter(
                        x=data['DateTime'][:1000],  # Limit to first 1000 points for performance
                        y=data[pollutant][:1000],
                        mode='lines',
                        name=pollutant,
                        line=dict(color=self.color_palette[i % len(self.color_palette)])
                    ),
                    row=i+1, col=1
                )
        
        fig.update_layout(
            height=300 * len(pollutants),
            title_text="Pollutant Concentration Trends",
            showlegend=True
        )
        
        fig.update_xaxes(title_text="Time")
        fig.update_yaxes(title_text="Concentration (mg/m³)")
        
        return fig
    
    def plot_correlation_matrix(self, data):
        """
        Plot correlation matrix of environmental variables
        """
        # Select numeric columns
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        correlation_matrix = data[numeric_cols].corr()
        
        fig = px.imshow(
            correlation_matrix,
            labels=dict(x="Features", y="Features", color="Correlation"),
            x=correlation_matrix.columns,
            y=correlation_matrix.columns,
            color_continuous_scale="RdBu",
            aspect="auto",
            title="Feature Correlation Matrix"
        )
        
        fig.update_layout(
            width=600,
            height=600
        )
        
        return fig
    
    def plot_pollutant_distribution(self, data, pollutant):
        """
        Plot distribution of a specific pollutant
        """
        if pollutant not in data.columns:
            return None
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=[f"{pollutant} Distribution", f"{pollutant} Box Plot"]
        )
        
        # Histogram
        fig.add_trace(
            go.Histogram(
                x=data[pollutant],
                nbinsx=30,
                name="Distribution",
                opacity=0.7
            ),
            row=1, col=1
        )
        
        # Box plot
        fig.add_trace(
            go.Box(
                y=data[pollutant],
                name="Box Plot",
                boxpoints='outliers'
            ),
            row=1, col=2
        )
        
        fig.update_layout(
            title_text=f"{pollutant} Statistical Analysis",
            showlegend=False,
            height=400
        )
        
        return fig
    
    def plot_aqi_distribution(self, data):
        """
        Plot Air Quality Index category distribution
        """
        if 'AQI_Category' not in data.columns:
            return None
        
        aqi_counts = data['AQI_Category'].value_counts()
        
        fig = make_subplots(
            rows=1, cols=2,
            specs=[[{"type": "domain"}, {"type": "xy"}]],
            subplot_titles=["AQI Category Distribution", "AQI Category Counts"]
        )
        
        # Pie chart
        fig.add_trace(
            go.Pie(
                labels=aqi_counts.index,
                values=aqi_counts.values,
                name="AQI Distribution"
            ),
            row=1, col=1
        )
        
        # Bar chart
        fig.add_trace(
            go.Bar(
                x=aqi_counts.index,
                y=aqi_counts.values,
                name="AQI Counts",
                marker_color=px.colors.qualitative.Set2[:len(aqi_counts)]
            ),
            row=1, col=2
        )
        
        fig.update_layout(
            title_text="Air Quality Index Analysis",
            showlegend=False,
            height=400
        )
        
        return fig
    
    def plot_feature_importance(self, model, feature_names, title="Feature Importance"):
        """
        Plot feature importance for tree-based models
        """
        if not hasattr(model, 'feature_importances_'):
            return None
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=True)
        
        fig = px.bar(
            importance_df,
            x='importance',
            y='feature',
            orientation='h',
            title=title,
            labels={'importance': 'Feature Importance', 'feature': 'Features'}
        )
        
        fig.update_layout(
            height=max(400, len(feature_names) * 25),
            margin=dict(l=150)
        )
        
        return fig
    
    def plot_model_comparison(self, results_dict, metric='r2_score'):
        """
        Plot comparison of different models
        """
        models = list(results_dict.keys())
        scores = [results_dict[model][metric] for model in models]
        
        fig = px.bar(
            x=models,
            y=scores,
            title=f"Model Comparison - {metric.upper()}",
            labels={'x': 'Models', 'y': metric.replace('_', ' ').title()}
        )
        
        fig.update_layout(
            xaxis_tickangle=-45,
            height=400
        )
        
        return fig
    
    def plot_prediction_vs_actual(self, y_actual, y_predicted, title="Predictions vs Actual"):
        """
        Plot predicted vs actual values for regression models
        """
        fig = go.Figure()
        
        # Scatter plot
        fig.add_trace(
            go.Scatter(
                x=y_actual,
                y=y_predicted,
                mode='markers',
                name='Predictions',
                opacity=0.6
            )
        )
        
        # Perfect prediction line
        min_val = min(min(y_actual), min(y_predicted))
        max_val = max(max(y_actual), max(y_predicted))
        
        fig.add_trace(
            go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode='lines',
                name='Perfect Prediction',
                line=dict(dash='dash', color='red')
            )
        )
        
        fig.update_layout(
            title=title,
            xaxis_title="Actual Values",
            yaxis_title="Predicted Values",
            height=400
        )
        
        return fig
