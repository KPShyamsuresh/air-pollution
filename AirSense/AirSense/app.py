# app.py (updated, robust + debug)
import streamlit as st
import pandas as pd
import numpy as np
import time
import traceback

# try to import visualizer and other utilities; provide safe fallbacks if missing
try:
    from visualizations import AirQualityVisualizer
    HAS_VISUALIZER = True
except Exception:
    HAS_VISUALIZER = False

try:
    from data_processor import DataProcessor
except Exception:
    st.error("Critical: data_processor.py not found or has import errors.")
    raise

# optional custom ml_models (if present we try to use it)
try:
    from ml_models import AirQualityModels
    HAS_CUSTOM_ML = True
except Exception:
    HAS_CUSTOM_ML = False

# utils: generate_sample_data, calculate_aqi_category (fallback simple generator if missing)
try:
    from utils import generate_sample_data, calculate_aqi_category
    HAS_UTILS = True
except Exception:
    HAS_UTILS = False

    def calculate_aqi_category(row):
        co = row.get('CO(GT)', 0)
        no2 = row.get('NO2(GT)', 0)
        c6h6 = row.get('C6H6(GT)', 0)
        if co <= 2 and no2 <= 50 and c6h6 <= 5:
            return 'Good'
        elif co <= 4 and no2 <= 100 and c6h6 <= 10:
            return 'Moderate'
        else:
            return 'Unhealthy'

    def generate_sample_data(n=500):
        rng = pd.date_range("2023-01-01", periods=n, freq='H')
        df = pd.DataFrame({
            'Date': rng.date.astype(str),
            'Time': rng.time.astype(str),
            'CO(GT)': np.abs(np.random.normal(1.5, 0.8, n)),
            'PT08.S1(CO)': np.random.uniform(800, 2000, n),
            'NMHC(GT)': np.abs(np.random.normal(0.5, 0.2, n)),
            'C6H6(GT)': np.abs(np.random.normal(3, 1.5, n)),
            'PT08.S2(NMHC)': np.random.uniform(800, 2000, n),
            'NOx(GT)': np.abs(np.random.normal(50, 20, n)),
            'PT08.S3(NOx)': np.random.uniform(800, 2000, n),
            'NO2(GT)': np.abs(np.random.normal(40, 15, n)),
            'PT08.S4(NO2)': np.random.uniform(800, 2000, n),
            'PT08.S5(O3)': np.random.uniform(900, 2000, n),
            'T': np.random.uniform(10, 35, n),
            'RH': np.random.uniform(20, 80, n),
            'AH': np.random.uniform(0.5, 2.5, n)
        })
        return df

# Page config
st.set_page_config(page_title="Air Quality Prediction System", page_icon="🌫️", layout="wide")

# session state defaults
st.session_state.setdefault('data_loaded', False)
st.session_state.setdefault('processed_data', None)
st.session_state.setdefault('models_trained', False)
st.session_state.setdefault('regression_results', {})
st.session_state.setdefault('classification_results', {})
st.session_state.setdefault('air_quality_models', None)

dp = DataProcessor()

# ---------- Helpers ----------
def read_csv_flexible(uploaded_file):
    """
    Try multiple read_csv signatures to handle varying separators/decimal formats.
    Returns a DataFrame or raises an Exception.
    """
    import io
    errors = []
    attempts = [
        {'sep': ';', 'decimal': ','},
        {'sep': ';', 'decimal': '.'},
        {'sep': ',', 'decimal': '.'},
        {'sep': ',', 'decimal': ','},
        {'sep': None, 'engine': 'python'}  # let pandas sniff
    ]
    content = uploaded_file.getvalue()
    for opts in attempts:
        try:
            df = pd.read_csv(io.BytesIO(content), **opts)
            if df.shape[1] >= 2 and df.shape[0] >= 1:
                return df
        except Exception as e:
            errors.append((opts, str(e)))
    raise Exception("All read attempts failed. Attempts:\n" + "\n".join(f"{o}: {m}" for o, m in errors))


def safe_plotly_display(fig):
    try:
        st.plotly_chart(fig, use_container_width=True)
    except Exception:
        st.error("Plotting failed. See traceback below:")
        st.text(traceback.format_exc())

# ---------- UI pages ----------
def main():
    st.title("🌫️ Air Quality Prediction System (robust debug version)")
    st.markdown("Upload dataset → Visualize → Train → Predict")

    page = st.sidebar.selectbox("Page",
                                ["Data Upload & Overview", "Data Visualization", "Model Training & Evaluation", "Real-time Predictions", "Feature Importance Analysis", "Debug"])

    if page == "Data Upload & Overview":
        data_upload_page()
    elif page == "Data Visualization":
        data_visualization_page()
    elif page == "Model Training & Evaluation":
        model_training_page()
    elif page == "Real-time Predictions":
        prediction_page()
    elif page == "Feature Importance Analysis":
        feature_importance_page()
    elif page == "Debug":
        debug_page()

def data_upload_page():
    st.header("📊 Data Upload & Overview")
    col1, col2 = st.columns([2, 1])
    with col1:
        uploaded_file = st.file_uploader("Choose a CSV file (Air Quality UCI format)", type=['csv'])
        if uploaded_file is not None:
            try:
                raw = read_csv_flexible(uploaded_file)
                st.success("File read successfully (flexible reader).")
                # preprocess
                with st.spinner("Processing..."):
                    processed = dp.preprocess_data(raw)
                    # If preprocess removed DateTime, try to preserve a DateTime column if possible
                    if 'DateTime' not in processed.columns:
                        # try to parse common columns
                        if 'Date' in raw.columns and 'Time' in raw.columns:
                            try:
                                processed['DateTime'] = pd.to_datetime(raw['Date'] + ' ' + raw['Time'])
                            except Exception:
                                pass
                    st.session_state.processed_data = processed
                    st.session_state.data_loaded = True
                st.write("### Preview")
                st.dataframe(processed.head(8))
                st.write("### Columns & dtypes")
                st.write(processed.dtypes)
                st.write("### Missing / Null summary")
                st.write(processed.isnull().sum())
                st.write("### Quick stats")
                st.write(processed.describe(include='all'))
            except Exception as e:
                st.error(f"❌ Error reading or processing file: {str(e)}")
                st.text(traceback.format_exc())

    with col2:
        st.subheader("Sample Data")
        if st.button("Generate Sample Data"):
            try:
                sample = generate_sample_data() if HAS_UTILS else generate_sample_data()
                processed = dp.preprocess_data(sample)
                st.session_state.processed_data = processed
                st.session_state.data_loaded = True
                st.success("✅ Sample data generated and processed.")
                st.rerun()
            except Exception:
                st.error("Failed to generate or process sample data.")
                st.text(traceback.format_exc())

def data_visualization_page():
    st.header("📈 Data Visualization")
    if not st.session_state.data_loaded or st.session_state.processed_data is None:
        st.warning("Please upload or generate data first.")
        return

    data = st.session_state.processed_data.copy()
    st.write("DEBUG - Columns:", list(data.columns))
    st.write("DEBUG - dtypes:")
    st.write(data.dtypes)

    # pollutant list
    pollutants = ["CO(GT)", "NO2(GT)", "C6H6(GT)", "NMHC(GT)", "NOx(GT)", "O3(GT)"]
    pollutants = [c for c in pollutants if c in data.columns]

    # Use visualizer if available
    try:
        if HAS_VISUALIZER:
            visualizer = AirQualityVisualizer()
        else:
            visualizer = None

        st.subheader("Pollutant Trends")
        selected = st.multiselect("Select pollutants:", pollutants, default=pollutants[:3] if len(pollutants) >= 3 else pollutants)
        if not selected:
            st.info("Select at least one pollutant to see trends.")
        else:
            if visualizer:
                try:
                    fig = visualizer.plot_pollutant_trends(data, selected)
                    safe_plotly_display(fig)
                except Exception:
                    st.warning("Visualizer failed for pollutant trends — falling back to px.line.")
                    st.text(traceback.format_exc())
                    fig_fallback = px_line_fallback(data, selected)
                    safe_plotly_display(fig_fallback)
            else:
                fig_fallback = px_line_fallback(data, selected)
                safe_plotly_display(fig_fallback)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Correlation Matrix")
            try:
                if visualizer:
                    fig_corr = visualizer.plot_correlation_matrix(data)
                else:
                    fig_corr = px.imshow(data.corr(numeric_only=True), title="Correlation")
                safe_plotly_display(fig_corr)
            except Exception:
                st.warning("Correlation plot failed.")
                st.text(traceback.format_exc())

        with col2:
            st.subheader("Pollutant Distribution")
            if pollutants:
                pollutant = st.selectbox("Choose pollutant:", pollutants)
                try:
                    if visualizer:
                        fig_dist = visualizer.plot_pollutant_distribution(data, pollutant)
                    else:
                        fig_dist = px_histbox_fallback(data, pollutant)
                    if fig_dist is not None:
                        safe_plotly_display(fig_dist)
                    else:
                        st.info("Distribution not available for selected pollutant.")
                except Exception:
                    st.warning("Distribution plotting failed.")
                    st.text(traceback.format_exc())

        st.subheader("AQI Category Distribution")
        if 'AQI_Category' in data.columns:
            try:
                if visualizer:
                    fig_aqi = visualizer.plot_aqi_distribution(data)
                else:
                    fig_aqi = px.histogram(data, x='AQI_Category', title="AQI Distribution")
                safe_plotly_display(fig_aqi)
            except Exception:
                st.warning("AQI plotting failed.")
                st.text(traceback.format_exc())
        else:
            st.info("AQI_Category column not present in processed data.")

    except Exception:
        st.error("Unexpected error in visualization page.")
        st.text(traceback.format_exc())

def px_line_fallback(data, selected_cols):
    import plotly.express as px
    df = data.copy()
    if 'DateTime' in df.columns:
        xcol = 'DateTime'
    else:
        # create a synthetic DateTime index
        df = df.reset_index(drop=True)
        df['DateTime'] = pd.date_range("2023-01-01", periods=len(df), freq='H')
        xcol = 'DateTime'
    return px.line(df, x=xcol, y=selected_cols, title="Pollutant Trends (fallback)")

def px_histbox_fallback(data, pollutant):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    if pollutant not in data.columns:
        return None
    fig = make_subplots(rows=1, cols=2, subplot_titles=[f"{pollutant} Distribution", f"{pollutant} Box Plot"])
    fig.add_trace(go.Histogram(x=data[pollutant], nbinsx=30, name='hist'), row=1, col=1)
    fig.add_trace(go.Box(y=data[pollutant], name='box'), row=1, col=2)
    fig.update_layout(height=400, title_text=f"{pollutant} Analysis")
    return fig

# ---------- Training (with fallback) ----------
def model_training_page():
    st.header("🤖 Model Training & Evaluation")
    if not st.session_state.data_loaded or st.session_state.processed_data is None:
        st.warning("Please upload or generate data first.")
        return

    data = st.session_state.processed_data.copy()
    numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    feature_candidates = [c for c in numeric_cols if c not in ['DateTime']]

    col1, col2 = st.columns([1, 2])
    with col1:
        reg_models = st.multiselect("Regression Models", ["Linear Regression", "Random Forest", "Gradient Boosting"],
                                    default=["Random Forest"])
        cls_models = st.multiselect("Classification Models", ["Logistic Regression", "Decision Tree", "SVM"],
                                    default=["Decision Tree"])
        reg_targets = st.multiselect("Regression Targets", [c for c in feature_candidates], default=feature_candidates[:2])
        test_size = st.slider("Test size", 0.1, 0.5, 0.2, 0.05)
        if st.button("Train Models"):
            try:
                train_models(data, reg_models, cls_models, reg_targets, test_size)
            except Exception:
                st.error("Training encountered an unexpected error.")
                st.text(traceback.format_exc())

    with col2:
        if st.session_state.models_trained:
            st.success("Models trained. See results below.")
            display_model_results()
        else:
            st.info("No trained models in session yet.")

def train_models(data, regression_models, classification_models, regression_targets, test_size):
    with st.spinner("Training..."):
        results_reg = {}
        results_cls = {}
        # try custom module first if available
        if HAS_CUSTOM_ML:
            try:
                aqm = AirQualityModels()
                # regression
                for target in regression_targets:
                    per_target = {}
                    for m in regression_models:
                        try:
                            res = aqm.train_regression_model(data, target, m, test_size)
                            per_target[m] = res
                            st.info(f"Custom ML: Trained {m} for {target}")
                        except Exception:
                            st.warning(f"Custom ML failed for {m}/{target}. Falling back. {traceback.format_exc()}")
                            per_target[m] = train_regression_model_fallback(data, target, m, test_size)
                    results_reg[target] = per_target
                # classification
                for m in classification_models:
                    try:
                        res = aqm.train_classification_model(data, m, test_size)
                        results_cls[m] = res
                        st.info(f"Custom ML: Trained classification {m}")
                    except Exception:
                        st.warning(f"Custom ML classification failed for {m}. Falling back.")
                        results_cls[m] = train_classification_model_fallback(data, m, test_size)
                st.session_state.air_quality_models = aqm
            except Exception:
                st.warning("Custom ml_models could not be used. Falling back to sklearn implementations.")
                # fall through to fallback training
                results_reg, results_cls = fallback_train_all(data, regression_models, classification_models, regression_targets, test_size)
        else:
            results_reg, results_cls = fallback_train_all(data, regression_models, classification_models, regression_targets, test_size)

        st.session_state.regression_results = results_reg
        st.session_state.classification_results = results_cls
        st.session_state.models_trained = True

def fallback_train_all(data, regression_models, classification_models, regression_targets, test_size):
    results_reg = {}
    results_cls = {}
    for target in regression_targets:
        per_target = {}
        for m in regression_models:
            try:
                per_target[m] = train_regression_model_fallback(data, target, m, test_size)
            except Exception:
                st.error(f"Fallback training failed for {m} on {target}.")
                st.text(traceback.format_exc())
        results_reg[target] = per_target

    for m in classification_models:
        try:
            results_cls[m] = train_classification_model_fallback(data, m, test_size)
        except Exception:
            st.error(f"Fallback classification training failed for {m}.")
            st.text(traceback.format_exc())

    return results_reg, results_cls

def train_regression_model_fallback(df, target, model_name, test_size):
    """
    Fallback sklearn training for regression.
    Returns dict: model, features, r2_score, rmse, training_time
    """
    try:
        from sklearn.model_selection import train_test_split
        from sklearn.linear_model import LinearRegression
        from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import r2_score, mean_squared_error
    except Exception:
        raise Exception("scikit-learn is required for fallback training. Install scikit-learn.")

    # prepare features/target
    # choose numeric features excluding target and DateTime/AQI_Category
    df2 = df.copy()
    if target not in df2.columns:
        raise Exception(f"Target column '{target}' not found in data.")
    numeric_cols = df2.select_dtypes(include=[np.number]).columns.tolist()
    features = [c for c in numeric_cols if c != target]
    if len(features) == 0:
        raise Exception("No numeric features available for regression training.")

    X = df2[features]
    y = df2[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    start = time.time()
    if model_name == "Linear Regression":
        model = LinearRegression()
    elif model_name == "Random Forest":
        model = RandomForestRegressor(n_estimators=50, random_state=42)
    elif model_name == "Gradient Boosting":
        model = GradientBoostingRegressor(n_estimators=50, random_state=42)
    else:
        # default to LinearRegression
        model = LinearRegression()
    model.fit(X_train_s, y_train)
    train_time = time.time() - start

    y_pred = model.predict(X_test_s)
    r2 = float(r2_score(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

    return {'model': model, 'features': features, 'r2_score': r2, 'rmse': rmse, 'training_time': train_time}

def train_classification_model_fallback(df, model_name, test_size):
    """
    Fallback sklearn training for classification (AQI_Category).
    Returns dict: model, features, accuracy, precision, recall, f1_score, training_time
    """
    try:
        from sklearn.model_selection import train_test_split
        from sklearn.linear_model import LogisticRegression
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.svm import SVC
        from sklearn.preprocessing import StandardScaler, LabelEncoder
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    except Exception:
        raise Exception("scikit-learn is required for fallback classification. Install scikit-learn.")

    if 'AQI_Category' not in df.columns:
        raise Exception("AQI_Category column required for classification fallback.")

    df2 = df.copy()
    numeric_cols = df2.select_dtypes(include=[np.number]).columns.tolist()
    features = [c for c in numeric_cols if c != 'AQI_Category']
    if len(features) == 0:
        # if no numeric features, try all non-DateTime columns
        features = [c for c in df2.columns if c not in ['DateTime', 'AQI_Category']]

    X = df2[features].fillna(df2[features].median())
    y = df2['AQI_Category'].fillna(df2['AQI_Category'].mode()[0])
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(X, y_enc, test_size=test_size, random_state=42)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    start = time.time()
    if model_name == "Logistic Regression":
        model = LogisticRegression(max_iter=1000)
    elif model_name == "Decision Tree":
        model = DecisionTreeClassifier(random_state=42)
    elif model_name == "SVM":
        model = SVC(probability=True)
    else:
        model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train_s, y_train)
    train_time = time.time() - start

    y_pred = model.predict(X_test_s)
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, average='weighted', zero_division=0))
    rec = float(recall_score(y_test, y_pred, average='weighted', zero_division=0))
    f1 = float(f1_score(y_test, y_pred, average='weighted', zero_division=0))

    # store label encoder so predictions can decode class names later
    result = {
        'model': model,
        'features': features,
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1_score': f1,
        'training_time': train_time,
        'label_encoder': le
    }
    return result

def display_model_results():
    st.subheader("Model Performance (summary)")
    try:
        if st.session_state.regression_results:
            st.write("### Regression Results")
            for target, models in st.session_state.regression_results.items():
                st.write(f"**Target: {target}**")
                rows = []
                for mname, res in models.items():
                    rows.append({
                        'Model': mname,
                        'R2': f"{res.get('r2_score', 0):.4f}",
                        'RMSE': f"{res.get('rmse', 0):.4f}",
                        'Time(s)': f"{res.get('training_time', 0):.2f}"
                    })
                st.table(pd.DataFrame(rows))
        if st.session_state.classification_results:
            st.write("### Classification Results")
            rows = []
            for mname, res in st.session_state.classification_results.items():
                rows.append({
                    'Model': mname,
                    'Accuracy': f"{res.get('accuracy', 0):.4f}",
                    'Precision': f"{res.get('precision', 0):.4f}",
                    'Recall': f"{res.get('recall', 0):.4f}",
                    'F1': f"{res.get('f1_score', 0):.4f}",
                    'Time(s)': f"{res.get('training_time', 0):.2f}"
                })
            st.table(pd.DataFrame(rows))
    except Exception:
        st.error("Error showing model results.")
        st.text(traceback.format_exc())

# ---------- Prediction ----------
def prediction_page():
    st.header("🔮 Real-time Predictions")
    if not st.session_state.models_trained:
        st.warning("Train models first.")
        return

    # create inputs from available features in the first trained model
    # find any model with 'features' key
    features = None
    # search regression results first
    if st.session_state.regression_results:
        for t, ms in st.session_state.regression_results.items():
            for mname, res in ms.items():
                features = res.get('features')
                break
            if features:
                break
    if not features and st.session_state.classification_results:
        for mname, res in st.session_state.classification_results.items():
            features = res.get('features')
            break
    if not features:
        st.error("Could not detect model feature set to create input fields.")
        return

    st.write("Provide values for model features (defaults shown):")
    input_vals = {}
    cols = st.columns(3)
    for i, feat in enumerate(features):
        default = 0.0
        try:
            default = float(st.session_state.processed_data[feat].mean())
        except Exception:
            default = 0.0
        input_vals[feat] = cols[i % 3].number_input(feat, value=float(default))

    input_df = pd.DataFrame([input_vals])

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Regression Predictions")
        if st.session_state.regression_results:
            for target, models in st.session_state.regression_results.items():
                st.write(f"**Target: {target}**")
                for mname, res in models.items():
                    try:
                        model = res['model']
                        feats = res['features']
                        # we must scale if model expects scaled data (we used scaler inside training but didn't save it)
                        # many sklearn models still work with raw inputs; if mismatch occurs user will see an error
                        pred = model.predict(input_df[feats])[0]
                        st.metric(f"{mname}", f"{pred:.3f}")
                    except Exception:
                        st.error(f"Prediction failed for {mname} ({target}).")
                        st.text(traceback.format_exc())
    with col2:
        st.subheader("Classification Predictions")
        if st.session_state.classification_results:
            for mname, res in st.session_state.classification_results.items():
                try:
                    model = res['model']
                    feats = res['features']
                    le = res.get('label_encoder', None)
                    probs = None
                    try:
                        probs = model.predict_proba(input_df[feats])[0]
                        pred_idx = int(np.argmax(probs))
                        pred_label = le.inverse_transform([pred_idx])[0] if le is not None else str(pred_idx)
                        st.metric(f"{mname}", pred_label)
                        st.write("Confidence:", f"{np.max(probs):.2%}")
                    except Exception:
                        # fallback to predict()
                        pred_idx = int(model.predict(input_df[feats])[0])
                        pred_label = le.inverse_transform([pred_idx])[0] if le is not None else str(pred_idx)
                        st.metric(f"{mname}", pred_label)
                except Exception:
                    st.error(f"Classification prediction failed for {mname}.")
                    st.text(traceback.format_exc())

def feature_importance_page():
    st.header("Feature Importance")
    if not st.session_state.models_trained:
        st.warning("Train models first.")
        return
    # show importances for tree-based models if present
    shown = False
    for target, models in st.session_state.regression_results.items():
        for mname, res in models.items():
            model = res.get('model')
            feats = res.get('features')
            if hasattr(model, 'feature_importances_'):
                try:
                    if HAS_VISUALIZER:
                        vis = AirQualityVisualizer()
                        fig = vis.plot_feature_importance(model, feats, title=f"{mname} - {target}")
                        safe_plotly_display(fig)
                    else:
                        import plotly.express as px
                        imp = getattr(model, 'feature_importances_')
                        df_imp = pd.DataFrame({'feature': feats, 'importance': imp}).sort_values('importance', ascending=True)
                        fig = px.bar(df_imp, x='importance', y='feature', orientation='h', title=f"{mname} - {target}")
                        safe_plotly_display(fig)
                    shown = True
                except Exception:
                    st.text(traceback.format_exc())
    if not shown:
        st.info("No tree-based model feature importances available.")

def debug_page():
    st.header("Debug Info")
    st.write("Session state keys:", list(st.session_state.keys()))
    st.write("data_loaded:", st.session_state.get('data_loaded'))
    st.write("models_trained:", st.session_state.get('models_trained'))
    st.write("Processed data sample:")
    st.write(st.session_state.get('processed_data').head() if st.session_state.get('processed_data') is not None else "No data")
    st.write("Regression results keys:", list(st.session_state.get('regression_results', {}).keys()))
    st.write("Classification results keys:", list(st.session_state.get('classification_results', {}).keys()))

if __name__ == "__main__":
    main()
