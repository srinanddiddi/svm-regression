import streamlit as st
import pandas as pd
import numpy as np
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Salary Prediction - SVR", layout="centered")

st.title("Salary Prediction with Support Vector Regression")
st.write(
    "Upload a salary dataset with numeric feature columns and a `Salary` target, or use the sample dataset below. "
    "The app trains an SVR model and lets you enter feature values to predict salary."
)


def load_sample_data():
    return pd.DataFrame(
        {
            "YearsExperience": [1.1, 1.3, 1.5, 2.0, 2.2, 2.9, 3.0, 3.2, 3.2, 3.7, 3.9, 4.0, 4.0, 4.1, 4.5, 4.9, 5.1, 5.3, 5.9, 6.0, 6.8, 7.1, 7.9, 8.2, 8.7, 9.0, 9.5, 9.6, 10.3, 10.5],
            "Salary": [39343, 46205, 37731, 43525, 39891, 56642, 60150, 54445, 64445, 57189, 63218, 55794, 56957, 57081, 61111, 67938, 66029, 83088, 81363, 93940, 91738, 98273, 101302, 113812, 109431, 105582, 116969, 112635, 122391, 121872],
        }
    )


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.loc[:, ~df.columns.str.contains(r"^Unnamed", case=False)]
    return df


def train_svr_model(df: pd.DataFrame, target_column: str):
    df = df.select_dtypes(include=[np.number]).dropna()
    X = df.drop(columns=[target_column]).values
    y = df[target_column].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()

    model = SVR(kernel="rbf", C=100, gamma="scale", epsilon=0.1)
    model.fit(X_train_scaled, y_train_scaled)

    y_pred_scaled = model.predict(X_test_scaled)
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    return {
        "model": model,
        "scaler_X": scaler_X,
        "scaler_y": scaler_y,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
        "mse": mse,
        "rmse": rmse,
        "r2": r2,
    }


uploaded_file = st.sidebar.file_uploader("Upload salary CSV file", type=["csv"])
use_sample = st.sidebar.checkbox("Use sample salary dataset", value=uploaded_file is None)

if uploaded_file is not None and not use_sample:
    try:
        data = pd.read_csv(uploaded_file)
        data = clean_dataframe(data)
    except Exception as exc:
        st.error(f"Unable to read uploaded file: {exc}")
        st.stop()
else:
    data = load_sample_data()

if data.empty:
    st.warning("The dataset is empty. Please upload a valid CSV file or use the sample dataset.")
    st.stop()

numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()
if len(numeric_columns) < 2:
    st.warning(
        "The dataset must contain at least one numeric feature column and one numeric target column."
    )
    st.stop()

default_target = "Salary" if "Salary" in numeric_columns else numeric_columns[-1]
target_column = st.sidebar.selectbox("Select target column", numeric_columns, index=numeric_columns.index(default_target))
feature_columns = [col for col in numeric_columns if col != target_column]

if not feature_columns:
    st.warning("No numeric feature columns remain after selecting the target column.")
    st.stop()

st.subheader("Dataset preview")
st.dataframe(data.head())

st.sidebar.write("### Training options")
st.sidebar.write(f"Target: **{target_column}**")
st.sidebar.write(f"Features: **{', '.join(feature_columns)}**")

results = train_svr_model(data[[*feature_columns, target_column]], target_column)

st.subheader("Model evaluation")
st.write(f"Mean Squared Error (MSE): **{results['mse']:.2f}**")
st.write(f"Root Mean Squared Error (RMSE): **{results['rmse']:.2f}**")
st.write(f"R² Score: **{results['r2']:.2f}**")

st.subheader("Predict salary from input values")
input_values = {}
for feature in feature_columns:
    min_val = float(data[feature].min())
    max_val = float(data[feature].max())
    step = max((max_val - min_val) / 100.0, 0.1)
    input_values[feature] = st.number_input(
        feature,
        min_value=min_val,
        max_value=max_val,
        value=float(data[feature].median()),
        step=step,
    )

if st.button("Predict salary"):
    values = np.array([input_values[col] for col in feature_columns]).reshape(1, -1)
    values_scaled = results["scaler_X"].transform(values)
    pred_scaled = results["model"].predict(values_scaled)
    salary_prediction = results["scaler_y"].inverse_transform(pred_scaled.reshape(-1, 1)).item()
    st.success(f"Predicted {target_column}: **{salary_prediction:,.2f}**")

st.subheader("Actual vs Predicted on test set")
comparison = pd.DataFrame(
    {
        "Actual": results["y_test"],
        "Predicted": results["y_pred"],
    }
)
comparison = comparison.reset_index(drop=True)
st.line_chart(comparison)
