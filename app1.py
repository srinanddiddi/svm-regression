import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

st.set_page_config(page_title="Iris SVM Classifier", layout="centered")
st.title("Iris Flower Classification with SVM")
st.write(
    "Enter measurements for an iris flower and predict its species using a trained SVM classifier."
)

@st.cache_data
def load_and_train_model():
    iris = load_iris()
    X = iris.data
    y = iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    model = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=target_names, zero_division=0)

    return {
        "model": model,
        "scaler": scaler,
        "feature_names": feature_names,
        "target_names": target_names,
        "accuracy": accuracy,
        "report": report,
    }

results = load_and_train_model()

st.subheader("Model Evaluation")
st.write(f"Accuracy on Iris test set: **{results['accuracy']:.2f}**")
with st.expander("Classification report"):
    st.text(results["report"])

st.subheader("Predict iris species")
inputs = {}
for feature in results["feature_names"]:
    clean_feature = feature.replace(" (cm)", "").capitalize()
    inputs[feature] = st.slider(
        clean_feature,
        min_value=0.0,
        max_value=10.0,
        value=float(np.mean(results["scaler"].inverse_transform(np.zeros((1, len(results["feature_names"]))))[0][results["feature_names"].index(feature)])),
        step=0.1,
    )

if st.button("Predict Species"):
    x_input = np.array([[inputs[feature] for feature in results["feature_names"]]])
    x_scaled = results["scaler"].transform(x_input)
    prediction = results["model"].predict(x_scaled)[0]
    prediction_proba = results["model"].predict_proba(x_scaled)[0]
    predicted_species = results["target_names"][prediction]

    st.success(f"Predicted species: **{predicted_species.title()}**")
    proba_df = pd.DataFrame(
        {
            "Species": results["target_names"],
            "Probability": prediction_proba,
        }
    )
    st.write("Prediction probabilities:")
    st.dataframe(proba_df)

st.subheader("Feature reference")
st.write(
    "Use the sliders to enter sepal length, sepal width, petal length, and petal width in centimeters. "
    "The model is trained on the standard Iris dataset."
)
