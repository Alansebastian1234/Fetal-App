import streamlit as st
import pickle
import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings('ignore')

# Generative AI Use Disclosure:
# I used OpenAI's ChatGPT (GPT-5.1 Thinking) to help with idea generation,
# syntax help, and refactoring while building this app.
# I reviewed, modified, and tested all generated code myself

st.title('🩺 Fetal Health Classification App')
st.image('fetal_health_image.gif')
st.write("""
This app uses Cardiotocogram (CTG) features to predict **fetal health status**:
**Normal**, **Suspect**, or **Pathological**.
Upload a CSV file with CTG feature values to generate predictions.
""")

feature_cols = [
    'baseline value',
    'accelerations',
    'fetal_movement',
    'uterine_contractions',
    'light_decelerations',
    'severe_decelerations',
    'prolongued_decelerations',
    'abnormal_short_term_variability',
    'mean_value_of_short_term_variability',
    'percentage_of_time_with_abnormal_long_term_variability',
    'mean_value_of_long_term_variability',
    'histogram_width',
    'histogram_min',
    'histogram_max',
    'histogram_number_of_peaks',
    'histogram_number_of_zeroes',
    'histogram_mode',
    'histogram_mean',
    'histogram_median',
    'histogram_variance',
    'histogram_tendency'
]

label_map = {1: "Normal", 2: "Suspect", 3: "Pathological"}

with open('model_rf_fetal.pickle', 'rb') as f:
    rf_model = pickle.load(f)

with open('model_dt_fetal.pickle', 'rb') as f:
    dt_model = pickle.load(f)

with open('model_ada_fetal.pickle', 'rb') as f:
    ada_model = pickle.load(f)

with open('model_vote_fetal.pickle', 'rb') as f:
    vote_model = pickle.load(f)

model_dict = {
    "Random Forest": rf_model,
    "Decision Tree": dt_model,
    "AdaBoost": ada_model,
    "Soft Voting (RF + DT + AdaBoost)": vote_model
}

st.sidebar.header("Model & Input Settings")

model_choice = st.sidebar.selectbox(
    "Select model",
    options=list(model_dict.keys()),
    index=3
)

st.sidebar.markdown("---")
st.sidebar.write("**Input format:**")
st.sidebar.write("- Upload a CSV with CTG feature columns.")
st.sidebar.write("- Do **not** include the `fetal_health` target column.")
st.sidebar.write("- Column names must match exactly.")

# Show sample DataFrame to guide formatting
with st.expander("📄 Show sample input format"):
    try:
        sample_df = pd.read_csv("fetal_health.csv")[feature_cols].head(5)
        st.dataframe(sample_df)
    except Exception:
        st.info("Place `fetal_health.csv` in the folder to show a sample.")

uploaded_file = st.file_uploader(
    "Upload CTG data (CSV)",
    type=["csv"]
)

def color_predicted_class(val):
    if val == "Normal":
        return "background-color: lime"
    elif val == "Suspect":
        return "background-color: yellow"
    elif val == "Pathological":
        return "background-color: orange"
    else:
        return ""

if uploaded_file is not None:
    df_user = pd.read_csv(uploaded_file)
    st.subheader("Uploaded Data Preview")
    st.dataframe(df_user.head())

    # Validate columns
    missing_cols = [c for c in feature_cols if c not in df_user.columns]
    if missing_cols:
        st.error(f"Missing required columns: {missing_cols}")
    else:
        X_user = df_user[feature_cols]

        clf = model_dict[model_choice]
        preds = clf.predict(X_user)
        proba = clf.predict_proba(X_user)

        # Map predictions to labels
        pred_labels = pd.Series(preds).map(label_map)

        # Extract probability of predicted class
        classes_sorted = np.array(sorted(label_map.keys()))
        class_to_index = {c: i for i, c in enumerate(classes_sorted)}
        indices = np.array([class_to_index[p] for p in preds])
        pred_probs = proba[np.arange(len(preds)), indices]

        result_df = df_user.copy()
        result_df["Predicted_Class"] = pred_labels
        result_df["Prediction_Probability"] = pred_probs

        st.subheader("Prediction Results")

        styled = result_df.style.applymap(
            color_predicted_class,
            subset=["Predicted_Class"]
        ).format({"Prediction_Probability": "{:.2%}"})

        st.dataframe(styled)

else:
    st.info("Upload a CSV file above to generate predictions.")

# ---------------------- EXPLANATORY MATERIALS ----------------------
st.markdown("---")
st.subheader("Model Evaluation and Explainability (Soft Voting Model)")

tab1, tab2, tab3 = st.tabs(["Feature Importance", "Confusion Matrix", "Classification Report"])

with tab1:
    st.write("### Aggregated Feature Importance")
    try:
        st.image("fetal_feature_importance.png")
        st.caption("Feature importance aggregated using F1-weighted Soft Voting classifier.")
    except Exception:
        st.warning("Feature importance image not found.")

with tab2:
    st.write("### Confusion Matrix")
    try:
        st.image("fetal_confusion_matrix.png")
        st.caption("Confusion matrix for Soft Voting classifier on the test set.")
    except Exception:
        st.warning("Confusion matrix image not found.")

with tab3:
    st.write("### Classification Report")
    try:
        report_df = pd.read_csv("fetal_classification_report.csv", index_col=0)
        st.dataframe(report_df.style.background_gradient(cmap="RdBu").format(precision=3))
        st.caption("Precision, recall, F1-score, and support per class.")
    except Exception:
        st.warning("Classification report CSV not found.")
