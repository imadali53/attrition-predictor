import streamlit as st
import pickle
import shap
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

st.set_page_config(page_title="Employee Attrition Predictor")

@st.cache_resource
def load_model():
    with open("rf_model.pkl", "rb") as f:
        return pickle.load(f)

@st.cache_resource
def load_features():
    with open("feature_names.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()
feature_names = load_features()

st.title("HR Attrition Risk Analyzer")
st.sidebar.header("Employee Details Input")

Age = st.sidebar.number_input("Age", min_value=18, max_value=65, value=30)
MonthlyIncome = st.sidebar.number_input("Monthly Income", min_value=1000, max_value=20000, value=5000)
OverTime = st.sidebar.selectbox("OverTime", ["No", "Yes"])
YearsAtCompany = st.sidebar.number_input("Years at Company", min_value=0, max_value=40, value=5)
DistanceFromHome = st.sidebar.number_input("Distance From Home", min_value=1, max_value=29, value=10)
JobSatisfaction = st.sidebar.selectbox("Job Satisfaction", [1, 2, 3, 4])
WorkLifeBalance = st.sidebar.selectbox("Work Life Balance", [1, 2, 3, 4])
NumCompaniesWorked = st.sidebar.number_input("Number of Companies Worked", min_value=0, max_value=10, value=2)
TotalWorkingYears = st.sidebar.number_input("Total Working Years", min_value=0, max_value=40, value=6)
JobLevel = st.sidebar.selectbox("Job Level", [1, 2, 3, 4, 5])

if st.button("Predict Attrition Risk"):
    input_dict = {
        "Age": Age,
        "MonthlyIncome": MonthlyIncome,
        "YearsAtCompany": YearsAtCompany,
        "DistanceFromHome": DistanceFromHome,
        "JobSatisfaction": JobSatisfaction,
        "WorkLifeBalance": WorkLifeBalance,
        "NumCompaniesWorked": NumCompaniesWorked,
        "TotalWorkingYears": TotalWorkingYears,
        "JobLevel": JobLevel,
        "OverTime_Yes": 1 if OverTime == "Yes" else 0
    }

    input_df = pd.DataFrame([input_dict])

    for col in feature_names:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[feature_names]

    attrition_probability = model.predict_proba(input_df)[0][1]

    if attrition_probability >= 0.5:
        st.error("🔴 HIGH RISK")
    else:
        st.success("🟢 LOW RISK")

    st.metric(label="Attrition Probability", value=f"{attrition_probability * 100:.2f}%")

    explainer = shap.TreeExplainer(model)
    shap_output = explainer.shap_values(input_df)

    if isinstance(shap_output, list):
        shap_vals_array = shap_output[1]
        base_val = explainer.expected_value[1]
    elif hasattr(shap_output, 'shape') and len(shap_output.shape) == 3:
        shap_vals_array = shap_output[:, :, 1]
        base_val = explainer.expected_value[1]
    else:
        shap_vals_array = shap_output
        base_val = explainer.expected_value

    shap_exp = shap.Explanation(
        values=shap_vals_array[0],
        base_values=base_val,
        data=input_df.iloc[0].values,
        feature_names=feature_names
    )

    st.subheader("Why this prediction?")
    fig, ax = plt.subplots()
    shap.waterfall_plot(shap_exp, show=False)
    st.pyplot(plt.gcf())
    plt.clf()

    st.write("### Top factors driving this prediction:")
    shap_vals = shap_vals_array[0]
    feature_names_arr = np.array(feature_names)
    top_indices = np.argsort(np.abs(shap_vals))[::-1][:3]

    for i, idx in enumerate(top_indices, 1):
        direction = "UP" if shap_vals[idx] > 0 else "DOWN"
        st.write(f"{i}. {feature_names_arr[idx]} → pushes risk {direction} ({shap_vals[idx]:+.2f})")
