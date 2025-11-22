import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# --- 1. Configuration (MUST BE FIRST) ---
st.set_page_config(page_title="HR Attrition Predictor", layout="wide")

# --- 2. Load the Model & Artifacts ---
@st.cache_resource
def load_artifacts():
    try:
        artifacts = joblib.load('rf_attrition_model.pkl')
        return artifacts
    except FileNotFoundError:
        st.error("Model file 'rf_attrition_model.pkl' not found. Please run the training notebook first.")
        return None

artifacts = load_artifacts()

if artifacts:
    model = artifacts["model"]
    model_features = artifacts["feature_names"]
    travel_map = artifacts["travel_map"]
    
    # --- 3. UI Design ---
    
    st.title("👔 Employee Attrition Prediction")
    st.markdown("""
    This app helps HR professionals predict if an employee is at risk of leaving the company (Attrition).
    Adjust the employee details below to get a real-time risk assessment.
    """)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("👤 Personal Info")
        age = st.slider("Age", 18, 60, 30)
        gender = st.selectbox("Gender", ["Male", "Female"])
        marital = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
        distance = st.number_input("Distance From Home (km)", 1, 30, 5)

    with col2:
        st.subheader("💼 Job Details")
        dept = st.selectbox("Department", ['Sales', 'Research & Development', 'Human Resources'])
        role = st.selectbox("Job Role", [
            'Sales Executive', 'Research Scientist', 'Laboratory Technician',
            'Manufacturing Director', 'Healthcare Representative', 'Manager',
            'Sales Representative', 'Research Director', 'Human Resources'
        ])
        level = st.slider("Job Level", 1, 5, 2)
        years_at_company = st.number_input("Years at Company", 0, 40, 5)
        
    with col3:
        st.subheader("💰 Comp & Satisfaction")
        income = st.number_input("Monthly Income", 1000, 20000, 5000)
        ot = st.selectbox("OverTime", ["Yes", "No"])
        travel = st.selectbox("Business Travel", ["Non-Travel", "Travel_Rarely", "Travel_Frequently"])
        satisfaction = st.slider("Job Satisfaction (1-4)", 1, 4, 3)

    # --- 4. Data Preprocessing ---
    
    # Create a dictionary for the raw input
    input_data = {
        'Age': age,
        'DistanceFromHome': distance,
        'JobLevel': level,
        'MonthlyIncome': income,
        'YearsAtCompany': years_at_company,
        'JobSatisfaction': satisfaction,
        # Add other numerical columns with default/median values to avoid errors if they were in training
        'DailyRate': 800, 
        'HourlyRate': 65,
        'MonthlyRate': 14000,
        'NumCompaniesWorked': 1,
        'PercentSalaryHike': 15,
        'PerformanceRating': 3,
        'RelationshipSatisfaction': 3,
        'StockOptionLevel': 0,
        'TotalWorkingYears': years_at_company + 2, # logical assumption
        'TrainingTimesLastYear': 2,
        'WorkLifeBalance': 3,
        'YearsInCurrentRole': 2,
        'YearsSinceLastPromotion': 1,
        'YearsWithCurrManager': 2,
        'EnvironmentSatisfaction': 3,
        'JobInvolvement': 3
    }
    
    # Create DataFrame
    input_df = pd.DataFrame([input_data])

    # Encode Manual Columns (Must match training logic)
    input_df['Gender'] = 1 if gender == "Male" else 0
    input_df['OverTime'] = 1 if ot == "Yes" else 0
    input_df['BusinessTravel'] = travel_map[travel]

    # One-Hot Encode Categories
    # We create the categorical columns manually and set them to 1
    # This mimics pd.get_dummies but for a single row
    
    # Initialize all categorical columns to 0 first (to match model structure)
    # This avoids the "mismatch shape" error
    for col in model_features:
        if col not in input_df.columns:
            input_df[col] = 0

    # Activate the specific categories selected by user
    # e.g., if Department is Sales, set Department_Sales = 1
    if f"Department_{dept}" in input_df.columns:
        input_df[f"Department_{dept}"] = 1
        
    if f"JobRole_{role}" in input_df.columns:
        input_df[f"JobRole_{role}"] = 1
        
    if f"MaritalStatus_{marital}" in input_df.columns:
        input_df[f"MaritalStatus_{marital}"] = 1
        
    if f"EducationField_Life Sciences" in input_df.columns: # Default assumption
        input_df[f"EducationField_Life Sciences"] = 1

    # Ensure column order matches exactly
    input_df = input_df[model_features]

    # --- 5. Prediction Logic ---
    if st.button("Predict Attrition Risk"):
        
        # Get Prediction
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1] # Probability of class 1 (Yes)

        st.divider()
        
        # Display Results
        c1, c2 = st.columns([1, 2])
        
        with c1:
            if prediction == 1:
                st.error("⚠️ High Risk of Attrition")
                st.metric(label="Probability of Leaving", value=f"{probability:.1%}")
            else:
                st.success("✅ Low Risk of Attrition")
                st.metric(label="Probability of Leaving", value=f"{probability:.1%}")
                
        with c2:
            # Visualize the probability
            st.write("Risk Factor Meter:")
            st.progress(probability)
            
            if probability > 0.5:
                st.warning("Recommendation: Review salary competitiveness and work-life balance.")
            else:
                st.info("Recommendation: Keep engaging this employee to maintain high satisfaction.")

    # --- 6. Sidebar: Global Feature Importance ---
    # Show what generally drives attrition in the company
    st.sidebar.title("📊 Model Insights")
    st.sidebar.write("Top factors driving attrition across the company:")
    
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        top_n = 10
        
        # Create DataFrame for Plotting
        feat_df = pd.DataFrame({
            'Feature': [model_features[i] for i in indices[:top_n]],
            'Importance': importances[indices[:top_n]]
        })
        
        # Plot using Seaborn
        fig, ax = plt.subplots(figsize=(4, 6))
        sns.barplot(y='Feature', x='Importance', data=feat_df, palette='viridis', ax=ax)
        plt.title("Top Factors")
        st.sidebar.pyplot(fig)