import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="House Price Prediction", layout="wide")

st.title("🏡 House Price Prediction - Linear Regression")
st.markdown("This Streamlit app demonstrates Simple and Multiple Linear Regression on the California Housing dataset.")

@st.cache_data
def load_data():
    filepath = "data/house_data.csv"
    if os.path.exists(filepath):
        return pd.read_csv(filepath)
    else:
        st.error(f"Dataset not found at {filepath}. Please ensure data is generated.")
        return None

df = load_data()

if df is not None:
    st.header("1. Dataset Overview")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("First 5 Rows")
        st.dataframe(df.head())
    with col2:
        st.subheader("Descriptive Statistics")
        st.dataframe(df.describe())
        
    st.write(f"**Dataset Shape:** {df.shape[0]} rows, {df.shape[1]} columns")
    
    # Preprocessing
    df = df.drop_duplicates()
    target_col = 'price' if 'price' in df.columns else df.columns[-1]
    
    y = df[target_col]
    X = df.drop(columns=[target_col])
    
    st.header("2. Simple Linear Regression")
    
    # Feature Selection for Simple LR
    correlations = X.corrwith(y).abs().sort_values(ascending=False)
    best_single_feature = correlations.index[0]
    
    st.write(f"Selected **{best_single_feature}** for Simple Linear Regression due to highest absolute correlation ({correlations.iloc[0]:.4f}).")
    
    X_simple = X[[best_single_feature]]
    X_train_simple, X_test_simple, y_train, y_test = train_test_split(X_simple, y, test_size=0.2, random_state=42)
    
    model_simple = LinearRegression()
    model_simple.fit(X_train_simple, y_train)
    y_pred_simple = model_simple.predict(X_test_simple)
    
    mae_simple = mean_absolute_error(y_test, y_pred_simple)
    mse_simple = mean_squared_error(y_test, y_pred_simple)
    r2_simple = r2_score(y_test, y_pred_simple)
    
    col_s1, col_s2, col_s3 = st.columns(3)
    col_s1.metric("MAE", f"{mae_simple:.4f}")
    col_s2.metric("MSE", f"{mse_simple:.4f}")
    col_s3.metric("R² Score", f"{r2_simple:.4f}")
    
    fig_simple, ax_simple = plt.subplots(figsize=(8, 5))
    ax_simple.scatter(X_test_simple, y_test, color='blue', alpha=0.5, label='Actual')
    ax_simple.plot(X_test_simple, y_pred_simple, color='red', linewidth=2, label='Regression Line')
    ax_simple.set_title(f'Simple Linear Regression: {best_single_feature} vs Price')
    ax_simple.set_xlabel(best_single_feature)
    ax_simple.set_ylabel('Price')
    ax_simple.legend()
    ax_simple.grid(True, linestyle='--', alpha=0.7)
    st.pyplot(fig_simple)
    
    
    st.header("3. Multiple Linear Regression")
    X_train_multi, X_test_multi, y_train_m, y_test_m = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model_multi = LinearRegression()
    model_multi.fit(X_train_multi, y_train_m)
    y_pred_multi = model_multi.predict(X_test_multi)
    
    mae_multi = mean_absolute_error(y_test_m, y_pred_multi)
    mse_multi = mean_squared_error(y_test_m, y_pred_multi)
    r2_multi = r2_score(y_test_m, y_pred_multi)
    
    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("MAE", f"{mae_multi:.4f}")
    col_m2.metric("MSE", f"{mse_multi:.4f}")
    col_m3.metric("R² Score", f"{r2_multi:.4f}")
    
    st.subheader("Model Coefficients")
    coefficients = pd.DataFrame({
        'Feature': X.columns,
        'Coefficient': model_multi.coef_
    }).sort_values(by='Coefficient', ascending=False)
    st.dataframe(coefficients)
    
    col_p1, col_p2 = st.columns(2)
    
    with col_p1:
        st.subheader("Actual vs Predicted")
        fig_multi, ax_multi = plt.subplots(figsize=(6, 5))
        ax_multi.scatter(y_test_m, y_pred_multi, alpha=0.5, color='green')
        min_val = min(y_test_m.min(), y_pred_multi.min())
        max_val = max(y_test_m.max(), y_pred_multi.max())
        ax_multi.plot([min_val, max_val], [min_val, max_val], color='red', linestyle='--')
        ax_multi.set_xlabel('Actual Values')
        ax_multi.set_ylabel('Predicted Values')
        ax_multi.grid(True, linestyle='--', alpha=0.7)
        st.pyplot(fig_multi)
        
    with col_p2:
        st.subheader("Residual Plot")
        residuals = y_test_m - y_pred_multi
        fig_res, ax_res = plt.subplots(figsize=(6, 5))
        ax_res.scatter(y_pred_multi, residuals, alpha=0.5, color='purple')
        ax_res.axhline(y=0, color='red', linestyle='--')
        ax_res.set_xlabel('Predicted Values')
        ax_res.set_ylabel('Residuals')
        ax_res.grid(True, linestyle='--', alpha=0.7)
        st.pyplot(fig_res)
        
    
    st.header("4. Multicollinearity Analysis")
    st.write("Using Variance Inflation Factor (VIF) and Correlation Matrix.")
    
    col_v1, col_v2 = st.columns(2)
    
    with col_v1:
        st.subheader("Correlation Matrix")
        corr_matrix = X.corr()
        fig_corr, ax_corr = plt.subplots(figsize=(6, 5))
        cax = ax_corr.matshow(corr_matrix, cmap='coolwarm')
        fig_corr.colorbar(cax)
        ax_corr.set_xticks(range(len(corr_matrix.columns)))
        ax_corr.set_yticks(range(len(corr_matrix.columns)))
        ax_corr.set_xticklabels(corr_matrix.columns, rotation=90)
        ax_corr.set_yticklabels(corr_matrix.columns)
        st.pyplot(fig_corr)
        
    with col_v2:
        st.subheader("VIF Scores")
        X_with_const = sm.add_constant(X)
        vif_data = pd.DataFrame()
        vif_data["Feature"] = X_with_const.columns
        vif_data["VIF"] = [variance_inflation_factor(X_with_const.astype(float).values, i) for i in range(X_with_const.shape[1])]
        vif_data = vif_data[vif_data['Feature'] != 'const'].sort_values(by="VIF", ascending=False)
        st.dataframe(vif_data)
        
    st.header("5. Model Comparison")
    comp_df = pd.DataFrame({
        "Model": ["Simple Linear Regression", "Multiple Linear Regression"],
        "MAE": [mae_simple, mae_multi],
        "MSE": [mse_simple, mse_multi],
        "R²": [r2_simple, r2_multi]
    })
    st.table(comp_df.set_index("Model"))
