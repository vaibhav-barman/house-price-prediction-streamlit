import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def ensure_output_dir():
    """Ensure the output directory exists."""
    os.makedirs("output", exist_ok=True)

def load_and_explore_data(filepath):
    """Load the dataset and print exploratory information."""
    print("=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)
    
    df = pd.read_csv(filepath)
    print("\n1. First 5 rows:")
    print(df.head())
    
    print(f"\n2. Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    
    print("\n3. Data Types:")
    print(df.dtypes)
    
    print("\n4. Missing Values Analysis:")
    print(df.isnull().sum())
    
    print("\n5. Duplicate Analysis:")
    print(f"Number of duplicate rows: {df.duplicated().sum()}")
    
    print("\n6. Descriptive Statistics:")
    print(df.describe())
    
    return df

def preprocess_data(df):
    """Preprocess the dataset (handle missing values, duplicates, categorical variables)."""
    # Drop duplicates if any
    df = df.drop_duplicates()
    
    # Handle categorical columns if they exist (e.g., using get_dummies)
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns
    if len(categorical_cols) > 0:
        print(f"\nEncoding categorical features: {list(categorical_cols)}")
        df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    else:
        print("\nNo categorical features to encode.")
    
    return df

def simple_linear_regression(X_train, X_test, y_train, y_test, feature_name):
    """Implement and evaluate simple linear regression."""
    print("\n" + "=" * 60)
    print(f"SIMPLE LINEAR REGRESSION (Feature: {feature_name})")
    print("=" * 60)
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"MAE: {mae:.4f}")
    print(f"MSE: {mse:.4f}")
    print(f"R²:  {r2:.4f}")
    
    # Visualization
    plt.figure(figsize=(8, 6))
    plt.scatter(X_test, y_test, color='blue', alpha=0.5, label='Actual')
    plt.plot(X_test, y_pred, color='red', linewidth=2, label='Regression Line')
    plt.title(f'Simple Linear Regression: {feature_name} vs Target')
    plt.xlabel(feature_name)
    plt.ylabel('Target')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig("output/simple_regression.png", dpi=300)
    plt.close()
    
    return {"MAE": mae, "MSE": mse, "R2": r2}

def multiple_linear_regression(X_train, X_test, y_train, y_test, feature_names):
    """Implement and evaluate multiple linear regression."""
    print("\n" + "=" * 60)
    print("MULTIPLE LINEAR REGRESSION")
    print("=" * 60)
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"MAE: {mae:.4f}")
    print(f"MSE: {mse:.4f}")
    print(f"R²:  {r2:.4f}")
    
    # Coefficient Interpretation
    print("\nCoefficient Interpretation:")
    print(f"Intercept: {model.intercept_:.4f}")
    coefficients = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': model.coef_
    }).sort_values(by='Coefficient', ascending=False)
    print(coefficients.to_string(index=False))
    
    # Visualization: Actual vs Predicted
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.5, color='green', label='Predictions')
    # Perfect prediction line
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], color='red', linestyle='--', label='Perfect Prediction')
    plt.title('Actual vs Predicted Values (Multiple Regression)')
    plt.xlabel('Actual Values')
    plt.ylabel('Predicted Values')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig("output/actual_vs_predicted.png", dpi=300)
    plt.close()
    
    # Visualization: Residual Plot
    residuals = y_test - y_pred
    plt.figure(figsize=(8, 6))
    plt.scatter(y_pred, residuals, alpha=0.5, color='purple')
    plt.axhline(y=0, color='red', linestyle='--')
    plt.title('Residual Plot (Multiple Regression)')
    plt.xlabel('Predicted Values')
    plt.ylabel('Residuals')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig("output/residual_plot.png", dpi=300)
    plt.close()
    
    return {"MAE": mae, "MSE": mse, "R2": r2}, coefficients

def check_multicollinearity(X):
    """Check for multicollinearity using VIF and Correlation Matrix."""
    print("\n" + "=" * 60)
    print("MULTICOLLINEARITY ANALYSIS")
    print("=" * 60)
    
    # Convert all boolean columns to integers so correlation matrix works properly
    X_numeric = X.copy()
    for col in X_numeric.columns:
        if X_numeric[col].dtype == 'bool':
            X_numeric[col] = X_numeric[col].astype(int)

    # Correlation Matrix Visualization
    corr_matrix = X_numeric.corr()
    
    plt.figure(figsize=(10, 8))
    plt.matshow(corr_matrix, fignum=1, cmap='coolwarm')
    plt.xticks(range(len(corr_matrix.columns)), corr_matrix.columns, rotation=90)
    plt.yticks(range(len(corr_matrix.columns)), corr_matrix.columns)
    plt.colorbar()
    plt.title('Correlation Matrix', pad=20)
    plt.tight_layout()
    plt.savefig("output/correlation_matrix.png", dpi=300)
    plt.close()
    
    # Variance Inflation Factor (VIF)
    vif_data = pd.DataFrame()
    # Add a constant term to calculate VIF correctly
    X_with_const = sm.add_constant(X_numeric)
    vif_data["Feature"] = X_with_const.columns
    
    # Only calculate VIF for columns that exist in X_with_const
    # astype(float) handles boolean issues in statsmodels
    vif_data["VIF"] = [variance_inflation_factor(X_with_const.astype(float).values, i) for i in range(X_with_const.shape[1])]
    
    # Remove the constant term from output
    vif_data = vif_data[vif_data['Feature'] != 'const'].sort_values(by="VIF", ascending=False)
    
    print("\nVariance Inflation Factor (VIF):")
    print(vif_data.to_string(index=False))

def print_model_comparison(simple_metrics, multiple_metrics):
    """Print a clean comparison table of the models."""
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    
    print(f"| {'Model':<26} | {'MAE':>10} | {'MSE':>10} | {'R²':>10} |")
    print(f"| {'-'*26} | {'-'*10} | {'-'*10} | {'-'*10} |")
    print(f"| {'Simple Linear Regression':<26} | {simple_metrics['MAE']:10.4f} | {simple_metrics['MSE']:10.4f} | {simple_metrics['R2']:10.4f} |")
    print(f"| {'Multiple Linear Regression':<26} | {multiple_metrics['MAE']:10.4f} | {multiple_metrics['MSE']:10.4f} | {multiple_metrics['R2']:10.4f} |")

def main():
    ensure_output_dir()
    filepath = "data/house_data.csv"
    
    if not os.path.exists(filepath):
        print(f"Error: Dataset not found at {filepath}")
        print("Please ensure the dataset is placed in the correct location.")
        return
        
    df = load_and_explore_data(filepath)
    df = preprocess_data(df)
    
    # Identify target and features
    target_col = None
    if 'price' in df.columns:
        target_col = 'price'
    elif 'MedHouseVal' in df.columns:
        target_col = 'MedHouseVal'
    else:
        target_col = df.columns[-1]
        
    print(f"\nUsing '{target_col}' as the target variable.")
    
    y = df[target_col]
    X = df.drop(columns=[target_col])
    
    # Select feature for Simple Linear Regression
    # We want a feature highly correlated with the target
    correlations = X.corrwith(y).abs().sort_values(ascending=False)
    best_single_feature = correlations.index[0]
    
    print(f"\nSelected '{best_single_feature}' for Simple Linear Regression due to highest absolute correlation ({correlations.iloc[0]:.4f}).")
    
    X_simple = X[[best_single_feature]]
    
    # Train/Test Split
    X_train_simple, X_test_simple, y_train, y_test = train_test_split(X_simple, y, test_size=0.2, random_state=42)
    X_train_multi, X_test_multi, _, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Run Simple Linear Regression
    simple_metrics = simple_linear_regression(X_train_simple, X_test_simple, y_train, y_test, best_single_feature)
    
    # Run Multiple Linear Regression
    multiple_metrics, coefficients = multiple_linear_regression(X_train_multi, X_test_multi, y_train, y_test, X.columns)
    
    # Check Multicollinearity
    check_multicollinearity(X)
    
    # Final Comparison
    print_model_comparison(simple_metrics, multiple_metrics)
    
    print("\nProject execution complete. Check the 'output' directory for visualizations.")

if __name__ == "__main__":
    main()
