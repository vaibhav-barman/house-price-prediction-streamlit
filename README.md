# Linear Regression – House Price Prediction

## Overview
This project demonstrates a complete machine learning pipeline for predicting house prices using both Simple and Multiple Linear Regression. It includes data loading, exploration, preprocessing, model training, evaluation, and visualizations, fulfilling standard requirements for a beginner-to-intermediate data science assignment.

## Objectives
* Perform Exploratory Data Analysis (EDA) on a housing dataset.
* Implement Simple Linear Regression using a single highly correlated feature.
* Implement Multiple Linear Regression using multiple features.
* Evaluate regression models using MAE, MSE, and R² scores.
* Interpret model coefficients and detect multicollinearity using VIF.
* Visualize the regression line, actual vs. predicted values, residuals, and correlations.

## Dataset
* **Source:** California Housing Dataset (fetched via Scikit-Learn)
* **Number of rows and columns:** 20640 rows, 9 columns
* **Target variable:** `price` (Median House Value)
* **Main features used:** `MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude`
* **Preprocessing:** The dataset was loaded, checked for duplicates and nulls (none were found). No categorical features were present in this specific version, so no one-hot encoding was necessary. The target variable `MedHouseVal` was renamed to `price` for clarity.

## Technologies Used
* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-learn
* Statsmodels

## Project Structure
```
linear-regression-task/
│
├── data/
│   └── house_data.csv
│
├── output/
│   ├── simple_regression.png
│   ├── actual_vs_predicted.png
│   ├── residual_plot.png
│   └── correlation_matrix.png
│
├── linear_regression.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Methodology
1. **Data Loading:** The `fetch_california_housing` dataset was saved to CSV and loaded using Pandas.
2. **Data Exploration:** Descriptive statistics, null value checks, data types, and dataframe shape were analyzed using `.describe()`, `.info()`, and `.isnull().sum()`.
3. **Preprocessing:** Target variable isolation (`price`) and basic cleaning. 
4. **Train-Test Split:** `train_test_split` with `test_size=0.2` and `random_state=42` to ensure reproducible results.
5. **Simple Linear Regression:** `MedInc` (Median Income) was selected as the sole predictor because it showed the highest absolute correlation (0.6881) with the target variable `price`. 
6. **Multiple Linear Regression:** All available features were used to build a multiple regression model to see the combined effect on house prices.
7. **Evaluation:** Both models were evaluated using MAE, MSE, and R² metrics.
8. **Multicollinearity Analysis:** Checked feature correlation visually and mathematically using Variance Inflation Factor (VIF).
9. **Visualization:** Scatter plots and residual plots were created to visually inspect model performance.

## Evaluation Metrics

### MAE (Mean Absolute Error)
MAE measures the average magnitude of the errors in a set of predictions, without considering their direction. It is the average over the test sample of the absolute differences between prediction and actual observation. A lower MAE means the model is generally closer to the actual values.

### MSE (Mean Squared Error)
MSE measures the average of the squares of the errors. Because the errors are squared before they are averaged, the MSE gives a relatively high weight to large errors. This means MSE is useful when large errors are particularly undesirable. Lower is better.

### R² (R-Squared / Coefficient of Determination)
R² represents the proportion of the variance for a dependent variable that's explained by an independent variable or variables. An R² of 1 indicates that the regression predictions perfectly fit the data. It should not be described simply as "accuracy," because accuracy typically refers to classification tasks (percentage of correct classes). Instead, R² is a measure of goodness-of-fit for continuous data.

## Results

| Model                      |        MAE |        MSE |         R² |
| -------------------------- | ---------- | ---------- | ---------- |
| Simple Linear Regression   |     0.6299 |     0.7091 |     0.4589 |
| Multiple Linear Regression |     0.5332 |     0.5559 |     0.5758 |

**Interpretation:** The Multiple Linear Regression model outperforms the Simple Linear Regression model across all metrics. It achieves a lower MAE and MSE, and a higher R², indicating that including additional features (like HouseAge, AveRooms, etc.) provides a better explanation of the variance in house prices compared to relying solely on Median Income.

## Coefficient Interpretation
The multiple linear regression model yielded an intercept of `-37.0233`.

Key coefficients from the model:
* **AveBedrms (0.7831):** Keeping the other variables constant, a one-unit increase in average bedrooms is associated with an estimated increase of ~0.78 units in the predicted house price.
* **MedInc (0.4487):** Keeping the other variables constant, a one-unit increase in median income is associated with an estimated increase of ~0.45 units in the predicted price.
* **AveRooms (-0.1233):** Keeping the other variables constant, a one-unit increase in average rooms is associated with an estimated decrease of ~0.12 units in the predicted price (likely due to the interaction and multicollinearity with AveBedrms).

*Note: Coefficients represent statistical associations and do not prove causation.*

## Multicollinearity
Multicollinearity occurs when independent variables in a regression model are correlated. High multicollinearity can make it difficult to determine the individual effect of each feature.

**VIF Findings from the dataset:**
* `Latitude` (9.30) and `Longitude` (8.96) show high VIF. This is expected because geographical coordinates are inherently correlated (homes in California follow a geographical trend).
* `AveRooms` (8.34) and `AveBedrms` (6.99) also show moderate to high VIF. Homes with more rooms generally have more bedrooms.
While VIF > 5 is often considered a rule of thumb for problematic multicollinearity, it does not necessarily ruin predictive power, but it does mean interpreting the individual coefficients for these specific features must be done cautiously.

## Visualizations

### Simple Linear Regression
![Simple Regression](output/simple_regression.png)

### Actual vs Predicted
![Actual vs Predicted](output/actual_vs_predicted.png)

### Residual Plot
![Residual Plot](output/residual_plot.png)

### Correlation Matrix
![Correlation Matrix](output/correlation_matrix.png)

## Linear Regression Assumptions
Linear regression relies on several key assumptions. Violations can affect coefficient interpretation, statistical inference, or predictive performance depending on the severity of the violation.
1. **Linearity:** The relationship between the predictors and the target variable is linear.
2. **Independence:** Observations are independent of each other (no autocorrelation in residuals).
3. **Homoscedasticity:** The variance of residual errors is constant across all levels of the independent variables.
4. **Normality:** For classical statistical inference (like p-values and confidence intervals), the residuals should be approximately normally distributed.
5. **No severe multicollinearity:** Predictors should not be perfectly or highly correlated with one another.

## Interview Questions

**1. What assumptions does linear regression make?**
Linear regression assumes linearity (the relationship between X and y is linear), independence of errors, homoscedasticity (constant variance of residuals), normality of residuals, and little-to-no multicollinearity among predictors.

**2. How do you interpret the coefficients?**
A coefficient represents the estimated change in the target variable for a one-unit change in the corresponding predictor, assuming all other predictors in the model are held constant.

**3. What is R² score and its significance?**
R² (Coefficient of Determination) measures the proportion of variance in the dependent variable that can be explained by the independent variables. It gives a sense of the goodness of fit of the model, but it shouldn't be confused with classification "accuracy".

**4. When would you prefer MSE over MAE?**
You would prefer Mean Squared Error (MSE) over Mean Absolute Error (MAE) when you want to penalize large errors more heavily. Because MSE squares the errors before averaging them, outliers or predictions that are wildly off have a much larger impact on the final metric than they do in MAE.

**5. How do you detect multicollinearity?**
You can detect multicollinearity by looking at a correlation matrix (checking for high absolute correlation values between predictors) or by calculating the Variance Inflation Factor (VIF). A VIF generally above 5 or 10 suggests problematic multicollinearity.

**6. What is the difference between simple and multiple regression?**
Simple linear regression uses only one independent variable to predict a target variable (forming a straight line in 2D space), whereas multiple linear regression uses two or more independent variables to predict the target variable (forming a hyperplane in multi-dimensional space).

**7. Can linear regression be used for classification?**
Technically yes, if a threshold is applied, but it is not recommended. Linear regression predicts continuous values and is sensitive to outliers, which can skew the decision boundary. For classification tasks (predicting discrete classes), Logistic Regression is much better suited because it outputs probabilities bounded between 0 and 1.

**8. What happens if you violate regression assumptions?**
Violating assumptions can lead to unreliable models. For instance, if the relationship isn't linear, predictions will be poor. If multicollinearity exists, the coefficients become unstable and hard to interpret. If homoscedasticity is violated, confidence intervals for the coefficients may be too wide or too narrow, making statistical tests invalid.

## How to Run

1. Create a virtual environment:
   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate
   
   # macOS/Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the Streamlit web app:
   ```bash
   streamlit run app.py
   ```
   
   Alternatively, you can run the terminal script version:
   ```bash
   python linear_regression.py
   ```

## Results / Conclusion
The multiple linear regression model successfully predicted housing prices with an R² of ~0.58. This shows that the selected features account for roughly 58% of the variance in the target variable. The improvement from the simple linear model to the multiple regression model highlights the benefit of incorporating multiple predictive factors. However, the residual plot suggests that there is still unexplained variance and potential non-linear relationships, meaning linear regression alone might be too simple to fully capture the complexity of the housing market.

## Future Improvements
* **Feature Engineering:** Combine `AveRooms` and `AveBedrms` or transform geographical coordinates.
* **Non-linear Models:** Explore Decision Trees, Random Forests, or Gradient Boosting which handle non-linear data better.
* **Regularization:** Apply Ridge or Lasso regression to penalize large coefficients and handle multicollinearity.
* **Cross-validation:** Implement k-fold cross-validation to ensure the model generalizes well to unseen data.
* **Better Residual Diagnostics:** Use statistical tests to rigorously test homoscedasticity.
