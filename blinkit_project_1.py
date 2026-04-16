import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, confusion_matrix, classification_report
df = pd.read_csv("blinkit_marketing_performance.csv")
# MODULE 1: Data LOADING AND CLEANING

# Preview
print(df.head())

# Basic info
print(df.info())

# Statistical summary (showing only numeric columns)
print(df.describe())
# Check missing values
print(df.isnull().sum())

# Fill missing values (example)
df.fillna(df.mean(numeric_only=True), inplace=True)

# Remove duplicates
df.drop_duplicates(inplace=True)
# MODULE 2: EXPLORATORY DATA ANALYSIS (EDA)
plt.figure(figsize=(12,10))
df.hist(figsize=(12,10))
plt.tight_layout()
plt.savefig('blinkit_histograms.png', dpi=150, bbox_inches='tight')
plt.close()

plt.figure(figsize=(10,6))
sns.boxplot(data=df.select_dtypes(include=[np.number]))
plt.xticks(rotation=90)
plt.savefig('blinkit_boxplots.png', dpi=150, bbox_inches='tight')
plt.close()

plt.figure(figsize=(10,8))
numeric_df = df.select_dtypes(include=[np.number])
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.savefig('blinkit_correlation.png', dpi=150, bbox_inches='tight')
plt.close()

plt.figure(figsize=(8,6))
sns.scatterplot(x='spend', y='revenue_generated', data=df, alpha=0.6)
plt.title('Marketing Spend vs Revenue Generated')
plt.xlabel('Marketing Spend ($)')
plt.ylabel('Revenue Generated ($)')
plt.savefig('blinkit_scatter.png', dpi=150, bbox_inches='tight')
plt.close()

# Pairplot for numeric columns only (sample to avoid memory issues)
numeric_cols = df.select_dtypes(include=[np.number]).columns[:5]  # First 5 numeric columns
if len(numeric_cols) > 1:
    sns.pairplot(df[numeric_cols].sample(1000, random_state=42))  # Sample for performance
    plt.savefig('blinkit_pairplot.png', dpi=150, bbox_inches='tight')
    plt.close()

print("✅ All plots saved as PNG files in the current directory")

# MODULE 3: MACHINE LEARNING MODELS
# Feature Engineering and Train-Test Split

X = df[['spend', 'impressions', 'clicks', 'conversions']]
y_reg = df['revenue_generated']  

# For classification, let's create a binary target: High ROAS vs Low ROAS
df['high_roas'] = (df['roas'] > df['roas'].median()).astype(int)
y_cls = df['high_roas']  # 1 for high ROAS campaigns, 0 for low

# Train-test split for regression
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)

# Train-test split for classification (using same X)
X_train_cls, X_test_cls, y_train_cls, y_test_cls = train_test_split(
    X, y_cls, test_size=0.2, random_state=42
)

# LINEAR REGRESSION MODEL
print("\n" + "="*50)
print("LINEAR REGRESSION: Predicting Revenue from Marketing Metrics")
print("="*50)

lr = LinearRegression()
lr.fit(X_train_reg, y_train_reg)
y_pred_reg = lr.predict(X_test_reg)

# Evaluation
print(f"R² Score: {r2_score(y_test_reg, y_pred_reg):.4f}")
print(f"MSE: {mean_squared_error(y_test_reg, y_pred_reg):.2f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test_reg, y_pred_reg)):.2f}")

# Plot predictions vs actual
plt.figure(figsize=(8, 6))
plt.scatter(y_test_reg, y_pred_reg, alpha=0.6, color='blue')
plt.plot([y_test_reg.min(), y_test_reg.max()], [y_test_reg.min(), y_test_reg.max()],
         'r--', linewidth=2, label='Perfect Prediction')
plt.xlabel("Actual Revenue")
plt.ylabel("Predicted Revenue")
plt.title("Linear Regression: Actual vs Predicted Revenue")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('blinkit_regression_results.png', dpi=150, bbox_inches='tight')
plt.close()

print("✅ Regression results saved as 'blinkit_regression_results.png'")

# LOGISTIC REGRESSION MODEL
print("\n" + "="*50)
print("LOGISTIC REGRESSION: Predicting High ROAS Campaigns")
print("="*50)

log_reg = LogisticRegression(random_state=42, max_iter=1000)
log_reg.fit(X_train_cls, y_train_cls)
y_pred_cls = log_reg.predict(X_test_cls)
y_pred_proba = log_reg.predict_proba(X_test_cls)[:, 1]

# Evaluation
print(f"Accuracy: {accuracy_score(y_test_cls, y_pred_cls):.4f}")
print("\nClassification Report:")
print(classification_report(y_test_cls, y_pred_cls))

# Confusion Matrix
cm = confusion_matrix(y_test_cls, y_pred_cls)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Low ROAS', 'High ROAS'],
            yticklabels=['Low ROAS', 'High ROAS'])
plt.title('Confusion Matrix: ROAS Classification')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.savefig('blinkit_classification_confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close()

print("✅ Classification results saved as 'blinkit_classification_confusion_matrix.png'")
print("\n🎉 Machine Learning analysis complete!")

# MODULE 4: ADVANCED MODELING WITH FEATURE SCALING
print("\n" + "="*60)
print("ADVANCED MODELING: Comparing Scaled vs Unscaled Features")
print("="*60)

from sklearn.preprocessing import StandardScaler

# Create scaled versions of features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split scaled data
X_train_reg_scaled, X_test_reg_scaled, _, _ = train_test_split(
    X_scaled, y_reg, test_size=0.2, random_state=42
)
X_train_cls_scaled, X_test_cls_scaled, _, _ = train_test_split(
    X_scaled, y_cls, test_size=0.2, random_state=42
)

# LINEAR REGRESSION WITH SCALED FEATURES
print("\n--- Linear Regression with Scaled Features ---")
lr_scaled = LinearRegression()
lr_scaled.fit(X_train_reg_scaled, y_train_reg)
y_pred_reg_scaled = lr_scaled.predict(X_test_reg_scaled)

print(f"R² Score (Scaled): {r2_score(y_test_reg, y_pred_reg_scaled):.4f}")
print(f"MSE (Scaled): {mean_squared_error(y_test_reg, y_pred_reg_scaled):.2f}")
print(f"RMSE (Scaled): {np.sqrt(mean_squared_error(y_test_reg, y_pred_reg_scaled)):.2f}")

# Compare with original
print(f"\nImprovement from scaling:")
print(f"R² Change: {r2_score(y_test_reg, y_pred_reg_scaled) - r2_score(y_test_reg, y_pred_reg):+.4f}")

# LOGISTIC REGRESSION WITH SCALED FEATURES
print("\n--- Logistic Regression with Scaled Features ---")
log_reg_scaled = LogisticRegression(random_state=42, max_iter=1000)
log_reg_scaled.fit(X_train_cls_scaled, y_train_cls)
y_pred_cls_scaled = log_reg_scaled.predict(X_test_cls_scaled)

print(f"Accuracy (Scaled): {accuracy_score(y_test_cls, y_pred_cls_scaled):.4f}")
print("\nClassification Report (Scaled):")
print(classification_report(y_test_cls, y_pred_cls_scaled))

# Compare with original
print(f"\nImprovement from scaling:")
print(f"Accuracy Change: {accuracy_score(y_test_cls, y_pred_cls_scaled) - accuracy_score(y_test_cls, y_pred_cls):+.4f}")

# FEATURE IMPORTANCE ANALYSIS
print("\n--- Feature Importance Analysis ---")

# For regression (coefficients)
reg_coef = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': lr_scaled.coef_
})
reg_coef['Abs_Coefficient'] = reg_coef['Coefficient'].abs()
reg_coef = reg_coef.sort_values('Abs_Coefficient', ascending=False)

print("Linear Regression Feature Importance:")
for _, row in reg_coef.iterrows():
    print(f"  {row['Feature']}: {row['Coefficient']:+.4f}")

# For classification (coefficients)
cls_coef = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': log_reg_scaled.coef_[0]
})
cls_coef['Abs_Coefficient'] = cls_coef['Coefficient'].abs()
cls_coef = cls_coef.sort_values('Abs_Coefficient', ascending=False)

print("\nLogistic Regression Feature Importance:")
for _, row in cls_coef.iterrows():
    print(f"  {row['Feature']}: {row['Coefficient']:+.4f}")

print("\n🎉 Advanced modeling with feature scaling complete!")

