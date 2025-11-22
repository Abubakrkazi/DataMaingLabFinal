# -*- coding: utf-8 -*-
"""
LabFinal.py
VS Code এবং সাধারণ Python পরিবেশে রান করার জন্য
"""

# সাধারণ imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
import joblib
import gradio as gr

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# -----------------------------
# 1️⃣ Load dataset
# -----------------------------
df = pd.read_csv(r"D:\PHNLWD\DataMaing\Admission_Predict_5000.csv")
print(df.head())

# -----------------------------
# 2️⃣ Data inspection
# -----------------------------
print(df.info())
print("\n---\nMissing values per column:")
print(df.isnull().sum())
print("\n---\nDescribe:")
print(df.describe())

# -----------------------------
# 3️⃣ Data Visualization
# -----------------------------
plt.figure(figsize=(10,7))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation matrix")
plt.show()

plt.figure(figsize=(6,4))
sns.scatterplot(x="GRE Score", y="Chance of Admit ", data=df)
plt.title("GRE vs Chance of Admit")
plt.show()

plt.figure(figsize=(6,4))
sns.scatterplot(x="CGPA", y="Chance of Admit ", data=df)
plt.title("CGPA vs Chance of Admit")
plt.show()

# -----------------------------
# 4️⃣ Data cleaning
# -----------------------------
df.columns = [c.strip() for c in df.columns]
print("Columns:", df.columns.tolist())

# Fill missing values
for c in df.columns:
    if df[c].isnull().sum() > 0:
        if df[c].dtype in [np.float64, np.int64]:
            df[c].fillna(df[c].mean(), inplace=True)
        else:
            df[c].fillna(df[c].mode()[0], inplace=True)

print("Missing after fill:", df.isnull().sum().sum())

# -----------------------------
# 5️⃣ Features and target
# -----------------------------
target_col = "Chance of Admit"
if target_col not in df.columns:
    target_col = [c for c in df.columns if "Chance" in c][0]
    print("Detected target column:", target_col)

X = df.drop(columns=[target_col])
y = df[target_col]
print("X shape:", X.shape, "y shape:", y.shape)

# -----------------------------
# 6️⃣ Handle categorical & scale
# -----------------------------
for col in X.columns:
    if X[col].dtype == 'object':
        X = pd.get_dummies(X, columns=[col], drop_first=True)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Save scaler for later use in Gradio
joblib.dump(scaler, "scaler.pkl")

# -----------------------------
# 7️⃣ Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=RANDOM_STATE
)
print("Train:", X_train.shape, "Test:", X_test.shape)

# -----------------------------
# 8️⃣ Model training & evaluation
# -----------------------------
results = {}

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    return {"MSE": mse, "MAE": mae, "R2": r2}

# Linear Regression
linear_reg = LinearRegression()
linear_reg.fit(X_train, y_train)
results["Linear Regression"] = evaluate_model(linear_reg, X_test, y_test)

# Random Forest
rf_reg = RandomForestRegressor(random_state=RANDOM_STATE)
rf_reg.fit(X_train, y_train)
results["Random Forest"] = evaluate_model(rf_reg, X_test, y_test)

# Gradient Boosting
gb_reg = GradientBoostingRegressor(random_state=RANDOM_STATE)
gb_reg.fit(X_train, y_train)
results["Gradient Boosting"] = evaluate_model(gb_reg, X_test, y_test)

# XGBoost
xgb_reg = XGBRegressor(random_state=RANDOM_STATE, eval_metric='rmse', use_label_encoder=False)
xgb_reg.fit(X_train, y_train)
results["XGBoost"] = evaluate_model(xgb_reg, X_test, y_test)

# Save models in dict
models = {
    "Linear Regression": linear_reg,
    "Random Forest": rf_reg,
    "Gradient Boosting": gb_reg,
    "XGBoost": xgb_reg
}

results_df = pd.DataFrame(results).T
print(results_df.round(4))

# -----------------------------
# 9️⃣ Model comparison plot
# -----------------------------
plt.figure(figsize=(10, 6))
sns.barplot(x=results_df.index, y=results_df['R2'], palette='viridis')
plt.title('Model Comparison - R-squared Scores')
plt.xlabel('Model')
plt.ylabel('R-squared Score')
plt.ylim(0, 1.05)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# -----------------------------
# 10️⃣ Feature importance (XGBoost)
# -----------------------------
importances = xgb_reg.feature_importances_
feat_names = X.columns.tolist()
fi_df = pd.DataFrame({"feature": feat_names, "importance": importances})
fi_df = fi_df.sort_values("importance", ascending=False).head(15)

plt.figure(figsize=(8,6))
sns.barplot(x="importance", y="feature", data=fi_df)
plt.title("Top feature importances (XGBoost)")
plt.show()

# -----------------------------
# 11️⃣ Save best model
# -----------------------------
best_model = models["XGBoost"]
joblib.dump(best_model, "best_model_xgboost.pkl")
print("Best model (XGBoost) saved as best_model_xgboost.pkl")

# -----------------------------
# 12️⃣ Gradio UI
# -----------------------------
# Load saved model and scaler
loaded_model = joblib.load("best_model_xgboost.pkl")
scaler = joblib.load("scaler.pkl")

def predict_chance_of_admit(
    serial_no: int,
    gre_score: int,
    toefl_score: int,
    university_rating: int,
    sop: float,
    lor: float,
    cgpa: float,
    research: int
) -> str:
    input_data = pd.DataFrame([{
        'Serial No.': serial_no,
        'GRE Score': gre_score,
        'TOEFL Score': toefl_score,
        'University Rating': university_rating,
        'SOP': sop,
        'LOR': lor,
        'CGPA': cgpa,
        'Research': research
    }])

    # Ensure columns match training data
    input_data = input_data[X.columns]
    scaled_input = scaler.transform(input_data)
    prediction = loaded_model.predict(scaled_input)[0]
    final_prediction = 1 if prediction >= 0.5 else 0
    return str(final_prediction)

inputs = [
    gr.Slider(minimum=1, maximum=5000, value=1, step=1, label='Serial No.'),
    gr.Slider(minimum=290, maximum=340, value=310, step=1, label='GRE Score'),
    gr.Slider(minimum=92, maximum=120, value=105, step=1, label='TOEFL Score'),
    gr.Slider(minimum=1, maximum=5, value=3, step=1, label='University Rating'),
    gr.Slider(minimum=1.0, maximum=5.0, value=3.0, step=0.5, label='SOP'),
    gr.Slider(minimum=1.0, maximum=5.0, value=3.0, step=0.5, label='LOR'),
    gr.Slider(minimum=6.8, maximum=9.9, value=8.0, step=0.01, label='CGPA'),
    gr.Radio([0, 1], value=0, label='Research (0=No, 1=Yes)')
]

output = gr.Textbox(label='Chance of Admit')

gradio_interface = gr.Interface(
    fn=predict_chance_of_admit,
    inputs=inputs,
    outputs=output,
    title='Graduate Admission Chance Predictor',
    description='Enter the applicant\'s details to predict their chance of admission.'
)

# Launch Gradio interface (VS Code / Browser compatible)
gradio_interface.launch(share=True)
