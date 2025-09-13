# train_model.py
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor

# 1. Load dataset
df = pd.read_csv("/Users/rithwick/Desktop/HackCmu/13.csv")

# 2. Drop non-numeric columns ("Subject", "Student ID") + target
X = df.drop(columns=["Actual_Hrs", "Subject", "Student ID"])
y = df["Actual_Hrs"]

# 3. Ensure only numeric features remain
X = X.apply(pd.to_numeric, errors="coerce").fillna(0)

# 4. Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

# 5. Train Gradient Boosting model
model = GradientBoostingRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# 6. Save model
joblib.dump(model, "study_hours_model.pkl")
print("✅ Model trained & saved as study_hours_model.pkl")
print("Features used:", model.feature_names_in_)