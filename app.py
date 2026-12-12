from flask import Flask, render_template, request, jsonify
import pandas as pd
from pathlib import Path
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import joblib

app = Flask(__name__)
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "user_behavior_dataset.csv"
MODEL_PATH = ROOT / "battery_drain_model.joblib"

FEATURE_COLUMNS = [
    "App Usage Time (min/day)",
    "Screen On Time (hours/day)",
    "Number of Apps Installed",
    "Data Usage (MB/day)",
    "Age"
]
TARGET = "Battery Drain (mAh/day)"

# Train locally with the scikit-learn version installed on this Mac.
# This avoids loading a model file created under a different library version.
df = pd.read_csv(DATA_PATH)
X = df[FEATURE_COLUMNS].copy()
y = df[TARGET].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

model = GradientBoostingRegressor(
    n_estimators=200, learning_rate=0.05, max_depth=2, random_state=42
)
model.fit(X_train, y_train)

test_predictions = model.predict(X_test)
test_r2 = r2_score(y_test, test_predictions)
test_mae = mean_absolute_error(y_test, test_predictions)

# Refit on all available records for the website, then save a local copy.
model.fit(X, y)
joblib.dump(model, MODEL_PATH)

model_info = {
    "model_name": "Gradient Boosting",
    "rows": len(df),
    "test_r2": test_r2,
    "test_mae": test_mae
}

print("Model trained successfully from user_behavior_dataset.csv")
print(f"Test R2: {test_r2:.4f}")
print(f"Test MAE: {test_mae:.2f} mAh/day")

@app.route("/")
def home():
    return render_template("index.html", ready=True, info=model_info)

@app.route("/predict", methods=["POST"])
def predict():
    values = request.get_json(force=True)
    row = pd.DataFrame([{
        "App Usage Time (min/day)": float(values["app_time"]),
        "Screen On Time (hours/day)": float(values["screen_time"]),
        "Number of Apps Installed": float(values["n_apps"]),
        "Data Usage (MB/day)": float(values["data_usage"]),
        "Age": float(values["age"])
    }])
    prediction = float(model.predict(row)[0])
    return jsonify({"prediction": round(max(0, prediction), 1)})

@app.errorhandler(Exception)
def handle_prediction_error(error):
    app.logger.exception("Prediction request failed")
    return jsonify({"error": "Prediction failed. Check the VS Code terminal for details."}), 500

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=False)
