SMARTPHONE BATTERY DRAIN PREDICTION

Files:
- Battery_Drain_Prediction.ipynb: reproducible training notebook
- user_behavior_dataset.csv: dataset used for training
- battery_drain_model.joblib: trained model used by the website
- model_info.json: training and evaluation summary
- model_comparison.csv: comparison of the four tested models
- app.py and templates/index.html: local prediction website

TRAINING SUMMARY
Rows: 700
Train/test split: 80% / 20% (random_state=42)
Selected model: Gradient Boosting
Test R2: 0.9542
Test MAE: 143.79 mAh/day
Test RMSE: 168.64 mAh/day
10-fold CV R2: 0.9563 (± 0.0094)

RUN THE WEBSITE
1. Open Terminal in this folder.
2. Install packages: pip install -r requirements.txt
3. Start the website: python app.py
4. Open http://127.0.0.1:5001 in your browser.

When you run app.py, it trains Gradient Boosting locally from the included CSV using your Mac's installed scikit-learn version, then saves a local model file. This avoids model-file version compatibility errors.
To retrain it, run app.py again or open the notebook and select Run All.
