#!/usr/bin/env python3
"""Demo: Churn Prediction"""

from src.model import ChurnPredictor
import numpy as np

print("=" * 60)
print("CHURN PREDICTION - DEMO")
print("=" * 60)

print("
1. Generating customer data...")
# 500 customers, 30 days of history, 10 features
X = np.random.randn(500, 30, 10)
y = np.random.randint(0, 2, 500)

print("
2. Training LSTM model...")
predictor = ChurnPredictor(input_dim=10)
predictor.train(X, y, epochs=20)

print("
3. Making predictions...")
test_customers = X[:10]
predictions = predictor.predict(test_customers)

print("
4. Sample Predictions:")
for i, pred in enumerate(predictions[:5]):
    churn_prob = pred[0]
    status = "HIGH RISK" if churn_prob > 0.5 else "LOW RISK"
    print(f"   Customer {i+1}: {churn_prob:.2%} churn probability - {status}")

print("
✅ Demo complete!")
