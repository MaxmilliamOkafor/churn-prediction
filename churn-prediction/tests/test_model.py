import pytest
import numpy as np
from src.model import ChurnPredictor

def test_churn_prediction():
    X = np.random.randn(100, 30, 10)
    y = np.random.randint(0, 2, 100)
    
    predictor = ChurnPredictor(input_dim=10)
    predictor.train(X, y, epochs=5)
    
    predictions = predictor.predict(X[:10])
    assert len(predictions) == 10
