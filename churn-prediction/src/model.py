"""
Customer Churn Prediction with LSTM
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from typing import Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ChurnLSTM(nn.Module):
    """LSTM model for customer churn prediction"""
    
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 2):
        super(ChurnLSTM, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_dim, 
            hidden_dim, 
            num_layers, 
            batch_first=True,
            dropout=0.2
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_output = lstm_out[:, -1, :]
        return self.fc(last_output)


class ChurnPredictor:
    """Customer churn prediction system"""
    
    def __init__(self, input_dim: int, sequence_length: int = 30):
        self.input_dim = input_dim
        self.sequence_length = sequence_length
        self.model = ChurnLSTM(input_dim)
        self.is_trained = False
    
    def train(self, X, y, epochs=50, batch_size=32):
        """Train the LSTM model"""
        logger.info("Training churn prediction model...")
        
        criterion = nn.BCELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        
        X_tensor = torch.FloatTensor(X)
        y_tensor = torch.FloatTensor(y).reshape(-1, 1)
        
        self.model.train()
        for epoch in range(epochs):
            total_loss = 0
            for i in range(0, len(X_tensor), batch_size):
                batch_X = X_tensor[i:i+batch_size]
                batch_y = y_tensor[i:i+batch_size]
                
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            if (epoch + 1) % 10 == 0:
                avg_loss = total_loss / (len(X_tensor) / batch_size)
                logger.info(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
        
        self.is_trained = True
        logger.info("Training complete!")
    
    def predict(self, X):
        """Predict churn probability"""
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X)
            predictions = self.model(X_tensor)
        return predictions.numpy()


if __name__ == "__main__":
    # Demo
    print("Churn Prediction Demo")
    X = np.random.randn(1000, 30, 10)  # 1000 customers, 30 days, 10 features
    y = np.random.randint(0, 2, 1000)
    
    predictor = ChurnPredictor(input_dim=10)
    predictor.train(X, y, epochs=20)
    
    predictions = predictor.predict(X[:10])
    print(f"Sample predictions: {predictions.flatten()[:5]}")
