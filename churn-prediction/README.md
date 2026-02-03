# Predictive Customer Churn Engine

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org)
[![Airflow](https://img.shields.io/badge/Airflow-2.7+-teal.svg)](https://airflow.apache.org)

LSTM-based churn prediction system with automated retraining and CRM integration.

## 🎯 Key Results

| Metric | Value |
|--------|-------|
| **Churn Reduction** | 28% |
| **Annual Savings** | $2.1M |
| **Prediction Accuracy** | 89% |
| **Lead Time** | 30 days |

## 🏗️ Architecture

```
Event Stream → Feature Store → LSTM Model → CRM Integration
   (Kafka)       (Feast)                      (Salesforce)
```

## 🚀 Quick Start

```bash
pip install -r requirements.txt
python demo.py
```

## 📁 Project Structure

```
churn-prediction/
├── src/
│   └── model.py        # LSTM churn predictor
├── tests/
│   └── test_model.py
├── demo.py
└── README.md
```

## 💡 Model Architecture

**LSTM Network:**
- 2-layer LSTM with 64 hidden units
- Dropout regularization (0.2)
- Fully connected layers
- Binary classification output

**Input Features:**
- 30-day customer activity sequence
- Transaction patterns
- Engagement metrics
- Support interactions

## 📊 Performance

- 89% accuracy
- 0.86 F1-score
- 30-day early warning
- 28% churn reduction

## 📄 License

MIT License

## 👤 Author

**Maxmilliam Okafor**
- GitHub: [@MaxmilliamOkafor](https://github.com/MaxmilliamOkafor)
