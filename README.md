# 🔒 Fraud Detection System

A complete AI/ML-based fraud detection system for e-commerce orders that assigns risk scores and provides actionable recommendations.

## 📋 Overview

This system uses machine learning to identify potentially fraudulent orders in real-time by analyzing:
- Geographic mismatches (billing, shipping, IP countries)
- Payment verification results (AVS, CVV)
- Customer behavior patterns (velocity, first-time buyers)
- Device fingerprinting
- Temporal patterns
- Email domain risk

## 🎯 Risk Scoring

Orders are assigned a fraud probability (0-1) and categorized into:
- **LOW RISK** (< 0.5): ✅ Approve automatically
- **MEDIUM RISK** (0.5-0.8): ⚠️ Require ID verification  
- **HIGH RISK** (> 0.8): 🚫 Cancel or reject

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate Dataset

```bash
python generate_data.py
```

This creates `fraud_orders_dataset.csv` with ~500 synthetic orders.

### 3. Train Models

```bash
python fraud_detection_model.py
```

This trains Random Forest, XGBoost, and Isolation Forest models, evaluates them, and saves the best model to `fraud_model.pkl`.

### 4. Run the Demo

#### Option A: Streamlit Web App (Recommended)

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

#### Option B: FastAPI Backend

```bash
python api.py
```

API docs available at http://localhost:8000/docs

#### Option C: Jupyter Notebook

```bash
jupyter notebook fraud_detection_demo.ipynb
```

## 📁 Project Structure

```
AppMixo_task/
├── generate_data.py              # Synthetic dataset generator
├── fraud_detection_model.py      # ML model training & evaluation
├── api.py                        # FastAPI backend service
├── app.py                        # Streamlit interactive demo
├── fraud_detection_demo.ipynb    # Jupyter notebook walkthrough
├── requirements.txt              # Python dependencies
├── README.md                     # This file
├── APPROACH.md                   # Detailed approach explanation
├── fraud_orders_dataset.csv      # Generated dataset (after running generate_data.py)
└── fraud_model.pkl               # Trained model (after running fraud_detection_model.py)
```

## 🧠 Machine Learning Models

### Models Implemented

1. **Random Forest Classifier**
   - Ensemble of decision trees
   - Good interpretability
   - Handles mixed feature types well

2. **XGBoost Classifier** (Primary)
   - Gradient boosting algorithm
   - Best performance
   - Handles class imbalance

3. **Isolation Forest**
   - Anomaly detection approach
   - Unsupervised learning
   - Good for outlier detection

### Feature Engineering

The system creates 30+ features including:
- Country mismatch indicators
- Payment verification failures
- Email domain risk scores
- Order velocity metrics
- Amount-based features
- Temporal risk indicators

## 📊 Model Performance

Expected metrics (on test set):
- **ROC AUC**: ~0.95+
- **Precision**: ~0.85+ (fraud class)
- **Recall**: ~0.90+ (fraud class)

## 🔌 API Usage

### Single Order Prediction

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "order_id": "ORD12345",
    "customer_email": "customer@example.com",
    "billing_country": "US",
    "shipping_country": "CA",
    "ip_country": "US",
    "amount": 599.99,
    "is_first_time_buyer": true,
    "payment_avs_result": "N",
    "payment_cvv_result": "N",
    "num_orders_last_7_days": 0,
    "device_fingerprint_match": false,
    "order_hour": 2
  }'
```

### Response

```json
{
  "order_id": "ORD12345",
  "fraud_probability": 0.8542,
  "risk_level": "HIGH",
  "recommendation": "🚫 CANCEL ORDER",
  "is_fraud": true,
  "top_risk_factors": [
    "Billing and shipping countries don't match",
    "AVS verification failed",
    "CVV verification failed",
    "Order placed during unusual hours (midnight-5am)"
  ]
}
```

## 📈 Dataset Features

The synthetic dataset includes:

| Feature | Description |
|---------|-------------|
| `order_id` | Unique order identifier |
| `customer_email` | Customer email address |
| `billing_country` | Billing address country |
| `shipping_country` | Shipping address country |
| `ip_country` | IP geolocation country |
| `amount` | Order amount in USD |
| `is_first_time_buyer` | First-time customer flag |
| `payment_avs_result` | Address Verification System result |
| `payment_cvv_result` | CVV verification result |
| `num_orders_last_7_days` | Order velocity metric |
| `device_fingerprint_match` | Device consistency flag |
| `order_hour` | Hour of day (0-23) |
| `chargeback_flag` | **Label**: 1=Fraud, 0=Legitimate |

## 🎓 Model Assumptions

1. **Fraud Rate**: ~3-5% of total orders (realistic for e-commerce)
2. **Geographic Mismatches**: Strong fraud indicators
3. **Payment Failures**: Correlate with fraudulent activity
4. **Velocity Patterns**: Multiple orders in short time = higher risk
5. **Temporary Emails**: High-risk domains indicate fraud
6. **Class Imbalance**: Handled via class weighting and SMOTE

## 🔍 Why XGBoost?

XGBoost was selected as the primary model because:
- **Superior Performance**: Highest ROC AUC and F1 scores
- **Handles Imbalance**: Built-in `scale_pos_weight` parameter
- **Feature Importance**: Provides interpretable feature rankings
- **Robust**: Handles missing values and mixed data types
- **Production-Ready**: Fast inference, scalable

## 📊 Top Features (by importance)

1. Payment verification failures
2. Country mismatches
3. Order amount (log-transformed)
4. Order velocity
5. Email domain risk
6. Device fingerprint mismatch
7. First-time buyer + high amount
8. Unusual order hours

## 🛠️ Technology Stack

- **ML Framework**: scikit-learn, XGBoost
- **Data Processing**: Pandas, NumPy
- **API**: FastAPI, Uvicorn
- **UI**: Streamlit
- **Visualization**: Plotly, Matplotlib, Seaborn
- **Notebook**: Jupyter

## 🚀 Future Enhancements

- Deep learning models (LSTM, Transformers)
- Graph-based fraud detection (network analysis)
- Real-time streaming with Kafka
- Model monitoring and drift detection
- A/B testing framework
- Automated retraining pipeline
- Integration with payment gateways

## 📝 License

This is a demo project for educational purposes.

## 👤 Author

Created for AppMixo AI/ML Profile Task

---

**Note**: This is a simplified prototype for demonstration purposes. A production system would require additional features like:
- Database integration
- User authentication
- Audit logging
- Model versioning
- A/B testing
- Monitoring dashboards
- Automated retraining
