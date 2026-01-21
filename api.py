"""
FastAPI Backend for Fraud Detection
Real-time fraud scoring API
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, EmailStr
import pandas as pd
import pickle
from typing import Optional
import uvicorn

# Import our fraud detection model
from fraud_detection_model import FraudDetectionModel

app = FastAPI(
    title="Fraud Detection API",
    description="Real-time fraud detection for e-commerce orders",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model at startup
fraud_model = FraudDetectionModel()

@app.on_event("startup")
async def load_model():
    """Load the trained model on startup"""
    try:
        fraud_model.load_model('fraud_model.pkl')
        print("✓ Model loaded successfully")
    except Exception as e:
        print(f"⚠️  Warning: Could not load model - {e}")
        print("   Please train the model first by running: python fraud_detection_model.py")


class OrderInput(BaseModel):
    """Input schema for order fraud check"""
    order_id: str
    customer_email: EmailStr
    billing_country: str
    shipping_country: str
    ip_country: str
    amount: float
    is_first_time_buyer: bool
    payment_avs_result: str  # Y, N, P, U
    payment_cvv_result: str  # M, N, P, U
    num_orders_last_7_days: int
    device_fingerprint_match: bool
    order_hour: int
    
    class Config:
        schema_extra = {
            "example": {
                "order_id": "ORD12345",
                "customer_email": "customer@example.com",
                "billing_country": "US",
                "shipping_country": "US",
                "ip_country": "US",
                "amount": 299.99,
                "is_first_time_buyer": False,
                "payment_avs_result": "Y",
                "payment_cvv_result": "M",
                "num_orders_last_7_days": 1,
                "device_fingerprint_match": True,
                "order_hour": 14
            }
        }


class FraudScore(BaseModel):
    """Output schema for fraud detection result"""
    order_id: str
    fraud_probability: float
    risk_level: str
    recommendation: str
    is_fraud: bool
    top_risk_factors: Optional[list] = None


@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "online",
        "service": "Fraud Detection API",
        "version": "1.0.0"
    }


@app.post("/predict", response_model=FraudScore)
async def predict_fraud(order: OrderInput):
    """
    Predict fraud probability for an order
    
    Returns:
        - fraud_probability: Score between 0 and 1
        - risk_level: LOW, MEDIUM, or HIGH
        - recommendation: Action to take
        - is_fraud: Boolean prediction
    """
    try:
        # Convert input to DataFrame
        order_df = pd.DataFrame([order.dict()])
        
        # Get prediction
        result = fraud_model.predict_fraud_score(order_df)
        
        # Identify top risk factors
        risk_factors = []
        
        if order.billing_country != order.shipping_country:
            risk_factors.append("Billing and shipping countries don't match")
        
        if order.billing_country != order.ip_country:
            risk_factors.append("IP country differs from billing country")
        
        if order.payment_avs_result != 'Y':
            risk_factors.append("AVS verification failed")
        
        if order.payment_cvv_result != 'M':
            risk_factors.append("CVV verification failed")
        
        if order.num_orders_last_7_days >= 3:
            risk_factors.append("High order velocity (3+ orders in 7 days)")
        
        if order.is_first_time_buyer and order.amount > 500:
            risk_factors.append("First-time buyer with high-value order")
        
        if not order.device_fingerprint_match and not order.is_first_time_buyer:
            risk_factors.append("Device fingerprint doesn't match previous orders")
        
        email_domain = order.customer_email.split('@')[1]
        if email_domain in ['tempmail.com', 'guerrillamail.com', 'throwaway.email']:
            risk_factors.append("Temporary/disposable email domain")
        
        if order.order_hour >= 0 and order.order_hour <= 5:
            risk_factors.append("Order placed during unusual hours (midnight-5am)")
        
        return FraudScore(
            order_id=order.order_id,
            fraud_probability=round(result['fraud_probability'], 4),
            risk_level=result['risk_level'],
            recommendation=result['recommendation'],
            is_fraud=result['is_fraud'],
            top_risk_factors=risk_factors[:5] if risk_factors else ["No major risk factors detected"]
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/batch-predict")
async def batch_predict(orders: list[OrderInput]):
    """
    Predict fraud for multiple orders at once
    
    Returns list of fraud scores
    """
    try:
        results = []
        for order in orders:
            result = await predict_fraud(order)
            results.append(result)
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")


@app.get("/model-info")
async def model_info():
    """Get information about the loaded model"""
    if fraud_model.model is None:
        return {
            "status": "No model loaded",
            "message": "Please train the model first"
        }
    
    return {
        "model_type": type(fraud_model.model).__name__,
        "num_features": len(fraud_model.feature_names) if fraud_model.feature_names else 0,
        "features": fraud_model.feature_names[:10] if fraud_model.feature_names else []
    }


if __name__ == "__main__":
    print("🚀 Starting Fraud Detection API...")
    print("📖 API Documentation: http://localhost:8000/docs")
    print("🔍 Health Check: http://localhost:8000/")
    
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
