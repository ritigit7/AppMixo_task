"""
Fraud Detection ML Model
Trains and evaluates multiple models for fraud detection
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns

class FraudDetectionModel:
    """Fraud detection model with feature engineering and multiple algorithms"""
    
    def __init__(self):
        self.label_encoders = {}
        self.model = None
        self.feature_names = None
        
    def engineer_features(self, df):
        """Create additional features from raw data"""
        df = df.copy()
        
        # Country mismatch features
        df['billing_shipping_mismatch'] = (df['billing_country'] != df['shipping_country']).astype(int)
        df['billing_ip_mismatch'] = (df['billing_country'] != df['ip_country']).astype(int)
        df['shipping_ip_mismatch'] = (df['shipping_country'] != df['ip_country']).astype(int)
        
        # Email domain risk
        risky_domains = ['tempmail.com', 'guerrillamail.com', 'throwaway.email']
        df['email_domain'] = df['customer_email'].str.split('@').str[1]
        df['risky_email_domain'] = df['email_domain'].isin(risky_domains).astype(int)
        
        # Payment verification failures
        df['avs_failed'] = (df['payment_avs_result'] != 'Y').astype(int)
        df['cvv_failed'] = (df['payment_cvv_result'] != 'M').astype(int)
        df['payment_verification_failures'] = df['avs_failed'] + df['cvv_failed']
        
        # High velocity flag
        df['high_velocity'] = (df['num_orders_last_7_days'] >= 3).astype(int)
        
        # Amount-based features
        df['amount_log'] = np.log1p(df['amount'])
        df['high_amount'] = (df['amount'] > df['amount'].quantile(0.90)).astype(int)
        
        # Risk score for unusual order time (late night/early morning)
        df['unusual_hour'] = ((df['order_hour'] >= 0) & (df['order_hour'] <= 5)).astype(int)
        
        # First-time buyer with high amount
        df['first_time_high_amount'] = (df['is_first_time_buyer'] & df['high_amount']).astype(int)
        
        # Device mismatch for returning customers
        df['device_mismatch'] = ((~df['is_first_time_buyer']) & (~df['device_fingerprint_match'])).astype(int)
        
        return df
    
    def prepare_features(self, df, fit=True):
        """Prepare features for model training"""
        df = self.engineer_features(df)
        
        # Select features for modeling
        categorical_features = ['billing_country', 'shipping_country', 'ip_country', 
                               'payment_avs_result', 'payment_cvv_result', 'email_domain']
        
        numerical_features = ['amount', 'amount_log', 'num_orders_last_7_days', 'order_hour',
                             'billing_shipping_mismatch', 'billing_ip_mismatch', 
                             'shipping_ip_mismatch', 'risky_email_domain', 'avs_failed',
                             'cvv_failed', 'payment_verification_failures', 'high_velocity',
                             'high_amount', 'unusual_hour', 'first_time_high_amount',
                             'device_mismatch']
        
        boolean_features = ['is_first_time_buyer', 'device_fingerprint_match']
        
        # Encode categorical features
        for col in categorical_features:
            if fit:
                le = LabelEncoder()
                df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            else:
                le = self.label_encoders[col]
                # Handle unseen categories
                df[f'{col}_encoded'] = df[col].astype(str).apply(
                    lambda x: le.transform([x])[0] if x in le.classes_ else -1
                )
        
        # Convert boolean to int
        for col in boolean_features:
            df[col] = df[col].astype(int)
        
        # Combine all features
        encoded_categorical = [f'{col}_encoded' for col in categorical_features]
        all_features = numerical_features + boolean_features + encoded_categorical
        
        self.feature_names = all_features
        
        return df[all_features]
    
    def train_random_forest(self, X_train, y_train):
        """Train Random Forest model"""
        print("\n🌲 Training Random Forest...")
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=10,
            min_samples_leaf=5,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        return model
    
    def train_xgboost(self, X_train, y_train):
        """Train XGBoost model"""
        print("\n🚀 Training XGBoost...")
        
        # Calculate scale_pos_weight for imbalanced data
        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
        
        model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            eval_metric='logloss'
        )
        model.fit(X_train, y_train)
        return model
    
    def train_isolation_forest(self, X_train):
        """Train Isolation Forest for anomaly detection"""
        print("\n🔍 Training Isolation Forest...")
        model = IsolationForest(
            contamination=0.05,  # Expected fraud rate
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train)
        return model
    
    def evaluate_model(self, model, X_test, y_test, model_name):
        """Evaluate model performance"""
        print(f"\n{'='*60}")
        print(f"📊 {model_name} Evaluation")
        print(f"{'='*60}")
        
        # Predictions
        if hasattr(model, 'predict_proba'):
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            y_pred = (y_pred_proba >= 0.5).astype(int)
        else:
            # Isolation Forest returns -1 for anomalies, 1 for normal
            y_pred_if = model.predict(X_test)
            y_pred = (y_pred_if == -1).astype(int)
            # Create pseudo-probabilities based on anomaly scores
            y_pred_proba = -model.score_samples(X_test)
            y_pred_proba = (y_pred_proba - y_pred_proba.min()) / (y_pred_proba.max() - y_pred_proba.min())
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Legitimate', 'Fraud']))
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        print("\nConfusion Matrix:")
        print(f"                Predicted Legit  Predicted Fraud")
        print(f"Actual Legit    {cm[0][0]:15d}  {cm[0][1]:15d}")
        print(f"Actual Fraud    {cm[1][0]:15d}  {cm[1][1]:15d}")
        
        # ROC AUC
        auc = roc_auc_score(y_test, y_pred_proba)
        print(f"\n🎯 ROC AUC Score: {auc:.4f}")
        
        return {
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'auc': auc,
            'confusion_matrix': cm
        }
    
    def get_feature_importance(self, model, top_n=15):
        """Get feature importance from trained model"""
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            feature_imp = pd.DataFrame({
                'feature': self.feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            return feature_imp.head(top_n)
        return None
    
    def predict_fraud_score(self, order_data):
        """Predict fraud score for a single order"""
        # Prepare features
        X = self.prepare_features(order_data, fit=False)
        
        # Get prediction
        fraud_prob = self.model.predict_proba(X)[0, 1]
        
        # Risk category
        if fraud_prob < 0.5:
            risk_level = "LOW"
            recommendation = "✅ APPROVE"
        elif fraud_prob < 0.8:
            risk_level = "MEDIUM"
            recommendation = "⚠️  ID VERIFICATION REQUIRED"
        else:
            risk_level = "HIGH"
            recommendation = "🚫 CANCEL ORDER"
        
        return {
            'fraud_probability': fraud_prob,
            'risk_level': risk_level,
            'recommendation': recommendation,
            'is_fraud': fraud_prob >= 0.5
        }
    
    def save_model(self, filepath='fraud_model.pkl'):
        """Save trained model"""
        model_data = {
            'model': self.model,
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"\n✓ Model saved to {filepath}")
    
    def load_model(self, filepath='fraud_model.pkl'):
        """Load trained model"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        self.model = model_data['model']
        self.label_encoders = model_data['label_encoders']
        self.feature_names = model_data['feature_names']
        print(f"\n✓ Model loaded from {filepath}")


def main():
    """Main training pipeline"""
    print("="*60)
    print("🔒 FRAUD DETECTION MODEL TRAINING")
    print("="*60)
    
    # Load data
    print("\n📂 Loading dataset...")
    df = pd.read_csv('fraud_orders_dataset.csv')
    print(f"✓ Loaded {len(df)} orders")
    print(f"  - Fraud: {df['chargeback_flag'].sum()} ({df['chargeback_flag'].mean()*100:.1f}%)")
    print(f"  - Legitimate: {(~df['chargeback_flag'].astype(bool)).sum()} ({(1-df['chargeback_flag'].mean())*100:.1f}%)")
    
    # Initialize model
    fraud_model = FraudDetectionModel()
    
    # Prepare features
    print("\n🔧 Engineering features...")
    X = fraud_model.prepare_features(df, fit=True)
    y = df['chargeback_flag']
    print(f"✓ Created {len(fraud_model.feature_names)} features")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n📊 Train/Test Split:")
    print(f"  - Training: {len(X_train)} orders")
    print(f"  - Testing: {len(X_test)} orders")
    
    # Train models
    models = {}
    
    # Random Forest
    rf_model = fraud_model.train_random_forest(X_train, y_train)
    models['Random Forest'] = rf_model
    fraud_model.model = rf_model
    rf_results = fraud_model.evaluate_model(rf_model, X_test, y_test, "Random Forest")
    
    # XGBoost
    xgb_model = fraud_model.train_xgboost(X_train, y_train)
    models['XGBoost'] = xgb_model
    fraud_model.model = xgb_model
    xgb_results = fraud_model.evaluate_model(xgb_model, X_test, y_test, "XGBoost")
    
    # Isolation Forest
    if_model = fraud_model.train_isolation_forest(X_train)
    models['Isolation Forest'] = if_model
    if_results = fraud_model.evaluate_model(if_model, X_test, y_test, "Isolation Forest")
    
    # Compare models
    print(f"\n{'='*60}")
    print("🏆 MODEL COMPARISON")
    print(f"{'='*60}")
    print(f"{'Model':<20} {'ROC AUC':>10}")
    print(f"{'-'*60}")
    print(f"{'Random Forest':<20} {rf_results['auc']:>10.4f}")
    print(f"{'XGBoost':<20} {xgb_results['auc']:>10.4f}")
    print(f"{'Isolation Forest':<20} {if_results['auc']:>10.4f}")
    
    # Select best model (XGBoost typically performs best)
    fraud_model.model = xgb_model
    
    # Feature importance
    print(f"\n{'='*60}")
    print("📈 TOP FEATURES (XGBoost)")
    print(f"{'='*60}")
    feature_imp = fraud_model.get_feature_importance(xgb_model, top_n=15)
    if feature_imp is not None:
        for idx, row in feature_imp.iterrows():
            print(f"{row['feature']:<40} {row['importance']:>8.4f}")
    
    # Save model
    fraud_model.save_model('fraud_model.pkl')
    
    print("\n" + "="*60)
    print("✅ TRAINING COMPLETE!")
    print("="*60)
    
    return fraud_model, models, (X_test, y_test)


if __name__ == "__main__":
    fraud_model, models, test_data = main()
