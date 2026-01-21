"""
Synthetic Fraud Dataset Generator
Generates realistic e-commerce order data with fraud indicators
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

# Set seed for reproducibility
np.random.seed(42)
random.seed(42)

def generate_fraud_dataset(n_samples=500):
    """Generate synthetic fraud detection dataset"""
    
    # Define realistic data distributions
    countries = ['US', 'CA', 'GB', 'DE', 'FR', 'AU', 'IN', 'BR', 'MX', 'JP']
    country_weights = [0.40, 0.15, 0.10, 0.08, 0.07, 0.05, 0.05, 0.04, 0.03, 0.03]
    
    email_domains = ['gmail.com', 'yahoo.com', 'outlook.com', 'hotmail.com', 
                     'aol.com', 'protonmail.com', 'tempmail.com', 'guerrillamail.com']
    domain_fraud_risk = [0.02, 0.03, 0.02, 0.03, 0.04, 0.02, 0.85, 0.90]
    
    avs_results = ['Y', 'N', 'P', 'U']  # Y=Match, N=No Match, P=Partial, U=Unavailable
    cvv_results = ['M', 'N', 'P', 'U']  # M=Match, N=No Match, P=Not Processed, U=Unavailable
    
    data = []
    
    for i in range(n_samples):
        # Determine if this will be a fraudulent order (5% fraud rate)
        is_fraud = np.random.random() < 0.05
        
        # Generate order ID
        order_id = f"ORD{10000 + i}"
        
        # Generate email
        domain_idx = np.random.choice(len(email_domains), 
                                     p=[0.35, 0.25, 0.20, 0.10, 0.05, 0.03, 0.01, 0.01])
        if is_fraud:
            # Fraudsters more likely to use temporary emails
            domain_idx = np.random.choice(len(email_domains), 
                                         p=[0.10, 0.10, 0.10, 0.10, 0.05, 0.05, 0.25, 0.25])
        
        email_domain = email_domains[domain_idx]
        customer_email = f"customer{i}@{email_domain}"
        
        # Generate countries
        billing_country = np.random.choice(countries, p=country_weights)
        
        if is_fraud:
            # Fraudulent orders more likely to have mismatched countries
            if np.random.random() < 0.60:
                shipping_country = np.random.choice([c for c in countries if c != billing_country])
            else:
                shipping_country = billing_country
        else:
            # Legitimate orders mostly have matching countries
            if np.random.random() < 0.90:
                shipping_country = billing_country
            else:
                shipping_country = np.random.choice([c for c in countries if c != billing_country])
        
        # Generate order amount
        if is_fraud:
            # Fraudulent orders tend to be higher value
            amount = np.random.lognormal(mean=5.5, sigma=0.8)
        else:
            # Normal orders
            amount = np.random.lognormal(mean=4.2, sigma=0.9)
        amount = round(max(10, min(amount, 5000)), 2)
        
        # First time buyer
        if is_fraud:
            is_first_time = np.random.random() < 0.80  # Fraudsters usually first-time
        else:
            is_first_time = np.random.random() < 0.30  # 30% of legit are first-time
        
        # Payment verification results
        if is_fraud:
            # Fraudulent orders more likely to fail verification
            avs_result = np.random.choice(avs_results, p=[0.10, 0.50, 0.25, 0.15])
            cvv_result = np.random.choice(cvv_results, p=[0.15, 0.55, 0.20, 0.10])
        else:
            # Legitimate orders mostly pass verification
            avs_result = np.random.choice(avs_results, p=[0.85, 0.05, 0.05, 0.05])
            cvv_result = np.random.choice(cvv_results, p=[0.90, 0.03, 0.04, 0.03])
        
        # Number of orders in last 7 days (velocity check)
        if is_fraud:
            # Fraudsters may try multiple orders quickly
            num_orders_last_7_days = np.random.choice([0, 1, 2, 3, 4, 5, 6, 7, 8], 
                                                      p=[0.20, 0.15, 0.15, 0.15, 0.10, 0.10, 0.05, 0.05, 0.05])
        else:
            # Normal customers order less frequently
            num_orders_last_7_days = np.random.choice([0, 1, 2, 3, 4], 
                                                      p=[0.70, 0.20, 0.06, 0.03, 0.01])
        
        # IP country (additional feature)
        if is_fraud:
            # Fraudulent orders may have IP from different country
            if np.random.random() < 0.50:
                ip_country = np.random.choice([c for c in countries if c != billing_country])
            else:
                ip_country = billing_country
        else:
            if np.random.random() < 0.95:
                ip_country = billing_country
            else:
                ip_country = np.random.choice([c for c in countries if c != billing_country])
        
        # Device fingerprint match (returning customer)
        if is_first_time:
            device_match = False
        else:
            if is_fraud:
                device_match = np.random.random() < 0.20
            else:
                device_match = np.random.random() < 0.85
        
        # Time of order (fraudsters may order at unusual hours)
        if is_fraud:
            # Fraudsters more likely to order at unusual hours
            if np.random.random() < 0.3:
                hour = np.random.randint(0, 6)  # Late night/early morning
            else:
                hour = np.random.randint(6, 24)  # Normal hours
        else:
            # Normal customers mostly order during business hours
            if np.random.random() < 0.7:
                hour = np.random.randint(9, 22)  # Business hours
            else:
                hour = np.random.randint(0, 24)  # Any time

        
        # Chargeback flag (label)
        chargeback_flag = 1 if is_fraud else 0
        
        data.append({
            'order_id': order_id,
            'customer_email': customer_email,
            'billing_country': billing_country,
            'shipping_country': shipping_country,
            'ip_country': ip_country,
            'amount': amount,
            'is_first_time_buyer': is_first_time,
            'payment_avs_result': avs_result,
            'payment_cvv_result': cvv_result,
            'num_orders_last_7_days': num_orders_last_7_days,
            'device_fingerprint_match': device_match,
            'order_hour': hour,
            'chargeback_flag': chargeback_flag
        })
    
    df = pd.DataFrame(data)
    return df

if __name__ == "__main__":
    # Generate dataset
    print("Generating synthetic fraud detection dataset...")
    df = generate_fraud_dataset(n_samples=500)
    
    # Save to CSV
    output_file = 'fraud_orders_dataset.csv'
    df.to_csv(output_file, index=False)
    
    print(f"\n✓ Dataset generated successfully!")
    print(f"✓ Saved to: {output_file}")
    print(f"\nDataset Statistics:")
    print(f"  Total orders: {len(df)}")
    print(f"  Fraudulent orders: {df['chargeback_flag'].sum()} ({df['chargeback_flag'].mean()*100:.1f}%)")
    print(f"  Legitimate orders: {(1-df['chargeback_flag']).sum()} ({(1-df['chargeback_flag'].mean())*100:.1f}%)")
    print(f"\nFirst 5 rows:")
    print(df.head())
    print(f"\nColumn info:")
    print(df.info())
