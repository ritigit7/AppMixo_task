"""
Streamlit Interactive Demo for Fraud Detection
User-friendly interface for testing fraud detection
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from fraud_detection_model import FraudDetectionModel
import pickle

# Page config
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🔒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .risk-high {
        background-color: #ff4444;
        color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        font-size: 1.5rem;
        font-weight: bold;
        text-align: center;
    }
    .risk-medium {
        background-color: #ffaa00;
        color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        font-size: 1.5rem;
        font-weight: bold;
        text-align: center;
    }
    .risk-low {
        background-color: #00cc66;
        color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        font-size: 1.5rem;
        font-weight: bold;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    """Load the trained fraud detection model"""
    try:
        fraud_model = FraudDetectionModel()
        fraud_model.load_model('fraud_model.pkl')
        return fraud_model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.info("Please train the model first by running: python fraud_detection_model.py")
        return None

@st.cache_data
def load_dataset():
    """Load the fraud dataset for analysis"""
    try:
        return pd.read_csv('fraud_orders_dataset.csv')
    except:
        return None

def create_gauge_chart(value, title):
    """Create a gauge chart for fraud probability"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title, 'font': {'size': 24}},
        delta={'reference': 50, 'increasing': {'color': "red"}},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "darkblue"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 50], 'color': '#00cc66'},
                {'range': [50, 80], 'color': '#ffaa00'},
                {'range': [80, 100], 'color': '#ff4444'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 80
            }
        }
    ))
    
    fig.update_layout(
        height=300,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    
    return fig

def main():
    """Main Streamlit application"""
    
    # Header
    st.markdown('<div class="main-header">🔒 Fraud Detection System</div>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Load model
    fraud_model = load_model()
    
    if fraud_model is None:
        st.stop()
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Select Page", [
        "🔍 Single Order Check", 
        "📤 Batch CSV Upload", 
        "📊 Dataset Analysis", 
        "ℹ️ About"
    ])
    
    if page == "🔍 Single Order Check":
        show_single_order_page(fraud_model)
    elif page == "📤 Batch CSV Upload":
        show_csv_upload_page(fraud_model)
    elif page == "📊 Dataset Analysis":
        show_dataset_analysis_page(fraud_model)
    else:
        show_about_page()

def show_single_order_page(fraud_model):
    """Page for checking a single order"""
    st.header("Check Order for Fraud")
    st.write("Enter order details below to get a real-time fraud risk assessment")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Order Information")
        order_id = st.text_input("Order ID", value="ORD12345")
        customer_email = st.text_input("Customer Email", value="customer@example.com")
        amount = st.number_input("Order Amount ($)", min_value=0.0, value=299.99, step=10.0)
        order_hour = st.slider("Order Hour (24h format)", 0, 23, 14)
        
        st.subheader("Customer Profile")
        is_first_time = st.checkbox("First-time buyer", value=False)
        num_orders = st.number_input("Orders in last 7 days", min_value=0, max_value=20, value=1)
        device_match = st.checkbox("Device fingerprint matches", value=True)
    
    with col2:
        st.subheader("Geographic Information")
        countries = ['US', 'CA', 'GB', 'DE', 'FR', 'AU', 'IN', 'BR', 'MX', 'JP']
        billing_country = st.selectbox("Billing Country", countries, index=0)
        shipping_country = st.selectbox("Shipping Country", countries, index=0)
        ip_country = st.selectbox("IP Country", countries, index=0)
        
        st.subheader("Payment Verification")
        avs_result = st.selectbox("AVS Result", ['Y', 'N', 'P', 'U'], index=0,
                                 help="Y=Match, N=No Match, P=Partial, U=Unavailable")
        cvv_result = st.selectbox("CVV Result", ['M', 'N', 'P', 'U'], index=0,
                                 help="M=Match, N=No Match, P=Not Processed, U=Unavailable")
    
    # Predict button
    if st.button("🔍 Check for Fraud", type="primary", use_container_width=True):
        # Create order dataframe
        order_data = pd.DataFrame([{
            'order_id': order_id,
            'customer_email': customer_email,
            'billing_country': billing_country,
            'shipping_country': shipping_country,
            'ip_country': ip_country,
            'amount': amount,
            'is_first_time_buyer': is_first_time,
            'payment_avs_result': avs_result,
            'payment_cvv_result': cvv_result,
            'num_orders_last_7_days': num_orders,
            'device_fingerprint_match': device_match,
            'order_hour': order_hour,
            'chargeback_flag': 0  # Placeholder
        }])
        
        # Get prediction
        result = fraud_model.predict_fraud_score(order_data)
        
        st.markdown("---")
        st.header("Fraud Risk Assessment")
        
        # Display gauge
        col1, col2 = st.columns([1, 1])
        
        with col1:
            fig = create_gauge_chart(result['fraud_probability'], "Fraud Probability")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.metric("Fraud Probability", f"{result['fraud_probability']*100:.2f}%")
            st.metric("Risk Level", result['risk_level'])
            
            # Display recommendation with color
            if result['risk_level'] == 'HIGH':
                st.markdown(f'<div class="risk-high">{result["recommendation"]}</div>', unsafe_allow_html=True)
            elif result['risk_level'] == 'MEDIUM':
                st.markdown(f'<div class="risk-medium">{result["recommendation"]}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="risk-low">{result["recommendation"]}</div>', unsafe_allow_html=True)
        
        # Risk factors
        st.subheader("Risk Factors Detected")
        risk_factors = []
        
        if billing_country != shipping_country:
            risk_factors.append("⚠️ Billing and shipping countries don't match")
        if billing_country != ip_country:
            risk_factors.append("⚠️ IP country differs from billing country")
        if avs_result != 'Y':
            risk_factors.append("⚠️ AVS verification failed")
        if cvv_result != 'M':
            risk_factors.append("⚠️ CVV verification failed")
        if num_orders >= 3:
            risk_factors.append("⚠️ High order velocity (3+ orders in 7 days)")
        if is_first_time and amount > 500:
            risk_factors.append("⚠️ First-time buyer with high-value order")
        if not device_match and not is_first_time:
            risk_factors.append("⚠️ Device fingerprint doesn't match previous orders")
        if order_hour >= 0 and order_hour <= 5:
            risk_factors.append("⚠️ Order placed during unusual hours")
        
        if risk_factors:
            for factor in risk_factors:
                st.write(factor)
        else:
            st.success("✅ No major risk factors detected")

def show_dataset_analysis_page(fraud_model):
    """Page for analyzing the dataset"""
    st.header("Dataset Analysis")
    
    df = load_dataset()
    
    if df is None:
        st.warning("Dataset not found. Please generate it first by running: python generate_data.py")
        return
    
    # Overview metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Orders", len(df))
    with col2:
        fraud_count = df['chargeback_flag'].sum()
        st.metric("Fraudulent Orders", fraud_count)
    with col3:
        fraud_rate = df['chargeback_flag'].mean() * 100
        st.metric("Fraud Rate", f"{fraud_rate:.2f}%")
    with col4:
        avg_amount = df['amount'].mean()
        st.metric("Avg Order Amount", f"${avg_amount:.2f}")
    
    st.markdown("---")
    
    # Visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        # Fraud distribution
        fraud_dist = df['chargeback_flag'].value_counts()
        fig = px.pie(
            values=fraud_dist.values,
            names=['Legitimate', 'Fraud'],
            title='Order Distribution',
            color_discrete_sequence=['#00cc66', '#ff4444']
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Amount distribution by fraud
        fig = px.box(
            df,
            x='chargeback_flag',
            y='amount',
            title='Order Amount by Fraud Status',
            labels={'chargeback_flag': 'Fraud Status', 'amount': 'Amount ($)'},
            color='chargeback_flag',
            color_discrete_map={0: '#00cc66', 1: '#ff4444'}
        )
        fig.update_xaxes(ticktext=['Legitimate', 'Fraud'], tickvals=[0, 1])
        st.plotly_chart(fig, use_container_width=True)
    
    # Feature importance
    if hasattr(fraud_model.model, 'feature_importances_'):
        st.subheader("Top Features Influencing Fraud Detection")
        
        feature_imp = fraud_model.get_feature_importance(fraud_model.model, top_n=15)
        
        fig = px.bar(
            feature_imp,
            x='importance',
            y='feature',
            orientation='h',
            title='Feature Importance',
            labels={'importance': 'Importance Score', 'feature': 'Feature'},
            color='importance',
            color_continuous_scale='Blues'
        )
        fig.update_layout(yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, use_container_width=True)
    
    # Sample data
    st.subheader("Sample Orders")
    st.dataframe(df.head(20), use_container_width=True)

def show_about_page():
    """About page with model information"""
    st.header("About This System")
    
    st.markdown("""
    ## 🎯 Objective
    This fraud detection system uses machine learning to identify potentially fraudulent e-commerce orders
    in real-time, helping businesses reduce chargebacks and financial losses.
    
    ## 🧠 Model Approach
    
    ### Data Features
    The system analyzes multiple signals including:
    - **Geographic mismatches**: Billing, shipping, and IP country differences
    - **Payment verification**: AVS and CVV check results
    - **Customer behavior**: Order velocity, first-time buyer status
    - **Device fingerprinting**: Device consistency for returning customers
    - **Temporal patterns**: Order timing and unusual hours
    - **Email analysis**: Disposable/temporary email detection
    
    ### Machine Learning Models
    Three models are trained and compared:
    1. **Random Forest**: Ensemble method with good interpretability
    2. **XGBoost**: Gradient boosting for superior performance
    3. **Isolation Forest**: Anomaly detection approach
    
    The best-performing model (typically XGBoost) is selected for production use.
    
    ### Risk Scoring
    Orders are assigned a fraud probability (0-1) and categorized into:
    - **LOW RISK** (< 0.5): ✅ Approve automatically
    - **MEDIUM RISK** (0.5-0.8): ⚠️ Require ID verification
    - **HIGH RISK** (> 0.8): 🚫 Cancel or reject
    
    ## 📊 Key Features
    - Real-time fraud scoring
    - Explainable predictions with risk factors
    - RESTful API for integration
    - Interactive web interface
    - Batch processing support
    
    ## 🛠️ Technology Stack
    - **ML**: scikit-learn, XGBoost
    - **API**: FastAPI
    - **UI**: Streamlit
    - **Data**: Pandas, NumPy
    - **Viz**: Plotly
    
    ## 📝 Model Assumptions
    1. Fraud rate is approximately 3-5% of total orders
    2. Geographic mismatches are strong fraud indicators
    3. Payment verification failures correlate with fraud
    4. High-velocity ordering patterns suggest fraud
    5. Temporary email domains are high-risk
    
    ## 🚀 Future Enhancements
    - Deep learning models (Neural Networks)
    - Graph-based fraud detection (network analysis)
    - Real-time streaming data processing
    - A/B testing framework
    - Automated model retraining pipeline
    """)

if __name__ == "__main__":
    main()
