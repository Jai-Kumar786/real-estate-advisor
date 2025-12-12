import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Real Estate Investment Advisor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling for a cleaner UI
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stButton>button { width: 100%; border-radius: 5px; font-weight: bold; }
    .metric-container { background-color: #ffffff; padding: 15px; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); margin-bottom: 10px; }
    h1, h2, h3 { color: #2c3e50; }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# 2. LOAD ASSETS (Models & Data)
# ==========================================
@st.cache_resource
def load_assets():
    # Load the Optimized Models from Day 7
    reg_model = joblib.load('models/xgb_regressor_tuned.pkl')
    class_model = joblib.load('models/xgb_classifier_tuned.pkl')
    preprocessor = joblib.load('models/preprocessor.pkl')
    
    # Load Data for Dropdowns & Comparables
    df = pd.read_csv('data/silver/cleaned_housing_data.csv')
    return reg_model, class_model, preprocessor, df

try:
    reg_model, class_model, preprocessor, df_options = load_assets()
except FileNotFoundError:
    st.error("❌ Critical Error: Models not found. Please run Day 7 notebook.")
    st.stop()

# ==========================================
# 3. SIDEBAR INPUTS
# ==========================================
st.sidebar.title("🏠 Property Details")
st.sidebar.markdown("---")

def get_user_inputs():
    # 1. Location
    city = st.sidebar.selectbox("City", sorted(df_options['City'].unique()))
    
    # Filter Localities by selected City
    localities = sorted(df_options[df_options['City'] == city]['Locality'].unique())
    locality = st.sidebar.selectbox("Locality", localities)
    
    # 2. Specs
    col_bhk, col_size = st.sidebar.columns(2)
    bhk = col_bhk.number_input("BHK", 1, 10, 2)
    size = col_size.number_input("Size (SqFt)", 100, 20000, 1000, step=50)
    
    prop_type = st.sidebar.selectbox("Property Type", df_options['Property_Type'].unique())
    
    # 3. Advanced Attributes
    with st.sidebar.expander("Advanced Attributes"):
        status = st.selectbox("Status", df_options['Availability_Status'].unique())
        furnishing = st.selectbox("Furnishing", df_options['Furnished_Status'].unique())
        parking = st.selectbox("Parking", df_options['Parking_Space'].unique())
        transport = st.selectbox("Transport", df_options['Public_Transport_Accessibility'].unique())

    # Build DataFrame matching training schema
    data = {
        'City': city, 'Locality': locality, 'Property_Type': prop_type,
        'BHK': bhk, 'Size_in_SqFt': size, 'Year_Built': 2018,
        'Furnished_Status': furnishing, 'Floor_No': 5, 'Total_Floors': 12,
        'Age_of_Property': 5, 'Nearby_Schools': 2, 'Nearby_Hospitals': 2,
        'Public_Transport_Accessibility': transport, 'Parking_Space': parking,
        'Security': 'Yes', 'Amenities': 'Clubhouse', 'Facing': 'East',
        'Owner_Type': 'Agent', 'Availability_Status': status,
        'State': df_options[df_options['City'] == city]['State'].iloc[0]
    }
    return pd.DataFrame([data])

input_df = get_user_inputs()

# ==========================================
# 4. DASHBOARD LOGIC
# ==========================================
st.title("🏡 AI Investment Advisor")
st.markdown(f"### Investment Analysis for **{input_df['Locality'][0]}, {input_df['City'][0]}**")

# Top Banner: Input Summary
c1, c2, c3, c4 = st.columns(4)
c1.metric("Size", f"{input_df['Size_in_SqFt'][0]} sqft")
c2.metric("Config", f"{input_df['BHK'][0]} BHK")
c3.metric("Type", input_df['Property_Type'][0])
c4.metric("Status", input_df['Availability_Status'][0])

st.divider()

if st.button("🚀 Analyze Investment Potential", type="primary"):
    
    with st.spinner("Analyzing market data & running valuation models..."):
        
        # --- A. AI PREDICTIONS ---
        input_processed = preprocessor.transform(input_df)
        pred_future_price = reg_model.predict(input_processed)[0]
        pred_class = class_model.predict(input_processed)[0]
        confidence = class_model.predict_proba(input_processed)[0][1]

        # --- B. MARKET CONTEXT (Baseline) ---
        # Get data for this specific locality
        local_data = df_options[
            (df_options['City'] == input_df['City'][0]) & 
            (df_options['Locality'] == input_df['Locality'][0])
        ]
        
        # Fallback to City data if Locality is new/empty
        if len(local_data) < 5:
            local_data = df_options[df_options['City'] == input_df['City'][0]]
            st.warning("⚠️ Limited data for this Locality. Using City-level trends.")

        avg_price_sqft = local_data['Price_per_SqFt'].median()
        est_current_val = avg_price_sqft * input_df['Size_in_SqFt'][0]
        
        roi = ((pred_future_price - est_current_val) / est_current_val) * 100

        # --- C. DISPLAY RESULTS ---
        
        # 1. The Verdict
        st.subheader("1. Investment Verdict")
        col_verdict, col_score = st.columns([2, 1])
        
        with col_verdict:
            if pred_class == 1:
                st.success("## ✅ RECOMMENDATION: BUY")
                st.write("**Undervalued Asset:** Predicted to outperform market average.")
            else:
                st.error("## ⚠️ RECOMMENDATION: CAUTION")
                st.write("**Overvalued Asset:** Likely priced above intrinsic value.")
        
        with col_score:
            st.metric("AI Confidence Score", f"{confidence*100:.1f}%")
            st.progress(confidence)

        # 2. Financials
        st.subheader("2. Financial Forecast (5-Year Horizon)")
        f1, f2, f3 = st.columns(3)
        f1.metric("Est. Market Value (Today)", f"₹ {est_current_val:.2f} L")
        f2.metric("Predicted Value (2030)", f"₹ {pred_future_price:.2f} L")
        f3.metric("Net ROI", f"{roi:.1f}%", delta="Proj. Growth")

        # 3. Smart Insights (Charts)
        st.subheader("3. Market Insights")
        
        tab1, tab2 = st.tabs(["💰 Price Distribution", "📈 Price vs. Size"])
        
        with tab1:
            # Histogram: Where does this property sit in the market?
            fig = px.histogram(local_data, x="Price_in_Lakhs", nbins=30, 
                               title=f"Price Distribution in {input_df['Locality'][0]}",
                               color_discrete_sequence=['#3b82f6'])
            fig.add_vline(x=est_current_val, line_dash="dash", line_color="red", 
                          annotation_text="This Property")
            st.plotly_chart(fig, use_container_width=True)
            
        with tab2:
            # Scatter: Is it an outlier?
            fig2 = px.scatter(local_data, x="Size_in_SqFt", y="Price_in_Lakhs", 
                              color="BHK", size="BHK", title="Price vs Size Analysis",
                              hover_data=['Property_Type'])
            # Highlight our property
            fig2.add_trace(go.Scatter(x=[input_df['Size_in_SqFt'][0]], y=[est_current_val],
                                      mode='markers', marker=dict(color='red', size=15, symbol='star'),
                                      name='Target Property'))
            st.plotly_chart(fig2, use_container_width=True)

        # 4. Comparable Listings (Comps)
        st.subheader("4. Comparable Listings (Comps)")
        st.write("Similar properties in this area for price benchmarking:")
        
        # Simple Comps Logic: Same BHK, +/- 20% Size
        comps = local_data[
            (local_data['BHK'] == input_df['BHK'][0]) &
            (local_data['Size_in_SqFt'] > input_df['Size_in_SqFt'][0] * 0.8) & 
            (local_data['Size_in_SqFt'] < input_df['Size_in_SqFt'][0] * 1.2)
        ].head(5)
        
        if not comps.empty:
            st.dataframe(comps[['Property_Type', 'BHK', 'Size_in_SqFt', 'Price_in_Lakhs', 'Availability_Status']])
        else:
            st.write("No exact comparables found in this specific locality.")

else:
    st.info("👈 Please enter property details in the sidebar to begin analysis.")