import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import IsolationForest
import sqlite3
import io

# --- APP CONFIGURATION ---
st.set_page_config(page_title="BOT AI Intelligent System", layout="wide")

# --- HELPER FUNCTIONS (BACKEND LOGIC) ---

# 1. Smart Cleaning Function
def clean_pipeline(df_raw):
    def find_col(cols, keywords, avoid=None):
        sorted_cols = sorted(cols, key=len, reverse=True)
        for col in sorted_cols:
            col_low = col.lower()
            if avoid:
                if any(a in col_low for a in avoid): continue
            if any(k in col_low for k in keywords): return col
        return None

    # Detect Columns
    col_date = find_col(df_raw.columns, ['date', 'time'])
    col_amt = find_col(df_raw.columns, ['amount', 'value', 'money'])
    col_type = find_col(df_raw.columns, ['type', 'category'], avoid=['date'])
    col_src = find_col(df_raw.columns, ['source', 'bank', 'provider'])

    # Build Clean Data
    df_clean = pd.DataFrame({
        'Date': pd.to_datetime(df_raw[col_date]) if col_date else pd.NaT,
        'Transaction_Type': df_raw[col_type] if col_type else 'Unknown',
        'Amount': pd.to_numeric(df_raw[col_amt], errors='coerce').fillna(0).astype(int),
        'Source': df_raw[col_src] if col_src else 'Unknown'
    })
    
    # Standardize Text
    df_clean['Transaction_Type'] = df_clean['Transaction_Type'].astype(str).str.capitalize()
    df_clean['Source'] = df_clean['Source'].astype(str).str.upper()
    return df_clean

# 2. AI Analysis Function
def run_ai_analysis(df):
    model = IsolationForest(contamination=0.05, random_state=42)
    df['Anomaly_Score'] = model.fit_predict(df[['Amount']])
    df['Status'] = df['Anomaly_Score'].apply(lambda x: 'Suspicious' if x == -1 else 'Normal')
    return df

# 3. Prediction Function
def predict_trend(df):
    daily = df.groupby('Date')['Amount'].sum().reset_index().sort_values('Date')
    if len(daily) < 10: return 0 
    
    from sklearn.linear_model import LinearRegression
    X = np.array(range(len(daily))).reshape(-1, 1)
    y = daily['Amount'].values
    model = LinearRegression().fit(X, y)
    next_day_pred = model.predict([[len(daily)]])
    return int(next_day_pred[0])


# --- MAIN APP UI ---

st.title("🏦 BOT Financial Intelligence System")
st.markdown("### *Automated ETL & AI Assistant Platform*")

# --- SIDEBAR (CONTROL PANEL) ---
st.sidebar.header("🔧 System Control")

option = st.sidebar.radio("Select Data Source:", ["Run Simulation (Demo)", "Upload Your Own CSV"])

df = None

if option == "Run Simulation (Demo)":
    st.sidebar.info("Running pipeline with synthetic data...")
    
    if st.sidebar.button("🚀 RUN FULL PIPELINE"):
        with st.spinner('Cleaning Data, Filling Warehouse, and Running AI Analysis...'):
            # Generate Synthetic Data (Dirty)
            dates = pd.date_range('2024-01-01', periods=100)
            data = {
                'Transaction_Date': dates,
                'Type': np.random.choice(['Deposit', 'Withdraw', 'Transfer'], 100),
                'Value': np.random.randint(10000, 5000000, 100),
                'Bank': np.random.choice(['CRDB', 'NMB', 'M-PESA'], 100)
            }
            df_raw = pd.DataFrame(data)
            
            # Run Pipeline
            df_clean = clean_pipeline(df_raw)
            df_ai = run_ai_analysis(df_clean)
            pred = predict_trend(df_ai)
            
            # Save to Session State
            st.session_state['data'] = df_ai
            st.session_state['prediction'] = pred
            st.success("✅ Pipeline Completed! Data processed by AI.")

elif option == "Upload Your Own CSV":
    uploaded_file = st.sidebar.file_uploader("Upload CSV File", type="csv")
    if uploaded_file is not None:
        with st.spinner('Processing your file...'):
            df_raw = pd.read_csv(uploaded_file)
            df_clean = clean_pipeline(df_raw)
            df_ai = run_ai_analysis(df_clean)
            pred = predict_trend(df_ai)
            
            st.session_state['data'] = df_ai
            st.session_state['prediction'] = pred
            st.success("✅ File Processed Successfully!")


# --- DASHBOARD DISPLAY (APPEARS AFTER PROCESSING) ---
if 'data' in st.session_state:
    df = st.session_state['data']
    pred_val = st.session_state['prediction']

    # --- METRICS ---
    st.subheader("📊 Real-Time Insights")
    col1, col2, col3, col4 = st.columns(4)
    
    total_vol = df['Amount'].sum()
    suspicious = len(df[df['Status'] == 'Suspicious'])
    normal = len(df[df['Status'] == 'Normal'])
    
    col1.metric("💰 Total Volume (TZS)", f"{total_vol:,.0f}")
    col2.metric("📉 Total Transactions", len(df))
    col3.metric("⚠️ Risk Detected (AI)", suspicious, delta_color="inverse")
    col4.metric("📈 Tomorrow's Prediction", f"{pred_val:,.0f}")

    # --- CHARTS ---
    col_left, col_right = st.columns(2)
    
    with col_left:
        st.subheader("Transaction Trend (Daily)")
        daily = df.groupby('Date')['Amount'].sum().reset_index()
        fig = px.line(daily, x='Date', y='Amount', title="Daily Transaction Volume")
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("Source vs Status (Security)")
        source_status = df.groupby(['Source', 'Status']).count().reset_index()
        fig_bar = px.bar(source_status, x='Source', y='Amount', color='Status', barmode='group')
        st.plotly_chart(fig_bar, use_container_width=True)

    # --- DATA TABLE ---
    st.subheader("🧾 AI Detected Anomalies (Suspicious)")
    suspicious_data = df[df['Status'] == 'Suspicious']
    st.dataframe(suspicious_data, use_container_width=True)

    with st.expander("👁️ Click to view all Processed Data"):
        st.dataframe(df)

else:
    st.info("👈 Please select a data source from the sidebar (left) to begin.")