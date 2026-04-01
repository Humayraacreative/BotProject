import pandas as pd
import numpy as np
import glob
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression
import sqlite3

# ==============================================================================
# PHASE 1: SYNTHETIC DATA GENERATION
# ==============================================================================

print("=== STARTING DATA GENERATION ===")
data_a = {
    'Date': pd.date_range(start='2024-01-01', periods=100),
    'Transaction_Type': np.random.choice(['Deposit', 'Withdrawal', 'Transfer'], 100),
    'Amount': np.random.randint(10000, 5000000, 100),
    'Bank': 'CRDB'
}
df_a = pd.DataFrame(data_a)
df_a.to_csv('bank_a_data.csv', index=False)

data_b = {
    'date': pd.date_range(start='2024-03-11', periods=80),
    'Trans_Type': np.random.choice(['deposit', 'withdrawal', 'transfer'], 80), 
    'Amount': np.random.randint(5000, 2000000, 80),
    'Bank': 'nmb'
}
df_b = pd.DataFrame(data_b)
df_b.loc[10:15, 'Amount'] = np.nan 
df_b.to_csv('bank_b_data.csv', index=False)

data_c = {
    'Transaction_Date': pd.date_range(start='2024-01-10', periods=120),
    'Type': np.random.choice(['Payment', 'Withdraw', 'Cash In'], 120),
    'Value': np.random.randint(1000, 1000000, 120),
    'Source': 'M-PESA'
}
df_c = pd.DataFrame(data_c)
df_c.to_csv('agent_data.csv', index=False)

print("✅ Data files generated successfully (bank_a_data.csv, bank_b_data.csv, agent_data.csv)\n")

# ==============================================================================
# PHASE 2: SMART CLEANING FUNCTION
# ==============================================================================

def find_column_name(columns, keywords):
    # Sort by length (longer names are usually more specific)
    sorted_cols = sorted(columns, key=len, reverse=True) 
    for col in sorted_cols:
        col_lower = col.lower()
        # Avoid columns containing date/time (to prevent confusion)
        if 'date' in col_lower or 'time' in col_lower:
            continue
        if any(k in col_lower for k in keywords):
            return col
    return None 

# ==============================================================================
# PHASE 3: ETL PIPELINE & DATA WAREHOUSING
# ==============================================================================

files = glob.glob('*.csv')
all_clean_data = []

print("=== STARTING DATA CLEANING PIPELINE ===")
for file in files:
    # Skip output files
    if 'final' in file.lower() or 'cleaned' in file.lower(): 
        continue
    
    print(f"✅ Cleaning: {file}...")
    df = pd.read_csv(file)
    
    # --- DETECT COLUMNS ---
    
    # 1. Find Date Column (Manual search to avoid NaT)
    found_date = False
    for col in df.columns:
        if 'date' in col.lower() or 'time' in col.lower():
            col_date = col
            found_date = True
            break
    
    if not found_date:
        col_date = None
    
    col_amount = find_column_name(df.columns, ['amount', 'value', 'money'])
    col_type = find_column_name(df.columns, ['type', 'category'])
    col_source = find_column_name(df.columns, ['source', 'bank', 'provider'])
    
    # 2. BUILD CLEAN DATAFRAME
    df_clean = pd.DataFrame({
        'Date': df[col_date] if col_date else np.nan,
        'Transaction_Type': df[col_type] if col_type else 'Unknown',
        'Amount': df[col_amount] if col_amount else 0,
        'Source': df[col_source] if col_source else 'Unknown'
    })
    
    # 3. STANDARDIZE DATA
    df_clean['Amount'] = pd.to_numeric(df_clean['Amount'], errors='coerce').fillna(0).astype(int)
    df_clean['Transaction_Type'] = df_clean['Transaction_Type'].astype(str).str.capitalize()
    df_clean['Source'] = df_clean['Source'].astype(str).str.upper()
    
    all_clean_data.append(df_clean)

# MERGE DATA
final_data = pd.concat(all_clean_data, ignore_index=True)
final_data['Date'] = pd.to_datetime(final_data['Date'], errors='coerce')
print("✅ Data cleaned and merged successfully.\n")

# ==============================================================================
# PHASE 4: AI ANALYTICS (ANOMALY DETECTION & PREDICTION)
# ==============================================================================

print("=== AI ASSISTANT 1: ANOMALY DETECTION (SECURITY) ===")
model_anomaly = IsolationForest(contamination=0.05, random_state=42)
final_data['Anomaly_Score'] = model_anomaly.fit_predict(final_data[['Amount']])
final_data['Status'] = final_data['Anomaly_Score'].apply(lambda x: 'Suspicious' if x == -1 else 'Normal')

suspicious_count = len(final_data[final_data['Status'] == 'Suspicious'])
print(f"⚠️  AI has detected {suspicious_count} suspicious transactions.\n")

# --- PREDICTIVE ANALYTICS ---
print("=== AI ASSISTANT 2: TREND PREDICTION (FORECASTING) ===")
daily_data = final_data.groupby('Date')['Amount'].sum().reset_index()
daily_data = daily_data.sort_values('Date')

if len(daily_data) > 10:
    daily_data['Day_Number'] = range(len(daily_data))
    X = daily_data[['Day_Number']]
    y = daily_data['Amount']
    model_predict = LinearRegression()
    model_predict.fit(X, y)
    next_day_number = len(daily_data)
    predicted_amount_next_day = model_predict.predict([[next_day_number]])
    
    print(f"📊 AI Prediction for tomorrow ({daily_data['Date'].max() + pd.Timedelta(days=1)}):")
    print(f"   Total transaction volume expected: {int(predicted_amount_next_day[0]):,} TZS\n")
else:
    predicted_amount_next_day = [0]
    print("⚠️ Insufficient data for accurate prediction.\n")

# ==============================================================================
# PHASE 5: STRATEGIC SUMMARY & WAREHOUSE LOADING
# ==============================================================================

print("=== AI ASSISTANT 3: STRATEGIC SUMMARY ===")
top_source = final_data.groupby('Source')['Amount'].sum().idxmax()
total_volume = final_data['Amount'].sum()

print(f"🏆 Top Transaction Source: {top_source}")
print(f"💰 Total Volume Transacted: {total_volume:,} TZS")

# --- LOAD TO DATA WAREHOUSE (SQLITE) ---
conn = sqlite3.connect('BOT_Data_Warehouse.db')
final_data.to_sql('transactions_warehouse', conn, if_exists='replace', index=False)
conn.close()

print("\n" + "="*50)
print("🎉 **AI ASSISTANT REPORT COMPLETED** 🎉")
print("="*50)
print(f"1. SECURITY: {suspicious_count} risky transactions identified.")
print(f"2. FORECAST: {int(predicted_amount_next_day[0]):,} TZS expected tomorrow.")
print(f"3. STRATEGY: {top_source} leads in activity volume.")
print("="*50)
print("✅ Data saved to WAREHOUSE (SQL Database) instead of CSV.")
print("✅ Ready for Big Data Queries.")