import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="EV Charging Analytics", layout="wide")

st.title("⚡ EV Charging Usage & Future Prediction Dashboard")

# Upload dataset
uploaded_file = st.file_uploader("Upload your EV dataset (CSV file)", type=["csv"])

if uploaded_file is not None:
    
    df = pd.read_csv(uploaded_file)
    
    st.subheader("Raw Data")
    st.dataframe(df)

    # Convert date_time
    df['date_time'] = pd.to_datetime(df['date_time'])
    df = df.sort_values('date_time')

    st.subheader("Basic Statistics")
    st.write(df.describe())

    # -----------------------------
    # Total Vehicles Charged
    # -----------------------------
    st.subheader("Total Vehicles Charged Over Time")

    plt.figure()
    plt.plot(df['date_time'], df['vehicles_charged'])
    plt.xticks(rotation=45)
    st.pyplot(plt)

    # -----------------------------
    # Station Type Analysis
    # -----------------------------
    st.subheader("Station Type Distribution")

    station_counts = df['station_type'].value_counts()
    st.bar_chart(station_counts)

    # -----------------------------
    # Fast Charging Usage %
    # -----------------------------
    fast_usage = df[df['station_type'] == 'Fast']['vehicles_charged'].sum()
    total_usage = df['vehicles_charged'].sum()

    fast_percent = (fast_usage / total_usage) * 100

    st.metric("Fast Charging Usage %", f"{fast_percent:.2f}%")

    # -----------------------------
    # Peak Load Risk Distribution
    # -----------------------------
    st.subheader("Peak Load Risk Distribution")
    st.bar_chart(df['peak_load_risk'].value_counts())

    # -----------------------------
    # Future Prediction (Linear Regression)
    # -----------------------------
    st.subheader("Future Prediction - Vehicles Charged")

    df['time_index'] = np.arange(len(df))

    X = df[['time_index']]
    y = df['vehicles_charged']

    model = LinearRegression()
    model.fit(X, y)

    # Predict next 10 time periods
    future_index = np.arange(len(df), len(df) + 10).reshape(-1, 1)
    future_pred = model.predict(future_index)

    plt.figure()
    plt.plot(df['time_index'], y, label="Actual")
    plt.plot(future_index, future_pred, linestyle='dashed', label="Predicted")
    plt.legend()
    st.pyplot(plt)

    # -----------------------------
    # Suggestions Section
    # -----------------------------
    st.subheader("Business Recommendations")

    if fast_percent > 40:
        st.write("🔹 High Fast Charging Demand → Install more Fast/Superchargers")

    if df['renewable_energy_used_percent'].mean() < 30:
        st.write("🔹 Renewable usage low → Increase Solar/Grid Integration")

    if df['grid_load_mw'].mean() > 300:
        st.write("🔹 Grid Load High → Implement Load Balancing System")

    st.success("Analysis Completed Successfully!")

else:
    st.info("Please upload a dataset to start analysis.")