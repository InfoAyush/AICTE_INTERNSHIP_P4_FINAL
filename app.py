import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from io import BytesIO

# --- Page Configuration ---
st.set_page_config(
    page_title="EV Forecasting Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Load Data ---
@st.cache_data
def load_data():
    df = pd.read_csv("EV.csv", parse_dates=['Date'])
    df.sort_values("Date", inplace=True)
    df["EV Total"] = df["Electric Vehicle (EV) Total"]
    return df

# --- Load Trained SARIMA Model ---
@st.cache_resource
def load_model():
    with open('ev_sarima_model.pkl', 'rb') as f:
        return pickle.load(f)

# --- Forecast Future EV Totals ---
def forecast_ev(model, steps=36):
    forecast = model.get_forecast(steps=steps)
    return forecast.predicted_mean, forecast.conf_int()

# --- MAIN APP ---
def main():
    st.title("🔌 Electric Vehicle (EV) Adoption Forecasting Dashboard")
    st.markdown("""
    This dashboard presents historical trends and forecasts of EV adoption using a SARIMA time series model.
    Built as an enhancement to standard regression approaches, this app uses temporal patterns for more accurate predictions.
    """)

    df = load_data()
    model = load_model()

    # Sidebar Controls
    st.sidebar.header("🔧 Controls")
    show_history = st.sidebar.checkbox("Show Historical Data", value=True)
    show_forecast = st.sidebar.checkbox("Show Forecast (Next 36 Months)", value=True)
    state_filter = st.sidebar.selectbox("Filter by State", options=["All"] + sorted(df["State"].dropna().unique().tolist()))
    county_filter = st.sidebar.selectbox("Filter by County", options=["All"] + sorted(df["County"].dropna().unique().tolist()))

    # Apply filters
    filtered_df = df.copy()
    if state_filter != "All":
        filtered_df = filtered_df[filtered_df["State"] == state_filter]
    if county_filter != "All":
        filtered_df = filtered_df[filtered_df["County"] == county_filter]

    # Time Series Plot
    st.subheader("📈 Electric Vehicle Adoption Over Time")
    fig, ax = plt.subplots(figsize=(14, 5))

    if show_history:
        ax.plot(filtered_df["Date"], filtered_df["EV Total"], label="Historical EV Total", color='blue')

    if show_forecast:
        forecast, conf_int = forecast_ev(model, steps=36)
        future_dates = pd.date_range(df["Date"].max() + pd.Timedelta(days=1), periods=36, freq='ME')
        ax.plot(future_dates, forecast, label="Forecasted EV Total", color='green', linestyle='--')
        ax.fill_between(future_dates, conf_int.iloc[:, 0], conf_int.iloc[:, 1], color='green', alpha=0.2, label="Confidence Interval")

    ax.set_xlabel("Date")
    ax.set_ylabel("Number of EVs")
    ax.legend()
    ax.grid(True)
    st.pyplot(fig)

    # Historical Data Table
    with st.expander("📋 View Historical Data"):
        st.dataframe(filtered_df[["Date", "County", "State", "EV Total"]].sort_values("Date"), use_container_width=True)

    # Forecast Table
    with st.expander("📊 Forecast Table (Next 36 Months)"):
        forecast, conf_int = forecast_ev(model)
        forecast_df = pd.DataFrame({
            "Date": pd.date_range(df["Date"].max() + pd.Timedelta(days=1), periods=36, freq='ME'),
            "Forecasted EV Total": forecast.values,
            "Lower Bound": conf_int.iloc[:, 0].values,
            "Upper Bound": conf_int.iloc[:, 1].values
        })
        st.dataframe(forecast_df, use_container_width=True)

    # Download Forecast CSV
    csv = forecast_df.to_csv(index=False).encode('utf-8')
    st.download_button("⬇️ Download Forecast as CSV", data=csv, file_name='ev_forecast.csv', mime='text/csv')

        # --- Replacing EV Trends by Region with New Plots ---
    st.markdown("### 📊 EV Composition and Trends Over Time")

    # 1. Line Plot: EV Total Over Time
    fig_line1, ax_line1 = plt.subplots(figsize=(10, 4))
    ax_line1.plot(df["Date"], df["EV Total"], label="EV Total", color="blue")
    ax_line1.set_title("EV Total Over Time")
    ax_line1.set_xlabel("Date")
    ax_line1.set_ylabel("Number of EVs")
    ax_line1.grid(True)
    ax_line1.legend()
    st.pyplot(fig_line1)

    # 2. Line Plot: Percent EVs Over Time
    if "Percent Electric Vehicles" in df.columns:
        fig_line2, ax_line2 = plt.subplots(figsize=(10, 4))
        ax_line2.plot(df["Date"], df["Percent Electric Vehicles"], label="% Electric Vehicles", color="green")
        ax_line2.set_title("Percentage of Electric Vehicles Over Time")
        ax_line2.set_xlabel("Date")
        ax_line2.set_ylabel("Percent")
        ax_line2.grid(True)
        ax_line2.legend()
        st.pyplot(fig_line2)

    # Footer
    st.markdown("---")
    st.markdown("🚀 Developed as part of Shell Skills4Future Internship | By Ayush Singh")

if __name__ == '__main__':
    main()
