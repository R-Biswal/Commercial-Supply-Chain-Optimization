import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from generate_data import generate_supply_chain_data
from src.demand_forecast import DemandForecaster
from src.monte_carlo_sim import MonteCarloStockoutSimulator
from src.milp_optimizer import SupplyChainMILPOptimizer
from src.genai_copilot import GenAIScenarioCopilot
from src.preprocessor import generate_quality_report, clean_dataframe
from src.sensitivity import run_sensitivity_analysis
from src.ml_segmentation import aggregate_zone_features, cluster_hubs

# Page Configuration
st.set_page_config(
    page_title="Commercial Supply Chain Decision Engine",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Ensure synthetic data exists
DATA_DIR = "data"
if not os.path.exists(os.path.join(DATA_DIR, "historical_demand.csv")):
    generate_supply_chain_data(DATA_DIR)

# Load Datasets
@st.cache_data
def load_datasets():
    raw_demand = pd.read_csv(os.path.join(DATA_DIR, "historical_demand.csv"))
    hubs = pd.read_csv(os.path.join(DATA_DIR, "hub_parameters.csv"))
    shipping = pd.read_csv(os.path.join(DATA_DIR, "shipping_matrix.csv"))
    return raw_demand, hubs, shipping

df_demand_raw, df_hubs, df_shipping = load_datasets()

# ---------------------------------------------------------
# DATA PREPROCESSING & QUALITY REPORT
# ---------------------------------------------------------
# We run the quality report on the RAW data, then clean it.
quality_report = generate_quality_report(df_demand_raw)
df_demand = clean_dataframe(df_demand_raw)

# App Header
st.title("📦 Commercial Supply Chain Decision & Optimization Engine")
st.caption("Decision Analytics: Forecasting | MILP Optimization | Monte Carlo | Sensitivity | ML Clustering | GenAI Chat")

st.markdown("---")

# ---------------------------------------------------------
# SIDEBAR CONTROLS
# ---------------------------------------------------------
st.sidebar.header("🎛️ Executive Decision Controls")

target_sla = st.sidebar.slider(
    "Target Service Level Agreement (SLA %)",
    min_value=90.0,
    max_value=99.5,
    value=98.0,
    step=0.5,
    help="Minimum percentage of customer demand that must be satisfied."
) / 100.0

forecast_horizon = st.sidebar.slider(
    "Demand Forecast Horizon (Days)",
    min_value=14,
    max_value=90,
    value=30,
    step=7
)

n_simulations = st.sidebar.select_slider(
    "Monte Carlo Simulation Runs",
    options=[500, 1000, 2500, 5000],
    value=1000
)

api_key = st.sidebar.text_input(
    "OpenAI API Key (Optional)",
    type="password",
    help="Provide an API key for live GPT chat, or leave blank to use fallback."
)

st.sidebar.markdown("---")

# Display Data Quality Report in Sidebar
with st.sidebar.expander("🧹 Data Quality Report", expanded=False):
    st.info("Raw data contains intentionally injected issues. The `preprocessor.py` module cleans these automatically using Median Imputation and IQR Capping.")
    st.write("**Missing Values Found:**")
    st.json(quality_report.get("missing_values", {}))
    st.metric("Extreme Outliers Capped", quality_report.get("extreme_outliers", 0))

# ---------------------------------------------------------
# TABS LAYOUT (6 Pillars of Decision Analytics)
# ---------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📈 Forecasting & Diagnostics",
    "⚙️ MILP Optimizer",
    "🎲 Monte Carlo Risk",
    "🌡️ Sensitivity Analysis",
    "🗺️ ML Clustering",
    "🤖 GenAI Chat"
])

# Initialize Core Modules
forecaster = DemandForecaster(df_demand)

# --- TAB 1: DEMAND FORECASTING ---
with tab1:
    st.subheader("1. Demand Forecasting & Model Diagnostics")
    
    col_a, col_b = st.columns([1, 3])
    with col_a:
        selected_hub = st.selectbox("Select Regional Hub", options=df_demand['hub'].unique())
        selected_prod = st.selectbox("Select Product Line", options=df_demand['product'].unique())
        
        forecast_res = forecaster.forecast_hub_product(selected_hub, selected_prod, forecast_horizon)
        
        st.metric("Forecasted Total Demand", f"{forecast_res['total_mean_demand']:,.0f} units")
        
        st.markdown("#### Model Diagnostics")
        st.write("How well does the linear model fit the historical data?")
        m1, m2 = st.columns(2)
        m1.metric("R² Score", f"{forecast_res.get('r2_score', 0):.2f}", help="1.0 is perfect fit")
        m2.metric("MAPE", f"{forecast_res.get('mape', 0)*100:.1f}%", help="0% is perfect fit", delta_color="inverse")
        
    with col_b:
        df_sub = df_demand[(df_demand['hub'] == selected_hub) & (df_demand['product'] == selected_prod)].copy()
        df_sub['date'] = pd.to_datetime(df_sub['date'])
        df_sub_recent = df_sub.tail(90)
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df_sub_recent['date'], y=df_sub_recent['daily_demand'],
            mode='lines', name='Historical Demand (Cleaned)', line=dict(color='#1f77b4', width=2)
        ))
        
        future_dates = pd.to_datetime(forecast_res['future_dates'])
        future_preds = forecast_res['daily_predictions']
        std_err = forecast_res['daily_std_error']
        
        fig.add_trace(go.Scatter(
            x=future_dates, y=future_preds,
            mode='lines+markers', name=f'Forecast ({forecast_horizon} Days)',
            line=dict(color='#ff7f0e', width=3, dash='dash')
        ))
        
        # 95% Confidence Band
        fig.add_trace(go.Scatter(
            x=future_dates.tolist() + future_dates.tolist()[::-1],
            y=[p + 1.96 * std_err for p in future_preds] + [max(0, p - 1.96 * std_err) for p in future_preds][::-1],
            fill='toself', fillcolor='rgba(255, 127, 14, 0.2)',
            line=dict(color='rgba(255,255,255,0)'), hoverinfo="skip", showlegend=True, name='95% Confidence Band'
        ))
        
        fig.update_layout(title="Demand Trajectory & Confidence Bounds", template="plotly_white", height=400)
        st.plotly_chart(fig, use_container_width=True)

# Generate demand matrix for Optimization and other tabs
zones = df_shipping['demand_zone'].unique()
products = df_demand['product'].unique()
demand_matrix = {}
for z in zones:
    for p in products:
        demand_matrix[(z, p)] = int(np.random.normal(1200, 200)) # Placeholder for actual zonal forecasting

# Initialize Optimizer (used in Tab 2 and GenAI)
optimizer = SupplyChainMILPOptimizer(df_hubs, df_shipping)
opt_results = optimizer.optimize_allocation(demand_matrix, min_service_level=target_sla)

# --- TAB 2: MILP OPTIMIZATION ---
with tab2:
    st.subheader("2. MILP Supply Chain Optimizer")
    
    col_opt1, col_opt2 = st.columns([1, 2])
    with col_opt1:
        st.success(f"Solver Status: **{opt_results['solver_status']}**")
        st.metric("Total Optimal Cost", f"${opt_results['total_optimal_cost']:,.2f}")
        st.metric("Shipping Subtotal", f"${opt_results['shipping_cost_subtotal']:,.2f}")
        st.metric("Holding Subtotal", f"${opt_results['holding_cost_subtotal']:,.2f}")
    
    with col_opt2:
        df_alloc = opt_results['allocation_dataframe']
        if not df_alloc.empty:
            fig_alloc = px.bar(df_alloc, x="Demand_Zone", y="Shipped_Units", color="Hub", title="Optimal Allocation", barmode="stack", template="plotly_white")
            st.plotly_chart(fig_alloc, use_container_width=True)

# --- TAB 3: MONTE CARLO SIMULATOR ---
with tab3:
    st.subheader("3. Monte Carlo Stockout Risk Simulator")
    
    col_sim1, col_sim2 = st.columns([1, 2])
    with col_sim1:
        sim_mean_d = st.number_input("Average Daily Demand", value=forecast_res['daily_mean_demand'])
        sim_std_d = st.number_input("Demand Std Dev", value=forecast_res['daily_std_error'])
        
        hub_row = df_hubs[df_hubs['hub'] == selected_hub].iloc[0]
        sim_lt_mean = st.number_input("Mean Lead Time (Days)", value=float(hub_row['lead_time_days_mean']))
        sim_lt_std = st.number_input("Lead Time Std Dev (Days)", value=float(hub_row['lead_time_std']))
        sim_inv = st.number_input("Current Starting Inventory", value=float(int(sim_mean_d * sim_lt_mean * 1.1)))
        
        simulator = MonteCarloStockoutSimulator(n_iterations=n_simulations)
        sim_results = simulator.simulate_stockout_risk(sim_mean_d, sim_std_d, sim_lt_mean, sim_lt_std, sim_inv, target_sla)
        
    with col_sim2:
        m1, m2, m3 = st.columns(3)
        m1.metric("Risk of Stockout", f"{sim_results['risk_of_stockout_pct']}%", delta_color="inverse")
        m2.metric("Achieved Service Level", f"{sim_results['service_level_achieved_pct']}%")
        m3.metric("Rec. Safety Stock", f"{sim_results['recommended_safety_stock']:,.0f} units")
        
        np.random.seed(42)
        sim_ltd_draws = np.random.normal(sim_results['mean_lead_time_demand'], sim_std_d * np.sqrt(sim_lt_mean), n_simulations)
        fig_hist = px.histogram(x=sim_ltd_draws, nbins=30, title="Simulated Lead-Time Demand Distribution", template="plotly_white")
        fig_hist.add_vline(x=sim_inv, line_dash="dash", line_color="red", annotation_text="Current Inv")
        st.plotly_chart(fig_hist, use_container_width=True)

# --- TAB 4: SENSITIVITY ANALYSIS ---
with tab4:
    st.subheader("4. One-at-a-Time (OAT) Sensitivity Analysis")
    st.write("Which parameter variations cause the biggest swings in our Total Operational Cost?")
    
    if st.button("▶️ Run Sensitivity Analysis"):
        with st.spinner("Running MILP Optimizer multiple times..."):
            base_cost, df_sens = run_sensitivity_analysis(df_hubs, df_shipping, demand_matrix, target_sla)
            
            fig_sens = px.bar(
                df_sens, x="Cost_Swing", y="Parameter", color="Variation",
                orientation='h', title="Tornado Chart: Parameter Impact on Total Cost",
                template="plotly_white", barmode="group"
            )
            st.plotly_chart(fig_sens, use_container_width=True)
            st.dataframe(df_sens, use_container_width=True)

# --- TAB 5: ML SEGMENTATION ---
with tab5:
    st.subheader("5. K-Means Hub Segmentation")
    st.write("Uses ML (K-Means + StandardScaler) to cluster hubs based on their historical volume and volatility.")
    
    hub_stats = aggregate_zone_features(df_demand)
    clustered_hubs = cluster_hubs(hub_stats, n_clusters=2)
    
    col_ml1, col_ml2 = st.columns([1, 2])
    with col_ml1:
        st.metric("Optimal Clusters (k)", 2)
        sil_score = clustered_hubs['Silhouette_Score'].iloc[0]
        if sil_score is not None:
            st.metric("Silhouette Score", f"{sil_score:.2f}", help="Closer to 1 is better separation")
            
    with col_ml2:
        fig_cluster = px.scatter(
            clustered_hubs, x="total_volume", y="demand_volatility", 
            color="Business_Strategy", size="avg_daily_demand", text="hub",
            title="Hub Segmentation by Volume & Volatility",
            template="plotly_white"
        )
        fig_cluster.update_traces(textposition='top center')
        st.plotly_chart(fig_cluster, use_container_width=True)

# --- TAB 6: GENAI CO-PILOT CHAT ---
with tab6:
    st.subheader("6. Interactive GenAI Co-Pilot")
    
    # Initialize chat history in session state
    if "messages" not in st.session_state:
        st.session_state.messages = []
        
    # Display chat messages from history on app rerun
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # React to user input
    if prompt := st.chat_input("Ask the Co-Pilot a question..."):
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        copilot = GenAIScenarioCopilot(api_key=api_key)
        
        with st.chat_message("assistant"):
            with st.spinner("Analyzing..."):
                response = copilot.generate_interactive_chat_response(
                    user_query=prompt,
                    chat_history=st.session_state.messages,
                    optimization_results=opt_results,
                    simulation_results=sim_results
                )
            st.markdown(response)
            
        st.session_state.messages.append({"role": "assistant", "content": response})
