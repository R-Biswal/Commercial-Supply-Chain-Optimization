# Commercial Supply Chain Decision & Optimization Engine

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B.svg)](https://streamlit.io/)
[![PuLP](https://img.shields.io/badge/Optimization-PuLP--MILP-green.svg)](https://coin-or.github.io/pulp/)
[![OpenAI](https://img.shields.io/badge/GenAI-OpenAI--LLM-orange.svg)](https://platform.openai.com/)

An end-to-end **Decision Analytics & Optimization Platform** built for commercial enterprise supply chains. It combines **Time-Series Demand Forecasting**, **Monte Carlo Risk Simulation**, **Mixed-Integer Linear Programming (MILP)**, and an **OpenAI-powered Scenario Co-Pilot** to minimize operational logistics costs while guaranteeing high Service Level Agreements (SLAs).

---

## 🎯 Business Problem & Context

A multinational commercial healthcare and retail distributor manages 5 high-throughput product lines across 4 regional fulfillment centers (Hub-East, Hub-West, Hub-Central, Hub-South) serving 5 demand zones. 

### Key Challenges:
- **High Inventory Holding Costs**: Oversupply in slow-moving hubs leads to **$1.2M+ in annual holding overhead**.
- **Stockout Penalties**: Supplier lead-time delays and demand spikes cause **$800K+ in stockout penalty fees** and SLA violations.
- **Suboptimal Logistics**: Manual shipment planning fails to account for distance-based freight tariffs and hub capacity limits.

---

## 🔬 Core Decision Science Pillars

### 1. Data Preprocessing & Quality Pipeline
- **Detection**: Automatic reporting of missing values and extreme outliers.
- **Cleaning**: Robust Median Imputation (to preserve time-series integrity without outlier distortion) and IQR-Based Outlier Capping.

### 2. Demand Forecasting & Model Diagnostics
- **Method**: Interpretable Linear Regression with seasonal (sin/cos harmonic) and weekly trend indicators.
- **Diagnostics**: R² goodness-of-fit, Mean Absolute Percentage Error (MAPE), and residual standard errors.
- **Output**: Point estimates for 14 to 90-day demand horizons with **95% Confidence Intervals** to quantify variance.

### 3. Monte Carlo Stockout Risk Simulator
- **Method**: Vectorized Monte Carlo simulation ($1,000+$ iterations) drawing from stochastic demand and lead-time distributions.
- **Output**: Calculates exact **Risk of Stockout (RoS %)** and derives the optimal **Safety Stock Buffer** required to meet target SLA (e.g. 98%).

### 4. Multi-Echelon MILP Optimization (PuLP)
- **Mathematical Model**:
  $$\text{Minimize } Z = \sum \text{Shipping Costs} + \sum \text{Holding Costs} + \sum \text{Stockout Penalties}$$
  - **Subject to**:
    1. Demand Balance: $\sum_{h} X_{h,z,p} + \text{Unfulfilled}_{z,p} = \text{Demand}_{z,p}$
    2. SLA Minimum Bound: $\sum_{h} X_{h,z,p} \ge \text{SLA} \cdot \text{Demand}_{z,p}$
    3. Hub Capacity Limit: $\sum_{z,p} X_{h,z,p} \le \text{Capacity}_h$

### 5. Sensitivity Analysis & Trade-offs
- **Method**: One-at-a-Time (OAT) parameter variation (±20% on freight and holding costs, ±3% on SLA limits).
- **Output**: Tornado chart ranking supply chain levers by their absolute financial impact on the optimal operational cost.

### 6. Machine Learning Hub Segmentation
- **Method**: Unsupervised K-Means clustering with StandardScaler to group hubs based on historical demand volume and volatility.
- **Validation**: Silhouette Score calculation to verify cluster separation.
- **Output**: Automatic mapping of hubs to business strategies (e.g., "Tier 1: Core Hub" vs "Tier 2: Efficiency Hub").

### 7. Generative AI Executive Scenario Co-Pilot
- **Interactive Chat**: Multi-turn conversational interface powered by GPT.
- **Data Grounding**: Live mathematical outputs from the MILP optimizer and Monte Carlo simulator are injected into the system prompt to prevent hallucination.
- **Fallback Mode**: Intelligent template generation when no API key is provided.

---

## 🚀 Quickstart Guide

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/your-username/commercial-supply-chain-optimization.git
cd commercial-supply-chain-optimization
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Generate Synthetic Datasets
```bash
python generate_data.py
```

### 3. Run Unit Tests
```bash
pytest tests/ -v
```

### 4. Launch Interactive Web Dashboard
```bash
streamlit run app.py
```

---

## 📂 Repository Structure

```
├── app.py                     # Streamlit 6-Tab Executive Dashboard
├── generate_data.py           # Synthetic Dataset Generator (with injected anomalies)
├── requirements.txt           # Python Dependencies
├── README.md                  # Project Documentation
├── src/
│   ├── __init__.py
│   ├── preprocessor.py        # Data Cleaning (Median Imputation, IQR Capping)
│   ├── demand_forecast.py     # Linear Regression Forecasting + R2/MAPE Diagnostics
│   ├── monte_carlo_sim.py     # Stochastic Stockout Risk Simulator
│   ├── milp_optimizer.py      # PuLP Mixed-Integer Linear Programming Solver
│   ├── sensitivity.py         # OAT Sensitivity Analysis & Tornado Charts
│   ├── ml_segmentation.py     # K-Means Volume/Volatility Hub Clustering
│   └── genai_copilot.py       # OpenAI Executive Briefing & Interactive Chat
└── tests/                     # pytest suite for forecaster, optimizer, and simulator
```

---

## 🧰 Core Technologies & Concepts

| Category | Technologies |
|---|---|
| **Data Engineering** | Pandas, Median Imputation, IQR Outlier Capping, Data Quality Reporting |
| **Predictive Analytics** | Linear Regression, Seasonal Harmonics (sin/cos), Time-Series Forecasting |
| **Statistical Diagnostics** | R² (Goodness-of-Fit), MAPE, Residual Standard Error, 95% Confidence Intervals |
| **Simulation** | Monte Carlo Simulation, Stochastic Volatility, Risk of Stockout (RoS) |
| **Optimization** | PuLP (MILP Solver), Constrained Linear Programming |
| **Sensitivity Analysis** | One-at-a-Time (OAT) Variation, Tornado Charts, Trade-off Matrix |
| **Machine Learning** | K-Means Clustering, StandardScaler, Silhouette Score Validation |
| **Artificial Intelligence** | OpenAI GPT, Prompt Engineering, Live Data Grounding, Conversational AI |
| **Testing** | pytest, Assertion Logic, Edge Case Coverage |
| **Visualization** | Streamlit, Plotly (Scatter, Stacked Bar, Histogram, Tornado, Confidence Bands) |
