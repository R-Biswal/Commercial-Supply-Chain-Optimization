import os
import numpy as np
import pandas as pd

def generate_supply_chain_data(output_dir="data"):
    """
    Generates realistic synthetic datasets for commercial supply chain decision analytics:
    1. Historical daily demand per product and regional hub (2 years).
    2. Fulfillment hub parameters (capacity, holding cost, handling fee).
    3. Shipping cost matrix between hubs and regional demand zones.
    """
    os.makedirs(output_dir, exist_ok=True)
    np.random.seed(42)

    hubs = ["Hub-East", "Hub-West", "Hub-Central", "Hub-South"]
    products = [
        "CardioCare-A",
        "NeuroShield-B",
        "OncoMed-C",
        "ImmunoMax-D",
        "Pediatric-E"
    ]
    zones = ["Zone-North", "Zone-South", "Zone-East", "Zone-West", "Zone-Central"]

    # 1. Generate Historical Daily Demand (730 days ~ 2 years)
    date_range = pd.date_range(start="2024-01-01", periods=730, freq="D")
    demand_records = []

    base_demands = {
        "CardioCare-A": 450,
        "NeuroShield-B": 300,
        "OncoMed-C": 150,
        "ImmunoMax-D": 600,
        "Pediatric-E": 350
    }

    hub_weights = {
        "Hub-East": 0.35,
        "Hub-West": 0.25,
        "Hub-Central": 0.25,
        "Hub-South": 0.15
    }

    for current_date in date_range:
        day_of_year = current_date.dayofyear
        day_of_week = current_date.dayofweek
        
        # Seasonality factors
        annual_seasonality = 1 + 0.15 * np.sin(2 * np.pi * day_of_year / 365)
        weekly_seasonality = 1.1 if day_of_week in [0, 1, 2] else 0.9

        for prod in products:
            base = base_demands[prod]
            for hub in hubs:
                weight = hub_weights[hub]
                trend = 1.0 + (current_date - date_range[0]).days * 0.0003
                noise = np.random.normal(1.0, 0.12)
                
                daily_qty = max(10, int(base * weight * annual_seasonality * weekly_seasonality * trend * noise))
                
                # ---------------------------------------------------------
                # INJECT IMPERFECTIONS (For Data Preprocessing Demonstration)
                # ---------------------------------------------------------
                # We intentionally add missing values and outliers so the learner
                # can see how the preprocessor.py module handles dirty data.
                
                rand_val = np.random.random()
                
                if rand_val < 0.03:
                    # 3% chance: Simulate missing data (e.g. system outage)
                    final_demand = np.nan
                elif rand_val < 0.05:
                    # 2% chance: Simulate massive outlier (e.g. panic buying or data entry error)
                    final_demand = daily_qty * np.random.uniform(5.0, 10.0)
                else:
                    # 95% chance: Keep the normal generated demand
                    final_demand = daily_qty

                demand_records.append({
                    "date": current_date.strftime("%Y-%m-%d"),
                    "hub": hub,
                    "product": prod,
                    "daily_demand": final_demand
                })

    df_demand = pd.DataFrame(demand_records)
    df_demand.to_csv(os.path.join(output_dir, "historical_demand.csv"), index=False)

    # 2. Fulfillment Hub Parameters
    hub_params = [
        {"hub": "Hub-East", "max_capacity": 50000, "holding_cost_per_unit": 2.50, "lead_time_days_mean": 4.0, "lead_time_std": 1.2, "stockout_penalty_per_unit": 18.0},
        {"hub": "Hub-West", "max_capacity": 40000, "holding_cost_per_unit": 2.80, "lead_time_days_mean": 5.0, "lead_time_std": 1.5, "stockout_penalty_per_unit": 20.0},
        {"hub": "Hub-Central", "max_capacity": 60000, "holding_cost_per_unit": 2.10, "lead_time_days_mean": 3.5, "lead_time_std": 0.9, "stockout_penalty_per_unit": 15.0},
        {"hub": "Hub-South", "max_capacity": 35000, "holding_cost_per_unit": 2.30, "lead_time_days_mean": 4.5, "lead_time_std": 1.1, "stockout_penalty_per_unit": 16.5}
    ]
    df_hubs = pd.DataFrame(hub_params)
    df_hubs.to_csv(os.path.join(output_dir, "hub_parameters.csv"), index=False)

    # 3. Transportation Cost Matrix (Hub to Demand Zone)
    shipping_records = []
    distances = {
        ("Hub-East", "Zone-North"): 1.8, ("Hub-East", "Zone-East"): 0.8, ("Hub-East", "Zone-Central"): 2.2, ("Hub-East", "Zone-West"): 4.5, ("Hub-East", "Zone-South"): 3.8,
        ("Hub-West", "Zone-North"): 3.5, ("Hub-West", "Zone-East"): 4.8, ("Hub-West", "Zone-Central"): 2.5, ("Hub-West", "Zone-West"): 0.9, ("Hub-West", "Zone-South"): 3.2,
        ("Hub-Central", "Zone-North"): 1.5, ("Hub-Central", "Zone-East"): 2.0, ("Hub-Central", "Zone-Central"): 0.7, ("Hub-Central", "Zone-West"): 2.1, ("Hub-Central", "Zone-South"): 1.9,
        ("Hub-South", "Zone-North"): 4.0, ("Hub-South", "Zone-East"): 3.2, ("Hub-South", "Zone-Central"): 1.8, ("Hub-South", "Zone-West"): 3.5, ("Hub-South", "Zone-South"): 0.8,
    }

    for (h, z), dist_multiplier in distances.items():
        shipping_records.append({
            "hub": h,
            "demand_zone": z,
            "shipping_cost_per_unit": round(3.50 * dist_multiplier, 2),
            "transit_days": max(1, int(round(1.5 * dist_multiplier)))
        })

    df_shipping = pd.DataFrame(shipping_records)
    df_shipping.to_csv(os.path.join(output_dir, "shipping_matrix.csv"), index=False)

    print(f"✅ Synthetic supply chain data successfully generated in '{output_dir}/'")

if __name__ == "__main__":
    generate_supply_chain_data()
