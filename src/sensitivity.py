import pandas as pd
from src.milp_optimizer import SupplyChainMILPOptimizer

def run_sensitivity_analysis(df_hubs: pd.DataFrame, df_shipping: pd.DataFrame, demand_matrix: dict, base_sla: float = 0.98):
    """
    Performs One-at-a-Time (OAT) sensitivity analysis to see which parameters
    impact the total supply chain cost the most. 
    This is highly useful for learners to understand Trade-offs.
    """
    # 1. Calculate Baseline
    optimizer = SupplyChainMILPOptimizer(df_hubs, df_shipping)
    base_res = optimizer.optimize_allocation(demand_matrix, min_service_level=base_sla)
    base_cost = base_res['total_optimal_cost']
    
    results = []
    
    # -------------------------------------------------------------
    # Helper to run a scenario and measure the "swing" in total cost
    # -------------------------------------------------------------
    def evaluate_scenario(param_name, variation_pct, modified_hubs, modified_shipping, sla=base_sla):
        opt = SupplyChainMILPOptimizer(modified_hubs, modified_shipping)
        res = opt.optimize_allocation(demand_matrix, min_service_level=sla)
        cost = res['total_optimal_cost']
        swing = cost - base_cost
        results.append({
            "Parameter": param_name,
            "Variation": variation_pct,
            "New_Total_Cost": cost,
            "Cost_Swing": swing,
            "Absolute_Impact": abs(swing)
        })

    # -------------------------------------------------------------
    # Scenario 1: Shipping Costs (+20%, -20%)
    # -------------------------------------------------------------
    df_ship_high = df_shipping.copy()
    df_ship_high['shipping_cost_per_unit'] *= 1.20
    evaluate_scenario("Shipping Cost", "+20%", df_hubs, df_ship_high)
    
    df_ship_low = df_shipping.copy()
    df_ship_low['shipping_cost_per_unit'] *= 0.80
    evaluate_scenario("Shipping Cost", "-20%", df_hubs, df_ship_low)

    # -------------------------------------------------------------
    # Scenario 2: Holding Costs (+20%, -20%)
    # -------------------------------------------------------------
    df_hub_high = df_hubs.copy()
    df_hub_high['holding_cost_per_unit'] *= 1.20
    evaluate_scenario("Holding Cost", "+20%", df_hub_high, df_shipping)
    
    df_hub_low = df_hubs.copy()
    df_hub_low['holding_cost_per_unit'] *= 0.80
    evaluate_scenario("Holding Cost", "-20%", df_hub_low, df_shipping)

    # -------------------------------------------------------------
    # Scenario 3: Target SLA (e.g. 98% -> 99%, 98% -> 95%)
    # Note: SLA impacts the minimum bound in the MILP model.
    # -------------------------------------------------------------
    # +1% (Very tight SLA)
    evaluate_scenario("Target SLA", "+1% (99%)", df_hubs, df_shipping, sla=min(0.99, base_sla + 0.01))
    
    # -3% (Relaxed SLA)
    evaluate_scenario("Target SLA", "-3% (95%)", df_hubs, df_shipping, sla=max(0.90, base_sla - 0.03))

    df_results = pd.DataFrame(results)
    
    # Sort by absolute impact for the Tornado Chart
    df_results = df_results.sort_values(by="Absolute_Impact", ascending=True)
    return base_cost, df_results
