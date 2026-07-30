import pytest
from src.monte_carlo_sim import MonteCarloStockoutSimulator

def test_monte_carlo_low_inventory():
    """If inventory is exactly the mean lead time demand, risk should be roughly 50%."""
    sim = MonteCarloStockoutSimulator(n_iterations=5000)
    
    # 100 units/day * 5 days = 500 units mean LTD
    res = sim.simulate_stockout_risk(
        daily_demand_mean=100.0,
        daily_demand_std=10.0,
        lead_time_mean_days=5.0,
        lead_time_std_days=1.0,
        starting_inventory=500.0,
        target_service_level=0.95
    )
    
    # It won't be exactly 50% due to positive truncation and compounding variance,
    # but it should be high risk (>30%)
    assert res['risk_of_stockout_pct'] > 30.0
    assert res['recommended_safety_stock'] > 0

def test_monte_carlo_high_inventory():
    """If inventory is massive, risk of stockout should be zero."""
    sim = MonteCarloStockoutSimulator(n_iterations=1000)
    
    res = sim.simulate_stockout_risk(
        daily_demand_mean=10.0,
        daily_demand_std=1.0,
        lead_time_mean_days=2.0,
        lead_time_std_days=0.5,
        starting_inventory=10000.0, # Massive buffer
        target_service_level=0.95
    )
    
    assert res['risk_of_stockout_pct'] == 0.0
    assert res['recommended_safety_stock'] > 0 # Still recommends some safety stock for the future
