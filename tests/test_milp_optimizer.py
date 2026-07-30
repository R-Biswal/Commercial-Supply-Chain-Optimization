import pytest
import pandas as pd
from src.milp_optimizer import SupplyChainMILPOptimizer

@pytest.fixture
def mock_supply_chain_data():
    """Mock hub and shipping data to test MILP constraints."""
    df_hubs = pd.DataFrame([
        {"hub": "Hub-East", "max_capacity": 500, "holding_cost_per_unit": 2.0, "stockout_penalty_per_unit": 20.0},
        {"hub": "Hub-West", "max_capacity": 500, "holding_cost_per_unit": 2.0, "stockout_penalty_per_unit": 20.0},
    ])
    
    df_shipping = pd.DataFrame([
        {"hub": "Hub-East", "demand_zone": "Zone-A", "shipping_cost_per_unit": 1.0},
        {"hub": "Hub-West", "demand_zone": "Zone-A", "shipping_cost_per_unit": 10.0}, # Expensive
    ])
    
    demand_matrix = {("Zone-A", "Prod-1"): 100}
    return df_hubs, df_shipping, demand_matrix

def test_optimizer_chooses_cheapest_route(mock_supply_chain_data):
    """MILP should route all 100 units from the cheap Hub-East, not Hub-West."""
    df_hubs, df_shipping, demand_matrix = mock_supply_chain_data
    
    opt = SupplyChainMILPOptimizer(df_hubs, df_shipping)
    res = opt.optimize_allocation(demand_matrix, min_service_level=1.0)
    
    df_alloc = res['allocation_dataframe']
    
    east_shipped = df_alloc[df_alloc['Hub'] == "Hub-East"]['Shipped_Units'].sum()
    west_shipped = df_alloc[df_alloc['Hub'] == "Hub-West"]['Shipped_Units'].sum() if "Hub-West" in df_alloc['Hub'].values else 0
    
    assert east_shipped == 100, "Should ship from cheaper hub"
    assert west_shipped == 0, "Should avoid expensive hub"
    assert res['solver_status'] == "Optimal"

def test_optimizer_respects_sla(mock_supply_chain_data):
    """If shipping is extremely expensive, it should only ship the SLA minimum (50%)."""
    df_hubs, df_shipping, demand_matrix = mock_supply_chain_data
    
    # Make ALL shipping massively expensive so it avoids shipping anything above SLA
    df_shipping['shipping_cost_per_unit'] = 100.0
    
    opt = SupplyChainMILPOptimizer(df_hubs, df_shipping)
    res = opt.optimize_allocation(demand_matrix, min_service_level=0.50)
    
    assert res['total_units_shipped'] == 50, "Should only ship SLA minimum to minimize extreme costs"
