import pytest
import pandas as pd
import numpy as np
from src.demand_forecast import DemandForecaster

@pytest.fixture
def sample_demand_data():
    """Generates simple mock data for testing the forecaster."""
    dates = pd.date_range("2024-01-01", periods=100)
    data = []
    for d in dates:
        data.append({"date": d, "hub": "Hub-East", "product": "Prod-A", "daily_demand": 100 + np.random.normal(0, 5)})
    return pd.DataFrame(data)

def test_forecast_returns_expected_keys(sample_demand_data):
    """Ensures the new diagnostics (R2, MAPE) are returned in the output."""
    forecaster = DemandForecaster(sample_demand_data)
    res = forecaster.forecast_hub_product("Hub-East", "Prod-A", forecast_days=10)
    
    assert "r2_score" in res, "R2 score missing from diagnostics"
    assert "mape" in res, "MAPE missing from diagnostics"
    assert "daily_predictions" in res
    assert len(res["daily_predictions"]) == 10

def test_forecast_handles_empty_data(sample_demand_data):
    """Ensures a clear error is raised if wrong hub/product is requested."""
    forecaster = DemandForecaster(sample_demand_data)
    with pytest.raises(ValueError, match="No data found"):
        forecaster.forecast_hub_product("Fake-Hub", "Prod-A", forecast_days=10)
