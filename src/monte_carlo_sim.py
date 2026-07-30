import numpy as np

class MonteCarloStockoutSimulator:
    """
    Monte Carlo Stockout Risk Simulator.
    Simulates stochastic daily demand and lead time volatility over N iterations (e.g. 1,000 runs)
    to calculate the Risk of Stockout (RoS %) and optimal Safety Stock level.
    """
    def __init__(self, n_iterations: int = 1000):
        self.n_iterations = n_iterations

    def simulate_stockout_risk(self,
                               daily_demand_mean: float,
                               daily_demand_std: float,
                               lead_time_mean_days: float,
                               lead_time_std_days: float,
                               starting_inventory: float,
                               target_service_level: float = 0.95):
        """
        Runs Monte Carlo simulation for a given inventory level.
        Returns:
            dict containing stockout probability, expected stockout units,
            recommended safety stock, and simulated inventory distributions.
        """
        np.random.seed(42)

        # 1. Sample lead times for N iterations (truncated at 1 day minimum)
        simulated_lead_times = np.maximum(1.0, np.random.normal(lead_time_mean_days, lead_time_std_days, self.n_iterations))

        # 2. Compute Lead Time Demand (LTD) for each iteration
        # LTD = Lead Time * Daily Demand
        # Random daily demand during lead time is aggregated
        simulated_ltd = []
        for lt in simulated_lead_times:
            days = int(np.ceil(lt))
            daily_draws = np.random.normal(daily_demand_mean, daily_demand_std, days)
            daily_draws = np.maximum(0, daily_draws)
            simulated_ltd.append(np.sum(daily_draws))

        simulated_ltd = np.array(simulated_ltd)

        # 3. Analyze Stockouts
        stockout_occurrences = simulated_ltd > starting_inventory
        risk_of_stockout = np.mean(stockout_occurrences)
        service_level_achieved = 1.0 - risk_of_stockout

        stockout_quantities = np.maximum(0, simulated_ltd - starting_inventory)
        expected_stockout_units = np.mean(stockout_quantities)

        # 4. Calculate Recommended Safety Stock for Target Service Level
        # Safety Stock = z * sqrt(LT * std_d^2 + d^2 * std_lt^2)
        # Or directly taking the (Target Service Level) percentile of Lead Time Demand minus Mean LTD
        mean_ltd = np.mean(simulated_ltd)
        required_inventory_for_target = np.percentile(simulated_ltd, target_service_level * 100)
        recommended_safety_stock = max(0, required_inventory_for_target - mean_ltd)

        return {
            "n_iterations": self.n_iterations,
            "starting_inventory": float(starting_inventory),
            "mean_lead_time_demand": round(float(mean_ltd), 2),
            "simulated_ltd_p95": round(float(np.percentile(simulated_ltd, 95)), 2),
            "simulated_ltd_p99": round(float(np.percentile(simulated_ltd, 99)), 2),
            "risk_of_stockout_pct": round(float(risk_of_stockout * 100), 2),
            "service_level_achieved_pct": round(float(service_level_achieved * 100), 2),
            "expected_stockout_units": round(float(expected_stockout_units), 2),
            "target_service_level_pct": round(float(target_service_level * 100), 1),
            "recommended_safety_stock": round(float(recommended_safety_stock), 2),
            "recommended_total_reorder_point": round(float(mean_ltd + recommended_safety_stock), 2)
        }
