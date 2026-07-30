import pulp
import pandas as pd

class SupplyChainMILPOptimizer:
    """
    Mixed-Integer Linear Programming (MILP) Optimizer for Multi-Echelon Supply Chain Allocation.
    Uses PuLP solver to minimize total costs (shipping, holding, stockout penalties)
    while strictly satisfying regional demand, hub capacity limits, and service-level constraints.
    """
    def __init__(self, df_hubs: pd.DataFrame, df_shipping: pd.DataFrame):
        self.df_hubs = df_hubs.copy()
        self.df_shipping = df_shipping.copy()

    def optimize_allocation(self, demand_forecast_matrix: dict, min_service_level: float = 0.98):
        """
        Runs PuLP Linear Programming Solver.
        Args:
            demand_forecast_matrix: dict mapping (zone, product) -> demand_qty
            min_service_level: float (e.g., 0.98 for 98% SLA)
        Returns:
            dict containing solver status, total minimized cost, breakdown by cost category,
            and shipping allocation dataframe.
        """
        hubs = self.df_hubs['hub'].unique().tolist()
        shipping_lookup = self.df_shipping.set_index(['hub', 'demand_zone'])['shipping_cost_per_unit'].to_dict()
        holding_cost_lookup = self.df_hubs.set_index('hub')['holding_cost_per_unit'].to_dict()
        capacity_lookup = self.df_hubs.set_index('hub')['max_capacity'].to_dict()
        stockout_penalty_lookup = self.df_hubs.set_index('hub')['stockout_penalty_per_unit'].to_dict()

        zones = list(set(z for (z, p) in demand_forecast_matrix.keys()))
        products = list(set(p for (z, p) in demand_forecast_matrix.keys()))

        # 1. Initialize PuLP Problem (Minimize Cost)
        prob = pulp.LpProblem("MultiEchelon_SupplyChain_Optimization", pulp.LpMinimize)

        # 2. Define Decision Variables: X[h, z, p] = quantity shipped from hub h to zone z for product p
        X = pulp.LpVariable.dicts("Ship_Qty",
                                  ((h, z, p) for h in hubs for z in zones for p in products),
                                  lowBound=0,
                                  cat=pulp.LpContinuous)

        # Unfulfilled demand penalty variable
        Unfulfilled = pulp.LpVariable.dicts("Unfulfilled_Demand",
                                           ((z, p) for z in zones for p in products),
                                           lowBound=0,
                                           cat=pulp.LpContinuous)

        # 3. Objective Function: Minimize (Shipping Costs + Holding Costs + Penalty Costs)
        shipping_cost_expr = pulp.lpSum(X[h, z, p] * shipping_lookup.get((h, z), 10.0)
                                        for h in hubs for z in zones for p in products)

        holding_cost_expr = pulp.lpSum(X[h, z, p] * holding_cost_lookup.get(h, 2.5) * 0.1
                                       for h in hubs for z in zones for p in products)

        penalty_cost_expr = pulp.lpSum(Unfulfilled[z, p] * 25.0
                                       for z in zones for p in products)

        prob += shipping_cost_expr + holding_cost_expr + penalty_cost_expr, "Total_Operational_Cost"

        # 4. Constraints
        # Constraint A: Demand Satisfaction & SLA Target per (zone, product)
        for z in zones:
            for p in products:
                dem = demand_forecast_matrix.get((z, p), 0)
                prob += (pulp.lpSum(X[h, z, p] for h in hubs) + Unfulfilled[z, p] == dem), f"Demand_Balance_{z}_{p}"
                prob += (pulp.lpSum(X[h, z, p] for h in hubs) >= min_service_level * dem), f"SLA_Constraint_{z}_{p}"

        # Constraint B: Hub Maximum Capacity Limits
        for h in hubs:
            max_cap = capacity_lookup.get(h, 50000)
            prob += (pulp.lpSum(X[h, z, p] for z in zones for p in products) <= max_cap), f"Hub_Capacity_{h}"

        # 5. Solve LP problem using default CBC solver
        solver = pulp.PULP_CBC_CMD(msg=False)
        prob.solve(solver)

        status_str = pulp.LpStatus[prob.status]

        # Extract Results
        results_list = []
        total_units_shipped = 0
        for h in hubs:
            for z in zones:
                for p in products:
                    qty = X[h, z, p].varValue or 0.0
                    if qty > 0.001:
                        unit_ship_cost = shipping_lookup.get((h, z), 10.0)
                        results_list.append({
                            "Hub": h,
                            "Demand_Zone": z,
                            "Product": p,
                            "Shipped_Units": round(qty, 1),
                            "Shipping_Cost": round(qty * unit_ship_cost, 2)
                        })
                        total_units_shipped += qty

        df_results = pd.DataFrame(results_list)
        total_cost = pulp.value(prob.objective) or 0.0
        ship_cost_val = pulp.value(shipping_cost_expr) or 0.0
        hold_cost_val = pulp.value(holding_cost_expr) or 0.0
        pen_cost_val = pulp.value(penalty_cost_expr) or 0.0

        return {
            "solver_status": status_str,
            "total_optimal_cost": round(float(total_cost), 2),
            "shipping_cost_subtotal": round(float(ship_cost_val), 2),
            "holding_cost_subtotal": round(float(hold_cost_val), 2),
            "penalty_cost_subtotal": round(float(pen_cost_val), 2),
            "total_units_shipped": round(float(total_units_shipped), 1),
            "min_service_level_target_pct": round(min_service_level * 100, 1),
            "allocation_dataframe": df_results
        }
