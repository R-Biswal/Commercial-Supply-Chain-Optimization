import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_percentage_error

class DemandForecaster:
    """
    Lightweight, interpretable demand forecaster using Linear Regression
    with trend, day-of-week, and day-of-year features.
    Provides point estimates and standard errors for confidence bounds.
    """
    def __init__(self, df_demand: pd.DataFrame):
        self.df = df_demand.copy()
        self.df['date'] = pd.to_datetime(self.df['date'])

    def _prepare_features(self, df_sub: pd.DataFrame):
        df_sub = df_sub.sort_values('date').copy()
        df_sub['time_idx'] = (df_sub['date'] - df_sub['date'].min()).dt.days
        df_sub['day_of_week'] = df_sub['date'].dt.dayofweek
        df_sub['sin_day_year'] = np.sin(2 * np.pi * df_sub['date'].dt.dayofyear / 365)
        df_sub['cos_day_year'] = np.cos(2 * np.pi * df_sub['date'].dt.dayofyear / 365)
        
        feature_cols = ['time_idx', 'day_of_week', 'sin_day_year', 'cos_day_year']
        return df_sub, feature_cols

    def forecast_hub_product(self, hub: str, product: str, forecast_days: int = 30):
        """
        Forecasts daily demand for a specific hub and product over a future horizon.
        Returns:
            summary_dict: dict with forecasted total mean demand, std dev, and daily values.
        """
        mask = (self.df['hub'] == hub) & (self.df['product'] == product)
        df_sub = self.df[mask].copy()

        if df_sub.empty:
            raise ValueError(f"No data found for Hub: {hub}, Product: {product}")

        df_sub, feature_cols = self._prepare_features(df_sub)

        X = df_sub[feature_cols].values
        y = df_sub['daily_demand'].values

        # Fit simple Linear Regression model
        model = LinearRegression()
        model.fit(X, y)
        y_pred = model.predict(X)
        
        # ---------------------------------------------------------
        # MODEL DIAGNOSTICS (Added for the Learner)
        # ---------------------------------------------------------
        # R-squared (R2) tells us what % of the variance in demand is explained by our model.
        # 1.0 is perfect, 0.0 is terrible.
        r2 = r2_score(y, y_pred)
        
        # Mean Absolute Percentage Error (MAPE) tells us on average how far off our predictions are (as a %).
        # 0.0 is perfect. If MAPE is 0.10, we are off by 10% on average.
        mape = mean_absolute_percentage_error(y, y_pred)
        
        # Calculate residual standard deviation (uncertainty metric)
        residuals = y - y_pred
        std_error = np.std(residuals)

        # Prepare future dates features
        last_date = df_sub['date'].max()
        future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=forecast_days, freq='D')
        
        df_future = pd.DataFrame({'date': future_dates})
        df_future['time_idx'] = (df_future['date'] - self.df['date'].min()).dt.days
        df_future['day_of_week'] = df_future['date'].dt.dayofweek
        df_future['sin_day_year'] = np.sin(2 * np.pi * df_future['date'].dt.dayofyear / 365)
        df_future['cos_day_year'] = np.cos(2 * np.pi * df_future['date'].dt.dayofyear / 365)

        X_future = df_future[feature_cols].values
        future_predictions = model.predict(X_future)
        future_predictions = np.maximum(5.0, future_predictions) # Ensure non-negative

        total_mean_demand = np.sum(future_predictions)
        daily_mean_demand = np.mean(future_predictions)

        return {
            "hub": hub,
            "product": product,
            "forecast_days": forecast_days,
            "total_mean_demand": round(float(total_mean_demand), 2),
            "daily_mean_demand": round(float(daily_mean_demand), 2),
            "daily_std_error": round(float(std_error), 2),
            "r2_score": round(float(r2), 3),
            "mape": round(float(mape), 3),
            "future_dates": [d.strftime("%Y-%m-%d") for d in future_dates],
            "daily_predictions": [round(float(p), 2) for p in future_predictions]
        }

    def forecast_all_hubs(self, forecast_days: int = 30):
        """
        Generates aggregated demand forecasts across all hub and product combinations.
        """
        results = []
        hubs = self.df['hub'].unique()
        products = self.df['product'].unique()

        for h in hubs:
            for p in products:
                res = self.forecast_hub_product(h, p, forecast_days)
                results.append(res)

        return pd.DataFrame(results)
