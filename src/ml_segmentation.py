import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def aggregate_zone_features(df_demand: pd.DataFrame) -> pd.DataFrame:
    """
    Groups historical daily demand by Demand Zone (if available) or Hub.
    In our synthetic data, zones aren't directly in df_demand, only hubs.
    So we will cluster the Hubs based on their demand volume and volatility.
    """
    # Calculate Total Volume and Volatility (Std Dev) for each Hub
    hub_stats = df_demand.groupby('hub').agg(
        total_volume=('daily_demand', 'sum'),
        demand_volatility=('daily_demand', 'std'),
        avg_daily_demand=('daily_demand', 'mean')
    ).reset_index()
    
    return hub_stats

def cluster_hubs(hub_stats: pd.DataFrame, n_clusters: int = 2) -> pd.DataFrame:
    """
    Uses K-Means Machine Learning to cluster Hubs into categories based on 
    their demand behavior. This helps in tailoring specific supply chain strategies.
    
    Why K-Means? It's simple, interpretable, and perfect for learners to understand
    unsupervised learning.
    """
    # -------------------------------------------------------------
    # STEP 1: Feature Scaling (Crucial for ML)
    # -------------------------------------------------------------
    # Volume is in thousands, but Volatility might be in tens. 
    # If we don't scale, the ML model will only care about Volume.
    # StandardScaler forces all features to have mean=0 and variance=1.
    features = ['total_volume', 'demand_volatility']
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(hub_stats[features])
    
    # -------------------------------------------------------------
    # STEP 2: K-Means Clustering
    # -------------------------------------------------------------
    # Note: Since we only have 4 hubs, n_clusters=2 is the most logical choice.
    # We will just divide them into 2 groups (e.g. "High Volume Core", "Secondary Volatile").
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    hub_stats['Cluster_ID'] = kmeans.fit_predict(scaled_data)
    
    # Optional: Calculate Silhouette Score to check cluster quality
    # (Only works if n_samples > n_clusters)
    if len(hub_stats) > n_clusters:
        score = silhouette_score(scaled_data, hub_stats['Cluster_ID'])
        hub_stats['Silhouette_Score'] = round(float(score), 3)
    else:
        hub_stats['Silhouette_Score'] = None
        
    # -------------------------------------------------------------
    # STEP 3: Business Logic Mapping (Making it useful for humans)
    # -------------------------------------------------------------
    # We want to give human-readable names to the clusters based on their stats
    def assign_strategy(row):
        # Find which cluster has higher average volume overall
        cluster_means = hub_stats.groupby('Cluster_ID')['total_volume'].mean()
        high_vol_cluster = cluster_means.idxmax()
        
        if row['Cluster_ID'] == high_vol_cluster:
            return "Tier 1: Core Distribution Hub (Prioritize Safety Stock)"
        else:
            return "Tier 2: Secondary Hub (Focus on Cost Efficiency)"
            
    hub_stats['Business_Strategy'] = hub_stats.apply(assign_strategy, axis=1)
    
    return hub_stats
