import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def run_clustering():
    print("\n===== Running Clustering (With Interpretation) =====")

    df = pd.read_csv("data/fitbit_data.csv")

    if "Unnamed: 0" in df.columns:
        df = df.drop("Unnamed: 0", axis=1)

    # Drop target column
    df_cluster = df.drop("Calories_Burned (kcal)", axis=1)

    # Use numeric features
    X = df_cluster.select_dtypes(include=["int64", "float64"])

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    # KMeans
    kmeans = KMeans(n_clusters=3, random_state=42)
    clusters = kmeans.fit_predict(X_scaled)

        # Add cluster labels
    df_cluster["Cluster"] = clusters

    # Silhouette Score
    score = silhouette_score(X_scaled, clusters)
    print("Silhouette Score:", score)

    # Only numeric columns for mean
    numeric_cols = df_cluster.select_dtypes(include=["int64", "float64"]).columns

    print("\nCluster Feature Means:")
    print(df_cluster.groupby("Cluster")[numeric_cols].mean())