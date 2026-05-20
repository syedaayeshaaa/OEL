import matplotlib.pyplot as plt

# Feature Importance Plot

def plot_feature_importance(model, feature_names):

    importance = model.feature_importances_

    plt.figure(figsize=(8, 5))

    plt.bar(feature_names, importance)

    plt.title("Feature Importance")

    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig("results/feature_importance.png")

    plt.close()


# Cluster Plot

def plot_clusters(X, clusters):

    plt.figure(figsize=(8, 5))

    plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=clusters)

    plt.title("Soil Clusters")

    plt.xlabel(X.columns[0])
    plt.ylabel(X.columns[1])

    plt.savefig("results/cluster_plot.png")

    plt.close()


# Residual Plot

def plot_residuals(y_true, predictions):

    residuals = y_true - predictions

    plt.figure(figsize=(8, 5))

    plt.scatter(predictions, residuals)

    plt.axhline(y=0)

    plt.title("Residual Plot")

    plt.xlabel("Predictions")
    plt.ylabel("Residuals")

    plt.savefig("results/residual_plot.png")

    plt.close()