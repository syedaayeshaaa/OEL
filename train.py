from preprocessing import load_dataset, preprocess_data

from models import (
    train_decision_tree,
    train_cluster_model,
    train_regression_model
)

from utils import (
    plot_feature_importance,
    plot_clusters,
    plot_residuals
)


# ==========================
# Load Dataset
# ==========================

print("Loading dataset...")


df = load_dataset()


# ==========================
# Preprocess Data
# ==========================

X, y, X_train, X_test, y_train, y_test = preprocess_data(df)


# ==========================
# Decision Tree
# ==========================

print("Training Decision Tree...")


dt_model = train_decision_tree(
    X_train,
    X_test,
    y_train,
    y_test
)


# ==========================
# Clustering
# ==========================

print("Training Clustering Model...")

cluster_model, clusters = train_cluster_model(X)


# ==========================
# Regression
# ==========================

print("Training Regression Model...")

reg_model, y_test_reg, predictions = train_regression_model(
    X_train,
    X_test
)


# ==========================
# Visualizations
# ==========================

print("Generating visualizations...")

plot_feature_importance(dt_model, X.columns)

plot_clusters(X, clusters)

plot_residuals(y_test_reg, predictions)


print("\nAll models trained successfully!")