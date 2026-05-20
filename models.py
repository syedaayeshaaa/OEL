import joblib
import numpy as np

from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score
)


# Decision Tree Classifier

def train_decision_tree(X_train, X_test, y_train, y_test):

    model = DecisionTreeClassifier(
        criterion='entropy',
        random_state=42,
        max_depth=5
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        average='weighted'
    )

    recall = recall_score(
        y_test,
        predictions,
        average='weighted'
    )

    print("\n===== Decision Tree Results =====")
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)

    joblib.dump(model, "models/decision_tree.pkl")

    return model


# KMeans Clustering

def train_cluster_model(X):

    model = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    clusters = model.fit_predict(X)

    score = silhouette_score(X, clusters)

    print("\n===== Clustering Results =====")
    print("Silhouette Score:", score)

    joblib.dump(model, "models/cluster.pkl")

    return model, clusters


# Linear Regression

def train_regression_model(X_train, X_test):

    # Artificial numeric target for demo
    # You can replace this with real crop yield dataset

    y_train_reg = np.random.randint(20, 100, len(X_train))
    y_test_reg = np.random.randint(20, 100, len(X_test))

    model = LinearRegression()

    model.fit(X_train, y_train_reg)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test_reg, predictions)

    rmse = np.sqrt(mean_squared_error(y_test_reg, predictions))

    r2 = r2_score(y_test_reg, predictions)

    print("\n===== Regression Results =====")
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2 Score:", r2)

    joblib.dump(model, "models/regression.pkl")

    return model, y_test_reg, predictions