import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib


def load_dataset():

    df = pd.read_csv("data/crop_recommendation.csv")

    return df


def preprocess_data(df):

    X = df.drop("label", axis=1)
    y = df["label"]

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    joblib.dump(scaler, "models/scaler.pkl")

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=0.2,
        random_state=42
    )

    return X, y, X_train, X_test, y_train, y_test