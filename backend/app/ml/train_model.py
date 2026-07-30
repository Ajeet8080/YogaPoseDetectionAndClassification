import os
import json
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


def train_model():

    dataset_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "data",
        "YogaPose_Final_Dataset.csv"
    )

    model_dir = os.path.join(
        os.path.dirname(__file__),
        "model"
    )

    os.makedirs(model_dir, exist_ok=True)


    print("Loading dataset...")
    df = pd.read_csv(dataset_path)


    X = df.drop("Label", axis=1)
    y_text = df["Label"]


    encoder = LabelEncoder()
    y = encoder.fit_transform(y_text)


    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )


    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )


    print("Training model...")
    model.fit(X_train, y_train)


    prediction = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        prediction
    )

    print("Accuracy:", accuracy)


    joblib.dump(
        model,
        os.path.join(model_dir,"model.pkl")
    )


    joblib.dump(
        encoder,
        os.path.join(model_dir,"label_encoder.pkl")
    )


    with open(
        os.path.join(model_dir,"feature_columns.json"),
        "w"
    ) as f:
        json.dump(
            list(X.columns),
            f
        )


    print("Model saved successfully!")


if __name__ == "__main__":
    train_model()