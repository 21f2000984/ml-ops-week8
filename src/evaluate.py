import pandas as pd
import joblib
import json
import os
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)
from sklearn.model_selection import train_test_split

def assess_model_performance():
    """
    Loads artifacts, evaluates the model on the correct test set,
    and saves the performance metrics.
    """
    print("--- Model Evaluation ---")

    # Load data
    data_df = pd.read_csv("data/iris.csv")

    # Load artifacts
    try:
        label_encoder = joblib.load("artifacts/label_encoder.joblib")
        ml_model = joblib.load("artifacts/model.joblib")
    except FileNotFoundError as e:
        print(f"Error: {e}. Ensure artifacts exist.")
        return

    # Re-create the exact same train/test split
    _, test_features, _, test_labels = train_test_split(
        data_df.drop(columns=['species']),
        data_df['species'],
        test_size=0.4,
        random_state=42,
        stratify=data_df['species']
    )

    # Predict
    predicted_labels = ml_model.predict(test_features)

    # Compute Metrics
    acc = accuracy_score(test_labels, predicted_labels)
    prec = precision_score(test_labels, predicted_labels, average="macro")
    rec = recall_score(test_labels, predicted_labels, average="macro")
    f1 = f1_score(test_labels, predicted_labels, average="macro")
    class_report = classification_report(test_labels, predicted_labels, target_names=label_encoder.classes_)

    # Save metrics
    eval_metrics = {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1
    }

    os.makedirs("artifacts", exist_ok=True)
    with open("artifacts/metrics.json", "w") as f:
        json.dump(eval_metrics, f, indent=4)
    
    print("Metrics saved.")

    # Print reports
    print("\n--- Evaluation Complete ---")
    print(json.dumps(eval_metrics, indent=2))
    print("\n--- Classification Report ---\n")
    print(class_report)
    print("---------------------------\n")


if __name__ == "__main__":
    assess_model_performance()
