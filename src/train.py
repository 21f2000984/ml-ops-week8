import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn import metrics
import joblib
import mlflow
from mlflow.models import infer_signature
from google.cloud import aiplatform, storage
import argparse

# Configuration
PROJECT_ID = "learned-balm-461612-k4"
LOCATION = "us-central1"
BUCKET_URI = "gs://learned-balm-461612-k4"
MODEL_ARTIFACT_DIR = "my-models/iris-classifier-week-8"
REPOSITORY = "iris-classifier-repo"
IMAGE = "iris-classifier-img"
MODEL_DISPLAY_NAME = "iris-classifier"

# MLflow Tracking URI
if os.getenv('CI'):
    mlflow_tracking_uri = "file:./mlruns"
    REGISTERED_MODEL_NAME = ""
else:
    mlflow_tracking_uri = "http://34.60.229.246:8100"
    REGISTERED_MODEL_NAME = "iris-classifier-gcp"

# Initialize clients and MLflow
aiplatform.init(project=PROJECT_ID, location=LOCATION, staging_bucket=BUCKET_URI)
mlflow.set_tracking_uri(mlflow_tracking_uri)
mlflow.set_experiment("Iris_Classification_Experiment")

# Helper Function for GCS Upload
def upload_to_gcs(bucket_name, source_file, destination_blob):
    """Uploads a file to the specified GCS bucket."""
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(destination_blob)
    blob.upload_from_filename(source_file)
    print(f"Uploaded {source_file} to gs://{bucket_name}/{destination_blob}")

# Main Logic
def main(data_path):
    # 1. Load Data
    raw_data = pd.read_csv(data_path)

    # 2. Split Data
    training_data, testing_data = train_test_split(raw_data, test_size=0.4, stratify=raw_data['species'], random_state=42)

    train_features = training_data[['sepal_length','sepal_width','petal_length','petal_width']]
    train_labels = training_data.species
    test_features = testing_data[['sepal_length','sepal_width','petal_length','petal_width']]
    test_labels = testing_data.species

    # 3. Fit Label Encoder
    label_encoder = LabelEncoder()
    label_encoder.fit(train_labels)

    # 4. Train Model
    model_params = {
        "max_depth": 4,
        "random_state": 1
    }
    classifier = DecisionTreeClassifier(**model_params)
    classifier.fit(train_features, train_labels)

    # 5. Evaluate Model
    predictions = classifier.predict(test_features)
    accuracy = metrics.accuracy_score(predictions, test_labels)
    print(f'Decision Tree Accuracy: {accuracy:.3f}')

    # 6. Save and Upload Artifacts
    os.makedirs("artifacts", exist_ok=True)
    joblib.dump(classifier, "artifacts/model.joblib")
    joblib.dump(label_encoder, "artifacts/label_encoder.joblib")

    bucket_name_str = BUCKET_URI.replace("gs://", "")
    model_gcs_path = f"{MODEL_ARTIFACT_DIR}/model.joblib"
    encoder_gcs_path = f"{MODEL_ARTIFACT_DIR}/label_encoder.joblib"

    upload_to_gcs(bucket_name_str, "artifacts/model.joblib", model_gcs_path)
    upload_to_gcs(bucket_name_str, "artifacts/label_encoder.joblib", encoder_gcs_path)

    # 7. Log Experiment with MLflow
    with mlflow.start_run() as run:
        mlflow.log_params(model_params)
        mlflow.log_metric("accuracy", accuracy)
        mlflow.set_tag("Training Info", "Decision tree for IRIS data")

        model_signature = infer_signature(train_features, classifier.predict(train_features))
        
        mlflow.sklearn.log_model(
            sk_model=classifier,
            artifact_path="iris_model",
            signature=model_signature,
            input_example=train_features.head(1),
            registered_model_name=REGISTERED_MODEL_NAME if REGISTERED_MODEL_NAME else None,
        )

    # 8. Deploy to Vertex AI
    if not os.getenv('CI'):
        print("\n--- Deploying to Vertex AI ---")
        vertex_model = aiplatform.Model.upload(
            display_name=MODEL_DISPLAY_NAME,
            artifact_uri=f"{BUCKET_URI}/{MODEL_ARTIFACT_DIR}",
            serving_container_image_uri="us-docker.pkg.dev/vertex-ai/prediction/sklearn-cpu.1-3:latest",
            serving_container_environment_variables={
                "MODEL_BASE_PATH": f"/gcs/{bucket_name_str}/{MODEL_ARTIFACT_DIR}"
            },
            description="Iris classifier."
        )

        endpoint = aiplatform.Endpoint.create(
            display_name=f"{MODEL_DISPLAY_NAME}-endpoint",
            project=PROJECT_ID,
            location=LOCATION
        )

        vertex_model.deploy(
            endpoint=endpoint,
            deployed_model_display_name=MODEL_DISPLAY_NAME,
            machine_type="n1-standard-2",
            min_replica_count=1,
            max_replica_count=1,
            traffic_split={"0": 100},
            traffic_percentage=100,
            sync=True
        )
        print("Model deployed to endpoint.")
    else:
        print("\nCI environment. Skipping Vertex AI deployment.")

    print("\n--- Script Finished ---")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train an Iris classifier.")
    parser.add_argument("--data-path", type=str, default="data/iris.csv", help="Path to the input CSV file.")
    args = parser.parse_args()
    main(args.data_path)
