import pandas as pd
import joblib
import matplotlib.pyplot as plt
import os
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split

def generate_and_save_visuals():
    """
    Loads artifacts, evaluates the model, and plots and saves
    the confusion matrix and classification report as a single image.
    """
    print("--- Plotting Metrics ---")

    # Load data
    data_frame = pd.read_csv("data/iris.csv")

    # Load artifacts
    try:
        encoder = joblib.load("artifacts/label_encoder.joblib")
        model_instance = joblib.load("artifacts/model.joblib")
    except FileNotFoundError as e:
        print(f"Error: {e}. Ensure artifacts exist.")
        return

    # Re-create the exact same train/test split
    _, test_features, _, ground_truth_labels = train_test_split(
        data_frame.drop(columns=['species']),
        data_frame['species'],
        test_size=0.4,
        random_state=42,
        stratify=data_frame['species']
    )

    # Predict
    model_predictions = model_instance.predict(test_features)

    # Generate Metrics for Plotting
    report_dictionary = classification_report(ground_truth_labels, model_predictions, target_names=encoder.classes_, output_dict=True)
    conf_matrix = confusion_matrix(ground_truth_labels, model_predictions)
    report_dataframe = pd.DataFrame(report_dictionary).transpose()

    # Plot
    figure, axes = plt.subplots(1, 2, figsize=(14, 6))
    figure.suptitle("Model Performance", fontsize=16)

    # Plot 1: Confusion Matrix
    matrix_display = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=encoder.classes_)
    matrix_display.plot(ax=axes[0], cmap="Blues", values_format='d')
    axes[0].set_title("Confusion Matrix")

    # Plot 2: Classification Report Table
    axes[1].axis("off") # Hide axes
    report_table = axes[1].table(
        cellText=report_dataframe.round(2).values,
        rowLabels=report_dataframe.index,
        colLabels=report_dataframe.columns,
        cellLoc='center',
        loc='center'
    )
    report_table.auto_set_font_size(False)
    report_table.set_fontsize(10)
    report_table.scale(1.2, 1.2)
    axes[1].set_title("Classification Report", pad=20)

    # Save plot
    os.makedirs("artifacts", exist_ok=True)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig("artifacts/metrics.png")
    
    print("Metrics plot saved.")

if __name__ == "__main__":
    generate_and_save_visuals()
