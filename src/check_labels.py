import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import argparse
import os

def detect_suspicious_entries(file_path, n_neighbors=5, disagreement_threshold=0.5):
    """
    Analyzes a dataset to find rows with potentially flipped labels using KNN.

    A row is considered suspicious if its label disagrees with a certain threshold
    of its k-nearest neighbors.

    Args:
        file_path (str): Path to the CSV data file.
        n_neighbors (int): Number of neighbors to consider.
        disagreement_threshold (float): Fraction of neighbors that must disagree to flag a point.

    Returns:
        list: A list of indices for rows with suspicious labels.
    """
    
    # Load the data
    try:
        dataframe = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: Data file not found at {file_path}")
        return []

    features = dataframe.drop(columns=['species'])
    labels = dataframe['species']

    # We use KNeighborsClassifier as a convenient way to find neighbors.
    # We ask for k+1 neighbors because the closest neighbor to any point is the point itself.
    knn_classifier = KNeighborsClassifier(n_neighbors=n_neighbors + 1)
    knn_classifier.fit(features, labels)

    # Find the k+1 nearest neighbors for every point in the dataset.
    neighbor_distances, neighbor_indices = knn_classifier.kneighbors(features)

    flagged_indices = []
    # Iterate through each data point
    for i in range(len(dataframe)):
        current_label = labels.iloc[i]
        
        # Get the labels of the k *other* neighbors (exclude the point itself)
        neighbor_target_values = neighbor_indices[i][1:]
        neighbor_labels = labels.iloc[neighbor_target_values]
        
        # Count how many neighbors have a different label
        mismatch_count = np.sum(neighbor_labels != current_label)
        
        # Check if the mismatch ratio exceeds our threshold
        if (mismatch_count / n_neighbors) >= disagreement_threshold:
            flagged_indices.append(i)

    print("--- Label Check Report ---")
    print(f"Found {len(flagged_indices)} suspicious rows out of {len(dataframe)}.")
    if flagged_indices:
        print(f"Flagged indices: {flagged_indices}")
    print("--------------")
    
    return flagged_indices

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check for suspicious labels in a dataset using KNN.")
    parser.add_argument("--file-path", type=str, required=True, help="Path to the input CSV file to check.")
    parser.add_argument("--n_neighbors", type=int, default=5, help="Number of nearest neighbors to check against.")
    parser.add_argument("--disagreement-threshold", type=float, default=0.5, help="Fraction of neighbors that must disagree to flag a point.")
    
    args = parser.parse_args()

    detect_suspicious_entries(file_path=args.file_path, n_neighbors=args.n_neighbors, disagreement_threshold=args.disagreement_threshold)
