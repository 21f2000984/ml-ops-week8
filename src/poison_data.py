import pandas as pd
import numpy as np
import argparse
import os
import random

def corrupt_labels(source_path, destination_path, corruption_rate):
    """
    Loads a CSV, flips the labels for a specified percentage of rows,
    and saves the result.

    Args:
        source_path (str): Path to the original CSV file.
        destination_path (str): Path to save the poisoned CSV file.
        corruption_rate (float): The percentage of labels to flip (e.g., 0.10 for 10%).
    """
    # Load the dataset
    dataset = pd.read_csv(source_path)
    
    # Get the unique labels in the target column
    unique_targets = dataset['species'].unique().tolist()
    if len(unique_targets) < 2:
        print("Error: Not enough classes to flip labels.")
        return

    # Determine the number of rows to poison
    total_rows = len(dataset)
    num_to_corrupt = int(total_rows * corruption_rate)

    if num_to_corrupt == 0 and corruption_rate > 0:
        print(f"Warning: Corruption rate is too low. No labels flipped.")
        dataset.to_csv(destination_path, index=False)
        return

    print(f"Flipping labels for {num_to_corrupt} of {total_rows} rows ({corruption_rate * 100:.2f}%)...")
    
    # Create a copy to modify
    corrupted_dataset = dataset.copy()

    # Select random row indices to poison
    corruption_indices = np.random.choice(dataset.index, size=num_to_corrupt, replace=False)

    # Flip the label for each selected row
    for index in corruption_indices:
        original_target = corrupted_dataset.loc[index, 'species']
        # Create a list of possible new labels
        possible_new_targets = [target for target in unique_targets if target != original_target]
        # Choose a new label randomly
        new_target = random.choice(possible_new_targets)
        # Apply the flipped label
        corrupted_dataset.loc[index, 'species'] = new_target
    
    # Ensure the output directory exists
    os.makedirs(os.path.dirname(destination_path), exist_ok=True)
    corrupted_dataset.to_csv(destination_path, index=False)
    print(f"Corrupted data saved to {destination_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Poison a dataset by flipping labels.")
    parser.add_argument("--source-path", type=str, default="data/iris.csv", help="Path to the input CSV file.")
    parser.add_argument("--destination-path", type=str, default="data/iris_poisoned.csv", help="Path for the poisoned output CSV.")
    parser.add_argument("--corruption-rate", type=float, required=True, help="Fraction of labels to flip (e.g., 0.05 for 5%).")
    
    args = parser.parse_args()

    if not 0.0 <= args.corruption_rate <= 1.0:
        raise ValueError("Corruption rate must be between 0.0 and 1.0")

    corrupt_labels(args.source_path, args.destination_path, args.corruption_rate)
