import os
from typing import Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from pyod.models.auto_encoder import AutoEncoder


# --------------------------
# CONFIGURATION
# --------------------------

# Change this if your file has a different name (e.g., "fraudTrain.csv")
DATA_FILE = "creditcard.csv"

# Change this if your label column name is different (e.g., "is_fraud")
LABEL_COLUMN = "Class"

RANDOM_STATE = 42


















# --------------------------
# DATA LOADING & PREPROCESSING
# --------------------------

def load_dataset(file_path: str) -> pd.DataFrame:
    """
    Load the dataset from a CSV file.

    :param file_path: Path to the CSV file.
    :return: Pandas DataFrame containing the dataset.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Could not find dataset file: {file_path}")
    df = pd.read_csv(file_path)
    print(f"Dataset loaded with shape: {df.shape}")
    return df


def split_features_labels(df: pd.DataFrame, label_col: str) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Split the DataFrame into features (X) and labels (y).

    :param df: Original DataFrame with all columns.
    :param label_col: Name of the label/target column.
    :return: (X, y) where X is feature DataFrame and y is label Series.
    """
    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' not found in dataset columns {list(df.columns)}")

    y = df[label_col]
    X = df.drop(columns=[label_col])

    print(f"Features shape: {X.shape}, Labels shape: {y.shape}")
    return X, y


def scale_features(X: pd.DataFrame) -> Tuple[np.ndarray, StandardScaler]:
    """
    Scale feature values using StandardScaler.

    :param X: Feature DataFrame (numeric).
    :return: (X_scaled, scaler) where X_scaled is a NumPy array.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print("Features scaled using StandardScaler.")
    return X_scaled, scaler


# --------------------------
# MODEL TRAINING & EVALUATION
# --------------------------

def train_autoencoder(X_train: np.ndarray, contamination: float) -> AutoEncoder:
    """
    Train a PyOD AutoEncoder on the training data.

    :param X_train: Training feature array (only normal/genuine transactions).
    :param contamination: Estimated fraction of anomalies in the data.
    :return: Trained AutoEncoder model.
    """
    print(f"Training AutoEncoder with contamination={contamination:.6f}")

    model = AutoEncoder(
        contamination=contamination,
        verbose=1
    )



    model.fit(X_train)
    print("AutoEncoder training completed.")
    return model


def evaluate_model(model: AutoEncoder, X_test: np.ndarray, y_test: np.ndarray) -> None:
    """
    Evaluate the trained model on test data.

    :param model: Trained AutoEncoder model.
    :param X_test: Test feature array.
    :param y_test: True labels for test data (0 = normal, 1 = fraud).
    """
    # PyOD convention: 0 = inlier (normal), 1 = outlier (anomaly)
    y_pred = model.predict(X_test)  # binary labels
    y_scores = model.decision_function(X_test)  # higher score = more abnormal

    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred, digits=4))

    print("\n=== Confusion Matrix ===")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)

    # ROC-AUC is useful when we have scores and true binary labels
    try:
        roc_auc = roc_auc_score(y_test, y_scores)
        print(f"\nROC-AUC Score: {roc_auc:.4f}")
    except ValueError:
        print("\nCould not compute ROC-AUC (perhaps only one class present in y_test).")

    # Simple counts
    total_frauds = int((y_test == 1).sum())
    detected_frauds = int(((y_test == 1) & (y_pred == 1)).sum())
    print(f"\nTotal fraud transactions in test data: {total_frauds}")
    print(f"Fraud transactions detected by AutoEncoder: {detected_frauds}")

    # Optional: plot distribution of anomaly scores
    plt.figure()
    plt.hist(y_scores[y_test == 0], bins=50, alpha=0.6, label="Normal")
    plt.hist(y_scores[y_test == 1], bins=50, alpha=0.6, label="Fraud")
    plt.title("Distribution of Anomaly Scores")
    plt.xlabel("Anomaly score")
    plt.ylabel("Count")
    plt.legend()
    plt.tight_layout()
    plt.show()


# --------------------------
# MAIN PIPELINE
# --------------------------

def main() -> None:
    """
    Main execution function for the fraud detection pipeline.
    """
    print("Starting Fraud Detection with PyOD AutoEncoder...")

    # 1. Load dataset
    df = load_dataset(DATA_FILE)

    # Quick peek at the data (optional, but useful in assignment screenshot)
    print("\nFirst 5 rows of the dataset:")
    print(df.head())

    # 2. Split into features and labels
    X, y = split_features_labels(df, LABEL_COLUMN)

    # 3. Scale features
    X_scaled, scaler = scale_features(X)

    # 4. Prepare training and testing data
    #    - Train only on normal transactions (label 0)
    #    - Test on the full dataset (normal + fraud)
    normal_mask = (y == 0)
    X_train = X_scaled[normal_mask]
    X_test = X_scaled
    y_test = y.values

    print(f"\nTraining on normal transactions only: {X_train.shape[0]} samples.")
    print(f"Testing on full dataset (normal + fraud): {X_test.shape[0]} samples.")

    # 5. Estimate contamination (fraction of fraud in the entire dataset)
    fraud_fraction = y.mean()
    print(f"Estimated fraud fraction (contamination): {fraud_fraction:.6f}")

    # 6. Train AutoEncoder
    model = train_autoencoder(X_train, contamination=float(fraud_fraction))

    # 7. Evaluate AutoEncoder
    evaluate_model(model, X_test, y_test)

    print("\nPipeline execution finished.")


if __name__ == "__main__":
    main()
