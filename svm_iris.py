from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "iris.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_PATH = OUTPUT_DIR / "svm_model_summary.json"
KERNEL_COMPARISON_CSV = OUTPUT_DIR / "kernel_comparison_report.csv"
KERNEL_COMPARISON_TXT = OUTPUT_DIR / "kernel_comparison_report.txt"
PREDICTIONS_PATH = OUTPUT_DIR / "svm_predictions_report.csv"
LINEAR_CONFUSION_PATH = OUTPUT_DIR / "confusion_matrix_linear.csv"
RBF_CONFUSION_PATH = OUTPUT_DIR / "confusion_matrix_rbf.csv"
REPORT_PATH = OUTPUT_DIR / "task9_svm_report.txt"

FEATURE_COLUMNS = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
TARGET_COLUMN = "species"
CLASS_NAMES = ["setosa", "versicolor", "virginica"]
CLASS_TO_ID = {name: index for index, name in enumerate(CLASS_NAMES)}
ID_TO_CLASS = {index: name for name, index in CLASS_TO_ID.items()}


def train_test_split_manual(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    shuffled = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    test_count = int(round(len(shuffled) * test_size))
    return shuffled.iloc[test_count:].copy(), shuffled.iloc[:test_count].copy()


def standardize(train_x: np.ndarray, test_x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std[std == 0] = 1
    return (train_x - mean) / std, (test_x - mean) / std, mean, std


def confusion_matrix_df(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    matrix = pd.DataFrame(0, index=CLASS_NAMES, columns=CLASS_NAMES)
    for actual, predicted in zip(y_true, y_pred):
        matrix.loc[ID_TO_CLASS[int(actual)], ID_TO_CLASS[int(predicted)]] += 1
    return matrix


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    matrix = confusion_matrix_df(y_true, y_pred)
    per_class = {}
    for class_id, class_name in ID_TO_CLASS.items():
        tp = int(((y_true == class_id) & (y_pred == class_id)).sum())
        fp = int(((y_true != class_id) & (y_pred == class_id)).sum())
        fn = int(((y_true == class_id) & (y_pred != class_id)).sum())
        support = int((y_true == class_id).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[class_name] = {
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "support": support,
        }
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "macro_precision": float(np.mean([per_class[name]["precision"] for name in CLASS_NAMES])),
        "macro_recall": float(np.mean([per_class[name]["recall"] for name in CLASS_NAMES])),
        "macro_f1": float(np.mean([per_class[name]["f1_score"] for name in CLASS_NAMES])),
        "per_class": per_class,
        "confusion_matrix": matrix.to_dict(),
    }


def train_linear_svm_manual(x_train: np.ndarray, y_train: np.ndarray, epochs: int = 2500, lr: float = 0.025, c: float = 1.0) -> dict:
    weights = np.zeros((len(CLASS_NAMES), x_train.shape[1]))
    bias = np.zeros(len(CLASS_NAMES))

    for _ in range(epochs):
        for row, label in zip(x_train, y_train):
            for class_id in range(len(CLASS_NAMES)):
                binary_label = 1 if label == class_id else -1
                margin = binary_label * (np.dot(weights[class_id], row) + bias[class_id])
                weights[class_id] *= 1 - lr * 0.01
                if margin < 1:
                    weights[class_id] += lr * c * binary_label * row
                    bias[class_id] += lr * c * binary_label

    return {
        "weights": weights,
        "bias": bias,
        "epochs": epochs,
        "learning_rate": lr,
        "regularization_c": c,
    }


def predict_linear_svm(model: dict, x_test: np.ndarray) -> np.ndarray:
    scores = x_test @ model["weights"].T + model["bias"]
    return np.argmax(scores, axis=1).astype(int)


def rbf_kernel(x1: np.ndarray, x2: np.ndarray, gamma: float) -> np.ndarray:
    x1_sq = np.sum(x1**2, axis=1).reshape(-1, 1)
    x2_sq = np.sum(x2**2, axis=1).reshape(1, -1)
    distances = x1_sq + x2_sq - 2 * x1 @ x2.T
    return np.exp(-gamma * distances)


def train_rbf_kernel_classifier(x_train: np.ndarray, y_train: np.ndarray, epochs: int = 35, gamma: float = 0.7) -> dict:
    kernel_train = rbf_kernel(x_train, x_train, gamma)
    alpha = np.zeros((len(CLASS_NAMES), len(x_train)))

    for _ in range(epochs):
        for sample_index, label in enumerate(y_train):
            for class_id in range(len(CLASS_NAMES)):
                binary_label = 1 if label == class_id else -1
                score = np.sum(alpha[class_id] * kernel_train[:, sample_index])
                if binary_label * score <= 0:
                    alpha[class_id, sample_index] += binary_label

    return {
        "alpha": alpha,
        "x_train": x_train,
        "gamma": gamma,
        "epochs": epochs,
    }


def predict_rbf_kernel(model: dict, x_test: np.ndarray) -> np.ndarray:
    kernel_test = rbf_kernel(model["x_train"], x_test, model["gamma"])
    scores = model["alpha"] @ kernel_test
    return np.argmax(scores, axis=0).astype(int)


def fit_predict_with_sklearn(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[dict, np.ndarray, np.ndarray, dict, str]:
    from sklearn.metrics import accuracy_score, precision_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    x_train = train_df[FEATURE_COLUMNS]
    x_test = test_df[FEATURE_COLUMNS]
    y_train = train_df["species_id"]
    y_test = test_df["species_id"]

    linear_model = make_pipeline(StandardScaler(), SVC(kernel="linear", C=1.0))
    rbf_model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale"))
    linear_model.fit(x_train, y_train)
    rbf_model.fit(x_train, y_train)
    linear_pred = linear_model.predict(x_test)
    rbf_pred = rbf_model.predict(x_test)

    summary = {
        "library": "scikit-learn",
        "linear_kernel": {"kernel": "linear", "c": 1.0},
        "rbf_kernel": {"kernel": "rbf", "c": 1.0, "gamma": "scale"},
        "linear_accuracy": float(accuracy_score(y_test, linear_pred)),
        "rbf_accuracy": float(accuracy_score(y_test, rbf_pred)),
        "linear_macro_precision": float(precision_score(y_test, linear_pred, average="macro", zero_division=0)),
        "rbf_macro_precision": float(precision_score(y_test, rbf_pred, average="macro", zero_division=0)),
    }
    return summary, linear_pred, rbf_pred, {}, "scikit-learn SVC"


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    OUTPUT_DIR.mkdir(exist_ok=True)
    df["species_id"] = df[TARGET_COLUMN].map(CLASS_TO_ID)

    missing_values = df.isnull().sum()
    species_counts = df[TARGET_COLUMN].value_counts().sort_index()
    train_df, test_df = train_test_split_manual(df, test_size=0.2, random_state=42)
    y_test = test_df["species_id"].to_numpy(dtype=int)

    try:
        model_summary, linear_predictions, rbf_predictions, scaler_summary, model_name = fit_predict_with_sklearn(train_df, test_df)
    except ModuleNotFoundError:
        x_train_raw = train_df[FEATURE_COLUMNS].to_numpy(dtype=float)
        x_test_raw = test_df[FEATURE_COLUMNS].to_numpy(dtype=float)
        y_train = train_df["species_id"].to_numpy(dtype=int)
        x_train, x_test, mean, std = standardize(x_train_raw, x_test_raw)
        linear_model = train_linear_svm_manual(x_train, y_train)
        rbf_model = train_rbf_kernel_classifier(x_train, y_train)
        linear_predictions = predict_linear_svm(linear_model, x_test)
        rbf_predictions = predict_rbf_kernel(rbf_model, x_test)
        scaler_summary = {
            "mean": {feature: float(value) for feature, value in zip(FEATURE_COLUMNS, mean)},
            "std": {feature: float(value) for feature, value in zip(FEATURE_COLUMNS, std)},
        }
        model_summary = {
            "library": "numpy manual fallback",
            "linear_kernel": {
                "kernel": "linear",
                "training_method": "one-vs-rest hinge-loss gradient updates",
                "epochs": linear_model["epochs"],
                "learning_rate": linear_model["learning_rate"],
                "regularization_c": linear_model["regularization_c"],
                "weights": {
                    ID_TO_CLASS[index]: [float(value) for value in row]
                    for index, row in enumerate(linear_model["weights"])
                },
                "bias": {
                    ID_TO_CLASS[index]: float(value)
                    for index, value in enumerate(linear_model["bias"])
                },
            },
            "rbf_kernel": {
                "kernel": "rbf",
                "training_method": "one-vs-rest kernel margin updates",
                "gamma": rbf_model["gamma"],
                "epochs": rbf_model["epochs"],
                "support_vectors_with_nonzero_alpha": int((np.abs(rbf_model["alpha"]).sum(axis=0) > 0).sum()),
            },
        }
        model_name = "NumPy manual Linear/RBF SVM-style classifier"

    linear_metrics = classification_metrics(y_test, linear_predictions)
    rbf_metrics = classification_metrics(y_test, rbf_predictions)
    linear_confusion = confusion_matrix_df(y_test, linear_predictions)
    rbf_confusion = confusion_matrix_df(y_test, rbf_predictions)
    linear_confusion.to_csv(LINEAR_CONFUSION_PATH)
    rbf_confusion.to_csv(RBF_CONFUSION_PATH)

    comparison_df = pd.DataFrame(
        [
            {
                "kernel": "Linear",
                "accuracy": linear_metrics["accuracy"],
                "macro_precision": linear_metrics["macro_precision"],
                "macro_recall": linear_metrics["macro_recall"],
                "macro_f1": linear_metrics["macro_f1"],
            },
            {
                "kernel": "RBF",
                "accuracy": rbf_metrics["accuracy"],
                "macro_precision": rbf_metrics["macro_precision"],
                "macro_recall": rbf_metrics["macro_recall"],
                "macro_f1": rbf_metrics["macro_f1"],
            },
        ]
    )
    comparison_df.to_csv(KERNEL_COMPARISON_CSV, index=False)

    predictions_df = test_df[[*FEATURE_COLUMNS, TARGET_COLUMN]].copy()
    predictions_df["actual_species"] = [ID_TO_CLASS[int(value)] for value in y_test]
    predictions_df["linear_prediction"] = [ID_TO_CLASS[int(value)] for value in linear_predictions]
    predictions_df["rbf_prediction"] = [ID_TO_CLASS[int(value)] for value in rbf_predictions]
    predictions_df["linear_correct"] = y_test == linear_predictions
    predictions_df["rbf_correct"] = y_test == rbf_predictions
    predictions_df.to_csv(PREDICTIONS_PATH, index=False)

    model_summary.update(
        {
            "model_used": model_name,
            "dataset": "Iris",
            "features": FEATURE_COLUMNS,
            "target": TARGET_COLUMN,
            "class_mapping": CLASS_TO_ID,
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "scaler": scaler_summary,
            "linear_metrics": linear_metrics,
            "rbf_metrics": rbf_metrics,
        }
    )
    MODEL_PATH.write_text(json.dumps(model_summary, indent=2), encoding="utf-8")

    comparison_text = "\n".join(
        [
            "Kernel Comparison Report",
            "=" * 58,
            comparison_df.to_string(index=False),
            "",
            "Linear Confusion Matrix",
            linear_confusion.to_string(),
            "",
            "RBF Confusion Matrix",
            rbf_confusion.to_string(),
        ]
    )
    KERNEL_COMPARISON_TXT.write_text(comparison_text, encoding="utf-8")

    lines = []
    lines.append("Edutech Solution Data Science Internship - Task 9")
    lines.append("=" * 58)
    lines.append("")
    lines.append("Task: Support Vector Machine (SVM) using Iris Dataset")
    lines.append("")
    lines.append("1. Dataset Shape")
    lines.append(f"Rows: {df.shape[0]}")
    lines.append(f"Columns after encoding: {df.shape[1]}")
    lines.append("")
    lines.append("2. Features And Target")
    lines.append(f"Features: {', '.join(FEATURE_COLUMNS)}")
    lines.append(f"Target: {TARGET_COLUMN}")
    lines.append("")
    lines.append("3. Missing Values")
    lines.append(missing_values.to_string())
    lines.append("")
    lines.append("4. Species Distribution")
    lines.append(species_counts.to_string())
    lines.append("")
    lines.append("5. Train-Test Split")
    lines.append(f"Training rows: {len(train_df)}")
    lines.append(f"Testing rows: {len(test_df)}")
    lines.append("Test size: 20%")
    lines.append("Random state: 42")
    lines.append("")
    lines.append("6. SVM Kernels Compared")
    lines.append(comparison_df.to_string(index=False))
    lines.append("")
    lines.append("7. Linear Kernel Confusion Matrix")
    lines.append(linear_confusion.to_string())
    lines.append("")
    lines.append("8. RBF Kernel Confusion Matrix")
    lines.append(rbf_confusion.to_string())
    lines.append("")
    lines.append("9. Interpretation")
    lines.append("- Linear SVM tries to separate classes using straight hyperplanes.")
    lines.append("- RBF kernel can create non-linear boundaries by comparing samples in a transformed feature space.")
    lines.append("- Confusion matrices show class-wise correct and incorrect predictions.")
    lines.append("- Iris petal features make the species mostly separable.")
    lines.append("")
    lines.append("10. Output Files")
    lines.append("outputs/svm_model_summary.json")
    lines.append("outputs/kernel_comparison_report.csv")
    lines.append("outputs/kernel_comparison_report.txt")
    lines.append("outputs/svm_predictions_report.csv")
    lines.append("outputs/confusion_matrix_linear.csv")
    lines.append("outputs/confusion_matrix_rbf.csv")
    lines.append("outputs/task9_svm_report.txt")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("")
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Kernel comparison saved to: {KERNEL_COMPARISON_CSV}")
    print(f"Predictions saved to: {PREDICTIONS_PATH}")
    print(f"Full report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
