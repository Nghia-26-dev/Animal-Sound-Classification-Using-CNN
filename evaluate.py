
import os
import csv
import numpy as np
import tensorflow as tf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_fscore_support
)


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "animal_sound_model_v2.h5"
)

CHART_DIR = os.path.join(BASE_DIR, "charts_v2")

CLASSES = [
    "cat", "cow", "crow", "dog", "frog",
    "hen", "insects", "pig", "rooster", "sheep"
]

NUM_CLASSES = len(CLASSES)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 50)
    print("CNN V2 - MODEL EVALUATION")
    print("=" * 50)

    # ========================================================
    # LOAD TEST DATA
    # ========================================================

    X_test = np.load(
        os.path.join(BASE_DIR, "X_test.npy")
    )

    y_test = np.load(
        os.path.join(BASE_DIR, "y_test.npy")
    )

    print("\nTEST DATA:")
    print("X_test:", X_test.shape)
    print("y_test:", y_test.shape)

    if X_test.shape[1:] != (128, 216, 1):
        raise ValueError("Invalid test input shape")

    # ========================================================
    # LOAD BEST MODEL
    # ========================================================

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Khong tim thay Best Model: " + MODEL_PATH
        )

    print("\nLoading Best Model...")

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    print("Model loaded successfully!")

    # ========================================================
    # PREDICTION
    # ========================================================

    probabilities = model.predict(
        X_test,
        batch_size=16,
        verbose=1
    )

    y_pred = np.argmax(
        probabilities,
        axis=1
    )

    # ========================================================
    # TEST ACCURACY
    # ========================================================

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    # Cross-entropy, khong bao gom L2 regularization
    test_loss = tf.keras.losses.sparse_categorical_crossentropy(
        y_test,
        probabilities
    )

    test_loss = float(
        tf.reduce_mean(test_loss).numpy()
    )

    correct = int(np.sum(y_test == y_pred))
    wrong = len(y_test) - correct

    print("\n" + "=" * 50)
    print("TEST RESULTS")
    print("=" * 50)

    print("Total samples:", len(y_test))
    print("Correct:", correct)
    print("Wrong:", wrong)

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    # ========================================================
    # CLASSIFICATION REPORT
    # ========================================================

    print("\n" + "=" * 50)
    print("CLASSIFICATION REPORT")
    print("=" * 50)

    print(
        classification_report(
            y_test,
            y_pred,
            labels=np.arange(NUM_CLASSES),
            target_names=CLASSES,
            digits=4,
            zero_division=0
        )
    )

    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=np.arange(NUM_CLASSES)
    )

    print("\nCONFUSION MATRIX:")
    print(cm)

    os.makedirs(
        CHART_DIR,
        exist_ok=True
    )

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=CLASSES
    )

    disp.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        xticks_rotation=45,
        colorbar=True
    )

    ax.set_title("CNN V2 - Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            CHART_DIR,
            "confusion_matrix_v2.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # ========================================================
    # PRECISION, RECALL, F1-SCORE
    # ========================================================

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_test,
            y_pred,
            labels=np.arange(NUM_CLASSES),
            zero_division=0
        )
    )

    x = np.arange(NUM_CLASSES)
    width = 0.26

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    ax.bar(
        x - width,
        precision,
        width,
        label="Precision"
    )

    ax.bar(
        x,
        recall,
        width,
        label="Recall"
    )

    ax.bar(
        x + width,
        f1,
        width,
        label="F1-score"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        CLASSES,
        rotation=35,
        ha="right"
    )

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")

    ax.set_title(
        "CNN V2 - Precision, Recall, F1-score"
    )

    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            CHART_DIR,
            "precision_recall_f1_v2.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # ========================================================
    # DETAILED TEST PREDICTIONS
    # ========================================================

    print("\n" + "=" * 50)
    print("DETAILED TEST PREDICTIONS")
    print("=" * 50)

    csv_path = os.path.join(
        CHART_DIR,
        "test_predictions_v2.csv"
    )

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "Index",
            "Actual",
            "Predicted",
            "Confidence",
            "Result"
        ])

        for i in range(len(y_test)):

            actual_index = int(y_test[i])
            predicted_index = int(y_pred[i])

            actual = CLASSES[actual_index]
            predicted = CLASSES[predicted_index]

            confidence = (
                probabilities[i, predicted_index] * 100
            )

            if actual_index == predicted_index:
                status = "CORRECT"
            else:
                status = "WRONG"

            print(
                f"{i + 1:02d}. "
                f"Actual: {actual:8s} | "
                f"Predicted: {predicted:8s} | "
                f"Confidence: {confidence:6.2f}% | "
                f"{status}"
            )

            writer.writerow([
                i + 1,
                actual,
                predicted,
                round(float(confidence), 2),
                status
            ])

    # ========================================================
    # SUMMARY
    # ========================================================

    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)

    print(f"Total samples : {len(y_test)}")
    print(f"Correct       : {correct}")
    print(f"Wrong         : {wrong}")
    print(f"Test Accuracy : {accuracy * 100:.2f}%")

    print("\nCharts saved to:", CHART_DIR)
    print("CSV saved to:", csv_path)

    print("\nEvaluation completed!")


if __name__ == "__main__":
    main()
