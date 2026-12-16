
import os
import random
import numpy as np
import tensorflow as tf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tensorflow.keras import layers, models, regularizers


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "animal_sound_model_v2.h5"
)

HISTORY_PATH = os.path.join(
    BASE_DIR, "training_history_v2.csv"
)

CHART_DIR = os.path.join(BASE_DIR, "charts_v2")

CLASSES = [
    "cat", "cow", "crow", "dog", "frog",
    "hen", "insects", "pig", "rooster", "sheep"
]

NUM_CLASSES = len(CLASSES)

RANDOM_SEED = 42
BATCH_SIZE = 16
MAX_EPOCHS = 70
LEARNING_RATE = 0.0003

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


# ============================================================
# LOAD NUMPY DATA
# ============================================================

def load_array(name):

    path = os.path.join(BASE_DIR, name + ".npy")

    if not os.path.exists(path):
        raise FileNotFoundError(
            "Khong tim thay: " + path
        )

    return np.load(path)


# ============================================================
# SPECAUGMENT - TRAINING ONLY
# ============================================================

def spec_augment(mel, label):

    def apply_masks():

        height = tf.shape(mel)[0]
        width = tf.shape(mel)[1]

        # Frequency masking
        f_len = tf.random.uniform(
            (),
            minval=0,
            maxval=13,
            dtype=tf.int32
        )

        f_start = tf.random.uniform(
            (),
            minval=0,
            maxval=height - f_len + 1,
            dtype=tf.int32
        )

        f_index = tf.range(height)

        f_keep = tf.logical_or(
            f_index < f_start,
            f_index >= f_start + f_len
        )

        # Time masking
        t_len = tf.random.uniform(
            (),
            minval=0,
            maxval=25,
            dtype=tf.int32
        )

        t_start = tf.random.uniform(
            (),
            minval=0,
            maxval=width - t_len + 1,
            dtype=tf.int32
        )

        t_index = tf.range(width)

        t_keep = tf.logical_or(
            t_index < t_start,
            t_index >= t_start + t_len
        )

        keep = tf.logical_and(
            f_keep[:, None, None],
            t_keep[None, :, None]
        )

        return mel * tf.cast(keep, mel.dtype)

    # 80% probability
    mel = tf.cond(
        tf.random.uniform(()) < 0.80,
        apply_masks,
        lambda: mel
    )

    return mel, label


# ============================================================
# CNN BLOCK
# ============================================================

def conv_block(x, filters, dropout_rate):

    # Convolution 1
    x = layers.Conv2D(
        filters=filters,
        kernel_size=(3, 3),
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizers.l2(1e-4)
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    # Convolution 2
    x = layers.Conv2D(
        filters=filters,
        kernel_size=(3, 3),
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizers.l2(1e-4)
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    # Pooling
    x = layers.MaxPooling2D(
        pool_size=(2, 2)
    )(x)

    # Dropout
    x = layers.SpatialDropout2D(
        dropout_rate
    )(x)

    return x


# ============================================================
# BUILD CNN MODEL
# ============================================================

def build_model(input_shape):

    inputs = layers.Input(
        shape=input_shape,
        name="mel_spectrogram"
    )

    # Block 1: 32 filters
    x = conv_block(
        inputs, 32, 0.05
    )

    # Block 2: 64 filters
    x = conv_block(
        x, 64, 0.10
    )

    # Block 3: 128 filters
    x = conv_block(
        x, 128, 0.15
    )

    # Block 4: 192 filters
    x = conv_block(
        x, 192, 0.20
    )

    # Global pooling
    avg = layers.GlobalAveragePooling2D()(x)
    mx = layers.GlobalMaxPooling2D()(x)

    x = layers.Concatenate()([avg, mx])

    # Dense classifier
    x = layers.Dense(
        128,
        use_bias=False,
        kernel_regularizer=regularizers.l2(1e-4)
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Dropout(0.40)(x)

    # Output: 10 classes
    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax",
        name="animal_class"
    )(x)

    model = models.Model(
        inputs=inputs,
        outputs=outputs,
        name="AnimalCNN_V2"
    )

    return model


# ============================================================
# SAVE TRAINING CHARTS
# ============================================================

def save_curves(history):

    os.makedirs(CHART_DIR, exist_ok=True)

    epochs = range(
        1,
        len(history.history["accuracy"]) + 1
    )

    # Accuracy
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        epochs,
        history.history["accuracy"],
        label="Training Accuracy"
    )

    ax.plot(
        epochs,
        history.history["val_accuracy"],
        label="Validation Accuracy"
    )

    ax.set_title("CNN V2 - Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        os.path.join(
            CHART_DIR,
            "accuracy_curve_v2.png"
        ),
        dpi=300
    )

    plt.close(fig)

    # Loss
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        epochs,
        history.history["loss"],
        label="Training Loss"
    )

    ax.plot(
        epochs,
        history.history["val_loss"],
        label="Validation Loss"
    )

    ax.set_title("CNN V2 - Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        os.path.join(
            CHART_DIR,
            "loss_curve_v2.png"
        ),
        dpi=300
    )

    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 50)
    print("CNN V2 - ANIMAL SOUND CLASSIFICATION")
    print("=" * 50)

    print("TensorFlow:", tf.__version__)

    # Load data
    X_train = load_array("X_train").astype(
        np.float32, copy=False
    )
    y_train = load_array("y_train").astype(
        np.int64, copy=False
    )

    X_val = load_array("X_val").astype(
        np.float32, copy=False
    )
    y_val = load_array("y_val").astype(
        np.int64, copy=False
    )

    print("\nTRAIN DATA:")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)

    print("\nVALIDATION DATA:")
    print("X_val:", X_val.shape)
    print("y_val:", y_val.shape)

    if X_train.shape[1:] != (128, 216, 1):
        raise ValueError(
            "Input shape khong dung: " +
            str(X_train.shape)
        )

    if X_val.shape[1:] != X_train.shape[1:]:
        raise ValueError(
            "Train va Val khac input shape"
        )

    if len(X_train) != len(y_train):
        raise ValueError("Sai so luong Train")

    if len(X_val) != len(y_val):
        raise ValueError("Sai so luong Val")

    if not np.all(
        (y_train >= 0) & (y_train < NUM_CLASSES)
    ):
        raise ValueError("Train label khong hop le")

    if not np.all(
        (y_val >= 0) & (y_val < NUM_CLASSES)
    ):
        raise ValueError("Val label khong hop le")

    print("\nClass distribution Train:")
    print(np.bincount(y_train, minlength=10))

    print("\nClass distribution Val:")
    print(np.bincount(y_val, minlength=10))

    # ========================================================
    # DATASET
    # ========================================================

    train_ds = (
        tf.data.Dataset.from_tensor_slices(
            (X_train, y_train)
        )
        .shuffle(
            len(y_train),
            seed=RANDOM_SEED,
            reshuffle_each_iteration=True
        )
        .map(
            spec_augment,
            num_parallel_calls=2
        )
        .batch(BATCH_SIZE)
        .prefetch(1)
    )

    val_ds = (
        tf.data.Dataset.from_tensor_slices(
            (X_val, y_val)
        )
        .batch(BATCH_SIZE)
        .prefetch(1)
    )

    # ========================================================
    # CREATE MODEL
    # ========================================================

    model = build_model(
        X_train.shape[1:]
    )

    model.summary()

    # ========================================================
    # COMPILE
    # ========================================================

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE,
            clipnorm=1.0
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # ========================================================
    # CALLBACKS
    # ========================================================

    # Save Best Model
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=MODEL_PATH,
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        verbose=1
    )

    # Early Stopping
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        mode="max",
        patience=12,
        restore_best_weights=False,
        verbose=1
    )

    # Reduce Learning Rate
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        mode="min",
        factor=0.5,
        patience=4,
        min_lr=0.000001,
        verbose=1
    )

    # Save history
    csv_logger = tf.keras.callbacks.CSVLogger(
        HISTORY_PATH,
        append=False
    )

    callbacks = [
        checkpoint,
        early_stopping,
        reduce_lr,
        csv_logger,
        tf.keras.callbacks.TerminateOnNaN()
    ]

    # ========================================================
    # TRAIN
    # ========================================================

    print("\n" + "=" * 50)
    print("START TRAINING")
    print("=" * 50)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=MAX_EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    # ========================================================
    # LOAD BEST MODEL
    # ========================================================

    print("\nLoading Best Model...")

    best_model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    best_epoch = int(
        np.argmax(history.history["val_accuracy"])
    ) + 1

    val_probabilities = best_model.predict(
        X_val,
        batch_size=BATCH_SIZE,
        verbose=0
    )

    val_predictions = np.argmax(
        val_probabilities,
        axis=1
    )

    best_val_accuracy = np.mean(
        val_predictions == y_val
    )

    # ========================================================
    # SAVE CHARTS
    # ========================================================

    save_curves(history)

    # ========================================================
    # RESULTS
    # ========================================================

    print("\n" + "=" * 50)
    print("TRAINING RESULTS")
    print("=" * 50)

    print("Best Epoch:", best_epoch)

    print(
        f"Best Validation Accuracy: "
        f"{best_val_accuracy * 100:.2f}%"
    )

    print("Best Model:", MODEL_PATH)
    print("History:", HISTORY_PATH)
    print("Charts:", CHART_DIR)

    print("\nTraining completed!")
    print("Next: python evaluate.py")


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()
