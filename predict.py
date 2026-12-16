
import os
import sys
import numpy as np
import librosa
import tensorflow as tf


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "animal_sound_model_v2.h5"
)

CLASSES = [
    "cat", "cow", "crow", "dog", "frog",
    "hen", "insects", "pig", "rooster", "sheep"
]

SAMPLE_RATE = 22050
DURATION = 5

N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512

MAX_SAMPLES = SAMPLE_RATE * DURATION

model = None


# ============================================================
# LOAD AUDIO
# ============================================================

def load_audio(file_path):

    audio, sr = librosa.load(
        file_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    if len(audio) < MAX_SAMPLES:

        audio = np.pad(
            audio,
            (0, MAX_SAMPLES - len(audio))
        )

    else:

        audio = audio[:MAX_SAMPLES]

    return audio


# ============================================================
# AUDIO TO MEL SPECTROGRAM
# ============================================================

def audio_to_mel(audio):

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS
    )

    mel_db = librosa.power_to_db(
        mel,
        ref=np.max
    )

    mel_db = (mel_db + 80) / 80

    mel_db = np.clip(
        mel_db,
        0,
        1
    )

    return mel_db.astype(np.float32)


# ============================================================
# LOAD BEST MODEL
# ============================================================

def get_model():

    global model

    if model is None:

        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                "Khong tim thay model: " + MODEL_PATH
            )

        print("Loading CNN V2 model...")

        model = tf.keras.models.load_model(
            MODEL_PATH,
            compile=False
        )

        print("Model loaded successfully!")

    return model


# ============================================================
# PREDICT AUDIO
# ============================================================

def predict_audio(file_path):

    # Load audio
    audio = load_audio(file_path)

    # Extract Mel-Spectrogram
    mel = audio_to_mel(audio)

    # (128,216) -> (1,128,216,1)
    mel = mel[np.newaxis, ..., np.newaxis]

    # CNN prediction
    predictions = get_model().predict(
        mel,
        verbose=0
    )[0]

    # Argmax
    predicted_index = int(
        np.argmax(predictions)
    )

    predicted_class = CLASSES[
        predicted_index
    ]

    confidence = float(
        predictions[predicted_index] * 100
    )

    # All probabilities
    probabilities = []

    for i, class_name in enumerate(CLASSES):

        probabilities.append({
            "name": class_name,
            "probability": round(
                float(predictions[i] * 100),
                2
            )
        })

    probabilities.sort(
        key=lambda x: x["probability"],
        reverse=True
    )

    return (
        predicted_class,
        confidence,
        probabilities
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    if len(sys.argv) < 2:

        print("\nUsage:")
        print('python predict.py "path/to/audio.wav"')

        sys.exit(1)

    audio_path = sys.argv[1]

    if not os.path.isfile(audio_path):

        print("ERROR: Audio file not found.")
        sys.exit(1)

    predicted_class, confidence, probabilities = (
        predict_audio(audio_path)
    )

    print("\n" + "=" * 50)
    print("PREDICTION RESULT")
    print("=" * 50)

    print("Animal:", predicted_class.upper())

    print(
        f"Confidence: {confidence:.2f}%"
    )

    print("\nAll probabilities:")

    for item in probabilities:

        print(
            f"{item['name']:10s}: "
            f"{item['probability']:.2f}%"
        )
