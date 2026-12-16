import os
import random
import numpy as np
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(
    BASE_DIR,
    "animal_audio"
)

# 10 LOÀI ĐỘNG VẬT
CLASSES = [
    "cat",
    "cow",
    "crow",
    "dog",
    "frog",
    "hen",
    "insects",
    "pig",
    "rooster",
    "sheep"
]

# Audio
SAMPLE_RATE = 22050
DURATION = 5

MAX_SAMPLES = SAMPLE_RATE * DURATION

# Mel Spectrogram
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512

# Random seed
RANDOM_SEED = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ============================================================
# LOAD AUDIO
# ============================================================

def load_audio(file_path):

    audio, sr = librosa.load(
        file_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    # Nếu audio ngắn hơn 5 giây
    if len(audio) < MAX_SAMPLES:

        audio = np.pad(
            audio,
            (0, MAX_SAMPLES - len(audio))
        )

    # Nếu audio dài hơn 5 giây
    else:

        audio = audio[:MAX_SAMPLES]

    return audio


# ============================================================
# AUDIO AUGMENTATION
# ============================================================

def add_noise(audio):

    noise = np.random.normal(
        0,
        0.005,
        len(audio)
    )

    return audio + noise


def time_shift(audio):

    shift = np.random.randint(
        -int(0.2 * SAMPLE_RATE),
        int(0.2 * SAMPLE_RATE)
    )

    if shift > 0:

        shifted = np.zeros_like(audio)

        shifted[shift:] = audio[:-shift]

    elif shift < 0:

        shifted = np.zeros_like(audio)

        shifted[:shift] = audio[-shift:]

    else:

        shifted = audio

    return shifted


def change_volume(audio):

    factor = np.random.uniform(
        0.8,
        1.2
    )

    return audio * factor


# ============================================================
# AUDIO -> MEL SPECTROGRAM
# ============================================================

def audio_to_mel(audio):

    mel = librosa.feature.melspectrogram(

        y=audio,

        sr=SAMPLE_RATE,

        n_fft=N_FFT,

        hop_length=HOP_LENGTH,

        n_mels=N_MELS
    )

    # Chuyển power spectrogram -> dB
    mel_db = librosa.power_to_db(
        mel,
        ref=np.max
    )

    # Chuẩn hóa về 0 -> 1
    mel_db = (mel_db + 80) / 80

    mel_db = np.clip(
        mel_db,
        0,
        1
    )

    return mel_db


# ============================================================
# PROCESS ONE AUDIO
# ============================================================

def process_audio(file_path):

    audio = load_audio(file_path)

    mel = audio_to_mel(audio)

    return mel


# ============================================================
# PROCESS AUGMENTED AUDIO
# ============================================================

def process_augmented_audio(
    file_path,
    augmentation_type
):

    audio = load_audio(file_path)

    # ----------------------------
    # Add noise
    # ----------------------------

    if augmentation_type == "noise":

        audio = add_noise(audio)

    # ----------------------------
    # Time shift
    # ----------------------------

    elif augmentation_type == "shift":

        audio = time_shift(audio)

    # ----------------------------
    # Volume
    # ----------------------------

    elif augmentation_type == "volume":

        audio = change_volume(audio)

    mel = audio_to_mel(audio)

    return mel


# ============================================================
# GET FILES
# ============================================================

print("============================================")
print("      ANIMAL SOUND DATASET PREPARATION")
print("============================================")

print("\nDataset path:")
print(DATASET_PATH)

print("\nClasses:")

for i, class_name in enumerate(CLASSES):

    print(
        f"{i} -> {class_name}"
    )


# ============================================================
# COLLECT FILES
# ============================================================

all_files = []
all_labels = []

print("\n============================================")
print("          LOADING DATASET FILES")
print("============================================")


for label, class_name in enumerate(CLASSES):

    class_path = os.path.join(
        DATASET_PATH,
        class_name
    )

    if not os.path.exists(class_path):

        print(
            f"ERROR: Folder not found: {class_path}"
        )

        continue

    files = sorted([
        f
        for f in os.listdir(class_path)
        if f.lower().endswith(".wav")
    ])

    print(
        f"{class_name.upper():8s} -> {len(files)} files"
    )

    for file_name in files:

        file_path = os.path.join(
            class_path,
            file_name
        )

        all_files.append(file_path)
        all_labels.append(label)


print("\n============================================")
print("ORIGINAL DATASET")
print("============================================")

print(
    "Total files:",
    len(all_files)
)


# ============================================================
# CHECK DATASET
# ============================================================

if len(all_files) == 0:

    print("\nERROR:")
    print("No WAV files found.")

    exit()


if len(set(all_labels)) != len(CLASSES):

    print("\nWARNING:")
    print("Some classes are missing.")

    print(
        "Found classes:",
        len(set(all_labels))
    )

    exit()


# ============================================================
# SPLIT ORIGINAL FILES
# ============================================================

train_files, temp_files, train_labels, temp_labels = train_test_split(

    all_files,

    all_labels,

    test_size=0.30,

    random_state=RANDOM_SEED,

    stratify=all_labels
)


val_files, test_files, val_labels, test_labels = train_test_split(

    temp_files,

    temp_labels,

    test_size=0.50,

    random_state=RANDOM_SEED,

    stratify=temp_labels
)


# ============================================================
# DISPLAY ORIGINAL SPLIT
# ============================================================

print("\n============================================")
print("ORIGINAL DATA SPLIT")
print("============================================")

print(
    "Training files   :",
    len(train_files)
)

print(
    "Validation files :",
    len(val_files)
)

print(
    "Testing files    :",
    len(test_files)
)


# ============================================================
# PREPARE TRAIN DATA
# ============================================================

X_train = []
y_train = []

print("\n============================================")
print("PROCESSING TRAIN DATA")
print("============================================")

print(
    "\nEach training audio will generate:"
)

print(
    "1 original + 3 augmented versions"
)


# Các augmentation
AUGMENTATIONS = [
    "noise",
    "shift",
    "volume"
]


for index, (file_path, label) in enumerate(
    zip(train_files, train_labels)
):

    try:

        # ----------------------------------------
        # ORIGINAL
        # ----------------------------------------

        mel = process_audio(
            file_path
        )

        X_train.append(mel)
        y_train.append(label)

        # ----------------------------------------
        # AUGMENTATION
        # ----------------------------------------

        for augmentation in AUGMENTATIONS:

            mel_aug = process_augmented_audio(

                file_path,

                augmentation
            )

            X_train.append(mel_aug)
            y_train.append(label)

        print(
            f"[TRAIN] {index + 1}/{len(train_files)} "
            f"{os.path.basename(file_path)}"
        )

    except Exception as e:

        print(
            "\nERROR processing:"
        )

        print(file_path)

        print(e)


# ============================================================
# PREPARE VALIDATION DATA
# ============================================================

X_val = []
y_val = []

print("\n============================================")
print("PROCESSING VALIDATION DATA")
print("============================================")


for index, (file_path, label) in enumerate(
    zip(val_files, val_labels)
):

    try:

        # IMPORTANT:
        # Validation KHÔNG augmentation

        mel = process_audio(
            file_path
        )

        X_val.append(mel)
        y_val.append(label)

        print(
            f"[VAL] {index + 1}/{len(val_files)} "
            f"{os.path.basename(file_path)}"
        )

    except Exception as e:

        print(
            "\nERROR processing:"
        )

        print(file_path)

        print(e)


# ============================================================
# PREPARE TEST DATA
# ============================================================

X_test = []
y_test = []

print("\n============================================")
print("PROCESSING TEST DATA")
print("============================================")


for index, (file_path, label) in enumerate(
    zip(test_files, test_labels)
):

    try:

        # IMPORTANT:
        # Test KHÔNG augmentation

        mel = process_audio(
            file_path
        )

        X_test.append(mel)
        y_test.append(label)

        print(
            f"[TEST] {index + 1}/{len(test_files)} "
            f"{os.path.basename(file_path)}"
        )

    except Exception as e:

        print(
            "\nERROR processing:"
        )

        print(file_path)

        print(e)


# ============================================================
# CONVERT TO NUMPY
# ============================================================

X_train = np.array(
    X_train,
    dtype=np.float32
)

y_train = np.array(
    y_train,
    dtype=np.int64
)

X_val = np.array(
    X_val,
    dtype=np.float32
)

y_val = np.array(
    y_val,
    dtype=np.int64
)

X_test = np.array(
    X_test,
    dtype=np.float32
)

y_test = np.array(
    y_test,
    dtype=np.int64
)


# ============================================================
# ADD CHANNEL DIMENSION
# ============================================================

X_train = X_train[..., np.newaxis]

X_val = X_val[..., np.newaxis]

X_test = X_test[..., np.newaxis]


# ============================================================
# SHUFFLE TRAIN DATA
# ============================================================

shuffle_index = np.random.permutation(
    len(X_train)
)

X_train = X_train[
    shuffle_index
]

y_train = y_train[
    shuffle_index
]


# ============================================================
# DATASET INFORMATION
# ============================================================

print("\n============================================")
print("             DATASET INFORMATION")
print("============================================")

print(
    "X_train:",
    X_train.shape
)

print(
    "X_val  :",
    X_val.shape
)

print(
    "X_test :",
    X_test.shape
)

print(
    "y_train:",
    y_train.shape
)

print(
    "y_val  :",
    y_val.shape
)

print(
    "y_test :",
    y_test.shape
)


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print("\n============================================")
print("             CLASS DISTRIBUTION")
print("============================================")


for label, class_name in enumerate(CLASSES):

    train_count = np.sum(
        y_train == label
    )

    val_count = np.sum(
        y_val == label
    )

    test_count = np.sum(
        y_test == label
    )

    print(
        f"{class_name.upper():8s} | "
        f"Train: {train_count:3d} | "
        f"Val: {val_count:2d} | "
        f"Test: {test_count:2d}"
    )


# ============================================================
# PLOT ORIGINAL DATASET DISTRIBUTION (BEFORE AUGMENTATION)
# ============================================================
CHART_DIR = os.path.join(BASE_DIR, "charts")
os.makedirs(CHART_DIR, exist_ok=True)
original_counts = np.bincount(
    np.asarray(all_labels, dtype=np.int64),
    minlength=len(CLASSES)
)

fig, ax = plt.subplots(figsize=(11, 5))
bars = ax.bar(CLASSES, original_counts)
for bar, count in zip(bars, original_counts):
    ax.text(bar.get_x() + bar.get_width() / 2, count + 0.3,
            str(int(count)), ha="center", va="bottom")
ax.set_ylim(0, max(original_counts) * 1.15 if len(original_counts) else 1)
ax.set_xlabel("Animal class")
ax.set_ylabel("Number of original WAV files")
ax.set_title("Original Dataset Distribution (Before Augmentation)")
ax.tick_params(axis="x", labelrotation=35)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(os.path.join(CHART_DIR, "dataset_distribution.png"), dpi=300)
plt.close(fig)
print("Saved dataset distribution to:", CHART_DIR)


# ============================================================
# SAVE DATA
# ============================================================

print("\n============================================")
print("             SAVING DATA")
print("============================================")


np.save(
    os.path.join(
        BASE_DIR,
        "X_train.npy"
    ),
    X_train
)

np.save(
    os.path.join(
        BASE_DIR,
        "y_train.npy"
    ),
    y_train
)

np.save(
    os.path.join(
        BASE_DIR,
        "X_val.npy"
    ),
    X_val
)

np.save(
    os.path.join(
        BASE_DIR,
        "y_val.npy"
    ),
    y_val
)

np.save(
    os.path.join(
        BASE_DIR,
        "X_test.npy"
    ),
    X_test
)

np.save(
    os.path.join(
        BASE_DIR,
        "y_test.npy"
    ),
    y_test
)


# ============================================================
# FINISH
# ============================================================

print("\n============================================")
print("                 SUCCESS")
print("============================================")

print(
    "\nTraining data saved:"
)

print(
    "X_train.npy"
)

print(
    "y_train.npy"
)

print(
    "\nValidation data saved:"
)

print(
    "X_val.npy"
)

print(
    "y_val.npy"
)

print(
    "\nTesting data saved:"
)

print(
    "X_test.npy"
)

print(
    "y_test.npy"
)

print("\n10 classes:")

for i, class_name in enumerate(CLASSES):

    print(
        f"{i} -> {class_name}"
    )

print("\nNext step:")
print("python train.py")