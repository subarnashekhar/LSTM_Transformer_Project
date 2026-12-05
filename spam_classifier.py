"""
SMS spam detecttion with LSTM and Transformer classifers.

The script download the UCI SMS Spam Collection, prepares text data,
trains both models, evaluates them, and save plots plus comparison results.
"""

# The next imports brings all libraries need by the program.
# io and zipfile handles downloading and opening the dataset archive.
# time records how long each neural network needs for training.
# Path makes it easier to construct folder and file names.
from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path

# matplotlib draws the confusion matrix and learning curves.
# numpy stores numeric arrays and random numbers efficiently.
# pandas reads tabular data and creates the final comparison table.
# requests downloads the ZIP archive from the UCI website.
# tensorflow builds, trains, and saves the LSTM and Transformer models.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import tensorflow as tf

# BIG-PICTURE GUIDE: the program runs in six understandable stages.
# Stage 1 downloads the SMS dataset and stores it inside the data folder.
# Stage 2 reads each label and message, then changes ham/spam into 0/1 numbers.
# Stage 3 turns every message into a list of word numbers with a Keras tokenizer.
# Stage 4 pads the lists so every message has exactly 100 positions.
# Stage 5 splits the prepared arrays into training, validation, and test groups.
# Stage 6 builds two models, trains them, checks test predictions, and saves outputs.

# The split follows a 70 percent / 15 percent / 15 percent arrangement.
# Training data teaches the model by updating its weights during backpropagation.
# Validation data is checked after each epoch but should not be used for learning.
# Test data is kept separate until the final comparison is ready to be measured.

# The LSTM model reads sequence values one position at a time.
# The Transformer model uses attention to compare several words with one another.
# Both models finish with sigmoid, which produces a spam probability from 0 to 1.
# Predictions below 0.5 are normally classified as ham (0).
# Predictions at or above 0.5 are normally classified as spam (1).

# Accuracy measures all correct predictions among every test message.
# Precision asks how many predicted spam messages were really spam.
# Recall asks how many actual spam messages the model successfully found.
# F1-score combines precision and recall into one balanced score.
# The confusion matrix separates true ham, true spam, false ham, and false spam counts.


# Scikit-learn provides train/test splitting and model evaluation functions.
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

# Keras components are use to build and train neural network models.
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer


# URL and folder names use in this project.
# DATASET DOWNLOAD AND STORAGE
# This section explains how the files are obtained and where they live.
# DATA_URL is a network address that points to the official UCI archive.
# DATA_DIR is the local folder that keeps the downloaded and extracted files.
# OUTPUT_DIR is the local folder that keeps plots, CSV results, and saved models.
# DATA_ZIP stores the downloaded archive before it gets extracted.
# DATA_FILE is the plain text file containing one labeled SMS message per line.

# The DATA_FILE format normally has one tab between the label and message.
# The first text field is ham or spam, while the second field is the full SMS text.
# The program avoids downloading again when SMSSpamCollection already exists.
DATA_URL = (
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
)
DATA_DIR = Path("data")
OUTPUT_DIR = Path("results")
DATA_ZIP = DATA_DIR / "sms_spam.zip"
DATA_FILE = DATA_DIR / "SMSSpamCollection"

# These settings controls the sequence length, model training, and random seed.
MAX_VOCAB_SIZE = 10_000
MAX_SEQUENCE_LENGTH = 100
EPOCHS = 8
BATCH_SIZE = 32
SEED = 42


# TRAINING AND SEQUENCE CONSTANTS
# MAX_VOCAB_SIZE limits the learned dictionary to 10,000 of the commonest words.
# Common words appear more often and usually provide a useful classification signal.
# MAX_SEQUENCE_LENGTH makes every SMS contain at most 100 word positions.
# EPOCHS means how many complete passes the training process makes over the training rows.
# BATCH_SIZE means how many rows are shown to the model before one weight update occurs.
# SEED makes shuffling and dataset splitting repeatable on later program executions.

def download_dataset() -> Path:
    """Download the official UCI SMS Spam Collection if nessesary."""
    # Create the data folder before trying to download the ZIP file.
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_FILE.exists():
        # The dataset is download only one time when the text file is missing.
        print("Downloading SMS Spam Collection from UCI...")
        response = requests.get(DATA_URL, timeout=60)
        response.raise_for_status()
        DATA_ZIP.write_bytes(response.content)

        # Extract SMSSpamCollection and readme from the downloaded archive.
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            archive.extractall(DATA_DIR)

    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset file not found: {DATA_FILE}")

    return DATA_FILE


def load_and_prepare_data() -> dict:
    """Load, clean, tokenize, pad, and split teh SMS data."""
    # This function first locate the extracted dataset file.
    dataset_path = download_dataset()

    # Read each line as a label followed by a tab-separated message.
    data = pd.read_csv(
        dataset_path,
        sep="\t",
        header=None,
        names=["label", "message"],
        quoting=3,
        encoding="utf-8",
    )

    # Task 1 output: display ten real examples with their labels.
    print("\nExample messages:")
    print(data.head(10).to_string(index=False))

    # The value_counts() method show how many ham and spam rows exist.
    print("\nClass counts:")
    print(data["label"].value_counts())

    # Convert text labels to binary numbers: ham becomes 0 and spam becomes 1.
    data["target"] = data["label"].map({"ham": 0, "spam": 1})
    if data["target"].isna().any():
        raise ValueError("Unexpected label found in the dataset.")

    messages = data["message"].astype(str).tolist()
    labels = data["target"].astype(np.int32).to_numpy()

    # Tokenizer assigns a number to every word and also handles unknown words.
    tokenizer = Tokenizer(
        num_words=MAX_VOCAB_SIZE,
        oov_token="<OOV>",
        filters='!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n',
    )
    tokenizer.fit_on_texts(messages)
    integer_sequences = tokenizer.texts_to_sequences(messages)

    # Pad short sequences and truncate long one, making all input length equal.
    padded_sequences = pad_sequences(
        integer_sequences,
        maxlen=MAX_SEQUENCE_LENGTH,
        padding="post",
        truncating="post",
    )

    # Split 70 percent for training and 30 percent for temporary validation/test data.
    x_train, x_remaining, y_train, y_remaining = train_test_split(
        padded_sequences,
        labels,
        test_size=0.30,
        random_state=SEED,
        stratify=labels,
    )

    # Divide the remaining 30 percent equally in two 15 percent portions.
    x_val, x_test, y_val, y_test = train_test_split(
        x_remaining,
        y_remaining,
        test_size=0.50,
        random_state=SEED,
        stratify=y_remaining,
    )

    # Vocabulary size cannot exceed the configured maximum number of words.
    vocabulary_size = min(MAX_VOCAB_SIZE, len(tokenizer.word_index) + 1)

    # Print the Task 1 preparation values for student to inspect.
    print("\nPrepared data:")
    print(f"Vocabulary size: {vocabulary_size}")
    print(f"Maximum sequence length: {MAX_SEQUENCE_LENGTH}")
    print(f"Training data shape: {x_train.shape}")
    print(f"Validation data shape: {x_val.shape}")
    print(f"Test data shape: {x_test.shape}")

    # Return NumPy arrays so both models can receive exactly the same data.
    return {
        "x_train": x_train,
        "y_train": y_train,
        "x_val": x_val,
        "y_val": y_val,
        "x_test": x_test,
        "y_test": y_test,
        "vocabulary_size": vocabulary_size,
    }


def build_lstm_model(vocabulary_size: int) -> tf.keras.Model:
    """Embedding -> LSTM -> Dropout -> sigmoid classifer."""
    # Sequential describes the LSTM architecture as a ordered layer stack.
    model = Sequential(
        [
            layers.Input(shape=(MAX_SEQUENCE_LENGTH,), dtype="int32"),
            layers.Embedding(vocabulary_size, 64),
            layers.LSTM(64),
            layers.Dropout(0.3),
            layers.Dense(1, activation="sigmoid"),
        ],
        name="LSTM",
    )

    # Binary cross-entropy is suitable for the two possible class labels.
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_transformer_model(vocabulary_size: int) -> tf.keras.Model:
    """Small Transformer encoder: embedding, attention, pooling, sigmoid."""
    # An input tensor receive padded integer sequences for each SMS message.
    inputs = layers.Input(shape=(MAX_SEQUENCE_LENGTH,), dtype="int32")

    # Convert word numbers into vectors and then adds positional information.
    x = layers.Embedding(vocabulary_size, 64)(inputs)
    x = x + layers.Embedding(MAX_SEQUENCE_LENGTH, 64)(
        tf.range(start=0, limit=MAX_SEQUENCE_LENGTH, delta=1)
    )

    # One attention block with two heads let the model compare different words.
    attention_output = layers.MultiHeadAttention(
        num_heads=2,
        key_dim=32,
        dropout=0.1,
    )(x, x)
    x = layers.Add()([x, attention_output])
    x = layers.LayerNormalization(epsilon=1e-6)(x)

    # The feed-forward section process each sequence position independently.
    feed_forward = layers.Dense(128, activation="relu")(x)
    feed_forward = layers.Dropout(0.1)(feed_forward)
    feed_forward = layers.Dense(64)(feed_forward)
    x = layers.Add()([x, feed_forward])
    x = layers.LayerNormalization(epsilon=1e-6)(x)

    # Pool all word representations and finish with one sigmoid output neuron.
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="Transformer")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_model(model: tf.keras.Model, data: dict):
    """Train one model and record wall-clok training time."""
    print(f"\nTraining {model.name} model...")

    # Balanced weights give the smaller spam class more influence while training.
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(data["y_train"]),
        y=data["y_train"],
    )
    class_weight = {
        int(class_id): float(weight)
        for class_id, weight in zip(np.unique(data["y_train"]), class_weights)
    }
    print(f"Using class weights: {class_weight}")

    # Measure elapsed wall-clock time, so the comparison table can include it.
    start_time = time.perf_counter()
    history = model.fit(
        data["x_train"],
        data["y_train"],
        validation_data=(data["x_val"], data["y_val"]),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weight,
        verbose=1,
    )
    training_time = time.perf_counter() - start_time
    print(f"{model.name} training time: {training_time:.2f} seconds")
    return history, training_time


def evaluate_model(model: tf.keras.Model, data: dict, training_time: float) -> dict:
    """Compute test metrics and confusion matrx for one model."""
    # Sigmoid probabilities are convert to zero-or-one spam predictions.
    probabilities = model.predict(data["x_test"], verbose=0).ravel()
    predictions = (probabilities >= 0.5).astype(np.int32)

    # Store all required Task 4 values in a common dictionary format.
    metrics = {
        "Model": model.name,
        "Accuracy": accuracy_score(data["y_test"], predictions),
        "Precision": precision_score(data["y_test"], predictions, zero_division=0),
        "Recall": recall_score(data["y_test"], predictions, zero_division=0),
        "F1-Score": f1_score(data["y_test"], predictions, zero_division=0),
        "Training Time": training_time,
    }

    print(f"\n{model.name} test results:")
    for name in ("Accuracy", "Precision", "Recall", "F1-Score"):
        print(f"{name}: {metrics[name]:.4f}")

    # Rows represent actual labels and columns represent predicted labels.
    matrix = confusion_matrix(data["y_test"], predictions)
    print("Confusion matrix:")
    print(matrix)

    # Draw and save a separate confusion-matrix plot for each model.
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Ham", "Spam"])
    ax.set_yticks([0, 1], labels=["Ham", "Spam"])
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"{model.name} Confusion Matrix")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{model.name.lower()}_confusion_matrix.png", dpi=150)
    plt.close(fig)

    return metrics


def plot_training_history(histories: dict[str, tf.keras.callbacks.History]) -> None:
    """Save accuracy and loss plots for both model."""
    # Use side-by-side plots to compare training and validation curves.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for model_name, history in histories.items():
        # Solid lines show training performance and dashed lines show validation.
        axes[0].plot(history.history["accuracy"], label=f"{model_name} train")
        axes[0].plot(history.history["val_accuracy"], linestyle="--", label=f"{model_name} val")
        axes[1].plot(history.history["loss"], label=f"{model_name} train")
        axes[1].plot(history.history["val_loss"], linestyle="--", label=f"{model_name} val")

    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "training_comparison.png", dpi=150)
    plt.close(fig)


def main() -> None:
    # Set seeds and prepare output folders for reproducible and organized results.
    np.random.seed(SEED)
    tf.random.set_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Task 1 runs first, so both models receives identical prepared data.
    data = load_and_prepare_data()

    # Build, summarize, train, and evaluate the simple LSTM model.
    lstm = build_lstm_model(data["vocabulary_size"])
    print("\nLSTM summary:")
    lstm.summary()
    lstm_history, lstm_time = train_model(lstm, data)
    lstm_metrics = evaluate_model(lstm, data, lstm_time)

    # Build, summarize, train, and evaluate the small Transformer model.
    transformer = build_transformer_model(data["vocabulary_size"])
    print("\nTransformer summary:")
    transformer.summary()
    transformer_history, transformer_time = train_model(transformer, data)
    transformer_metrics = evaluate_model(transformer, data, transformer_time)

    # Combine both history objects to create Task 4 comparison plots.
    plot_training_history(
        {
            "LSTM": lstm_history,
            "Transformer": transformer_history,
        }
    )

    # Create the table that fills the values asked for in the project image.
    comparison = pd.DataFrame([lstm_metrics, transformer_metrics])
    comparison["Training Time"] = comparison["Training Time"].round(2)
    comparison[["Accuracy", "Precision", "Recall", "F1-Score"]] = comparison[
        ["Accuracy", "Precision", "Recall", "F1-Score"]
    ].round(4)

    print("\nFinal comparison table:")
    print(comparison.to_string(index=False))
    comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    # Save trained Keras model for possible reuse or later demonstrations.
    lstm.save(OUTPUT_DIR / "lstm_model.keras")
    transformer.save(OUTPUT_DIR / "transformer_model.keras")

    print(f"\nResults saved in: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
