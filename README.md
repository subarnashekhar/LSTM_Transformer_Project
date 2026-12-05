# SMS Spam Detection: LSTM vs. Transformer

SMS spam detecton is a process that classify text message into normal message or unwanted spam. The system learn pattrens from labelled examples and try to identifiy suspicious promotions, frauds, or mass advertisment. This project compare two deep lerning approches to see how each model can help protect mobile users.

This project compares an LSTM neural network with a small Transformer network for SMS spam classification. It uses the **SMS Spam Collection** dataset and implements all project tasks described in `LSTM_Transformer_Project.pdf`.

## Table of Contents

1. [Project Overview](#project-overview)
2. [Requirements](#requirements)
3. [How to Run the Project](#how-to-run-the-project)
4. [Task 1: Load and Prepare the Text Data](#task-1-load-and-prepare-the-text-data)
5. [Task 2: Build the LSTM Model](#task-2-build-the-lstm-model)
6. [Task 3: Build the Transformer Model](#task-3-build-the-transformer-model)
7. [Task 4: Evaluate and Compare the Models](#task-4-evaluate-and-compare-the-models)
8. [Generated Results](#generated-results)
9. [How to Complete the Project Table](#how-to-complete-the-project-table)
10. [Project Deliverables](#project-deliverables)

## Project Overview

The project performs binary text classification:

- `ham = 0` represents a normal message.
- `spam = 1` represents an unwanted or promotional message.

The final script compares both models using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Training time
- Training and validation accuracy
- Training and validation loss

## Requirements

The project uses:

- Python 3.11 on Intel macOS
- TensorFlow
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Requests

The dependencies are installed automatically when the Bash launcher is run.

## How to Run the Project

Open a terminal in the project directory and run:

```bash
chmod +x run_spam_classifier.sh
./run_spam_classifier.sh
```

The script:

1. Detects the operating system and processor architecture.
2. Creates or reuses a Python virtual environment.
3. Installs missing dependencies.
4. Runs `spam_classifier.py`.

The Python program can also be run directly:

```bash
.venv-spam/bin/python spam_classifier.py
```

### Recorded run setup output

The shell launcher created `.venv-spam`, installed TensorFlow and the required Python packages, and then started the Python program:

```text
Creating the project environment at /Users/subarnagaine/Documents/LSTM_Transformer_Project/.venv-spam...
Installing the Python dependencies...
Successfully installed ... tensorflow-2.16.2 ...
Running spam_classifier.py...
```

## Task 1: Load and Prepare the Text Data

### 1. Load the SMS dataset

The script downloads the official UCI SMS Spam Collection ZIP file when needed.

```python
DATA_URL = (
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
)
DATA_DIR = Path("data")
DATA_FILE = DATA_DIR / "SMSSpamCollection"

response = requests.get(DATA_URL, timeout=60)
response.raise_for_status()
```

The extracted text file contains one labeled message on each line:

```text
ham     Go until jurong point, crazy.. Available only in bugis...
spam    Free entry in 2 a weekly competition to win a prize...
```

### 2. Display several example messages

The following code prints ten examples and their original text labels:

```python
print("\nExample messages:")
print(data.head(10).to_string(index=False))
```

**Recorded output:** the run printed ten real SMS examples, including both normal and spam messages. The output began with examples such as:

```text
ham  Go until jurong point, crazy.. Available only in bugis n great world la e buffet...
spam Free entry in 2 a wkly comp to win FA Cup final tkts...
spam WINNER!! As a valued network customer you have been selected to receive a £900 prize reward!
```

### 3. Show the ham and spam class counts

This code counts the number of messages in each category:

```python
print("\nClass counts:")
print(data["label"].value_counts())
```

The dataset is imbalanced because it contains substantially more ham messages than spam messages.

**Recorded class counts:**

```text
ham     4827
spam     747
```

### 4. Convert labels to numbers

The script changes text labels into binary numeric labels:

```python
data["target"] = data["label"].map({"ham": 0, "spam": 1})

messages = data["message"].astype(str).tolist()
labels = data["target"].astype(np.int32).to_numpy()
```

The label convention is:

- `0` = ham
- `1` = spam

### 5. Tokenize messages and create integer sequences

A tokenizer assigns an integer value to each known word:

```python
tokenizer = Tokenizer(
    num_words=MAX_VOCAB_SIZE,
    oov_token="<OOV>",
)
tokenizer.fit_on_texts(messages)
integer_sequences = tokenizer.texts_to_sequences(messages)
```

For example, a sentence may become:

```text
"win free prize now" -> [145, 32, 891, 19]
```

Words that are not in the vocabulary are represented by the `<OOV>` token.

### 6. Pad or truncate messages

Padding makes short sequences longer, while truncation makes long sequences shorter:

```python
padded_sequences = pad_sequences(
    integer_sequences,
    maxlen=MAX_SEQUENCE_LENGTH,
    padding="post",
    truncating="post",
)
```

Every sequence has a final shape of:

```text
(number of messages, 100)
```

### 7. Split data into training, validation, and testing sets

The script first reserves 30% of the data for validation and testing:

```python
x_train, x_remaining, y_train, y_remaining = train_test_split(
    padded_sequences,
    labels,
    test_size=0.30,
    random_state=SEED,
    stratify=labels,
)
```

It then divides the remaining data equally:

```python
x_val, x_test, y_val, y_test = train_test_split(
    x_remaining,
    y_remaining,
    test_size=0.50,
    random_state=SEED,
    stratify=y_remaining,
)
```

The approximate final split is:

| Dataset | Percentage | Purpose |
|---|---:|---|
| Training | 70% | Learn model weights |
| Validation | 15% | Tune and monitor the model |
| Testing | 15% | Perform final unseen-data evaluation |

### Task 1 outputs

The script prints:

- Example messages
- Ham and spam counts
- Vocabulary size
- Maximum sequence length
- Training, validation, and test shapes

```python
print(f"Vocabulary size: {vocabulary_size}")
print(f"Maximum sequence length: {MAX_SEQUENCE_LENGTH}")
print(f"Training data shape: {x_train.shape}")
print(f"Validation data shape: {x_val.shape}")
print(f"Test data shape: {x_test.shape}")
```

**Recorded Task 1 output:**

```text
Vocabulary size: 9011
Maximum sequence length: 100
Training data shape: (3901, 100)
Validation data shape: (836, 100)
Test data shape: (837, 100)
```

The run used 3,901 training sequences, 836 validation sequences, and 837 test sequences.

## Task 2: Build the LSTM Model

The LSTM architecture is:

```text
Embedding -> LSTM -> Dropout -> Dense(Sigmoid)
```

The related code is:

```python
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
```

Layer explanations:

- **Embedding** converts integer word IDs into dense 64-element vectors.
- **LSTM** processes the 100-word sequence in order.
- **Dropout** randomly disables 30% of the connections during training.
- **Dense with sigmoid** produces one probability between 0 and 1.

The model is compiled using binary cross-entropy:

```python
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)
```

The model summary and training output are printed before test evaluation:

```python
lstm.summary()
lstm_history, lstm_time = train_model(lstm, data)
lstm_metrics = evaluate_model(lstm, data, lstm_time)
```

**Recorded LSTM output:**

```text
LSTM summary:
Model: "LSTM"
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━┓
┃ Layer (type)                         ┃ Output Shape                ┃         Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━┩
│ embedding (Embedding)                │ (None, 100, 64)             │         576,704 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ lstm (LSTM)                          │ (None, 64)                  │          33,024 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ dropout (Dropout)                    │ (None, 64)                  │               0 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ dense (Dense)                        │ (None, 1)                   │              65 │
└──────────────────────────────────────┴─────────────────────────────┴─────────────────┘
 Total params: 609,793 (2.33 MB)
 Trainable params: 609,793 (2.33 MB)
 Non-trainable params: 0 (0.00 B)

Training LSTM model...
Using class weights: {0: 0.5774126702190645, 1: 3.729445506692161}
Epoch 1/8
122/122 ━━━━━━━━━━━━━━━━━━━━ 6s 33ms/step - accuracy: 0.3807 - loss: 0.6939 - val_accuracy: 0.8660 - val_loss: 0.6690
Epoch 2/8
122/122 ━━━━━━━━━━━━━━━━━━━━ 4s 32ms/step - accuracy: 0.4947 - loss: 0.6932 - val_accuracy: 0.8660 - val_loss: 0.6622
Epoch 3/8
122/122 ━━━━━━━━━━━━━━━━━━━━ 4s 35ms/step - accuracy: 0.4740 - loss: 0.6938 - val_accuracy: 0.8660 - val_loss: 0.6713
Epoch 4/8
122/122 ━━━━━━━━━━━━━━━━━━━━ 5s 44ms/step - accuracy: 0.4955 - loss: 0.6933 - val_accuracy: 0.8660 - val_loss: 0.6702
Epoch 5/8
122/122 ━━━━━━━━━━━━━━━━━━━━ 6s 48ms/step - accuracy: 0.4637 - loss: 0.6945 - val_accuracy: 0.8660 - val_loss: 0.6760
Epoch 6/8
122/122 ━━━━━━━━━━━━━━━━━━━━ 6s 48ms/step - accuracy: 0.5037 - loss: 0.6936 - val_accuracy: 0.8660 - val_loss: 0.6758
Epoch 7/8
122/122 ━━━━━━━━━━━━━━━━━━━━ 6s 51ms/step - accuracy: 0.4830 - loss: 0.6935 - val_accuracy: 0.8660 - val_loss: 0.6688
Epoch 8/8
122/122 ━━━━━━━━━━━━━━━━━━━━ 9s 70ms/step - accuracy: 0.4958 - loss: 0.6927 - val_accuracy: 0.8660 - val_loss: 0.6588
LSTM training time: 45.70 seconds

LSTM test results:
Accuracy: 0.8662
Precision: 0.0000
Recall: 0.0000
F1-Score: 0.0000
Confusion matrix:
[[725   0]
 [112   0]]
```

The recorded run shows that the LSTM predicted every test message as ham. It did not predict any spam message and detected none of the 112 spam messages in the test set.

## Task 3: Build the Transformer Model

The Transformer architecture contains:

```text
Embedding + Positional Encoding
-> Multi-Head Attention
-> Residual Connection and Normalization
-> Feed-Forward Network
-> Global Average Pooling
-> Dense(Sigmoid)
```

The input and position-aware embedding section is:

```python
inputs = layers.Input(shape=(MAX_SEQUENCE_LENGTH,), dtype="int32")

x = layers.Embedding(vocabulary_size, 64)(inputs)
x = x + layers.Embedding(MAX_SEQUENCE_LENGTH, 64)(
    tf.range(start=0, limit=MAX_SEQUENCE_LENGTH, delta=1)
)
```

One Transformer encoder block uses two attention heads:

```python
attention_output = layers.MultiHeadAttention(
    num_heads=2,
    key_dim=32,
    dropout=0.1,
)(x, x)

x = layers.Add()([x, attention_output])
x = layers.LayerNormalization(epsilon=1e-6)(x)
```

The feed-forward section and pooling are:

```python
feed_forward = layers.Dense(128, activation="relu")(x)
feed_forward = layers.Dropout(0.1)(feed_forward)
feed_forward = layers.Dense(64)(feed_forward)

x = layers.Add()([x, feed_forward])
x = layers.LayerNormalization(epsilon=1e-6)(x)
x = layers.GlobalAveragePooling1D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)
```

The complete model is created and compiled with:

```python
model = tf.keras.Model(inputs=inputs, outputs=outputs, name="Transformer")
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)
```

**Recorded Transformer output:**

```text
Total params: 610,241
Trainable params: 610,241
Non-trainable params: 0
Using class weights: {0: 0.5774, 1: 3.7294}
Transformer training time: 119.86 seconds

Transformer test results:
Accuracy: 0.9857
Precision: 0.9386
Recall: 0.9554
F1-Score: 0.9469

Confusion matrix:
[[718   7]
 [  5 107]]
```

The Transformer correctly identified 718 ham messages and 107 spam messages. It produced 7 false spam predictions and 5 false ham predictions.

## Task 4: Evaluate and Compare the Models

### Use class-balanced training

Because spam is less common than ham, class weights are used during training:

```python
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(data["y_train"]),
    y=data["y_train"],
)

class_weight = {
    int(class_id): float(weight)
    for class_id, weight in zip(np.unique(data["y_train"]), class_weights)
}

history = model.fit(
    data["x_train"],
    data["y_train"],
    validation_data=(data["x_val"], data["y_val"]),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    class_weight=class_weight,
)
```

### Convert probabilities to test predictions

The sigmoid output is a probability. Values of at least `0.5` become spam predictions:

```python
probabilities = model.predict(data["x_test"], verbose=0).ravel()
predictions = (probabilities >= 0.5).astype(np.int32)
```

### Calculate test metrics

```python
metrics = {
    "Model": model.name,
    "Accuracy": accuracy_score(data["y_test"], predictions),
    "Precision": precision_score(data["y_test"], predictions, zero_division=0),
    "Recall": recall_score(data["y_test"], predictions, zero_division=0),
    "F1-Score": f1_score(data["y_test"], predictions, zero_division=0),
    "Training Time": training_time,
}
```

Metric meanings:

- **Accuracy:** percentage of all test messages classified correctly.
- **Precision:** percentage of predicted spam messages that are truly spam.
- **Recall:** percentage of real spam messages detected by the model.
- **F1-score:** balance of precision and recall.

### Create the confusion matrix

```python
matrix = confusion_matrix(data["y_test"], predictions)
print(matrix)

fig, ax = plt.subplots(figsize=(5, 4))
ax.imshow(matrix, cmap="Blues")
ax.set_xticks([0, 1], labels=["Ham", "Spam"])
ax.set_yticks([0, 1], labels=["Ham", "Spam"])
ax.set_xlabel("Predicted label")
ax.set_ylabel("True label")
ax.set_title(f"{model.name} Confusion Matrix")
```

fig.tight_layout()
fig.savefig(OUTPUT_DIR / f"{model.name.lower()}_confusion_matrix.png", dpi=150)
plt.close(fig)

#### Recorded confusion-matrix images

**LSTM confusion matrix:**

![LSTM confusion matrix](results/lstm_confusion_matrix.png)

The LSTM image represents 725 correctly classified ham messages and 112 missed spam messages. Every value in the spam-prediction column is zero, which means the LSTM did not detect any spam in this run.

**Transformer confusion matrix:**

![Transformer confusion matrix](results/transformer_confusion_matrix.png)

The Transformer image represents 718 true ham messages and 107 true spam messages. The recorded confusion matrix also contains 7 false spam predictions and 5 false ham predictions.

### Plot training and validation accuracy and loss

```python
for model_name, history in histories.items():
    axes[0].plot(history.history["accuracy"], label=f"{model_name} train")
    axes[0].plot(
        history.history["val_accuracy"],
        linestyle="--",
        label=f"{model_name} val",
    )

    axes[1].plot(history.history["loss"], label=f"{model_name} train")
    axes[1].plot(
        history.history["val_loss"],
        linestyle="--",
        label=f"{model_name} val",
    )
```

These plots help identify:

- Good fitting
- Underfitting
- Overfitting
- Validation instability

#### Recorded training and validation comparison

![Training and validation accuracy and loss comparison](results/training_comparison.png)

This combined image compares the LSTM and Transformer training curves. The left chart compares accuracy for training and validation data, while the right chart compares training and validation loss. In the recorded run, the Transformer reached very high training accuracy quickly, while the LSTM remained near the majority-class accuracy and did not learn useful spam predictions.

### Create the final comparison table

```python
comparison = pd.DataFrame([lstm_metrics, transformer_metrics])
comparison["Training Time"] = comparison["Training Time"].round(2)
comparison[["Accuracy", "Precision", "Recall", "F1-Score"]] = comparison[
    ["Accuracy", "Precision", "Recall", "F1-Score"]
].round(4)

print(comparison.to_string(index=False))
comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
```

**Recorded final comparison output:**

```text
      Model  Accuracy  Precision  Recall  F1-Score  Training Time
       LSTM    0.8662     0.0000  0.0000    0.0000          45.70
Transformer    0.9857     0.9386  0.9554    0.9469         119.86
```

## Generated Results

After a successful run, the `results/` directory contains:

| File | Description |
|---|---|
| `run_output.txt` | Complete terminal text from the dependency setup, training, and test evaluation |
| `model_comparison.csv` | Machine-readable final metric table for LSTM and Transformer |
| `lstm_confusion_matrix.png` | Visual LSTM confusion matrix |
| `transformer_confusion_matrix.png` | Visual Transformer confusion matrix |
| `training_comparison.png` | Combined training and validation accuracy/loss curves |
| `lstm_model.keras` | Saved trained LSTM model |
| `transformer_model.keras` | Saved trained Transformer model |
| `Run_Screenshot1.png` | Recorded screenshot of the run |
| `Run_Screenshot2.png` | Recorded screenshot of the run |
| `Run_Screenshot3.png` | Recorded screenshot of the run |

### Output file explanations

**`run_output.txt`** stores the complete console output. It is useful for showing that the script created the environment, loaded the dataset, trained both models, and produced final metrics.

**`model_comparison.csv`** stores the same final values in a spreadsheet-friendly format:

```csv
Model,Accuracy,Precision,Recall,F1-Score,Training Time
LSTM,0.8662,0.0,0.0,0.0,45.7
Transformer,0.9857,0.9386,0.9554,0.9469,119.86
```

It can be opened in Excel or read by another Python program. This file makes it easy to copy the recorded values into the project table.

**Confusion-matrix PNG files** visually represent the printed confusion matrices. They show true and predicted ham/spam counts and are easier to discuss in a report than raw console numbers alone.

**`training_comparison.png`** is a combined learning-curve plot. It helps explain whether training accuracy improved, whether validation accuracy remained stable, and whether validation loss began rising while training loss decreased.

**`.keras` model files** contain the trained model architecture, learned weights, and compilation information. They allow the project to reuse or test a trained model without retraining it:

```python
from tensorflow import keras

lstm = keras.models.load_model("results/lstm_model.keras")
transformer = keras.models.load_model("results/transformer_model.keras")
```

**Run screenshot PNG files** provide visual evidence of the actual shell command and program execution. They can be placed directly in the project report or README documentation.

### Raw Run Screenshots

The following screenshots show the raw terminal output captured during the project run.

#### Run Screenshot 1

![Raw run screenshot 1](results/Run_Screenshot1.png)

#### Run Screenshot 2

![Raw run screenshot 2](results/Run_Screenshot2.png)

#### Run Screenshot 3

![Raw run screenshot 3](results/Run_Screenshot3.png)

## How to Complete the Project Table

Run the project and copy the values from `results/model_comparison.csv` into the project table:

| Model | Accuracy | Precision | Recall | F1-Score | Training Time |
|---|---:|---:|---:|---:|---:|
| LSTM | 0.8662 | 0.0000 | 0.0000 | 0.0000 | 45.70 seconds |
| Transformer | 0.9857 | 0.9386 | 0.9554 | 0.9469 | 119.86 seconds |

The values are determined by the test set and may vary slightly depending on TensorFlow, Python, or operating-system behavior.

## Comparison Answers

1. **Which model achieved better test performence?** The Transformer achived much more better test performence then the LSTM. It reachd 0.9857 for accuarcy, 0.9386 precisison, 0.9554 recall, plus 0.9469 F1-score, wheres LSTM only get 0.8662 accuarcy and zero for spam precision, recall, or F1-score. This mean Transformer is clearly the strongest in our test run.

2. **Which model trained fastter?** LSTM is the faster model because their training take 45.70 seconds, witch is lower than Transformer training time 119.86 seconds. The differance between two models was 74.16 seconds, so LSTM finished much quicklier.

3. **Did eather model show clear overfittting?** Neither model did not show very clear overfitting in the recorded run, although Transformer possibly show mild overfitting. His training accuracy rised to 1.0000 and train loss become almost zero, while validation accuracy was near 0.9892 and val loss had little rise around epochs 4 before goes lower again. LSTM remain very stable but it never learn useful spam predictons, so no clear overfit because it underfit instead.

4. **Which model detected spam more effectivley?** Transformer detected spam way more effectivley. It correctley classified 107 spam from 112 spam, giving 0.9554 recall, and it only misssed five spam. LSTM did not predict any spam at all and misssed all 112, because it predict every test message was ham.

5. **What is the main differance betwen recurrence and self-attention?** Recurrence is a model step process, where LSTM read each word one at time and pass an hidden state ahead, so a later word depend on words came before. Self-attention lets Transformer look on all words at simultaneosly and calculate how strong relationship is between every word pair. It can share information across far distance in the SMS directley, but recurrence must carry context step by step.

6. **Which model would you chose for this SMS classificaion task and why?** I would chose Transformer, even though he take more time and maybe need more resource. It have much stronger test accuarcy, F1-score and recall, plus detected 107 spam while LSTM detected none. LSTM is quickier to train, but it advantage do not help very much when it categorises no spam. Therefore, Transformer are the better practical choose for protect users from spam SMS in this project.

