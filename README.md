# Audio Keyword Detection with GRU

This project is a Google Colab notebook for training a recurrent neural network to detect whether an audio recording contains a target keyword. It extracts Mel-Frequency Cepstral Coefficient (MFCC) features from `.wav` files, encodes the `Y`/`N` labels, and trains a TensorFlow/Keras GRU model to classify the recordings.

The notebook is at [`Keyword_Detection (2).ipynb`](./Keyword_Detection%20(2).ipynb).

## Project overview

The code performs the following workflow:

1. Mount Google Drive in Colab.
2. Read cleaned `.wav` files from a Drive directory.
3. Parse metadata such as sentence number, emotion, speaker number, and keyword label from each filename.
4. Convert every recording into a fixed-length sequence of 13 MFCC features.
5. Encode the `Y` (keyword present) and `N` (keyword absent) labels.
6. Train a GRU classifier and evaluate it on a held-out test set.
7. Display training accuracy and a confusion matrix.
8. Run a prediction for one example `.wav` file.

## Filename format

The notebook uses a regular expression to extract metadata from filenames such as:

```text
001_happy_01_Y.wav
001_happy_01_N(2).wav
```

The expected pattern is:

```text
<sentence_number>_<emotion>_<speaker_number>_<Y|N>[(repetition)].wav
```

The captured fields are:

| Field | Example | Meaning |
|---|---:|---|
| `sentence_no` | `001` | Sentence or recording identifier |
| `emotion` | `happy` | Emotion label in the filename |
| `speaker_no` | `01` | Speaker identifier |
| `keyword` | `Y` or `N` | Whether the keyword is present |

Filenames that do not match the pattern are skipped.

## Audio preprocessing

For each file, `extract_mfcc_sequence()`:

- Loads the audio with `librosa.load(file_path, sr=None)`, preserving the source sample rate.
- Calculates 13 MFCC coefficients for each time frame.
- Transposes the result so the shape is `(time_steps, 13)`.
- Truncates sequences longer than 100 time steps.
- Zero-pads shorter sequences to exactly 100 time steps.

The resulting feature tensor has the shape:

```text
(number_of_samples, 100, 13)
```

This fixed shape is required for batch training with the GRU layer.

## Model architecture

The Keras model is:

```text
Input: (100 time steps, 13 MFCC features)
  |
  v
GRU(64)
  |
  v
Dense(64, ReLU)
  |
  v
Dense(number_of_classes, Softmax)
```

The model is compiled with:

- **Loss:** categorical cross-entropy
- **Optimizer:** Adam
- **Metric:** accuracy

The dataset is split with 80% for training and 20% for testing. The training set is further divided by Keras validation handling, using a 10% validation split. Training runs for 30 epochs with a batch size of 16.

## Running the notebook

### Requirements

- Google Colaboratory or a Jupyter environment with TensorFlow and GPU support enabled
- Google Drive
- Python packages:
  - `tensorflow`
  - `librosa`
  - `numpy`
  - `pandas`
  - `scikit-learn`
  - `matplotlib`

### Setup

1. Open `Keyword_Detection (2).ipynb` in Google Colab.
2. Upload or place the prepared `.wav` files in Google Drive.
3. Update the notebook's paths if your files are stored somewhere other than:

   ```text
   /content/drive/MyDrive/audios/audio/converted
   ```

4. Run the cells in order.
5. When prompted, authorize Colab to access Google Drive.

The notebook installs the required packages with:

```python
pip install librosa tensorflow
```

The remaining dependencies are commonly included in Colab or can be installed if missing.

## Prediction

The `predict_speaker_from_file()` function in the notebook:

1. Loads a `.wav` file.
2. Trims leading and trailing silence.
3. Normalizes the waveform.
4. Extracts 13 MFCC coefficients.
5. Pads or truncates the sequence to 100 time steps.
6. Runs the trained GRU model.
7. Uses `argmax` to select the predicted class.
8. Returns the predicted label and confidence.

Although the function name says “speaker,” the notebook currently trains and predicts the filename's `Y`/`N` keyword label, so it returns a keyword class rather than a speaker number.

Example:

```python
predicted_label, confidence = predict_speaker_from_file(
    file_to_test,
    model,
    le
)
```

## Outputs

The notebook produces:

- A parsed pandas table of filename metadata
- An encoded label array
- A model summary
- A training-versus-validation accuracy plot
- Test loss and accuracy
- A confusion matrix
- A predicted label and confidence percentage for a test file

## Repository contents

```text
.
├── Keyword_Detection (2).ipynb  # Colab notebook containing the complete pipeline
├── LICENSE                       # Apache License 2.0
└── README.md                     # Project documentation
```

## License

This project is licensed under the Apache License 2.0. See [`LICENSE`](./LICENSE) for details.
