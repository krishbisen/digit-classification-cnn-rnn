# Handwritten Digit Classification — CNN vs RNN (MNIST)

A comparative study of two deep-learning architectures on the MNIST handwritten
digit dataset (10 classes, 28x28 grayscale). Both models are trained on an
identical split, seed, optimizer and schedule so the only variable is the
architecture.

- **CNN** — 2D convolution, learns spatial stroke features directly.
- **RNN** — BiLSTM that reads each image as a sequence of 28 row-timesteps.

## Results

| Model | Params | Test Acc (%) | Errors / 10k | s/epoch | Train (min) | Best epoch |
|---|---|---|---|---|---|---|
| CNN | 468,202 | 99.29 | 71 | 14.9 | 2.99 | 9 |
| RNN | 559,626 | 98.88 | 112 | 14.9 | 2.98 | 11 |

Both models exceed the 95% accuracy target. The CNN is more accurate by
0.41 pp (z = 3.05, p = 0.002, two-proportion test on 10,000 test images),
produces **36.6% fewer errors** and uses about **16% fewer parameters**.
Training time is almost identical (2.99 vs 2.98 min).

![Validation curves](reports/curves.png)

## Method

| Setting | Value |
|---|---|
| Split | 55,000 train / 5,000 validation / 10,000 test |
| Seed | 42 (data, init, shuffling) |
| Loss / Optimizer | CrossEntropyLoss / AdamW (lr 1e-3, wd 1e-4) |
| Scheduler | ReduceLROnPlateau (factor 0.5, patience 2) |
| Batch size | 128 |
| Epochs | 12 with early stopping (patience 3) |
| Precision | AMP fp16 (T4 GPU) |
| Normalization | mean 0.1307, std 0.3081 |

### CNN
1x28x28 -> [Conv-BN-ReLU x2, MaxPool] (32 ch) -> [Conv-BN-ReLU x2, MaxPool] (64 ch) -> Flatten (3136) -> Dropout(0.5) -> Linear(128) -> ReLU -> Dropout(0.3) -> Linear(10)

### RNN
28 timesteps x 28 features -> BiLSTM(28->128, 2 layers, dropout 0.3) -> last hidden state (256) -> Dropout(0.4) -> Linear(256->10)

## Analysis

The CNN wins because its inductive bias matches the data: convolution shares
local 3x3 filters across all image positions, so stroke detectors are cheap to
reuse and small shifts are tolerated. The BiLSTM sees the image one row at a
time and has to carry 2D structure in its hidden state. Its most frequent
confusions are 9 as 4 (9 images), 9 as 7 (6) and 7 as 2 (6).

Known issue: the RNN classifies from the last timestep, where the backward
direction has only seen the bottom row. Joining both final hidden states is a
planned improvement.

## Repo layout
```
configs/    hyperparameters (JSON)
models/     training history (JSON)
reports/    plots and comparison.csv
src/        cnn_model.py, rnn_model.py
digit_cnn_rnn_colab.ipynb
Digit_classifier_CNN_vs_RNN_Explained.docx
```

## Run it

Open `digit_cnn_rnn_colab.ipynb` in Google Colab with a T4 GPU runtime and
run all cells. The dataset downloads automatically.

## Limitations

- MNIST is a clean, centred, size-normalised benchmark; accuracy on real
  handwriting (postal codes, cheques) will be lower without augmentation and
  deskewing.
- A single seed per model; no error bars across runs.
- Timing figures are from a free-tier Colab T4 and are indicative only.

## License

MIT
