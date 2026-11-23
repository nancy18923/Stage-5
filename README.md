# ECS 170 Project — Stage 4: Recurrent Networks for Text (PyTorch)

This repository implements **Stage 4** of the ECS 170 course project: two text
tasks solved with recurrent networks following the ECS 170 five-module code
template (dataset / method / setting / result / evaluate).

1. **Text classification** — sentiment classification of IMDB reviews into
   *positive* / *negative* with RNN, LSTM and GRU encoders.
2. **Text generation** — a word-level language model trained on a corpus of
   short jokes, used to continue a three-word prompt into a whole joke.

Stage 1–3 code (decision tree / SVM / MLP, then CNNs for image classification)
is kept in the same repository for reference.

## Results

### Task 4-3: IMDB sentiment classification

Evaluation on the 25,000-review test split, 10% of the training data held out
internally for monitoring and early stopping (the test split is touched once).

| Cell | Test accuracy | Peak val accuracy | Precision | Recall | F1 | Best epoch |
| --- | --- | --- | --- | --- | --- | --- |
| RNN | 0.8825 | 0.8940 | 0.8580 | 0.9166 | 0.8864 | 8 |
| LSTM | 0.8908 | 0.9020 | 0.8938 | 0.8871 | 0.8904 | 8 |
| GRU | **0.8927** | **0.9056** | 0.8758 | 0.9152 | **0.8951** | 7 |

### Task 4-4 / 4-5: joke generation

Word-level language modelling on the joke corpus (vocabulary from `min_freq=2`).

| Cell | Held-out perplexity (best ckpt) | Perplexity at last epoch | Token accuracy | Best epoch |
| --- | --- | --- | --- | --- |
| RNN | 35.22 | 36.65 | 0.3450 | 52 |
| LSTM | 34.37 | 34.76 | 0.3507 | 74 |
| GRU | **32.23** | **33.16** | **0.3537** | 53 |

Sample continuations of the prompt `what did the chicken`:

```
rnn  : what did the chicken cross the road? because he was a little - "
lstm : why did the chicken cross the road? he was the other day.
gru  : why did the chicken cross the road? because he was a little.
```

An interpolated trigram baseline measured on the *same* vocabulary lands at
about 46 perplexity, so all three recurrent models clearly beat the count-based
baseline on the identical token stream (perplexity is only comparable when the
vocabulary and the `<unk>` rate are identical, which is why the ablation reports
the vocabulary size next to every perplexity).

## Project Structure

```
groupproject/
├── script/
│   ├── stage_1_script/         # Stage 1 drivers (DT / SVM / MLP)
│   ├── stage_2_script/         # Stage 2 drivers (MLP on MNIST)
│   ├── stage_3_script/         # Stage 3 drivers (CNNs on MNIST / ORL / CIFAR)
│   └── stage_4_script/
│       ├── script_rnn_classification.py  # Task 4-3: train + test RNN/LSTM/GRU
│       ├── script_rnn_generation.py      # Task 4-4: joke generation with three cells
│       ├── script_ablation.py            # Uniform ablation protocol (both tasks)
│       ├── script_plot_curves.py         # Convergence / loss-curve figures
│       ├── script_plot_architecture.py   # many-to-one / many-to-many diagram
│       ├── script_data_loader.py         # Dataset sanity check
│       ├── script_load_result.py         # Read pickles and print metrics
│       └── script_build_report.py        # Fill the .docx report from the results
├── local_code/
│   ├── base_class/             # Abstract base classes of the template
│   ├── stage_1_code/  stage_2_code/  stage_3_code/
│   └── stage_4_code/
│       ├── Dataset_Loader_Classification.py  # IMDB loader, vocab, internal val split
│       ├── Dataset_Loader_Generation.py      # Joke corpus loader, tokenizer, LM samples
│       ├── Method_RNN_Classification.py      # RNN/LSTM/GRU encoder + masked pooling head
│       ├── Method_RNN_Generation.py          # RNN/LSTM/GRU language model (tied head)
│       ├── Pretrained_Embedding.py           # Streaming GloVe loader with per-vocab cache
│       ├── Setting_Train_Test.py             # Pre-partitioned train/test protocol (no CV)
│       ├── Evaluate_Metrics.py               # Accuracy, P/R/F1, perplexity, token accuracy
│       ├── Result_Saver.py
│       └── Result_Loader.py
├── data/                       # Datasets are provided by the instructor, NOT included
│   ├── stage_1_data/  stage_2_data/  stage_3_data/
│   ├── stage_4_data/           # text_classification/ (IMDB) + text_generation/ (jokes)
│   └── glove/                  # GloVe vectors (11 GB), downloaded separately
└── result/
    ├── stage_1_result/  stage_2_result/  stage_3_result/
    └── stage_4_result/         # Pickle results, summaries, ablation logs, figures/
```

## How to Run

All scripts must be run from the project root with `PYTHONPATH` set to it:

```bash
cd "/path/to/groupproject"

# Task 4-3: IMDB classification, three cells (~15 min CPU)
PYTHONPATH=. python script/stage_4_script/script_rnn_classification.py

# Task 4-4: joke generation, three cells (~1 min CPU)
PYTHONPATH=. python script/stage_4_script/script_rnn_generation.py

# Figures and ablation
PYTHONPATH=. python script/stage_4_script/script_plot_curves.py
PYTHONPATH=. python script/stage_4_script/script_plot_architecture.py
PYTHONPATH=. python script/stage_4_script/script_ablation.py
```

Every script locates the project root from its own file path, so it also works
when started from PyCharm with the project opened at the repository root.

## Hyper-parameters

Classification (`script_rnn_classification.py`, defaults):

| Item | Value |
| --- | --- |
| Optimizer / loss | Adam, lr 1e-3 / cross-entropy |
| Epochs / batch | 15 (early stop, patience 4) / 128 |
| Hidden / embedding | 128 / 100 (GloVe, fine-tuned) |
| Direction / pooling | bidirectional / masked max |
| Max sequence length | 384 tokens (keeps 85% of reviews whole) |
| Internal val split | 10% of every class, stratified, seed 2 |

Generation (`script_rnn_generation.py`, defaults):

| Item | Value |
| --- | --- |
| Optimizer / loss | Adam, lr 1e-3, weight decay 1e-5 / cross-entropy |
| Epochs / batch | 200 (early stop, patience 25) / 64 |
| Hidden / embedding | 100 / 100 (GloVe, fine-tuned) |
| Vocabulary | `min_freq=2`, sliding window stride 2, context 64 tokens |
| Regularisation | dropout 0.3, weight tying between embedding and output layer |
| Scheduler | optional `--scheduler cosine|plateau` (off by default) |

Both methods support `--scheduler none|cosine|plateau`, `--patience`,
`--glove/--no-glove`, `--freeze-emb` and `--seed`-equivalent fixed seeds so the
ablation can change exactly one knob at a time.

## Datasets

Provided by the instructor and placed under `data/stage_4_data/`:

- `text_classification/` — IMDB movie reviews, 25,000 train / 25,000 test, two classes
- `text_generation/` — corpus of short jokes used for the language model

GloVe vectors are **not** included (11 GB). The scripts expect the 100-d
`wiki_giga_2024_100_MFT20_vectors_seed_2024_alpha_0.75_eta_0.05.050_combined.txt`
file under `data/glove/`; a per-vocabulary cache is written to `data/glove/_cache`
on first use. Without the file the models fall back to randomly initialised
embeddings (`--no-glove`), which is exactly the ablation baseline.

Data, GloVe vectors, model weights and feature caches are excluded from version
control — see `.gitignore`.

## Ablation Study

`script_ablation.py` runs both tasks under one uniform protocol (same seed, fixed
epoch budget: 4 epochs for classification, 120 for generation) and changes a
single knob per configuration:

- **Classification** — no GloVe, frozen GloVe, unidirectional, mean pooling,
  single-direction LSTM/GRU instead of BiGRU.
- **Generation** — plain RNN instead of GRU, hidden size 64, untied output layer.

Measured deltas: on classification, dropping GloVe costs ~1.7 points of accuracy
and freezing it is worse than random initialisation; on generation, the cell type
accounts for only ~3 perplexity while hidden width and weight tying are within
noise, so the 32.2 perplexity of the GRU is driven by the data and the embedding
initialisation rather than by architectural capacity.

## Environment

- Python 3.13 (PyCharm `.venv` in the project works out of the box)
- PyTorch (CPU), scikit-learn, numpy, matplotlib, python-docx (report only)

---

# Stage 3: Image Classification with CNN (reference)

This stage covers image classification for object recognition with
Convolutional Neural Networks on three datasets (MNIST, ORL and CIFAR-10).

## Results (baseline CNNs, full training protocol)

| Dataset | Test instances | Accuracy | Precision | Recall | F1 score |
| --- | --- | --- | --- | --- | --- |
| MNIST | 10,000 | 0.9882 | 0.9883 | 0.9882 | 0.9882 |
| ORL | 40 | 0.8250 | 0.7375 | 0.8250 | 0.7667 |
| CIFAR-10 | 10,000 | 0.7771 | 0.7817 | 0.7771 | 0.7753 |

## How to Run

```bash
PYTHONPATH=. python script/stage_3_script/script_cnn.py           # baseline (~10 min CPU)
PYTHONPATH=. python script/stage_3_script/script_ablation.py      # ablation (~9 min CPU)
PYTHONPATH=. python script/stage_3_script/script_plot_curves.py   # convergence figures
PYTHONPATH=. python script/stage_3_script/script_plot_architecture.py
```

## Dataset

The three datasets are provided by the instructor and placed under
`data/stage_3_data/`:

- `MNIST` — 60,000 training / 10,000 testing 28x28 grayscale digits (10 classes)
- `ORL` — 400 face images of 40 people, 9 for training / 1 for testing per person
- `CIFAR` — 50,000 training / 10,000 testing 32x32 RGB images (10 classes)

They are excluded from this repository because they are far above GitHub's
file size limit (MNIST 424 MB, CIFAR 181 MB).

## Ablation Study

`script_ablation.py` changes one configuration knob at a time (kernel size,
padding, depth, width, pooling type, batch norm, dropout, hidden dimension,
optimizer, loss function, learning rate) and reports test accuracy for each
dataset in `result/stage_3_result/ablation_all.csv`. To keep the CPU runtime
manageable the sweep uses a reduced protocol: 3 epochs on 300 images per class
for MNIST and CIFAR, 20 epochs on the full 360 training images for ORL.
