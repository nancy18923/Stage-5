# ECS 170 Project — Stage 5: Graph Convolutional Networks for Node Classification (PyTorch)

This repository implements **Stage 5** of the ECS 170 course project: semi-supervised
node classification on three citation networks with a Graph Convolutional Network
(Kipf & Welling, ICLR 2017), written from scratch on the ECS 170 five-module template
(dataset / method / setting / result / evaluate). Stages 1–4 are kept for reference.

The model is the paper's, not an approximation of it: `H' = Â H W + b` per layer with
`Â = D̃^(-1/2) Ã D̃^(-1/2)`, `Ã = A + I`, two layers with 16 hidden units, dropout 0.5 on
every layer input, Glorot (Xavier) initialisation, row-normalised bag-of-words features,
Adam with lr 0.01, L2 5e-4 on the first layer, at most 200 epochs and early stopping with
a window of 10 epochs on the validation loss. Only the labelled nodes enter the loss; the
unlabelled ones still take part in the message passing, which is what makes the task
semi-supervised rather than a feature-based classifier.

## Results

### 5-3 / 5-4: the split that ships with the course loader

`script_gcn.py`, mean ± std over 3 weight initialisations (seeds 2, 3, 4), 1,000 test nodes.

| Dataset | Nodes | Feat. | Cls. | Edges | Train/Val/Test | Accuracy | Precision | Recall | F1 | Macro F1 | Paper (fixed split) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cora | 2,708 | 1,433 | 7 | 5,278 | 140/300/1000 | **0.8160** ± 0.0136 | 0.8236 | 0.8160 | 0.8130 | 0.7837 | 81.5 |
| Citeseer | 3,312 | 3,703 | 6 | 4,536 | 120/300/1000 | **0.6810** ± 0.0042 | 0.6356 | 0.6810 | 0.6171 | 0.4527 | 70.3 |
| Pubmed | 19,717 | 500 | 3 | 44,324 | 60/300/1000 | **0.7857** ± 0.0033 | 0.7948 | 0.7857 | 0.7856 | 0.7816 | 79.0 |

Precision / recall / F1 are support-weighted (the graphs are imbalanced: Cora contains 818
`Neural_Networks` nodes against 180 `Rule_Learning`), macro F1 is reported next to them for
the small classes, and the per-class tables are printed by `script_load_result.py`.

Cora and Pubmed land within half a point of the paper. Citeseer is about two points lower,
and the reason is the split, not the model: the course loader's validation block
(idx 1200–1500) and test block (idx 200–1200) are not the Planetoid blocks the paper used,
and Citeseer is the dataset of the three where that difference is visible — its 120 training
labels cover 6 classes with only 4 nodes in the smallest one.

### The graded protocol: 10 random splits (Table 2, row "GCN (rand. splits)")

The stage-5 requirement asks for the random-split row of Table 2: 20 labelled nodes per
class, 500 validation and 1,000 test nodes drawn at random, 10 splits, reported as mean ±
**standard error** (`script_random_split.py`).

| Dataset | This repo, 5 inits averaged | This repo, one model per split | Paper (rand. splits) |
| --- | --- | --- | --- |
| Citeseer | **69.87 ± 0.54** | 69.25 ± 0.43 | 67.9 ± 0.5 |
| Cora | **80.34 ± 0.51** | 79.45 ± 0.46 | 80.1 ± 0.5 |
| Pubmed | **78.62 ± 0.60** | 78.24 ± 0.58 | 78.9 ± 0.7 |

Every dataset is inside one standard error of the paper or better: Cora +0.24, Pubmed
−0.28, Citeseer +1.97. Two numbers are reported because the paper is not explicit about
whether a split is evaluated with one network or with an average over weight
initialisations ("we report mean accuracy of 100 runs with random weight initializations",
sec. 6.1). The `single` column is the strict reading; the headline column averages the
softmax probabilities of 5 initialisations trained on the same split, which removes the
initialisation variance worth +0.9 points on Cora, +0.6 on Citeseer and +0.4 on Pubmed.
Both are computed from the same drawn splits, so the comparison is paired.

Note the difference between std and standard error: with 10 splits SE = std / sqrt(10), so
the ±0.5 of the paper corresponds to a std of about 1.6. Quoting our std (1.6) next to the
paper's SE would make the reproduction look three times worse than it is.

### Ablation (report section 3.7)

`script_ablation.py`, Cora, the course split, 200 epochs, mean over seeds 2 and 3, one knob
changed per row. The baseline of the sweep keeps the raw bag-of-words rows, which is the
better starting point on 140 labelled nodes; the paper's row-normalisation is its own row.

| Configuration | Accuracy | Δ vs baseline | F1 | Macro F1 |
| --- | --- | --- | --- | --- |
| baseline (raw features) | 0.8200 | — | 0.8205 | 0.8029 |
| hidden 8 | 0.8190 | −0.10 | 0.8197 | 0.8009 |
| hidden 32 | 0.8225 | +0.25 | 0.8225 | 0.8067 |
| hidden 64 | 0.8270 | +0.70 | 0.8279 | 0.8090 |
| 1 layer | 0.7845 | −3.55 | 0.7831 | 0.7520 |
| 3 layers | 0.8155 | −0.45 | 0.8170 | 0.7955 |
| dropout 0.0 | 0.8170 | −0.30 | 0.8187 | 0.7986 |
| dropout 0.8 | **0.8335** | **+1.35** | 0.8334 | 0.8117 |
| no bias | 0.8165 | −0.35 | 0.8184 | 0.7966 |
| L2 on all layers | 0.8185 | −0.15 | 0.8196 | 0.8000 |
| row-normalised features (paper) | 0.8070 | −1.30 | 0.8033 | 0.7690 |
| lr 0.001 | 0.8095 | −1.05 | 0.8104 | 0.7865 |
| lr 0.05 | 0.8280 | +0.80 | 0.8287 | 0.8131 |
| no weight decay | 0.8130 | −0.70 | 0.8151 | 0.7942 |
| weight decay 0.005 | **0.8385** | **+1.85** | 0.8388 | 0.8236 |
| plain SGD (momentum 0.9) | 0.7020 | −11.80 | 0.6577 | 0.5667 |

What the table says: the depth is the one knob that must not be touched (one layer loses
3.5 points because a single propagation step cannot mix two-hop neighbourhoods, and three
layers oversmooth), width is nearly free, and regularisation is the productive direction —
both more dropout and stronger L2 help, which is consistent with 140 labels on a 2,708-node
graph. Adam is worth 11.8 points over plain SGD with the same budget, so the paper's
optimiser choice is doing real work here.

### Label-budget study

`script_label_budget.py` holds the model and the test split fixed and only changes how many
labels it may use (1× / 2× / 4× / 8× the labelled set each dataset ships with). The 1× row
is the official training set itself, so it reproduces the table above; larger budgets are
drawn from the nodes outside val and test, stratified by class so that the smallest class is
never dropped. Test accuracy, mean over seeds 2 and 3:

| Dataset | 1× (project split) | 2× | 4× | 8× |
| --- | --- | --- | --- | --- |
| Cora | 0.8070 (140) | 0.8355 (280) | 0.8415 (560) | 0.8635 (1120) |
| Citeseer | 0.6825 (120) | 0.7420 (240) | 0.7785 (480) | 0.7780 (960) |
| Pubmed | 0.7845 (60) | 0.8085 (120) | 0.8170 (240) | 0.8390 (480) |

Training accuracy on the same runs drops from 0.98–1.00 at 1× to 0.85–0.92 at 8×: the model
already fits the labelled nodes almost perfectly when only 60–140 of them exist, so the test
accuracy there is limited by the label set, not by capacity. Eight times the labels are worth
+5.7 points on Cora, +9.6 on Citeseer and +5.5 on Pubmed — an order of magnitude more than
any architectural knob in the ablation table, which is the point of the study.

It also explains the Citeseer gap in the fixed-split table. At the *same* budget of 120
labels, the balanced random draws of the protocol above reach 69.87 while the fixed
`idx_train` block reaches 68.25, and the paper's 70.3 sits on the first kind of split: the
remaining difference is which 120 nodes are labelled, not what the model does with them.

## Project Structure

```
groupproject/
├── script/
│   ├── stage_1_script/  stage_2_script/  stage_3_script/  stage_4_script/
│   └── stage_5_script/
│       ├── script_data_loader.py    # graph statistics + split sanity checks (5-1)
│       ├── script_gcn.py            # train + test the GCN on all three graphs (5-3, 5-4)
│       ├── script_random_split.py   # 10 random splits, the paper's Table 2 protocol
│       ├── script_ablation.py       # single-knob sweep on Cora (report 3.7)
│       ├── script_label_budget.py   # accuracy vs number of labels, figure
│       ├── script_plot_curves.py    # convergence curves from the saved results
│       ├── script_plot_report.py    # the report figures (architecture, 3-panel convergence)
│       └── script_load_result.py    # read the pickles, print metrics / confusion matrix
├── local_code/
│   ├── base_class/                  # abstract base classes of the template
│   ├── stage_1_code/  stage_2_code/  stage_3_code/  stage_4_code/
│   └── stage_5_code/
│       ├── Dataset_Loader_Node_Classification.py  # .content/.cites parsing, Â, splits
│       ├── Method_GCN.py                          # GraphConvolution layer + full-batch GCN
│       ├── Setting_Train_Test.py                  # one graph, three index splits
│       ├── Evaluate_Metrics.py                    # accuracy, weighted P/R/F1, per class, confusion
│       ├── Result_Saver.py
│       └── Result_Loader.py
├── data/                            # provided by the instructor, NOT in the repository
│   └── stage_5_data/                # cora/ citeseer/ pubmed/ (node + link files)
└── result/
    └── stage_5_result/              # pickles, summary_gcn.{txt,csv}, ablation_gcn.csv,
                                     # label_budget.csv, random_split/, figures/
```

## How to Run

```bash
cd "/path/to/groupproject"

# 5-1 graph inspection: nodes, edges, degrees, adjacency, split overlaps (~10 s)
python script/stage_5_script/script_data_loader.py --json result/stage_5_result/dataset_stats.json

# 5-3 / 5-4 train and test on cora, citeseer, pubmed (~2 min on a GPU, 6 min on CPU)
python script/stage_5_script/script_gcn.py --seeds 2 3 4

# convergence figures for the three runs, and the two figures of the report
python script/stage_5_script/script_plot_curves.py
python script/stage_5_script/script_plot_report.py

# the paper's random-split protocol (~15 min on a GPU)
python script/stage_5_script/script_random_split.py

# ablation table (16 configurations x 2 seeds, ~4 min) and label budget (~4 min)
python script/stage_5_script/script_ablation.py --seeds 2 3
python script/stage_5_script/script_label_budget.py --datasets cora citeseer pubmed --seeds 2 3

# read back any result file, with the per-class table and the confusion matrix
python script/stage_5_script/script_load_result.py cora --every 20
```

Every script locates the project root from its own file path, so they also run from
PyCharm with the project opened at the repository root. Nothing depends on the working
directory, and `PYTHONPATH` does not have to be set.

## Hyper-parameters

The defaults of `Method_GCN` are the paper's settings (sec. 5.2), and `script_gcn.py`
exposes every one of them as a flag for the ablation:

| Item | Value |
| --- | --- |
| Layers / hidden units | 2 GCN layers / 16 |
| Propagation | Â = D̃^(-1/2)(A + I)D̃^(-1/2), symmetrically normalised |
| Input features | bag-of-words rows divided by their L1 norm (row-normalised) |
| Dropout | 0.5 on the input of every layer |
| Initialisation | Glorot uniform, bias zero (bias is optional: `--no-bias`) |
| Optimizer / L2 | Adam, lr 0.01 / 5e-4 on the first layer (`--l2-all-layers` for all) |
| Epochs / stopping | 200 max, early stop after 10 epochs without val-loss improvement |
| Returned weights | the best validation epoch (`restore_best`), not the last one |
| Batch | full batch — the whole graph is one forward pass |

## Datasets

Provided by the instructor under `data/stage_5_data/`, in the Planetoid `.content` / `.cites`
format (`node` = id, features, label; `link` = two node ids per line):

| Dataset | Nodes | Features | Classes | Undirected edges | Self-loops in the file | Isolated nodes |
| --- | --- | --- | --- | --- | --- | --- |
| Cora | 2,708 | 1,433 | 7 | 5,278 | 0 | 0 |
| Citeseer | 3,312 | 3,703 | 6 | 4,536 | 124 | 48 |
| Pubmed | 19,717 | 500 | 3 | 44,324 | 0 | 0 |

The loader deduplicates the link lines, drops the self-loops that already sit in the
Citeseer file (they are re-added exactly once by `A + I`, otherwise those diagonal entries
would count double after normalisation) and symmetrises the result. Cora's file has 5,429
lines but only 5,278 distinct undirected pairs.

The data files are excluded from version control (Citeseer 24 MB, Pubmed 56 MB) — see
`.gitignore`.

## Environment

- Python 3.13 (PyCharm `.venv` works out of the box)
- PyTorch 2.6 (CPU or CUDA; MPS is deliberately not used because `torch.sparse.mm` has no
  MPS kernel), NumPy, SciPy (sparse adjacency), scikit-learn (metrics), Matplotlib

---

# Stage 4: Recurrent Networks for Text (reference)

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
