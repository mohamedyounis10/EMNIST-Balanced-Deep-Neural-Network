# EMNIST Balanced — Deep Neural Network Training & Optimization

**Course:** Neural Networks (AIE231) — King Salman International University  
**Authors:** Mohamed Younis, Somaiyah muhammad, Mohamed Ahmed 

This project builds and systematically optimizes a fully connected Deep Neural Network (DNN) for the **47-class EMNIST Balanced** handwritten character dataset. It analyzes overfitting in a baseline architecture, evaluates **Dropout** and **L2 Regularization** individually and combined, performs **Random Search hyperparameter tuning with Early Stopping**, and evaluates the final model on a held-out test set.

---

## 1. Project Overview & Key Findings

- **Dataset:** EMNIST Balanced (`emnist/balanced` via `tensorflow_datasets`) — **131,600** grayscale `28×28` images across **47 balanced classes** (`10` digits, `26` uppercase letters, `11` lowercase letters).
- **Baseline issue:** Clear overfitting (train–validation accuracy gap of **11.8 points** under clean evaluation; validation loss reached its minimum of `0.5392` at epoch 4 of 30 during training before climbing).
- **Best regularization setup (Part 3):** `Dropout (0.2) + L2 (1e-5)` achieved the lowest validation loss (`0.4556`, `85.01%` val accuracy) — slightly edging out `Dropout (0.2)` alone (`0.4638`, `85.01%`), showing most of the gain came from Dropout.
- **Hyperparameter tuning & Early Stopping (Part 4):** Across **20 random trials** (from 324 combinations), Early Stopping (`patience=5`) saved **574 of 1,000 epochs (57.4%)**, stopping 15 of 20 trials early. Best trial: **Trial 11** (`SGD` with `momentum=0.9`, `lr=0.01`, `batch_size=64`, `2 × 128` hidden units).
- **Final model vs. baseline (Test Set):**
  - Test Accuracy: **`84.04%`** vs. **`81.90%`** (**`+2.14` percentage points**)
  - Test Loss (pure cross-entropy): **`0.4913`** vs. **`0.7708`** (**`~36.3%` reduction**)
  - Parameters: **`123,055`** (`480.68 KB`) vs. **`572,207`** (`2.18 MB`) — **`~78.5%` smaller** (~`4.65×` fewer parameters).

---

## 2. Dataset & Preprocessing (Part 1)

### Dataset Summary
| Split | Total Images | Images / Class | Shape | Pixel Range |
|---|---:|---:|---|---|
| Training (original) | 112,800 | 2,400 | `(112800, 28, 28, 1)` | `0–255` (`uint8`) |
| Test (held-out) | 18,800 | 400 | `(18800, 28, 28, 1)` | `0–255` (`uint8`) |

After stratified splitting (`85%` train / `15%` validation, `random_state=42`):
- **Training set:** `95,880` images (`2,040` per class)
- **Validation set:** `16,920` images (`360` per class)
- **Test set:** `18,800` images (`400` per class — untouched until final evaluation)
- **Missing values (`NaN`):** `0`

EMNIST Balanced merges 15 visually similar lowercase letters (`c, i, j, k, l, m, o, p, s, u, v, w, x, y, z`) into their uppercase classes, leaving **47** classes: `0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt`. Because classes are perfectly balanced, accuracy is an appropriate primary metric and no class weights or resampling were used.

### Preprocessing Decisions
1. **Orientation fix (`np.transpose(..., (0, 2, 1, 3))`):** Original EMNIST images are stored transposed (rotated and mirrored); swapping height and width restores upright characters for accurate inspection and visualization.
2. **Normalization (`float32 / 255.0`):** Scales pixel intensities to `[0.0, 1.0]` for stable gradients and faster convergence.
3. **Single grayscale channel preserved:** Passed directly into `Flatten()` (`784`-dim vector) inside the model.
4. **Integer labels (`int64`, `0–46`):** Paired with `sparse_categorical_crossentropy` to avoid unnecessary one-hot memory overhead.
5. **No resizing or cleaning needed:** Images are already centered at `28×28` with zero missing values.

---

## 3. Baseline Model & Activation Selection (Part 2)

### Activation Function Comparison (`15` epochs, `512-256-128-47`, Adam `lr=0.001`)
| Activation | Train Loss | Val Loss | Train Acc | Val Acc |
|---|---:|---:|---:|---:|
| `relu` | 0.2297 | 0.7324 | 91.10% | 82.15% |
| **`tanh` (selected)** | **0.2511** | **0.6343** | **90.36%** | **82.62%** |
| `elu` | 0.2418 | 0.7576 | 90.75% | 82.29% |

### Baseline Architecture
- `Input(28, 28, 1) → Flatten (784) → Dense(512, tanh) → Dense(256, tanh) → Dense(128, tanh) → Dense(47, softmax)`
- **Total parameters:** `572,207` (`2.18 MB`), all trainable
- **Training setup:** `Adam` (`lr=0.001`), `sparse_categorical_crossentropy`, `batch_size=128`, `epochs=30`, `seed=42`

<img width="1707" height="588" alt="Screenshot 2026-12-23 125033" src="https://github.com/user-attachments/assets/1237a7b2-3325-4101-9aa1-9248ba7db576" />

### Diagnosis: Overfitting
During `fit()`, training accuracy climbed to `95.70%` (`loss = 0.1101`) while validation accuracy plateaued at `82.00%`, and validation loss diverged from `0.5392` (epoch 4) to `0.7794` (epoch 30). Under unified evaluation (`summarize()`), pure training/validation cross-entropy was `0.1583 / 0.7716` with accuracies `93.79% / 82.00%` (**11.8-point gap**).

---

## 4. Overfitting Techniques Study (Part 3)

> **Fair-comparison note:** Keras's training curves include any L2 penalty in `loss`/`val_loss`. To compare all models on the same scale, all summary tables below use `cross_entropy_and_accuracy()` — pure cross-entropy **without** the L2 penalty and with Dropout disabled at inference time.

All Part 3 experiments kept the baseline architecture (`512-256-128`), `tanh`, `Adam (0.001)`, `batch_size=128`, and `30` epochs.

### Experiment 2: Dropout Only
| Rate | Train Loss | Val Loss | Train Acc | Val Acc |
|---|---:|---:|---:|---:|
| **`0.2` (best)** | 0.2523 | **0.4638** | 90.51% | **85.01%** |
| `0.3` | 0.3158 | 0.4707 | 88.62% | 84.44% |
| `0.5` | 0.4586 | 0.5560 | 84.43% | 81.99% |

### Experiment 3: L2 Regularization Only
| L2 Value | Train Loss | Val Loss | Train Acc | Val Acc |
|---|---:|---:|---:|---:|
| `1e-5` | 0.1901 | 0.7389 | 92.65% | 82.22% |
| `1e-4` | 0.3067 | 0.6373 | 88.55% | 81.86% |
| **`1e-3` (best)** | 0.4320 | **0.5184** | 85.19% | **82.74%** |

### Experiment 4: Dropout (`0.2`) + L2 Regularization
| Setup | Train Loss | Val Loss | Train Acc | Val Acc |
|---|---:|---:|---:|---:|
| **`Dropout 0.2 + L2 1e-5` (selected)** | 0.2729 | **0.4556** | 89.74% | **85.01%** |
| `Dropout 0.2 + L2 1e-4` | 0.3500 | 0.4681 | 87.33% | 84.24% |
| `Dropout 0.2 + L2 1e-3` | 0.5476 | 0.5980 | 81.85% | 80.57% |

<img width="1698" height="615" alt="Screenshot 2026-12-23 125148" src="https://github.com/user-attachments/assets/9b3ac4cc-bdba-448c-ace4-6cb1eca52b97" />

**Key takeaway:** Dropout `0.2` drove nearly the entire improvement (`82.00% → 85.01%`). Adding a mild `L2=1e-5` nudged pure validation loss down slightly (`0.4638 → 0.4556`), whereas combining Dropout `0.2` with strong `L2=1e-3` over-regularized the model into underfitting (`80.57%`). The winning setup (`REG = {'dropout': 0.2, 'l2': 1e-5}`) was carried forward to Parts 4 and 5.

---

## 5. Hyperparameter Tuning & Early Stopping (Part 4)

- **Method:** Random Search (`random.Random(42)`), **20 trials** sampled without replacement from **324** total combinations.
- **Regularization:** Fixed to `REG` (`dropout=0.2`, `l2=1e-5`).
- **Early Stopping:** `monitor="val_loss"`, `patience=5`, `restore_best_weights=True`, `max_epochs=50`.
- **Search Space:**
  - `optimizer`: `adam`, `rmsprop`, `sgd` (`momentum=0.9`)
  - `learning_rate`: `0.01`, `0.003`, `0.001`, `0.0003`
  - `batch_size`: `64`, `128`, `256`
  - `n_layers`: `2`, `3`, `4` (equal width per layer)
  - `units`: `128`, `256`, `512`

### Top 5 Trials (Sorted by Pure Val Loss)
| Rank | Trial | Optimizer | LR | Batch | Layers × Units | Val Loss | Val Acc | Epochs (Best) |
|---:|---|---|---:|---:|---|---:|---:|---|
| **1** | **Trial 11** | **`sgd`** | **0.010** | **64** | **`2 × 128`** | **0.4936** | **83.74%** | 45 (40) |
| 2 | Trial 6 | `adam` | 0.001 | 128 | `4 × 512` | 0.4952 | 83.46% | 15 (10) |
| 3 | Trial 1 | `adam` | 0.001 | 64 | `3 × 128` | 0.5188 | 83.03% | 26 (21) |
| 4 | Trial 7 | `adam` | 0.003 | 256 | `4 × 256` | 0.5456 | 82.10% | 17 (12) |
| 5 | Trial 20 | `sgd` | 0.001 | 128 | `4 × 512` | 0.5517 | 82.19% | 50 (50) |

<img width="1500" height="607" alt="Screenshot 2026-12-23 125231" src="https://github.com/user-attachments/assets/f6d3bd4d-2244-4207-9ed9-e52ae71764f4" />

### Tuning & Early Stopping Summary
- **Compute saved:** `426` epochs run vs. `1,000` maximum (**574 epochs / `57.4%` saved**); **15 of 20 trials** stopped before epoch 50.
- **Learning-rate stability:** `lr=0.01` destabilized every `adam` and `rmsprop` trial (best epochs occurred at epochs 1–3; **Trial 4**, `rmsprop` at `lr=0.01`, diverged to chance-level `2.13%` accuracy / `12.4397` loss). Conversely, `lr=0.001` gave the lowest mean validation loss (`0.5799`).
- **Epoch-budget cap:** All 5 trials that reached epoch 50 were `sgd` runs with small learning rates (`0.0003–0.003`) still improving at the limit.
- **Best trial per optimizer (more reliable than mean):** `sgd` `0.4936` (min, 6 trials) vs. `adam` `0.4952` (min, 9 trials) vs. `rmsprop` `0.9267` (min, 5 trials).

*(Full trial table is exported to `tuning_results.csv`.)*

---

## 6. Final Model & Test Evaluation (Part 5)

### Architecture (`123,055` trainable parameters, `480.68 KB`)
`Input(28, 28, 1) → Flatten (784) → Dense(128, tanh, L2=1e-5) → Dropout(0.2) → Dense(128, tanh, L2=1e-5) → Dropout(0.2) → Dense(47, softmax)`

Trained with `SGD (lr=0.01, momentum=0.9)`, `batch_size=64`, `max_epochs=100`, `EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)`.
- Stopped at **epoch 78**; restored best weights from **epoch 70** (`val_loss = 0.5027` in `fit`, which includes the L2 term).

### Test Set Performance
| Model | Params | Val Loss | Val Acc | Test Loss | Test Acc |
|---|---:|---:|---:|---:|---:|
| Baseline Model | 572,207 | 0.7716 | 82.00% | 0.7708 | 81.90% |
| **Final Model** | **123,055** | **0.4811** | **84.10%** | **0.4913** | **84.04%** |

<img width="1686" height="611" alt="Screenshot 2026-12-23 125347" src="https://github.com/user-attachments/assets/d140b29e-717d-4475-afa5-e9d4145c335e" />

- **Correctly classified:** `15,800` / `18,800` test images (**`3,000` misclassified**).
- **Most frequent confusions (actual → predicted):**
  `f → F` (180), `L → 1` (140), `O → 0` / `0 → O` (139 and 74 — *verify exact order from notebook output*), `q → 9` (129), `F → f` (91), `I → 1` (80), `L → I` (75), `g → 9` (70), `5 → S` (61). Most errors occur between visually ambiguous character pairs.

---

## 7. Full Comparison Table (Part 6)

| Model / Experiment | Train Loss | Val Loss | Train Acc | Val Acc | Train–Val Gap | Epochs |
|---|---:|---:|---:|---:|---:|---:|
| Baseline Model | 0.1583 | 0.7716 | 93.79% | 82.00% | 11.79 pts | 30 |
| Technique 1: Dropout only (`0.2`) | 0.2523 | 0.4638 | 90.51% | 85.01% | 5.50 pts | 30 |
| Technique 2: L2 only (`0.001`) | 0.4320 | 0.5184 | 85.19% | 82.74% | 2.45 pts | 30 |
| Combined: Dropout (`0.2`) + L2 (`1e-5`) | 0.2729 | **0.4556** | 89.74% | **85.01%** | 4.73 pts | 30 |
| Best Hyperparameter Configuration | 0.3668 | 0.4936 | 87.11% | 83.74% | 3.37 pts | 45 |
| Final Model | 0.3297 | 0.4811 | 88.40% | 84.10% | 4.30 pts | 78 |

---

## 8. Limitations & Future Work

- **Why the Final Model (`84.10%` val) did not exceed Part 3's best (`85.01%` val):** The Part 4 search space only sampled equal-width layers (`2–4 × {128, 256, 512}`) across 20 of 324 combinations, so the funnel-shaped `512-256-128` architecture with Adam was never sampled during tuning.
- **Single random seed (`42`):** Small gaps (`< ~1` point) should be interpreted cautiously without multi-seed runs.
- **Shared learning-rate grid:** High `lr=0.01` values wasted budget on unstable `adam`/`rmsprop` trials while `0.0003` under-converged `sgd` trials.
- **Fully connected inductive bias:** Flattening `28×28` images discards 2D spatial structure.
- **Natural next steps:**
  1. Per-optimizer learning-rate ranges and larger search budget (including funnel-shaped architectures).
  2. Multi-seed evaluation and longer epoch budget for SGD.
  3. Data augmentation (small rotations/shifts) and **CNNs**, which leverage spatial locality on EMNIST.

---

## 9. Files & How to Run

### Expected Outputs / Repository Artifacts
- `EMNIST_DNN_Final_Project_Completed.ipynb` — Complete notebook with code, plots, and observations *(rename if your file differs)*
- `README.md` — Project documentation

### Requirements & Reproduction
1. Install Python dependencies:
   ```bash
   pip install numpy pandas matplotlib scikit-learn tensorflow tensorflow-datasets
   ```
2. Open the notebook in Jupyter or Google Colab (GPU recommended for fast execution — roughly a few seconds per epoch on GPU) and select **Run All**.
3. The dataset (`emnist/balanced`) downloads automatically through `tensorflow_datasets`, Random seeds (`42`) are fixed across `keras.utils.set_random_seed`, `train_test_split`, and `random.Random`.
