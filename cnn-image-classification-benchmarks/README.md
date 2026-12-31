# CNN Image Classification Benchmarks (TensorFlow / Keras)

A self-contained collection of **three end-to-end Convolutional Neural Network (CNN) image classification projects** built, evaluated, and iteratively fine-tuned in Google Colab using **TensorFlow / Keras**.

This repository is designed so anyone opening it can immediately understand **the datasets used, the modeling approach, every tuning iteration, what worked (and what didn't), and the final results** — without needing any external explanation.

---

## Executive Summary & Final Results

| # | Notebook | Dataset | Image Size & Type | Classes | Baseline | Best Model | Gain |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | `cnn-projects/01_cifar10_cnn.ipynb` | **CIFAR-10** | `32×32×3` RGB | 10 | `69.16%` | **`83.12%`** | **`+13.96%`** |
| 2 | `cnn-projects/02_cifar100_cnn.ipynb` | **CIFAR-100 (`fine`)** | `32×32×3` RGB | 100 | `55.03%` *(val)* | **`65.57%`** | **`~+10%`** |
| 3 | `cnn-projects/03_fashion_mnist_cnn.ipynb` | **Fashion-MNIST** | `28×28×1` Gray | 10 | `90.22%` | **`93.28%`** | **`+3.06%`** |

---

## Repository Structure

```text
cnn-image-classification-benchmarks/
├── README.md                                      # Complete project story, datasets, results & guide
├── CNN_Image_Classification_Benchmarks_Report.pdf # Formatted 2-page executive PDF report
└── cnn-projects/
    ├── 01_cifar10_cnn.ipynb                       # CIFAR-10 notebook (3-iteration CNN study)
    ├── 01_cifar10_cnn.pdf                         # PDF export of CIFAR-10 notebook (with plots & outputs)
    ├── 02_cifar100_cnn.ipynb                      # CIFAR-100 notebook (3-iteration CNN study)
    ├── 02_cifar100_cnn.pdf                        # PDF export of CIFAR-100 notebook (with plots & outputs)
    ├── 03_fashion_mnist_cnn.ipynb                 # Fashion-MNIST notebook (2-iteration CNN study)
    └── 03_fashion_mnist_cnn.pdf                   # PDF export of Fashion-MNIST notebook (with plots & outputs)
```

---

## Datasets Used (With Official Links)

All three datasets load automatically via `tf.keras.datasets`, so no manual downloading is required to run the notebooks.

### 1. CIFAR-10
- **Official URL:** https://cave.cs.toronto.edu/kriz/cifar.html
- **Creators:** Alex Krizhevsky, Vinod Nair, and Geoffrey Hinton (University of Toronto)
- **Images:** 60,000 color images (`32 × 32 × 3` RGB, pixel values `0–255`)
- **Split:** 50,000 training images / 10,000 test images (20% of training held out for validation during `.fit()`)
- **Classes (10, balanced — 6,000 images each):**  
  `airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`
- **Note:** Labels are mutually exclusive (`automobile` excludes large trucks; `truck` excludes pickup trucks).

### 2. CIFAR-100 (`fine` labels)
- **Official URL:** https://cave.cs.toronto.edu/kriz/cifar.html
- **Creators:** Alex Krizhevsky, Vinod Nair, and Geoffrey Hinton (University of Toronto)
- **Images:** 60,000 color images (`32 × 32 × 3` RGB, pixel values `0–255`)
- **Split:** 50,000 training images (**500 per class**) / 10,000 test images (**100 per class**)
- **Classes:** **100 fine-grained classes** grouped into **20 coarse superclasses** (5 classes per superclass):
  - **aquatic mammals:** beaver, dolphin, otter, seal, whale
  - **fish:** aquarium fish, flatfish, ray, shark, trout
  - **flowers:** orchids, poppies, roses, sunflowers, tulips
  - **food containers:** bottles, bowls, cans, cups, plates
  - **fruit and vegetables:** apples, mushrooms, oranges, pears, sweet peppers
  - **household electrical devices:** clock, computer keyboard, lamp, telephone, television
  - **household furniture:** bed, chair, couch, table, wardrobe
  - **insects:** bee, beetle, butterfly, caterpillar, cockroach
  - **large carnivores:** bear, leopard, lion, tiger, wolf
  - **large man-made outdoor things:** bridge, castle, house, road, skyscraper
  - **large natural outdoor scenes:** cloud, forest, mountain, plain, sea
  - **large omnivores and herbivores:** camel, cattle, chimpanzee, elephant, kangaroo
  - **medium-sized mammals:** fox, porcupine, possum, raccoon, skunk
  - **non-insect invertebrates:** crab, lobster, snail, spider, worm
  - **people:** baby, boy, girl, man, woman
  - **reptiles:** crocodile, dinosaur, lizard, snake, turtle
  - **small mammals:** hamster, mouse, rabbit, shrew, squirrel
  - **trees:** maple, oak, palm, pine, willow
  - **vehicles 1:** bicycle, bus, motorcycle, pickup truck, train
  - **vehicles 2:** lawn-mower, rocket, streetcar, tank, tractor
- **Why It's Harder:** 10× fewer training images per class than CIFAR-10, with random guessing at only **`1%`** (vs. `10%`).

### 3. Fashion-MNIST
- **Official URL:** https://github.com/zalandoresearch/fashion-mnist
- **Creators:** Zalando Research
- **Images:** 70,000 grayscale images (`28 × 28 × 1`, pixel values `0–255`)
- **Split:** 60,000 training images / 10,000 test images (20% of training held out for validation during `.fit()`)
- **Classes (10, balanced — 7,000 images each):**  
  `T-shirt/top`, `Trouser`, `Pullover`, `Dress`, `Coat`, `Sandal`, `Shirt`, `Sneaker`, `Bag`, `Ankle boot`
- **Purpose:** Designed as a more challenging drop-in replacement for classic handwritten-digit MNIST.

---

## Project-by-Project Story & Iteration Logs

Every notebook follows a consistent **10-step workflow**:
1. Import libraries → 2. Load dataset → 3. Summarize dataset (shapes, `dtype`, pixel range) → 4. Preprocess (normalize `/ 255.0`, reshape if grayscale, one-hot encode labels) → 5. Build CNN → 6. Compile (`adam`, `categorical_crossentropy`, `accuracy`) → 7. Train with `validation_split=0.2` → 8. Plot Accuracy & Loss curves → 9. Evaluate on the untouched test set → 10. Predict & inspect sample images.

---

### Project 1 — CIFAR-10 (`01_cifar10_cnn.ipynb`)
**Goal:** Classify `32×32` natural RGB images into 10 object categories.

| Iteration | Architecture & Key Changes | Epochs | Best Val Acc | Test Accuracy | Gain vs. Prev |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Exp 1 (Baseline)** | 2-layer CNN (`32 → 32`), `valid` padding, `Dropout(0.5)`, `Dense(128)` | 10 | — | **`69.16%`** | Baseline |
| **Exp 2 (Deeper CNN)** | 3 blocks (`32 → 64 → 128`), `padding='same'`, `Dropout(0.25/0.5)`, `Dense(128)` | 20 | `77.56%` | **`77.23%`** | **`+8.07%`** |
| **Exp 3 (Winner 🏆)** | Double-Conv blocks (`32-32`, `64-64`, `128-128`), `BatchNormalization`, progressive `Dropout(0.2 → 0.3 → 0.4 → 0.5)`, `Dense(128)` | 20 | `83.97%` | **`83.12%`** | **`+5.89%`** |

**Key Insights:**
- Moving from `valid` to **`padding='same'`** preserved border pixels in deeper layers.
- In Exp 2, validation accuracy (`77.56%`) was slightly above training accuracy (`74.22%`) — strong generalization caused by `Dropout` being active only during training.
- In Exp 3, **`BatchNormalization`** + double-conv blocks pushed test accuracy to **`83.12%`** (`+13.96%` total over baseline), with mild overfitting (`87.81%` train vs. `83.12%` test) because Data Augmentation was intentionally excluded in this run.
- **Sample Prediction Check:** Test image `i = 15` was correctly predicted as **`ship`** with **`99.74%`** confidence.

---

### Project 2 — CIFAR-100 (`02_cifar100_cnn.ipynb`)
**Goal:** Classify `32×32` natural RGB images into **100 fine-grained classes** (only 500 train images per class).

| Iteration | Architecture & Key Changes | Best Epoch | Best Val Acc | Test Accuracy |
| :--- | :--- | :---: | :---: | :---: |
| **`model_1` (Baseline)** | Double-Conv (`32 → 64 → 128`), `BatchNormalization`, `Dense(256)` | 20 | `55.03%` | — |
| **`model_2` (Winner 🏆)** | Wider Double-Conv (`64 → 128 → 256`), `Dense(512)`, Data Augmentation (`Flip`, `Translation`, `Zoom`), `ReduceLROnPlateau` + `EarlyStopping` | 39 | **`64.75%`** | **`65.57%`** |
| **`model_3` (+ Rotation)** | Same as `model_2` + **`RandomRotation(0.05)`** | 44 *(stopped at 54)* | `61.86%` | `61.97%` |

**Key Insights:**
- **`model_1`** had only a `2.78%` train–val gap (`57.81%` vs. `55.03%`), showing it still had room for more capacity and epochs.
- **`model_2`** delivered a **`~+10%` jump**! `ReduceLROnPlateau` lowered the learning rate three times (`0.001 → 0.0005 → 0.00025 → 0.000125`), triggering an immediate `+5.44%` validation jump at Epoch 18 (`54.43% → 59.87%`). Test accuracy (**`65.57%`**) exceeded validation accuracy (**`64.75%`**), proving strong generalization.
- **Controlled Negative Result (`model_3`):** Adding **`RandomRotation(0.05)`** lowered test accuracy by **`-3.60%`** (`65.57% → 61.97%`). On tiny `32×32` images, rotation blurs fine pixel details and introduces corner distortion — proving **more augmentation is not always better**.
- **Error Analysis (Sample Predictions from `model_2`):**
  - `i = 123` (**Correct**): Actual **`tulip`** → Predicted **`tulip`** (strong red/orange petal contrast against dark background).
  - `i = 455` (**Misclassified**): Actual **`bottle`** → Predicted **`chair`** (plain gray rectangular silhouette on a blank white background lacks fine texture at `32×32`).

---

### Project 3 — Fashion-MNIST (`03_fashion_mnist_cnn.ipynb`)
**Goal:** Classify `28×28` grayscale clothing images into 10 apparel categories.

| Iteration | Architecture & Key Changes | Epochs | Best Val Acc | Test Accuracy | Gain vs. Prev |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`model_1` (Baseline)** | 2-layer CNN (`32 → 32`), `Dropout(0.5)`, `Dense(128)` | 10 | — | **`90.22%`** | Baseline |
| **`model_2` (Winner 🏆)** | Double-Conv (`32-32 → 64-64`), `padding='same'`, `BatchNormalization`, progressive `Dropout(0.25 → 0.3 → 0.5)`, `Dense(256)`, `ReduceLROnPlateau` + `EarlyStopping` | 20 *(best: 16)* | **`94.11%`** | **`93.28%`** | **`+3.06%`** |

**Key Insights:**
- Fashion-MNIST starts high (`90.22%`) because items are clean, centered, and grayscale.
- Adding Double-Conv + `BatchNormalization` + callbacks improved test accuracy to **`93.28%`** (`94.11%` val accuracy), with `EarlyStopping(restore_best_weights=True)` restoring the best weights from **Epoch 16**.

---

## Key Concepts Explained (Quick Reference)

- **Normalization (`/ 255.0`):** Scales pixel integers (`0–255`) into decimals (`0.0–1.0`) for smoother, faster training.
- **One-Hot Encoding (`to_categorical`):** Converts class numbers into binary vectors (length `10` or `100`) so the model treats all classes equally.
- **`padding='same'`:** Adds a thin border of zeros so `Conv2D` keeps the same height and width instead of shrinking edge details.
- **`BatchNormalization()`:** Keeps activation values balanced between layers, making deeper CNNs train faster and more accurately.
- **Progressive `Dropout` (`0.2 → 0.3 → 0.4 → 0.5`):** Light dropout early (preserve image details), stronger dropout deeper (prevent memorizing in parameter-heavy layers).
- **Data Augmentation (`training only`):** Randomly flips, shifts, or zooms images during `.fit()` to prevent overfitting; automatically turns off during testing/prediction.
- **`ReduceLROnPlateau` & `EarlyStopping`:** Automatically lower the learning rate when validation loss stalls, stop training if it stops improving, and restore the best epoch's weights.

---

## How to Run

1. Open any notebook from `cnn-projects/` in **Google Colab**.
2. Enable GPU acceleration: **`Runtime → Change runtime type → T4 GPU`**.
3. Run cells from top to bottom. Each dataset downloads automatically via `tf.keras.datasets`.
4. **Prediction tip:** Always pass **normalized** images (`X_test_processed[i]`) into `model.predict(...)`, and original `X_test[i]` into `plt.imshow(...)`.

---

## Limitations & Future Improvements

- **Low Resolution (`28×28` / `32×32`):** Fine-grained details are blurry, making look-alike classes harder to separate (`cat` vs. `dog`, `oak` vs. `maple`, `bottle` vs. `chair`, `Shirt` vs. `T-shirt/top`).
- **Training from Scratch:** All final models were trained solely on their dataset images without pretrained weights.
- **Next Steps:**
  - **Transfer Learning** (e.g., pretrained `MobileNetV2` / `EfficientNetB0` resized to `96×96`) to push CIFAR-100 past `72–80%+`.
  - **Data Augmentation on CIFAR-10 Exp 3** and **Fashion-MNIST** to close the small train–validation gap.
  - **Residual Connections (ResNet)** for deeper from-scratch training.

---

## Tools & Libraries

- **Python 3** • **TensorFlow / Keras** • **NumPy** • **Matplotlib** • **scikit-learn** • **Google Colab (T4 GPU)**
