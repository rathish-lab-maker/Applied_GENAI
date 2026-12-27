================================================================================
MNIST Handwritten Digit Classification using CNN (TensorFlow / Keras)
================================================================================

Overview
--------
This repository contains the class session notebook (mnist_cnn.ipynb) and its
companion PDF summary report (mnist-cnn-session-notes.pdf). It demonstrates an
end-to-end Convolutional Neural Network (CNN) pipeline for classifying
handwritten digits (0-9) from the MNIST dataset using TensorFlow and Keras.

Repository Contents
-------------------
- mnist_cnn.ipynb              : Original Google Colab / Jupyter notebook (46 cells,
                           10 structured steps with executed outputs & plots).
- mnist-cnn-session-notes.pdf  : Formatted PDF report covering every step, model
                           architecture, 10-epoch training table, embedded
                           accuracy/loss plots, sample digit previews, and
                           evaluation results.
- README.txt             : Project documentation for GitHub.

Dataset Summary
---------------
Source     : tf.keras.datasets.mnist (auto-downloaded via Keras)
Train set  : 60,000 grayscale images (28 x 28 pixels, uint8)
Test set   : 10,000 grayscale images (28 x 28 pixels, uint8)
Classes    : 10 digits (0 through 9)

Preprocessing Pipeline
----------------------
1. Reshape images to (N, 28, 28, 1) to add the grayscale channel dimension.
2. Normalize pixel values by dividing by 255.0 (scaling [0, 255] -> [0.0, 1.0]).
3. One-hot encode labels using tensorflow.keras.utils.to_categorical() into
   10-element binary vectors.

CNN Architecture (Sequential)
-----------------------------
Layer                       Configuration             Output Shape       Params
--------------------------------------------------------------------------------
Conv2D                      32 filters, 3x3, ReLU     (None, 26, 26, 32)    320
MaxPooling2D                pool_size=(2, 2)          (None, 13, 13, 32)      0
Conv2D                      32 filters, 3x3, ReLU     (None, 11, 11, 32)  9,248
MaxPooling2D                pool_size=(2, 2)          (None, 5, 5, 32)        0
Flatten                     -                         (None, 800)             0
Dropout                     rate=0.5                  (None, 800)             0
Dense                       128 units, ReLU           (None, 128)       102,528
Dense                       10 units, Softmax         (None, 10)          1,290
--------------------------------------------------------------------------------
Total / Trainable Parameters: 113,386 (442.91 KB) | Non-trainable: 0

Training Configuration
----------------------
- Optimizer        : Adam
- Loss Function    : categorical_crossentropy
- Metric           : accuracy
- Epochs           : 10
- Batch Size       : 64
- Validation Split : 0.2 (48,000 train / 12,000 validation images)

Results
-------
- Final Training Accuracy (Epoch 10)   : 98.79%  (loss: 0.0369)
- Final Validation Accuracy (Epoch 10) : 99.18%  (val_loss: 0.0295)
- Test Set Accuracy (10,000 images)    : 99.27%  (accuracy_score = 0.9927)
- Single-Sample Inference (X_test[15]) : Predicted digit 5 (probability: 1.0)

Epoch-by-Epoch Summary
----------------------
Epoch | Train Acc | Train Loss | Val Acc | Val Loss
------|-----------|------------|---------|---------
  1   |  0.9089   |   0.2882   |  0.9815 |  0.0688
  2   |  0.9682   |   0.0996   |  0.9830 |  0.0559
  3   |  0.9760   |   0.0760   |  0.9863 |  0.0477
  4   |  0.9794   |   0.0652   |  0.9885 |  0.0418
  5   |  0.9825   |   0.0559   |  0.9892 |  0.0388
  6   |  0.9833   |   0.0520   |  0.9904 |  0.0332
  7   |  0.9855   |   0.0438   |  0.9907 |  0.0328
  8   |  0.9868   |   0.0421   |  0.9902 |  0.0334
  9   |  0.9876   |   0.0380   |  0.9916 |  0.0294
 10   |  0.9879   |   0.0369   |  0.9918 |  0.0295

How to Run
----------
Option A - Google Colab:
1. Upload mnist_cnn.ipynb to Google Colab (https://colab.research.google.com/).
2. Run all cells from top to bottom (Runtime -> Run all).

Option B - Local Environment:
1. Install dependencies:
     pip install tensorflow numpy pandas matplotlib scikit-learn jupyter
2. Launch Jupyter Notebook:
     jupyter notebook mnist_cnn.ipynb
3. Execute all cells in order.

Technical Notes & Suggestions
-----------------------------
- Modern Keras recommends adding Input(shape=(28, 28, 1)) as the first layer
  instead of passing input_shape directly to Conv2D (eliminates UserWarning).
- Dividing by 255.0 normalizes grayscale intensities from [0, 255] to [0.0, 1.0].
- For single-sample inference (Step 10), prefer normalized input
  (X_test_processed[i]) to match training preprocessing.
- In Step 8's loss plot, the legend labels refer to training/validation loss
  (categorical_crossentropy).
- pandas is imported in Step 1 but not used in this session.
