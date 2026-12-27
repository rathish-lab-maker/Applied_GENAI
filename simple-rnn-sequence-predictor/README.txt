================================================================================
SimpleRNN Next-Number Sequence Prediction (TensorFlow / Keras)
================================================================================

Overview
--------
This folder contains the class session notebook (simple_rnn_sequence.ipynb) and
its companion PDF summary report (simple-rnn-session-notes.pdf). It demonstrates
a minimal Recurrent Neural Network (SimpleRNN) in TensorFlow/Keras that learns
from short integer sequences and predicts the next number in an unseen sequence.

Folder Contents
---------------
- simple_rnn_sequence.ipynb    : Original Google Colab / Jupyter notebook
                                 (29 cells, 8 steps with outputs & loss plot).
- simple-rnn-session-notes.pdf : 3-page formatted PDF report covering all steps,
                                 model architecture, epoch loss milestones,
                                 embedded loss graph, and test prediction.
- README.txt                   : Documentation for GitHub.

Dataset Summary
---------------
Input Sequences (X_train) : [[1, 2, 3], [2, 3, 4], [3, 4, 5]]  -> shape (3, 3)
Target Values   (Y_train) : [4.0, 5.0, 6.0] (float32)          -> shape (3,)
Preprocessed    (3D)      : X_train.reshape(3, 3, 1)           -> shape (3, 3, 1)
                            (samples=3, timesteps=3, features=1)

Model Architecture (Sequential)
-------------------------------
Layer                  Configuration          Output Shape     Params
---------------------------------------------------------------------
SimpleRNN              50 units, ReLU         (None, 50)        2,600
Dense                  1 unit, linear         (None, 1)            51
---------------------------------------------------------------------
Total / Trainable Parameters: 2,651 (10.36 KB) | Non-trainable: 0

Training Configuration
----------------------
- Optimizer : Adam
- Loss      : mse (Mean Squared Error)
- Epochs    : 100

Results
-------
- Epoch 1 MSE Loss        : 24.8007
- Epoch 52 Local Minimum  : 0.2704
- Epoch 100 Final Loss    : 0.2227
- Test Input [4, 5, 6]    : Predicted 7.095768 (Expected: 7, error: ~0.0958)

Loss Milestones
---------------
Epoch | MSE Loss
------|---------
   1  |  24.8007
  10  |  17.5104
  20  |  10.4862
  30  |   4.8805
  40  |   1.4632
  52  |   0.2704
  61  |   0.3779
  75  |   0.2460
  90  |   0.2309
 100  |   0.2227

How to Run
----------
Option A - Google Colab:
1. Upload simple_rnn_sequence.ipynb to Google Colab (https://colab.research.google.com/).
2. Run all cells from top to bottom (Runtime -> Run all).

Option B - Local Environment:
1. Install dependencies:
     pip install tensorflow numpy pandas matplotlib jupyter
2. Launch Jupyter Notebook:
     jupyter notebook simple_rnn_sequence.ipynb
3. Execute all cells in order.

Technical Notes
---------------
- Modern Keras recommends adding Input(shape=(3, 1)) as the first layer rather
  than passing input_shape directly to SimpleRNN (eliminates UserWarning).
- Step 7's markdown heading reads "Visualising the dataset", while the code
  plots the model's training MSE loss curve over 100 epochs.
- pandas is imported in Step 1 but not used in this session.
