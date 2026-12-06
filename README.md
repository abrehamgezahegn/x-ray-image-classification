# X-ray image classification

Neural network experiments for classifying X-ray images. This repository contains a TensorFlow/Keras convolutional neural network notebook and two saved feedforward neural network models.

## Repository contents

| Path | Contents |
| --- | --- |
| [models/CNN/CNN.ipynb](models/CNN/CNN.ipynb) | Data loading, image preprocessing, CNN construction, training callbacks, learning curves, and a confusion matrix. |
| [First FNN model](models/FNN/best%20model%201%20%7C%2092%25/) | An HDF5 model in the directory labeled `best model 1 \| 92%`. |
| [Second FNN model](models/FNN/best%20model%202%20%7C%2094%25/) | An HDF5 model and JSON training history in the directory labeled `best model 2 \| 94%`. |

The FNN training code is not included. Each saved `.h5` model is about 46 MB.

## Data and model

The CNN notebook clones the separate [image-data repository](https://github.com/abrehamgezahegn/image-data), which contains:

- `X.npz`, with the image array under the key `arr_0`.
- `y.npy`, with numeric class labels.

Saved notebook outputs show 17,615 grayscale images of size 100 × 100. The code shuffles the data, divides pixel values by 255, repeats the grayscale channel three times, and creates an 80/20 train/test split.

The CNN uses pairs of convolution layers with 32, 64, and 128 filters, batch normalization, and max pooling. Dense layers and dropout follow, with a 10-unit softmax output. Training uses Adam, sparse categorical cross-entropy, early stopping, and a checkpoint written to `best_model.h5`.

The repository does not document the numeric labels' class names. Verify the label mapping before interpreting predictions.

## Open the notebook

[Open the CNN notebook in Google Colab](https://colab.research.google.com/github/abrehamgezahegn/x-ray-image-classification/blob/master/models/CNN/CNN.ipynb).

The notebook uses Colab paths under `/content/datasets`. Review the corrections below before running all cells.

For local Jupyter, clone the repository:

```bash
git clone https://github.com/abrehamgezahegn/x-ray-image-classification.git
```

From the cloned repository directory:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install notebook tensorflow numpy matplotlib scikit-learn h5py
.venv/bin/jupyter notebook
```

These commands use a macOS/Linux virtual environment. Package versions are not pinned. For local execution, change the notebook's dataset clone destination and both `np.load` paths to a local directory.

## Corrections needed before training

The checked-in CNN notebook is an experiment and needs these adjustments:

1. Skip the augmentation-preview cell or define `data_augmentation` first. Its definition is currently commented out.
2. Remove the unused `ImageDataGenerator` import if the installed Keras version cannot resolve it.
3. Use `validation_data=(X_test, y_test)` in `model.fit`. The current code slices the test arrays from index 14,093, beyond the 3,523 test samples shown by the saved dataset size and split.
4. Evaluate predictions on `X_test` and compare them with `y_test`. The existing confusion-matrix cell uses a slice of the full shuffled dataset, which can include training samples.
5. Reconcile the 10 output units and the five confusion-matrix labels with the actual unique values in `y`.

## Saved results

The second FNN model's [training history](models/FNN/best%20model%202%20%7C%2094%25/best_model%2094%25%20_%20history.json) records 42 epochs. Its final training accuracy is approximately 94.09%, and its final validation accuracy is approximately 94.55%.

Those values come from the stored FNN history. The repository does not include a separate test result for that model or its training procedure. The CNN notebook contains an interrupted training output. The models have not been retrained or independently evaluated as part of documenting this repository.
