# PK-GCN for MNIST

An experimental handwritten-digit classifier that combines a convolutional
neural network (CNN) with a graph convolutional network (GCN). The project is
inspired by *Prior Knowledge Assisted Image Classification Using Graph
Convolution Networks*, by Xueli Xiao, Chunyan Ji, Thosini Bamunu Mudiyanselage,
and Yi Pan. This notebook is an implementation experiment, not a claim of an
exact reproduction of a specific paper variant.

## Approach

1. Train a CNN on MNIST, reserving part of the training set for validation.
2. Build a class-similarity graph from the validation confusion matrix.
3. Combine CNN image features with classifier-weight class embeddings and
   train a GCN to produce class scores.
4. Select a GCN checkpoint by validation loss and evaluate on the separate
   MNIST test set.

The notebook's saved output reports **98.12% test accuracy** for one run.
The split is random and the seed is not fixed, so results may vary.

## Files

- `PK-GCN on MNIST.ipynb` - data preparation, training, graph construction,
  and evaluation.
- `project_setup.py` - notebook imports and data-loading settings.
- `requirements.txt` - Python packages needed by the notebook.
- `CNN_model_MNIST.pt` and `GCN_model_MNIST.pt` - saved model weights.

## Getting started

1. Open this folder in VS Code with the Python and Jupyter extensions installed.
2. Create or select a Python environment. You can use **Python: Create
   Environment** from the Command Palette and select `requirements.txt` when
   prompted. Install a compatible PyTorch and torchvision build for your
   system; see [PyTorch's installation instructions](https://pytorch.org/get-started/locally/).
3. Open the notebook, select the environment as its kernel, and run the cells
   in order.

MNIST downloads into the local `data/` folder on the first run. Change
`MNIST_ROOT` or `DOWNLOAD_MNIST` in `project_setup.py` to use an existing
dataset. The data folder is not included in the repository; add `data/` to
your local Git ignore rules to avoid accidentally committing it.

For compatibility with the original notebook, `project_setup.py` also checks
`C:\torchlib` for installed modules. Change `EXTRA_MODULE_PATH` if your
libraries are elsewhere, or remove that setting and its path-insertion block
to use only the selected environment.

**Current limitation:** Some notebook cells use CUDA directly, so running the
full notebook requires a CUDA-capable GPU and a CUDA-enabled PyTorch build.
The notebook is not currently CPU-compatible end to end.

Running the training cells saves checkpoints using the same names as the
included `.pt` files and may overwrite them. The final evaluation cell loads
the GCN checkpoint but relies on the CNN, graph, and other objects constructed
by earlier cells; it is not a standalone checkpoint-evaluation script.
