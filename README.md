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

One saved run compared both models on the same 10,000 test images: the CNN
achieved **98.06%** and the GCN achieved **98.09%**. The comparison uses the
in-memory CNN that supplied the GCN features and the GCN checkpoint selected
by validation loss. The split is random and the seed is not fixed, so results
may vary. Validation data is used both to build the graph and select the GCN
checkpoint.

## Graph ablation

The final notebook section compares the existing frozen CNN features with two
new, identically initialized GCNs: one uses an identity graph and the other
uses a directed misclassification graph. A fixed-seed split divides the CNN
validation indices in half: one half builds the graph and the other selects
the best checkpoint and graph by validation loss.

For the normalized graph, entry `(i, j)` starts as the rate of class `i`
misclassified as class `j`, multiplied by 10. The diagonal is set to 1,
then each row is normalized to sum to 1. This experimental normalization and
the notebook's dot-product class scoring are not presented as an exact
reproduction of either paper variant. Both GCNs use the same initialization,
minibatch order, and optimizer; unlike the original training cell, they update
once per minibatch rather than once per image.

Only the selected variant is then evaluated against the CNN on the test set.
Because the test set has already been inspected in earlier experiments, treat
these results as exploratory. The ablation uses the current in-memory CNN and
does not overwrite either saved checkpoint. Its split and training order are
seeded, but the earlier CNN training and its train/validation split are not.
The experimental GCN weights are not saved or substituted for the original
checkpoint.

In the recorded run, identity reached 98.70% validation accuracy
(loss 0.041733), and the normalized graph reached 98.68% (loss 0.041687).
The normalized graph was selected by loss and achieved 98.48% on the test
set versus the CNN's 98.06%. This single run does not establish that the
graph relationships caused the gain.

## Files

- `PK-GCN on MNIST.ipynb` - data preparation, training, graph construction,
  and evaluation.
- `project_setup.py` - notebook imports and data-loading settings.
- `graph_ablation.py` - normalized-graph and identity-graph experiment.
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
