"""Imports and data-loading settings for the PK-GCN notebook."""

import itertools
import math
import sys
from collections import defaultdict
from pathlib import Path

EXTRA_MODULE_PATH = Path(r"C:\torchlib")
if EXTRA_MODULE_PATH.is_dir():
    sys.path.insert(0, str(EXTRA_MODULE_PATH))

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from scipy.linalg import sqrtm
from sklearn.datasets import make_classification
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import ShuffleSplit, cross_val_score, train_test_split
from torch.nn.modules.module import Module
from torch.nn.parameter import Parameter
from torch.utils.data import SubsetRandomSampler
from torchvision import datasets, transforms

MNIST_ROOT = Path(__file__).resolve().parent / "data"
DOWNLOAD_MNIST = True
NUM_WORKERS = 0
BATCH_SIZE = 64
VALID_SIZE = 1 / 6
