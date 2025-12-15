# build_X_3.py
import numpy as np

INV_DIM = 1
ICI_DIM = 101
CC_DIM  = 100


def build_X_3(X, y, cycles):
    """
    First-element feature representation derived from X_full.
    """
    inv = X[:, :INV_DIM]
    ici = X[:, INV_DIM:INV_DIM + 1]
    cc  = X[:, INV_DIM + ICI_DIM:INV_DIM + ICI_DIM + 1]

    X_3 = np.column_stack((inv, ici, cc))

    return X_3, y, cycles
