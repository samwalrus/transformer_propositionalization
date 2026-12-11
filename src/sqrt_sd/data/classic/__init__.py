"""Classic relational / ILP and SSD++/DSSD benchmark dataset loaders."""

from sqrt_sd.data.classic.extra_loaders import EXTRA_DATASETS, prepare_extra_dataset
from sqrt_sd.data.classic.loaders import CLASSIC_DATASETS, prepare_classic_dataset

ALL_REAL_DATASETS = CLASSIC_DATASETS + EXTRA_DATASETS

__all__ = [
    "CLASSIC_DATASETS",
    "EXTRA_DATASETS",
    "ALL_REAL_DATASETS",
    "prepare_classic_dataset",
    "prepare_extra_dataset",
]
