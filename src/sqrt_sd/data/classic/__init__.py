"""Classic relational / ILP benchmark dataset loaders (Trains, Mutagenesis, Carcinogenesis/PTE)."""

from sqrt_sd.data.classic.loaders import (
    CLASSIC_DATASETS,
    prepare_classic_dataset,
)

__all__ = ["CLASSIC_DATASETS", "prepare_classic_dataset"]
