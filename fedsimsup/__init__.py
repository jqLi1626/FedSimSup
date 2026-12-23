"""FedSimSup: personalized federated learning under local supervision.

Use NumPy for CPU simulations and the optional PyTorch backend for image models.
"""

from .aggregation import (
    compute_alpha,
    compute_beta,
    compute_lambda,
    weighted_average,
)
from .config import FedSimSupConfig
from .partition import dirichlet_partition, pathological_partition
from .server import SimilarityServer
from .similarity import cosine_similarity_matrix, label_distribution
from .simulator import FedSimSupNumpy
from .types import ClientDataset

__all__ = [
    "FedSimSupConfig",
    "FedSimSupNumpy",
    "ClientDataset",
    "compute_alpha",
    "compute_beta",
    "compute_lambda",
    "cosine_similarity_matrix",
    "dirichlet_partition",
    "label_distribution",
    "pathological_partition",
    "SimilarityServer",
    "weighted_average",
]

__version__ = "0.1.0"
