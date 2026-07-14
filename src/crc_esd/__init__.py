"""CRC-ESD metastasis-risk prediction package."""

from .model import GatedABMILClassifier, load_model

__all__ = ["GatedABMILClassifier", "load_model"]
__version__ = "0.1.0"

