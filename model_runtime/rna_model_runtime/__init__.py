"""Public inference interface for the distributed RNA-compound model."""

from .runtime import Model, load_model

__all__ = ["Model", "load_model"]
__version__ = "1.0.0"
