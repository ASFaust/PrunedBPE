"""PrunedBPE: byte-level BPE whose tokens can be recycled when a better use for the slot appears."""
from .tokenizer import Tokenizer

__all__ = ["Tokenizer"]
__version__ = "0.1.0"
