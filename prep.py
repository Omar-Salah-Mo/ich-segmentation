"""Backward-compatible imports for the preprocessing package.

Existing research scripts use from prep import ... . Keep this shim so their
imports remain valid while the implementation lives in src.ich.preprocessing.
"""
from src.ich.preprocessing.prep import ROOT, brain_mask, largest, load_hu, load_mask

__all__ = ["ROOT", "brain_mask", "largest", "load_hu", "load_mask"]
