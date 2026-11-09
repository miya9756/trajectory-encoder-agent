"""Compatibility import for the product-owned reference_sperr_models implementation.

This name is an identity alias; there is no second encoder or decoder.
"""
import sys as _sys
from trajectory_codec import reference_sperr_models as _implementation

_sys.modules[__name__] = _implementation
