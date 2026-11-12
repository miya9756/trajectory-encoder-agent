"""Compatibility import for the product-owned reference_mixpiece implementation.

This name is an identity alias; there is no second encoder or decoder.
"""

import sys as _sys
from trajectory_codec.author import reference_mixpiece as _implementation

_sys.modules[__name__] = _implementation
