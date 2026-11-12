"""Small argument and identity checks shared by codecs and agents.

Importing this module does not import NumPy, a codec or a native library, so
it is safe inside capability and decoder-route discovery.
"""

from __future__ import annotations

import hashlib

_HEX_DIGITS = '0123456789abcdef'


def hexadecimal(value, length=64):
    """Whether ``value`` is a lowercase hexadecimal string of exactly ``length``."""
    return isinstance(value, str) and len(value) == length and all(c in _HEX_DIGITS for c in value)


def sha256_hex(value):
    """SHA-256 of an in-memory bytes-like object as lowercase hexadecimal."""
    return hashlib.sha256(value).hexdigest()


def bounded_int(value, low, high, name):
    """Return an exact Python ``int`` in ``[low, high]``; bools and NumPy scalars fail."""
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'{name} must be an integer in [{low},{high}]')
    return value
