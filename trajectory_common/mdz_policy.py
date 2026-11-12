"""Shared metadata-only choice among the existing authored MDZ profiles.

The author's adaptive full-batch probe reads beyond a group for 11..18 temporal
samples. Selecting its existing batch10 profile avoids that probe without
changing the executable or codec. Eligibility and visibility grouping belong to
the caller; this module receives only lengths of groups sent to the author.
"""

from __future__ import annotations
from numbers import Integral

LOGICAL_SAFE_PROFILE = 'adp-safe'
FULL_PROFILE = 'adp-full'
SAFE_PROFILE = 'adp-batch10'
MAX_ELIGIBLE_GROUPS = 512


def unsafe_full_probe(frames):
    """Whether the existing full-batch adaptive probe is unsafe for this T."""
    if isinstance(frames, bool) or not isinstance(frames, Integral) or frames < 1:
        raise ValueError('MDZ temporal group length must be a positive integer')
    return 11 <= frames <= 18


def effective_profile(eligible_run_lengths):
    """Use one physical profile for the complete bounded observed field.

    Exact/raw interval groups must be excluded by the caller. An empty authored
    family keeps the full-profile label; no author process is needed for it.
    Validate all supplied metadata even after finding an unsafe group.
    """
    unsafe = False
    for index, frames in enumerate(eligible_run_lengths):
        if index >= MAX_ELIGIBLE_GROUPS:
            raise ValueError('MDZ safety policy exceeds512 eligible interval groups')
        unsafe = unsafe_full_probe(frames) or unsafe
    return SAFE_PROFILE if unsafe else FULL_PROFILE
