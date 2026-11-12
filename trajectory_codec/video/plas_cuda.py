"""Optional, source-pinned upstream PLAS CUDA execution in a bounded child.

Discovery imports no numerical packages. Torch and Kornia live only in the
explicit external Python environment. The NumPy/SciPy CPU port is a separate
ordering choice; CUDA failures never silently select it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import resource
import sys
import tempfile

from trajectory_common.reference_runtime import ReferencePolicy, ReferenceRuntime, sha
from trajectory_codec.video.plas_grid import (
    SEED,
    UPSTREAM_COMMIT,
    UPSTREAM_CORE_SHA256,
    UPSTREAM_URL,
    workspace_bound,
)

ALGORITHM = 'plas-upstream-cuda-v1'
CHILD_ADDRESS_SPACE_BYTES = 8 << 30
MAX_GPU_MEMORY_BYTES = 512 << 20
_RT = ReferenceRuntime(
    ReferencePolicy(
        label='Upstream PLAS CUDA',
        cpu_seconds=90,
        child_scope='gpu-helper',
        child_address_space_bytes=CHILD_ADDRESS_SPACE_BYTES,
        max_stream_bytes=1 << 20,
        max_transient_bytes=4 << 20,
        max_binary_bytes=128 << 20,
        max_work_bytes=256 << 20,
    )
)


class CudaUnavailableError(RuntimeError):
    """The explicitly selected upstream CUDA environment is unavailable."""

    def __init__(self, message, details=None):
        super().__init__(message)
        self.details = {} if details is None else details


def _read_receipt(path):
    if not path.is_file() or not 0 < path.stat().st_size <= 64 << 10:
        raise ValueError('PLAS CUDA helper did not provide a bounded receipt')
    receipt = json.loads(path.read_bytes())
    if (
        not isinstance(receipt, dict)
        or receipt.get('schema') != 1
        or receipt.get('algorithm') != ALGORITHM
        or receipt.get('status') not in ('ok', 'unavailable', 'error')
    ):
        raise ValueError('PLAS CUDA helper receipt identity is invalid')
    return receipt


def _validate_success(receipt, mapping, rows, side, gpu_bytes):
    import numpy as np

    if (
        mapping.dtype != np.dtype('int32')
        or mapping.shape != (side * side,)
        or np.any(mapping < -1)
        or not np.array_equal(np.sort(mapping[mapping >= 0]), np.arange(rows))
        or int(np.sum(mapping == -1)) != side * side - rows
    ):
        raise ValueError('PLAS CUDA helper lost, duplicated or moved a row outside the grid')
    if (
        receipt.get('upstream_core_sha256') != UPSTREAM_CORE_SHA256
        or receipt.get('seed') != SEED
        or receipt.get('rows') != rows
        or receipt.get('side') != side
        or receipt.get('gpu_memory_bytes') != gpu_bytes
        or receipt.get('cuda_device_index') != 0
        or not isinstance(receipt.get('cuda_device_name'), str)
        or not receipt['cuda_device_name']
        or len(receipt['cuda_device_name']) > 256
        or receipt.get('sorted_parameters_match_map') is not True
    ):
        raise ValueError('PLAS CUDA helper success provenance is invalid')
    for key in ('gpu_peak_allocated_bytes', 'gpu_peak_reserved_bytes'):
        if type(receipt.get(key)) is not int or not 0 <= receipt[key] <= gpu_bytes:
            raise MemoryError('PLAS CUDA PyTorch allocator telemetry exceeds its budget')
    if receipt['gpu_peak_allocated_bytes'] > receipt['gpu_peak_reserved_bytes']:
        raise ValueError('PLAS CUDA allocator telemetry is inconsistent')
    for key in ('identity_energy', 'initial_energy', 'final_energy', 'sort_seconds'):
        value = receipt.get(key)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError('PLAS CUDA helper numeric telemetry is invalid')


def grid_order(
    descriptors,
    side,
    *,
    max_work_bytes=256 << 20,
    wall_seconds=88,
    python_executable=None,
    gpu_memory_bytes=MAX_GPU_MEMORY_BYTES,
):
    """Return a padded full-grid order produced by the actual upstream CUDA code.

    The input/map contract matches :mod:`plas_grid`. Parent auxiliary workspace
    is capped at 256 MiB; the external interpreter gets a separately declared
    8 GiB hard address-space cap and one CPU. ``gpu_memory_bytes`` limits the
    PyTorch caching allocator, excluding CUDA driver/context and other allocators.
    A working CUDA environment must be explicitly available in the selected
    Python interpreter. No package installation or CPU fallback occurs.
    """
    work = _RT.work(max_work_bytes)
    need = workspace_bound(getattr(descriptors, 'shape', None), side)
    if need > work:
        raise MemoryError('PLAS CUDA parent auxiliary workspace exceeds budget')
    if (
        isinstance(wall_seconds, bool)
        or not isinstance(wall_seconds, (int, float))
        or not math.isfinite(wall_seconds)
        or not 0 < wall_seconds <= 120
    ):
        raise ValueError('wall_seconds must be finite and in (0,120]')
    if type(gpu_memory_bytes) is not int or not 1 << 20 <= gpu_memory_bytes <= MAX_GPU_MEMORY_BYTES:
        raise ValueError('gpu_memory_bytes must be an integer from 1 to 512 MiB')
    budget = _RT.budget(wall_seconds)
    budget.remaining()
    inherited_hard = resource.getrlimit(resource.RLIMIT_AS)[1]
    if inherited_hard != resource.RLIM_INFINITY and inherited_hard < CHILD_ADDRESS_SPACE_BYTES:
        raise MemoryError(
            'PLAS CUDA requires an explicitly declared parent hard AS of at least 8 GiB'
        )
    executable, interpreter_sha = _RT.binary(
        sys.executable if python_executable is None else python_executable
    )
    helper = Path(__file__).with_name('_plas_cuda_worker.py').resolve(strict=True)
    helper_sha = sha(helper)
    import numpy as np

    if (
        not isinstance(descriptors, np.ndarray)
        or descriptors.dtype not in (np.dtype('float32'), np.dtype('float64'))
        or not np.all(np.isfinite(descriptors))
    ):
        raise ValueError('PLAS descriptors must be a finite float32 or float64 XYZ ndarray')
    rows = len(descriptors)
    count = side * side
    # A common scalar normalization and translation preserve Euclidean geometry.
    # The actual upstream CUDA routine receives stable, contiguous float32 input.
    scale = float(np.abs(descriptors).max()) or 1.0
    normalized = descriptors.astype(np.float64) / scale
    normalized -= normalized.mean(axis=0)
    padded = np.empty((count, 3), dtype=np.float32)
    padded[:rows] = normalized
    padded[rows:] = normalized.mean(axis=0)
    budget.remaining()
    with tempfile.TemporaryDirectory(prefix='trajectory-plas-cuda-') as directory:
        directory = Path(directory)
        source = directory / 'descriptors.npy'
        output = directory / 'grid.npy'
        receipt_path = directory / 'receipt.json'
        np.save(source, padded, allow_pickle=False)
        command = [
            str(executable),
            str(helper),
            str(source),
            str(output),
            str(receipt_path),
            str(side),
            str(rows),
            str(gpu_memory_bytes),
        ]
        try:
            elapsed = _RT.run(command, directory, budget, 1 << 20)
        except RuntimeError as error:
            if receipt_path.is_file():
                receipt = _read_receipt(receipt_path)
                if receipt['status'] == 'unavailable':
                    receipt['child_limits'] = budget.child_limits
                    raise CudaUnavailableError(
                        receipt.get('reason', 'PLAS CUDA unavailable'), receipt
                    ) from error
            raise
        receipt = _read_receipt(receipt_path)
        if receipt['status'] == 'unavailable':
            receipt['child_limits'] = budget.child_limits
            raise CudaUnavailableError(receipt.get('reason', 'PLAS CUDA unavailable'), receipt)
        if receipt['status'] != 'ok':
            raise RuntimeError(
                'PLAS CUDA helper failed: ' + str(receipt.get('reason', 'unknown error'))
            )
        if not output.is_file() or not 0 < output.stat().st_size <= 1 << 20:
            raise ValueError('PLAS CUDA helper did not provide a bounded grid')
        mapping = np.load(output, allow_pickle=False)
        _validate_success(receipt, mapping, rows, side, gpu_memory_bytes)
        budget.remaining()
    stats = dict(
        algorithm=ALGORITHM,
        upstream_url=UPSTREAM_URL,
        upstream_commit=UPSTREAM_COMMIT,
        upstream_core_sha256=UPSTREAM_CORE_SHA256,
        upstream_gpu_implementation=True,
        rows=rows,
        side=side,
        padding_slots=count - rows,
        kept_tracks=rows,
        dropped_tracks=0,
        workspace_bytes=need,
        seed=SEED,
        descriptor_dtype='float32',
        descriptor_normalization='common-scalar-and-centering',
        padding_descriptor='mean',
        min_block_size=16,
        min_blur_radius=1,
        improvement_break=1e-5,
        border_type_x='circular',
        border_type_y='reflect',
        radius_update=0.95,
        bounded_convergence=False,
        external_deadline_enforced=True,
        gpu_memory_bytes=gpu_memory_bytes,
        gpu_budget_scope='PyTorch caching allocator; CUDA context/driver and other allocators excluded',
        identity_energy=receipt['identity_energy'],
        initial_energy=receipt['initial_energy'],
        final_energy=receipt['final_energy'],
        schedule_completed=True,
        diagnostics=dict(
            helper=receipt,
            python_executable=str(executable),
            python_sha256=interpreter_sha,
            helper_sha256=helper_sha,
            child_address_space_bytes=CHILD_ADDRESS_SPACE_BYTES,
            helper_wall_seconds=elapsed,
            commands=budget.commands,
            child_limits=budget.child_limits,
        ),
    )
    return mapping, stats
