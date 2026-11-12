"""Owned, Python 3.9-compatible worker for the separately installed PLAS CUDA.

Only stdlib imports precede resource and installed-source checks. This file is
executed by ReferenceRuntime in an isolated subprocess, not imported by codec
discovery. Upstream PLAS remains unmodified and separately installed.
"""

import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

ALGORITHM = 'plas-upstream-cuda-v1'
UPSTREAM_CORE_SHA256 = 'dc9329fe30a09b3caf1b244ab51a87f225b696a46bdbdbc2c675aa111a21fc95'
SEED = 741031
CHILD_ADDRESS_SPACE_BYTES = 8 << 30
MAX_GPU_MEMORY_BYTES = 512 << 20


class UnavailableError(RuntimeError):
    pass


def _sha(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            value.update(chunk)
    return value.hexdigest()


def _limits():
    address = resource.getrlimit(resource.RLIMIT_AS)
    cpu = resource.getrlimit(resource.RLIMIT_CPU)
    file_size = resource.getrlimit(resource.RLIMIT_FSIZE)
    affinity = sorted(os.sched_getaffinity(0))
    names = (
        'OPENBLAS_NUM_THREADS',
        'OMP_NUM_THREADS',
        'MKL_NUM_THREADS',
        'NUMBA_NUM_THREADS',
        'OMP_THREAD_LIMIT',
    )
    if (
        address != (CHILD_ADDRESS_SPACE_BYTES, CHILD_ADDRESS_SPACE_BYTES)
        or not 0 < cpu[0] == cpu[1] <= 90
        or not 0 < file_size[0] == file_size[1] <= 1 << 20
        or len(affinity) != 1
        or any(os.environ.get(key) != '1' for key in names)
    ):
        raise RuntimeError(
            'PLAS CUDA helper requires declared AS/CPU/file/affinity/thread limits before numerical imports'
        )
    return dict(
        address_space_bytes=list(address),
        cpu_seconds=list(cpu),
        file_size_bytes=list(file_size),
        affinity=affinity,
        thread_env={key: os.environ[key] for key in names},
    )


def _core_path():
    spec = importlib.util.find_spec('plas')
    if spec is None or not spec.submodule_search_locations:
        raise UnavailableError(
            'PLAS is not installed in the explicitly selected Python environment'
        )
    choices = [Path(root) / 'core.py' for root in spec.submodule_search_locations]
    if (
        len(choices) != 1
        or not choices[0].is_file()
        or not 0 < choices[0].stat().st_size <= 256 << 10
    ):
        raise RuntimeError('Installed PLAS core source is missing or ambiguous')
    core = choices[0].resolve(strict=True)
    if _sha(core) != UPSTREAM_CORE_SHA256:
        raise RuntimeError('Installed PLAS core SHA-256 differs from the pinned upstream source')
    return core


def _energy(array):
    # Small bounded CPU diagnostic, evaluated in float64 without CUDA workspace.
    return float(
        ((array[1:] - array[:-1]) ** 2).sum() + ((array[:, 1:] - array[:, :-1]) ** 2).sum()
    )


def _run(source, output, side, rows, gpu_bytes, receipt):
    receipt['actual_limits'] = _limits()
    if not (
        16 <= side <= 128
        and side % 16 == 0
        and 1 <= rows <= 8192
        and rows <= side * side
        and 1 << 20 <= gpu_bytes <= MAX_GPU_MEMORY_BYTES
    ):
        raise ValueError('PLAS CUDA helper shape or allocator budget exceeds its contract')
    if not source.is_file() or not 0 < source.stat().st_size <= 1 << 20 or output.exists():
        raise ValueError('PLAS CUDA helper requires bounded fresh input/output paths')
    core_path = _core_path()
    receipt.update(upstream_core_path=str(core_path), upstream_core_sha256=_sha(core_path))
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    try:
        import numpy as np
        import torch
        import kornia
        import plas.core as core
    except ImportError as error:
        raise UnavailableError('CUDA PLAS dependencies are unavailable: ' + str(error)) from error
    if (
        Path(core.__file__).resolve(strict=True) != core_path
        or _sha(core_path) != UPSTREAM_CORE_SHA256
    ):
        raise RuntimeError('Imported PLAS core differs from the source-pinned module')
    receipt.update(
        python_version=sys.version.split()[0],
        numpy_version=np.__version__,
        torch_version=str(torch.__version__),
        torch_cuda_version=torch.version.cuda,
        kornia_version=kornia.__version__,
    )
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available():
        raise UnavailableError('CUDA is unavailable in the explicitly selected Python environment')
    try:
        torch.cuda.init()
    except RuntimeError as error:
        raise UnavailableError('CUDA initialization failed: ' + str(error)) from error
    device = torch.device('cuda:0')
    properties = torch.cuda.get_device_properties(device)
    if properties.total_memory < gpu_bytes:
        raise MemoryError('Requested PyTorch allocator cap exceeds device memory')
    torch.cuda.set_per_process_memory_fraction(gpu_bytes / properties.total_memory, device=device)
    torch.cuda.reset_peak_memory_stats(device)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    values = np.load(source, allow_pickle=False)
    if (
        values.dtype != np.float32
        or values.shape != (side * side, 3)
        or not np.isfinite(values).all()
    ):
        raise ValueError('Expected a finite float32 padded descriptor matrix')
    count = side * side
    source_gpu = torch.from_numpy(np.ascontiguousarray(values)).to(device)
    shuffle = torch.randperm(count, device=device)
    parameters = source_gpu[shuffle].transpose(0, 1).reshape(3, side, side).contiguous()
    initial_map = shuffle.cpu().numpy()
    torch.cuda.synchronize(device)
    started = time.monotonic()
    # Call the actual pinned upstream implementation. Its convergence loops are
    # unchanged; the external wall/CPU deadlines terminate an over-budget run.
    sorted_parameters, indices = core.sort_with_plas(
        parameters,
        min_block_size=16,
        min_blur_radius=1,
        improvement_break=1e-5,
        border_type_x='circular',
        border_type_y='reflect',
        seed=SEED,
        verbose=False,
    )
    torch.cuda.synchronize(device)
    sort_seconds = time.monotonic() - started
    positions = indices.reshape(-1).to(dtype=torch.int64)
    if (
        positions.numel() != count
        or int(positions.min().item()) != 0
        or int(positions.max().item()) != count - 1
        or not torch.equal(torch.sort(positions).values, torch.arange(count, device=device))
    ):
        raise RuntimeError('Upstream PLAS did not return a complete permutation')
    original_map = shuffle[positions]
    sorted_values = sorted_parameters.permute(1, 2, 0).reshape(count, 3)
    if not torch.equal(sorted_values, source_gpu[original_map]):
        raise RuntimeError('Upstream PLAS returned inconsistent parameters and indices')
    mapping = original_map.cpu().numpy().astype(np.int32)
    sorted_cpu = sorted_values.cpu().numpy().astype(np.float64).reshape(side, side, 3)
    peak_allocated = int(torch.cuda.max_memory_allocated(device))
    peak_reserved = int(torch.cuda.max_memory_reserved(device))
    if peak_allocated > gpu_bytes or peak_reserved > gpu_bytes:
        raise MemoryError('PyTorch caching allocator exceeded its declared cap')
    mapping[mapping >= rows] = -1
    np.save(output, mapping, allow_pickle=False)
    receipt.update(
        status='ok',
        rows=rows,
        side=side,
        seed=SEED,
        gpu_memory_bytes=gpu_bytes,
        cuda_device_index=0,
        cuda_device_name=properties.name,
        cuda_device_count=torch.cuda.device_count(),
        cuda_compute_capability=[properties.major, properties.minor],
        cuda_device_total_memory_bytes=int(properties.total_memory),
        gpu_peak_allocated_bytes=peak_allocated,
        gpu_peak_reserved_bytes=peak_reserved,
        gpu_budget_scope='PyTorch caching allocator; CUDA context/driver and other allocators excluded',
        torch_deterministic_algorithms=True,
        sorted_parameters_match_map=True,
        identity_energy=_energy(values.astype(np.float64).reshape(side, side, 3)),
        initial_energy=_energy(values[initial_map].astype(np.float64).reshape(side, side, 3)),
        final_energy=_energy(sorted_cpu),
        sort_seconds=sort_seconds,
    )


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 6:
        raise SystemExit('Expected input.npy output.npy receipt.json side rows allocator_bytes')
    source, output, receipt_path = (Path(item).resolve() for item in argv[:3])
    receipt = dict(schema=1, algorithm=ALGORITHM, status='error')
    returncode = 0
    try:
        _run(source, output, int(argv[3]), int(argv[4]), int(argv[5]), receipt)
    except Exception as error:
        returncode = 2
        receipt.update(
            status='unavailable' if isinstance(error, UnavailableError) else 'error',
            error_type=type(error).__name__,
            reason=str(error)[:2048],
        )
        print(receipt['error_type'] + ': ' + receipt['reason'], flush=True)
    with receipt_path.open('x') as handle:
        json.dump(receipt, handle, allow_nan=False, sort_keys=True)
    return returncode


if __name__ == '__main__':
    raise SystemExit(main())
