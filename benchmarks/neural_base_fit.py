"""Fit a small network base to one mesh field and save 16-bit weights.

Standalone (numpy and torch only) so that it runs in the external GPU
environment; nothing in the product imports it. Two models:

``coordinate``
    (rest position, time) -> displacement from the rest position.
``basis``
    rest position -> k basis values; the displacement at frame t is their
    product with a free k x 3 matrix per frame. This is a rank-k base whose
    per-vertex matrix is replaced by a network.

Inputs are scaled to [-1, 1] and lifted with Fourier features; hidden layers
use SiLU. Every tensor is saved as int16 with one float32 scale, and
``benchmarks.neural_base`` rebuilds the base from exactly those integers.

    python neural_base_fit.py X.npy times.npy OUT.npz --model basis --width 128
"""

import argparse
import time

import numpy as np
import torch

FREQUENCIES = 6


def lift(v):
    bands = [v]
    for k in range(FREQUENCIES):
        bands += [torch.sin(v * (2**k * torch.pi)), torch.cos(v * (2**k * torch.pi))]
    return torch.cat(bands, dim=-1)


def mlp(sizes):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [torch.nn.Linear(a, b), torch.nn.SiLU()]
    return torch.nn.Sequential(*layers[:-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('positions')
    parser.add_argument('times')
    parser.add_argument('output')
    parser.add_argument('--model', choices=('coordinate', 'basis'), required=True)
    parser.add_argument('--width', type=int, default=64)
    parser.add_argument('--depth', type=int, default=4)
    parser.add_argument('--rank', type=int, default=64)
    parser.add_argument('--steps', type=int, default=4000)
    parser.add_argument('--batch', type=int, default=65536)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    device = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(2.0 / 48)

    x = np.load(args.positions).astype(np.float64)
    clock = np.load(args.times).astype(np.float64)
    n, frames, _ = x.shape
    rest = x[:, 0]
    low, high = rest.min(axis=0), rest.max(axis=0)
    d0 = float(np.linalg.norm(high - low))
    p = (rest - low) / np.where(high > low, high - low, 1) * 2 - 1
    t = (clock - clock[0]) / (clock[-1] - clock[0]) * 2 - 1
    p = torch.tensor(p, dtype=torch.float32, device=device)
    t = torch.tensor(t, dtype=torch.float32, device=device)
    target = torch.tensor((x - rest[:, None]) / d0, dtype=torch.float32, device=device)

    width = 1 + 2 * FREQUENCIES
    if args.model == 'coordinate':
        net = mlp([4 * width] + [args.width] * args.depth + [3]).to(device)
        frame = None
        parameters = list(net.parameters())
    else:
        net = mlp([3 * width] + [args.width] * args.depth + [args.rank]).to(device)
        frame = torch.nn.Parameter(torch.randn(frames, args.rank, 3, device=device) * 0.01)
        parameters = list(net.parameters()) + [frame]
    optimizer = torch.optim.Adam(parameters, lr=2e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=2e-5)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    start = time.perf_counter()
    for _ in range(args.steps):
        i = torch.randint(n, (args.batch,), device=device, generator=generator)
        j = torch.randint(frames, (args.batch,), device=device, generator=generator)
        if frame is None:
            out = net(lift(torch.cat([p[i], t[j, None]], dim=-1)))
        else:
            out = torch.einsum('bk,bkc->bc', net(lift(p[i])), frame[j])
        loss = ((out - target[i, j]) ** 2).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
    seconds = time.perf_counter() - start

    saved = dict(
        model=args.model,
        frequencies=FREQUENCIES,
        fit_seconds=seconds,
        fit_rms_over_d0=float(loss) ** 0.5,
    )
    tensors = []
    for index, layer in enumerate(m for m in net if isinstance(m, torch.nn.Linear)):
        tensors += [('w%d' % index, layer.weight), ('b%d' % index, layer.bias)]
    if frame is not None:
        tensors.append(('frame', frame))
    for name, tensor in tensors:
        value = tensor.detach().cpu().numpy().astype(np.float64)
        scale = np.float32(max(np.abs(value).max(), 1e-12))
        saved[name] = np.rint(value / scale * 32767).astype('<i2')
        saved[name + '_scale'] = scale
    np.savez(args.output, **saved)
    print('%s fit %.1fs rms/D0 %.3e' % (args.model, seconds, saved['fit_rms_over_d0']))


if __name__ == '__main__':
    main()
