"""Online residual enhancer for one decoded field (our NeurLZ-style rebuild).

Standalone (numpy and torch only); runs in the external GPU environment.
Following the paper's text: a small convolutional encoder-decoder with four
down- and four up-sampling steps and skip connections is initialized fresh
for each field and trained during compression to predict the residual
``original - decoded`` from the decoded data; the three coordinates are the
cross-field channels. Training uses Adam, learning rate 1e-2 with cosine
annealing, batch 10 and 100 passes over the field (at least 4,000 steps). The output is bounded to
one tolerance. In the strict mode used here, a position whose enhanced error
exceeds the tolerance reverts to its decoded value and its coordinate is
charged at log2(positions) bits; weights are charged as float32.

Our choices where the paper is silent or the data differs: the field is one
vertex-by-time image per coordinate with vertices in Morton order of the
decoded first frame, crops of 256 x up to 256, eight channels (about 2.8k
weights per coordinate), tanh output, mean-squared loss.

    python neural_enhance_fit.py X.npy BASE.npy EPSILON REPORT.json
"""

import json
import math
import sys
import time

import numpy as np
import torch

CHANNELS = 8
CROP = 256
MIN_STEPS = 4000  # our fields are small: 100 passes alone would be about 200 steps


def morton_order(points):
    low, high = points.min(axis=0), points.max(axis=0)
    q = ((points - low) / np.where(high > low, high - low, 1) * 1023).astype(np.uint64)
    code = np.zeros(len(points), np.uint64)
    for bit in range(10):
        for axis in range(3):
            code |= ((q[:, axis] >> np.uint64(bit)) & np.uint64(1)) << np.uint64(3 * bit + axis)
    return np.argsort(code, kind='stable')


class Enhancer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        c = CHANNELS
        self.first = torch.nn.Conv2d(3, c, 3, padding=1)
        self.down = torch.nn.ModuleList(
            torch.nn.Conv2d(c, c, 3, stride=2, padding=1) for _ in range(4)
        )
        self.up = torch.nn.ModuleList(torch.nn.ConvTranspose2d(c, c, 2, stride=2) for _ in range(4))
        self.merge = torch.nn.ModuleList(torch.nn.Conv2d(2 * c, c, 3, padding=1) for _ in range(4))
        self.last = torch.nn.Conv2d(c, 3, 1)

    def forward(self, x):
        h = torch.relu(self.first(x))
        skips = []
        for layer in self.down:
            skips.append(h)
            h = torch.relu(layer(h))
        for layer, merge in zip(self.up, self.merge):
            h = torch.relu(merge(torch.cat([layer(h), skips.pop()], dim=1)))
        return torch.tanh(self.last(h))


def main():
    source, decoded, epsilon, report = sys.argv[1:5]
    epsilon = float(epsilon)
    torch.manual_seed(0)
    torch.set_num_threads(1)
    device = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(4.0 / 48)
    x = np.load(source).astype(np.float64)
    base = np.load(decoded).astype(np.float64)
    order = morton_order(base[:, 0])
    n, frames, _ = x.shape
    residual = ((x - base)[order] / epsilon).transpose(2, 0, 1)
    low = base.min(axis=(0, 1))
    span = np.where(base.max(axis=(0, 1)) > low, base.max(axis=(0, 1)) - low, 1)
    image = ((base[order] - low) / span).transpose(2, 0, 1)
    height = (n + 15) // 16 * 16
    width = (frames + 15) // 16 * 16
    pad = (0, width - frames, 0, height - n)
    image = torch.nn.functional.pad(
        torch.tensor(image, dtype=torch.float32, device=device)[None], pad, mode='replicate'
    )[0]
    target = torch.nn.functional.pad(
        torch.tensor(residual, dtype=torch.float32, device=device), pad
    )
    mask = torch.zeros(1, height, width, device=device)
    mask[:, :n, :frames] = 1

    net = Enhancer().to(device)
    ch, cw = min(CROP, height), min(CROP, width)
    steps = max(MIN_STEPS, 100 * math.ceil(height * width / (ch * cw) / 10))
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-2)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    generator = torch.Generator().manual_seed(0)
    start = time.perf_counter()
    for _ in range(steps):
        rows = torch.randint(height - ch + 1, (10,), generator=generator).tolist()
        cols = torch.randint(width - cw + 1, (10,), generator=generator).tolist()
        cut = [(slice(None), slice(r, r + ch), slice(c, c + cw)) for r, c in zip(rows, cols)]
        inputs = torch.stack([image[s] for s in cut])
        wanted = torch.stack([target[s] for s in cut])
        weight = torch.stack([mask[s] for s in cut])
        loss = (((net(inputs) - wanted) ** 2) * weight).sum() / (3 * weight.sum())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
    seconds = time.perf_counter() - start
    with torch.no_grad():
        predicted = net(image[None])[0, :, :n, :frames].cpu().numpy().astype(np.float64)

    correction = np.empty_like(base)
    correction[order] = predicted.transpose(1, 2, 0) * epsilon
    before = np.sqrt(((x - base) ** 2).sum(axis=-1))
    after = np.sqrt(((x - base - correction) ** 2).sum(axis=-1))
    outlier = after > epsilon
    after = np.where(outlier, before, after)
    weights = sum(p.numel() for p in net.parameters())
    result = dict(
        epsilon=epsilon,
        weights=weights,
        weight_bytes=4 * weights,
        outlier_fraction=float(outlier.mean()),
        outlier_bytes=float(outlier.sum()) * math.log2(n * frames) / 8,
        rms_before=float(np.sqrt((before**2).mean())),
        rms_after=float(np.sqrt((after**2).mean())),
        worst_over_epsilon=float(after.max()) / epsilon,
        fit_seconds=seconds,
        steps=steps,
    )
    with open(report, 'x') as handle:
        json.dump(result, handle, indent=1)
    print(
        'rms %.3e -> %.3e (%.1f%%), outliers %.2f%%, %.0fs'
        % (
            result['rms_before'],
            result['rms_after'],
            100 * (1 - result['rms_after'] / result['rms_before']),
            100 * result['outlier_fraction'],
            seconds,
        )
    )


if __name__ == '__main__':
    main()
