"""Optional CUDA window evaluation over compact batches of foreground centers."""

from itertools import product

import numpy as np


def _pairs(shape):
    """Half the edge set, including in-plane and tri-planar diagonals."""
    indices = np.arange(np.prod(shape)).reshape(shape)
    for shift in product((-1, 0, 1), repeat=3):
        if shift <= (0, 0, 0) or any(abs(i) >= n for i, n in zip(shift, shape)):
            continue
        a = tuple(slice(max(0, -i), n - max(0, i)) for i, n in zip(shift, shape))
        b = tuple(slice(max(0, i), n - max(0, -i)) for i, n in zip(shift, shape))
        yield indices[a].ravel(), indices[b].ravel()


def cuda_maps(values, positions, bins, config):
    """Compute the same valid-neighbor statistics in float64 on the selected CUDA device."""
    try:
        import torch
    except ImportError as error:
        raise ImportError("CUDA maps require a CUDA-enabled PyTorch installation.") from error
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch found no usable CUDA device.")
    device = torch.device("cuda")
    data = torch.tensor(values.ravel(), dtype=torch.float64, device=device)
    foreground = torch.tensor(positions, dtype=torch.long, device=device)
    gray = torch.zeros_like(data)
    gray[foreground] = torch.tensor(bins, device=device)
    codes = torch.zeros_like(gray, dtype=torch.long)
    unique, encoded = np.unique(bins, return_inverse=True)
    codes[foreground] = torch.tensor(encoded.reshape(-1) + 1, dtype=torch.long, device=device)
    points = torch.tensor(np.column_stack(np.unravel_index(positions, values.shape)), device=device)
    shape = torch.tensor(values.shape, dtype=torch.long, device=device)
    strides = torch.tensor([values.shape[1] * values.shape[2], values.shape[2], 1], device=device)
    features = config["features"]
    measure_pairs = bool(set(features) & {"contrast", "pair_count", "homogeneity", "dissimilarity"})
    histogram = bool(set(features) & {"entropy", "uniformity"})
    result = np.empty((len(positions), len(config["radii"]), len(features)), dtype=np.float64)
    for level, radius in enumerate(config["radii"]):
        r = np.minimum(radius, np.asarray(values.shape) - 1)
        if config["in_plane"]:
            r[0] = 0
        shape_zyx = tuple(r * 2 + 1)
        volume = int(np.prod(shape_zyx))
        if volume > 262144:
            raise ValueError("A CUDA window exceeds 262144 samples. Choose a smaller radius.")
        offsets = torch.tensor(np.indices(shape_zyx).reshape(3, -1).T - r, device=device)
        edges = []
        if measure_pairs:
            edges = [
                (torch.tensor(a, device=device), torch.tensor(b, device=device))
                for a, b in _pairs(shape_zyx)
            ]
        block = max(1, 262144 // max(volume, len(unique) + 1 if histogram else 1))
        for i in range(0, len(positions), block):
            group = slice(i, i + block)
            centers = foreground[group]
            q = points[group, None, :] + offsets
            valid = ((q >= 0) & (q < shape)).all(dim=-1)
            index = (q * strides).sum(dim=-1).clamp(0, len(data) - 1)
            inside = valid & (gray[index] > 0)
            x = torch.where(inside, data[index], 0.0)
            n = inside.sum(dim=1).to(torch.float64)
            mean = x.sum(dim=1) / n
            variance = torch.where(inside, (x - mean[:, None]).square(), 0.0).sum(dim=1) / n
            minimum = torch.where(inside, x, torch.inf).amin(dim=1)
            maximum = torch.where(inside, x, -torch.inf).amax(dim=1)
            energy = x.square().sum(dim=1)
            moments = dict(
                intensity=data[centers],
                gray=gray[centers],
                count=n,
                mean=mean,
                variance=variance,
                std=variance.sqrt(),
                minimum=minimum,
                maximum=maximum,
                range=maximum - minimum,
                energy=energy,
                rms=(energy / n).sqrt(),
            )
            if histogram:
                counts = torch.zeros(
                    (len(centers), len(unique) + 1), device=device, dtype=torch.long
                )
                counts.scatter_add_(1, codes[index], inside.long())
                p = counts[:, 1:] / n[:, None]
                moments.update(
                    entropy=-(p * torch.log2(p.clamp_min(torch.finfo(p.dtype).tiny))).sum(dim=1),
                    uniformity=p.square().sum(dim=1),
                )
            if measure_pairs:
                count, contrast, dissimilarity, homogeneity = (
                    torch.zeros_like(n) for _ in range(4)
                )
                g = gray[index]
                for left, right in edges:
                    ok = inside[:, left] & inside[:, right]
                    delta = torch.where(ok, g[:, left] - g[:, right], 0.0)
                    squared = delta.square()
                    count += ok.sum(dim=1)
                    contrast += squared.sum(dim=1)
                    dissimilarity += delta.abs().sum(dim=1)
                    homogeneity += (ok / (1.0 + squared)).sum(dim=1)
                denominator = count.clamp_min(1.0)
                moments.update(
                    pair_count=count,
                    contrast=contrast / denominator,
                    dissimilarity=dissimilarity / denominator,
                    homogeneity=(homogeneity / denominator).masked_fill(count == 0, float("nan")),
                )
            result[group, level] = (
                torch.stack([moments[name] for name in features], dim=1).cpu().numpy()
            )
    if np.isinf(result).any() or any(
        np.isnan(result[:, :, i]).any() for i, name in enumerate(features) if name != "homogeneity"
    ):
        raise ValueError("CUDA local measurement overflowed. Check the image scale.")
    return result.reshape(len(positions), -1)
