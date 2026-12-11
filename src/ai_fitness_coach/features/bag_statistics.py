"""Video-level frozen latent statistics; never per-frame form ground truth."""
import numpy as np


def latent_statistics(latents):
    x = np.asarray(latents, dtype=np.float32)
    if x.ndim != 2 or not len(x) or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError('Expected nonempty finite window latents')
    return np.concatenate((x.mean(0), x.std(0, ddof=0), x.max(0))).astype(np.float32)


def probe_inputs(statistics, scaler, variant):
    if variant not in {'mean_only', 'mean_std_max'}:
        raise ValueError('Unknown frozen form representation')
    x = np.asarray(statistics, dtype=np.float32)
    mean, std = np.asarray(scaler['mean']), np.asarray(scaler['std'])
    if (scaler.get('fit_partition') != 'train' or mean.ndim != 1 or len(mean) % 3
            or mean.shape != std.shape or x.shape[-1:] != mean.shape
            or not np.isfinite(x).all() or not np.isfinite(mean).all()
            or not np.isfinite(std).all() or (std <= 0).any()
            or not np.isfinite(scaler['clip']) or scaler['clip'] <= 0):
        raise ValueError('Invalid training-only latent scaler')
    result = np.clip((x-mean)/std, -scaler['clip'], scaler['clip']).astype(np.float32)
    if variant == 'mean_only':
        result[..., len(mean)//3:] = 0
    return result


def fit_statistics_scaler(statistics, *, partition, clip=8.):
    x = np.asarray(statistics, dtype=np.float64)
    if (partition != 'train' or x.ndim != 2 or not len(x) or not x.shape[1]
            or x.shape[1] % 3 or not np.isfinite(x).all()
            or not np.isfinite(clip) or clip <= 0):
        raise ValueError('Fit finite video statistics on training videos only')
    return dict(fit_partition='train', mean=x.mean(0).tolist(),
                std=np.maximum(x.std(0), 1e-4).tolist(), clip=clip)
