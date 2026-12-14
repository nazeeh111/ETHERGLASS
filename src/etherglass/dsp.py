"""Measured visual summaries and conservative occupancy estimates."""
from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.ndimage import median_filter, binary_closing, label


def power_db(x):
    return 10 * np.log10(np.maximum(np.asarray(x), 1e-20))


def spectrum(x: np.ndarray, fs: float, bins: int = 512) -> dict:
    x = np.asarray(x, dtype=np.complex128)
    n = min(len(x), bins)
    f, p = signal.welch(x, fs=fs, nperseg=n, noverlap=n // 2, return_onesided=False,
                        detrend=False, scaling="density")
    return {"frequency_hz": np.fft.fftshift(f).tolist(), "power_db": power_db(np.fft.fftshift(p)).tolist(),
            "units": "dB (input unit²/Hz)", "fft_size": n}


def _periodograms(samples, windows, window, centers, fs):
    """Two-sided densities with zero extension and edge energy correction."""
    n = len(window)
    starts = centers - n // 2
    last = len(samples) - n
    frames = windows[starts.clip(0, last)]
    energy = np.full(centers.shape, np.dot(window, window))
    # Only the first and last few cells can have partial windows.
    for i, j in zip(*np.nonzero((starts < 0) | (starts > last)), strict=True):
        start = starts[i, j]
        lo, hi = max(0, -start), min(n, len(samples) - start)
        frames[i, j] = 0
        frames[i, j, lo:hi] = samples[start + lo:start + hi]
        energy[i, j] = np.dot(window[lo:hi], window[lo:hi])
    density = abs(np.fft.fft(frames * window, axis=-1)) ** 2
    density /= fs * energy[:, :, None]
    return np.fft.fftshift(density, axes=-1)


def waterfall(x: np.ndarray, fs: float, bins: int = 256, max_frames: int = 128,
              *, sample_offset: int = 0) -> dict:
    """Peak-hold overview of a contiguous selection, in bounded FFT batches.

    Uniform time cells partition the selection. Each cell contributes one
    centered, overlapping Hann transform. Pool adjacent cells into display
    rows, retaining the most energetic bin's actual source window for review.
    """
    x = np.asarray(x)
    size = len(x)
    n = min(bins, size)
    if n < 1 or max_frames < 1 or not np.isfinite(fs) or fs <= 0:
        raise ValueError("Supply samples, positive bins, display rows and sample rate.")
    half = max(1, n // 2)
    required = (size + half - 1) // half
    rows = min(max_frames, required)
    per_row = (required + rows - 1) // rows
    count = rows * per_row
    frequencies = np.fft.fftshift(np.fft.fftfreq(n, 1 / fs))
    window = signal.windows.hann(n, sym=False)
    windows = np.lib.stride_tricks.sliding_window_view(x, n)
    power = np.zeros((rows, n))
    best = np.zeros(rows)
    centers = np.zeros(rows, dtype=np.int64)
    peak_bins = np.zeros(rows, dtype=np.int64)

    # Keep at most 256 transforms in flight. Grouping by whole rows avoids a
    # scattered reduction and keeps even long inputs independent of file size.
    batch_rows = max(1, 256 // per_row)
    for first in range(0, rows, batch_rows):
        group = np.arange(first, min(rows, first + batch_rows))
        for k in range(0, per_row, 256):
            frames = group[:, None] * per_row + np.arange(k, min(per_row, k + 256))
            center = ((2 * frames + 1) * size) // (2 * count)
            density = _periodograms(x, windows, window, center, fs)
            power[group] = np.maximum(power[group], density.max(axis=1))

            # In an exact tie keep the first frame, then the lowest bin.
            positions = density.reshape(len(group), -1).argmax(axis=1)
            frame, freq = np.divmod(positions, n)
            local = np.arange(len(group))
            values = density[local, frame, freq]
            changed = values > best[group]
            target = group[changed]
            best[target] = values[changed]
            centers[target] = center[local, frame][changed]
            peak_bins[target] = freq[changed]

    # The overview floor is a display convention. Do not invent a frequency
    # or a useful window for a silent row.
    db = power_db(power)
    peaks = []
    for row, (center, freq) in enumerate(zip(centers, peak_bins, strict=True)):
        start = int(center) - n // 2
        peaks.append(None if best[row] <= 1e-20 else {
            "start_sample": sample_offset + max(start, 0),
            "stop_sample": sample_offset + min(start + n, size),
            "frequency_hz": float(frequencies[freq]),
            "power_db": float(db[row, freq]),
        })
    return {
        "time_s": ((np.arange(rows) + 0.5) * size / rows / fs).tolist(),
        "row_edges_samples": (sample_offset + (2 * np.arange(rows + 1) * size + rows) // (2 * rows)).tolist(),
        "frequency_hz": frequencies.tolist(), "power_db": db.tolist(),
        "peak_frames": peaks, "peak_row": int(best.argmax()) if best.max() > 1e-20 else None,
        "aggregation": "per-bin peak hold", "frames_per_row": per_row,
        "source_frame_count": count, "hop_samples": (size + count - 1) // count,
        "fft_size": n, "units": "dB (input unit²/Hz)",
    }


def occupied_regions(spec: dict) -> list[dict]:
    """Heuristic energy detector, not an emitter count or calibrated CFAR."""
    p = np.asarray(spec["power_db"])
    f = np.asarray(spec["frequency_hz"])
    smooth = median_filter(p, size=5, mode="wrap")
    floor = float(np.percentile(smooth, 20))
    threshold = floor + 9.0
    mask = binary_closing(smooth > threshold, structure=np.ones(3))
    labels, count = label(mask)
    result = []
    step = float(f[1] - f[0])
    for i in range(1, count + 1):
        idx = np.flatnonzero(labels == i)
        if len(idx) < 2:
            continue
        result.append({"frequency_low_hz": float(f[idx[0]] - step / 2),
                       "frequency_high_hz": float(f[idx[-1]] + step / 2),
                       "power_db": float(np.max(p[idx])), "threshold_db": threshold,
                       "method": "median PSD > 20th-percentile floor + 9 dB"})
    return result


def waveform(x: np.ndarray, fs: float, points: int = 1024) -> dict:
    # Show contiguous time samples: downsampling without anti-alias filtering
    # would invent low-frequency features. Full-capture navigation uses selection.
    n = min(len(x), points)
    return {"time_s": (np.arange(n) / fs).tolist(), "i": x[:n].real.tolist(), "q": x[:n].imag.tolist(),
            "displayed_samples": n, "total_samples": len(x)}


def constellation(x: np.ndarray, fs: float, symbol_rate: float | None = None, points: int = 1200) -> dict:
    # This is raw I/Q density; no unsignalled clock/phase recovery or symbol-EVM claims.
    n = min(len(x), points)
    idx = np.linspace(0, len(x) - 1, n, dtype=int)
    return {"i": x[idx].real.tolist(), "q": x[idx].imag.tolist(),
            "kind": "raw sample density (no symbol synchronization)"}


def visual_summary(x: np.ndarray, fs: float, symbol_rate: float | None = None) -> dict:
    return {"spectrum": spectrum(x, fs), "waveform": waveform(x, fs),
            "constellation": constellation(x, fs, symbol_rate)}


def diagnostics(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.complex128)
    power = float(np.mean(np.abs(x) ** 2))
    peak = float(np.max(np.abs(x)))
    return {"rms": float(np.sqrt(power)), "peak_magnitude": peak,
            "papr_db": float(10 * np.log10(max(peak * peak, 1e-20) / max(power, 1e-20))),
            "dc_i": float(x.real.mean()), "dc_q": float(x.imag.mean()),
            "iq_power_imbalance_db": float(10 * np.log10(max(float(np.mean(x.real ** 2)), 1e-20) /
                                                       max(float(np.mean(x.imag ** 2)), 1e-20)))}
