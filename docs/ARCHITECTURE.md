# From a recording to a defensible estimate

```mermaid
flowchart LR
    A[Complex I/Q + explicit metadata] --> B[Validate format, bounds, finite samples and checksum]
    B --> C[Measured spectrum, waterfall, waveform and occupancy]
    B --> D[User target center and symbol-rate prior]
    D --> E[Downmix + Hann-windowed FFT frames]
    E --> F[Complex spectral features + multiscale contrasts + analytic support]
    F --> G[Compact trained spectral gain CNN]
    G --> H[Inverse FFT + weighted overlap-add]
    H --> I[Conditional target estimate]
    I --> J[Exact unassigned residual = mixture - estimate]
    I --> K[Physical features + trained PSK classifier + calibrated support gate]
    K --> L[Supported family or unknown]
    I --> M[Three-training-seed disagreement]
    M --> N[Synthetic-domain calibrated error bound]
    C --> O[Source-bound analysis report]
    I --> O
    J --> O
    L --> O
    N --> O
    O --> P[SigMF captures + JSON evidence ZIP]
```

The clean target appears only in supervised training and reference evaluation.
It is not an input to inference. The bundled reference demonstration permits
visibly labelled quality measurements. A user recording has no hidden reference
and receives no invented SI-SDR, EVM, or bit-error score.

## Numerical path

`io.py` decodes explicitly described interleaved samples, normalizes integer
formats, preserves floating amplitude and source metadata, and rejects unsupported
layouts. SHA-256 binds a report to input bytes. SigMF export includes a newly
calculated SHA-512 of the exported samples.

`dsp.py` computes Welch PSD in input-unit²/Hz and a bounded-frame Hann waterfall.
The sample cloud is unsynchronized. Waveforms show contiguous samples, avoiding
alias artifacts from arbitrary display decimation. Occupancy is a declared
energy heuristic rather than a calibrated detection probability.

`spectral.py` owns the NumPy/SciPy-only frame size, analytic support prior and seven
mixture-only spectral channels. Both the classical estimators and `models.py`
depend on these stable numerical functions. `models.py` maps the channels to a
support-constrained learned gain. It re-exports the helper names for existing
research callers; checkpoint architectures and state-dictionary keys are unchanged.

`separation.py` handles downmixing, frame overlap and synthesis. It imports torch
and neural model classes only when a neural method is requested. A classical call
does not configure torch's thread pool. The model
does not emit a bitstream. Its nonnegative spectral gain cannot recover missing
phase information or uniquely identify two arbitrary cochannel sources.

`classification.py` analyzes the first 2,048 samples with the same policy used
for calibration. Known-class probability is conditional on synthetic BPSK/QPSK
support. A separate support score and class threshold control abstention. A
residual is not passed off as a classified transmitter.

`uncertainty.py` compares three independent training seeds. Its waveform error
bound is split-calibrated on a separate synthetic population. Shared model bias
can give low disagreement on wrong estimates; real unknown recordings do not
inherit a coverage guarantee.

The uncertainty source identity includes `spectral.py`; moving or changing a
helper cannot accidentally preserve a calibration tied to earlier source bytes.
An old calibration remains unavailable rather than being relabeled as current.

## Shared interfaces

The CLI and FastAPI app call the same `analysis.analyze` function. Plot arrays
are bounded views; full reconstructions remain available for export. Selection
bounds are absolute source sample indices, while chart time coordinates are local
to the selected interval. Selections cannot cross SigMF retuning boundaries.

The base package contains the offline scientific path and SigMF interchange.
`[neural]` adds torch; `[web]` adds FastAPI/uvicorn and upload support; `[all]`
combines them. The CLI demo defaults to classical bandpass, while an explicitly
requested neural method retains its own capability and checkpoint requirements.
`[test-core]` verifies this boundary without installing the optional runtimes;
`[test]` retains the complete test environment.

The app binds to loopback and keeps a bounded in-memory store. No remote model
calls, accounts, telemetry code, transmissions, or private-message recovery are
implemented. Imported metadata paths are never followed. A file iterator provides
bounded reads for large recordings; live acquisition is outside v0.1.0.

## Artifact flow

The experiment runner records configuration, logs and checkpoint hashes;
evaluates the exact public inference path; and emits raw CSV/JSON. Figure scripts
read those measured outputs. The reference mixture has a fixed seed chosen before
its score was observed. Wheel resources copy released checkpoint bytes exactly.
`ARTIFACTS.json` binds source, evidence, recordings, weights and media to a version.

## Waterfall and sample coordinates

The waterfall uses at most 128 rows and 256 frequency bins. Earlier
previews spaced a fixed number of windows across a selection. A unit
125 kHz tone confined to samples `[3000, 3256)` of a million-sample,
1 MHz synthetic input fell between windows. It displayed only the
−200 dB floor. The regression in [test_io_dsp.py](../tests/test_io_dsp.py)
now locates the peak at 125 kHz and approximately −37.90 dB (input unit²/Hz).
The display does more work on long recordings to cover every sample.
The estimators and classifier never consume this overview.

For a selection of length `L`, take `n = min(L, 256)` and use at least
`ceil(L / floor(n/2))` centered Hann windows. Round this count up to a
whole number of windows per display row. For `M` resulting transforms,
window `k` centers on sample `floor((k + 0.5) L / M)`. The largest
spacing is `hop_samples`. A half-window maximum step keeps every sample
under nonzero weight, including both endpoints. The first and last
windows may extend past the selection. Zero extension and normalization
by `fs × sum(valid Hann weights²)` account for their shorter support.
Their effective resolution differs from a full window. See SciPy's
[centered STFT](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.ShortTimeFFT.html)
and [two-sided density scaling](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.periodogram.html).

Each frequency bin holds its maximum over the row's windows. This
[peak-hold convention](https://www.keysight.com/tr/en/assets/9018-05678/user-manuals/9018-05678.pdf#page=188)
retains brief energy at the cost of within-row timing. A row can combine
different instants. Do not integrate it for total power. A batch contains
at most 256 transforms. The output records `source_frame_count`,
`frames_per_row`, `fft_size` and `aggregation`.

- `time_s` gives display-row centers relative to the selection start.
  `row_edges_samples` gives boundaries in the original recording, rounded
  to the nearest sample with half-samples rounded up.
- `peak_frames` gives one strongest contributing window per row in
  original samples. Its support can cross a row boundary. The earliest
  frame then the lowest frequency wins an exact tie. `peak_row` is the
  strongest row, with the earliest row winning ties. A missing peak
  above the floor is JSON `null`.
- [FFT frequencies are bin centers](https://numpy.org/doc/stable/reference/generated/numpy.fft.fftfreq.html).
  Even-length transforms have one [Nyquist bin](https://numpy.org/doc/stable/reference/generated/numpy.fft.fftshift.html)
  split across the two plot edges. Both axes span the full observation.
  A centered drag selects zero offset. Pointer and numeric edits use
  original sample indices, so revisiting a crop cannot lose half a window
  at either end.
