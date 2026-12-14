# From samples to evidence

Current source is the unreleased **0.1.1.dev0** development build. Published v0.1.0 media and the retained scientific study remain historical records.

ETHERGLASS runs entirely on a CPU. Python 3.12 is the reference environment. A GPU, an SDR, a network model service, and an API key are unnecessary.

## Offline scientific core

```sh
git clone https://github.com/nazeeh111/ETHERGLASS.git
cd ETHERGLASS
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .
etherglass --version
etherglass demo --output reference-run
etherglass analyze reference-run/mixture.sigmf-data --symbol-rate 125000 \
  --method notch --output notch-run
```

This path needs only NumPy, SciPy and SigMF. The default demo uses bandpass, not a
neural model. The export contains the original generated reference, an analysis
report, and target/residual ZIPs with their own SigMF data and metadata. All four
classical methods (`bandpass`, `matched`, `wiener`, `notch`) work without torch.

## Optional observatory and neural methods

```sh
# Linux CPU-only installations can install torch first from its CPU wheel index:
# pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
pip install -e '.[all]'
etherglass serve
```

The checked-in models were actually trained; opening the observatory does not
train them again. Use `.[neural]` for neural CLI inference only, `.[web]` for a
classical-only observatory, or `.[all]` for both. Explicitly request
`etherglass demo --method hybrid --output neural-reference` for the neural demo.
The full regression environment is `.[test]`; the lightweight suite is
`.[test-core]` with `tests/test_core_runtime.py`, `tests/test_io_dsp.py` and
`tests/test_classification.py`.

Open the loopback address printed in the terminal. If the port is occupied, choose another port or `--port 0` to let the operating system select a free one. The server binds to `127.0.0.1` and stores up to four captures in memory. Restarting clears the session. It does not upload recordings anywhere.

## The reference observation

1. Select **Load reference capture**. This generates a fixed, independently seeded QPSK target with overlapping chirp interference. The raw traces come from those samples.
2. The target is centered at baseband 0 Hz with a symbol rate of 125,000 baud in a 1 Msps recording. These are explicit simulation priors, not automatically discovered protocol properties.
3. Choose **Hybrid** and **Separate selected interval**. Switch between mixture, recovered target, and residual. Spectrum, complex envelope, and raw I/Q cloud update together.
4. Drag within the waterfall to choose a time interval and target offset. Numeric start/stop controls provide the same operation without a pointer. **Apply** refreshes the selection. **Reset** restores the plotted tuning segment, or the full recording for a single segment.
5. Inspect the evidence panel. Classification can abstain. The reconstruction log includes runtime, consistency, and reference metrics only for the synthetic reference capture.
6. **Export evidence** downloads a ZIP containing I/Q data, SigMF metadata, and the analysis report and selected samples for the completed analysis/component. A changed draft must be applied or reconstructed before export.

The scatter plot contains unsynchronized samples. Its shape is not symbol EVM. The residual includes interference, noise, and target reconstruction errors.

## Revisit a short event

1. With the whole recording open, move to **Review row**. It starts at
   the row with the largest density. Use the arrow keys to step through
   time. Home and End reach the first and last rows. The readout shows
   the original sample interval of the strongest window in that row.
2. Choose **Use peak window** to draft that interval while keeping the
   target offset. **Apply** recalculates the measurements. The export
   button stays unavailable while the controls differ from the last result.
   Rows at the display floor and windows shorter than 64 samples cannot
   supply this shortcut. Enter a wider interval in milliseconds instead.
3. The time axis and controls refer to the original recording, including
   after a crop. Drag across the entire plot to keep the current interval
   with a zero offset. Dragging horizontally changes the offset using the
   midpoint. A target must lie strictly inside the frequency edges.

In `analysis.json`, `waterfall.peak_frames[waterfall.peak_row]` gives the
strongest window when the row index is present. Its start is inclusive
and stop is exclusive. Pass these exact indices to `--start` and `--stop`
on the **original** capture. The display holds each frequency bin's
maximum over a row. Peaks in the same row can occur at different times.
Use the Welch spectrum for an averaged density. The waterfall always
shows the mixture, including when reviewing a reconstructed component.

The outermost CSS pixel at each plot edge snaps to the exact boundary
so a full drag works in either direction. Clicking a frequency edge
alone is refused. A multi-segment SigMF capture offers a **Tuning segment**
selector. Choose a segment to draft its original sample range, then press
**Apply** to change the analyzed center. A crossing draft identifies the
boundary before either inspection or reconstruction is sent.

## Your own recording

Supply a `.sigmf-data` file with its `.sigmf-meta` sidecar, or raw interleaved complex samples plus an explicit sample rate, center frequency, and encoding. Enter RF center 0 for a baseband simulation. Raw input follows `I0,Q0,I1,Q1,…`; it is not a mono WAV file.

Supported encodings are `cf32_le`, `cf32_be`, `cf64_le`, `cf64_be`, `ci16_le`, `ci16_be`, `ci32_le`, `ci32_be`, `ci8`, and `cu8` through the Python API/CLI. Integer samples are normalized by the signed full-scale magnitude; unsigned 8-bit samples are centered at 128. Floating samples retain amplitude. The observatory exposes the most common encodings.

```sh
etherglass analyze observation.sigmf-data --output result
etherglass analyze observation.iq --datatype ci16_le --sample-rate 1000000 \
  --center-frequency 915000000 --target-center 0 --symbol-rate 125000 \
  --method notch --output reconstruction
etherglass demo --output reference-run
```

Output directories must be new. This protects previous reports from accidental replacement. Captures are capped at 64 MiB in the interactive app. For larger recordings, the reusable `iter_iq_blocks` API reads bounded chunks; model separation operates in overlapped frames. Streaming file iteration and offline replay are supported; live SDR acquisition is not implemented in this release.

## Interoperability and limits

SigMF export uses `cf32_le`, a SHA-512 checksum, sample rate, center frequency, optional source license, and optional ETHERGLASS provenance. The original input's SHA-256 and crop bounds accompany the report. Multi-tune captures must be analyzed one tuning segment at a time. Multiple channels, embedded headers, trailing bytes, and nonzero SigMF offsets are rejected explicitly.

Exported data can be opened in SigMF-aware tools or a GNU Radio File Source configured for complex float32 at the supplied sample rate. The API does not claim a tested live GNU Radio or hardware integration.

The separator uses a known pulse-shape/rate prior. Unknown wideband and arbitrary overlapping digital inputs remain outside its validated domain. No messages are recovered. Imported recordings do not acquire redistribution permission through analysis; keep their original license and attribution.

Numerical input support is 1e-9 to 1e15 samples/second. Values outside this broad range are rejected before plotting or duration calculations can overflow. This numeric range does not extend the model's scientifically validated domain.

Moving numerical code changes its source identity even when the arithmetic is
unchanged. Existing source-bound uncertainty calibration is not automatically
reissued: neural seed disagreement can remain available while a stale calibrated
bound is withheld until separately recalibrated. Classical estimates do not
acquire a neural error guarantee.
