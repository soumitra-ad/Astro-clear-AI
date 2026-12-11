# AstroClear AI — Level 10 Scientific Evaluation Suite

Reproducible evaluation suite measuring calibration fidelity, background gradient removal, synthetic & real satellite trail handling, classical vs. Tiny U-Net N2N denoising (including fixed-threshold & fixed-aperture photometry), valid PSNR/SSIM reference benchmarks, runtime/memory profiling, and uniform-stretch visual inspection grids.

## Run Reproduction

Ensure the competition dataset is available read-only at the path configured in `evaluation_config.yaml` and the backend Python 3.12 environment is synced:

```bash
cd AstroClearAI
backend/.venv/bin/python evaluation/run_evaluation.py
```

Outputs are saved under `evaluation/results/` (`evaluation_summary.json`, `*.csv`, `evaluation.log`, and fixed-stretch `*.png` comparison figures). Large temporary FITS intermediates are never generated inside the original dataset directory.
