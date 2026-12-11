# AstroClear AI — Judge & Stakeholder Demonstration Guide

A structured ~5-minute live walkthrough demonstrating AstroClear AI's scientific workflow, defense-in-depth engineering, and honest evaluation boundaries.

---

## Before Starting the Demo
- Confirm the backend is healthy (`GET /health` -> `ok`) and the Workspace header shows **Backend Online**.
- Confirm **Denoising Options** defaults to **`Off`** and review whether Tiny U-Net shows **Available** (checkpoint present & verified) or **Unavailable** (safe fallback mode).
- Use an approved small `.fits` test frame (or local evaluation sample outside live public hosting; never expose raw competition storage directories).

---

## 10-Step Demonstration Sequence

1. **What AstroClear AI Does (Landing Page `/`):**
   - Open the landing page showing the astronomy hero image (*Big Ear Radio Telescope*) and the headline *"Reveal the Universe, Beyond the Noise."*
   - Highlight the six modular workflow stages (**Upload -> Validate -> Calibrate -> Restore -> Compare -> Download**) and the **Scientific Integrity** principles (linear data preservation, explicit trail masks, no star hallucination, optional AI denoising).
2. **Contextual Project Guide (`/assistant`):**
   - Navigate to **Assistant** to show the Ink Garden `<AsciiArt />` animated canvas behind readable glass controls.
   - **Important note for judges:** Explicitly clarify that `/assistant` is a **client-side contextual project guide** explaining FITS headers, calibration, trail inpainting, and denoising trade-offs — **not** an external generative AI chatbot, ensuring user astronomical images never leave the server.
3. **FITS Upload (`/workspace` -> Upload Panel):**
   - Drag and drop a `.fits` Light frame (and optionally `.fits`/`.fit` `Master_Bias`, `Master_Dark`, `Master_Flat` masters into the same authenticated session).
   - Point out client progress tracking and server-side validation rules (`.fits`/`.fit`/`.fts`, 64 MB streaming cap, `SIMPLE  =` signature, header-first `<= 6144×6144` limit).
4. **Validation & FITS Metadata Inspection:**
   - Show the parsed header summary (`NAXIS1 × NAXIS2`, `BITPIX`, `BAYERPAT = RGGB`, `EXPTIME`, `GAIN`, `OFFSET`, `CCD-TEMP`, `INSTRUME`, `TELESCOP`) and automatic calibration compatibility warnings (e.g., if `Master_Dark` mismatches target temperature or hot pixels).
5. **Scientific Calibration (`CalibrationEngine`):**
   - Explain how AstroClear prevents double bias subtraction (`Dark = Bias + DarkCurrent`), falls back to validated `Master_Bias` scalar/frame subtraction when `Master_Dark` is incompatible (`PARTIALLY_CALIBRATED`), normalizes flat fields after bias removal, and logs hot-pixel counts without clipping negative noise tails.
6. **Star- & Nebula-Protected Background Extraction:**
   - Keep **Background Correction** enabled so bright stars and faint nebulae are masked on `G1` before fitting smooth `poly2` per-Bayer IRLS sky surfaces (`background_model.fits` saved separately).
7. **Satellite Trail Detection & Bayer Harmonic Repair:**
   - Keep **Trail Removal** enabled on a trail-affected frame (e.g., `M31_0017` or a synthetic trail sample). Point out the detected trail overlay (`trail_overlay.png`) and explain that harmonic diffusion operates inside each RGGB Bayer subplane independently while leaving all unmasked pixels bit-for-bit untouched.
8. **Optional Denoising (`Off` Default -> Optional `Classical Bilateral` / `Tiny U-Net AI`):**
   - Point out the visible photometric caution notice and confirm **`Off`** is the safe default.
   - Optionally submit a second job with `Classical Bilateral` or `Tiny U-Net AI` (if checkpoint verified) to illustrate noise smoothing vs. faint-star attenuation trade-offs.
9. **Before-and-After Comparison & Photometric Preservation Metrics:**
   - Use the interactive **Before / After** slider and **Trail Overlay** toggle with zoom/fit controls.
   - Review the Compare panel: `calibration_status`, background MAD / HF noise reduction, gradient SNR drop, `fixed_star_flux_ratio`, faint-star vs. bright-star flux ratios, unmatched/invalid source counts, reconstructed pixel count, and explicit `scientific_limitations`.
10. **Authenticated Artifact Downloads & Job Cleanup:**
    - Download `restored.fits`, `background_model.fits`, `trail_mask.fits`, and `audit.json` via authenticated `X-AstroClear-Token` blob fetches (no tokens in URLs).
    - Optionally click **Cancel / Delete Job** to show immediate workspace & temporary disk cleanup.
