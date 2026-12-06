# FaceVitals enhancement integration and validation

The Tkinter application uses `enhanced_session.py` as its adapter to `facevitals_enhancements`, while retaining original POS/CHROM processing as fallback and comparison. The enhanced front end receives a clean frame copy, ROI geometry and real timestamps. Enhanced BPM, confidence, quality hints and additional CSV fields are exposed by the adapter.

- **Skin tone:** per-session chroma calibration, ITA profiling in suitable light, and tone-dependent window/patch weighting. Initial calibration still uses a broad YCrCb prior and needs diverse real-person validation.
- **Lighting:** quality assessment, glare/shadow rejection, detector-only brightening in dim scenes and optional shared-background illumination cancellation.
- **Occlusion:** per-region skin quality, exclusion of covered regions and warnings for masks/sunglasses/partial coverage. Skin-coloured hands remain difficult to distinguish.
- **Resolution/timing:** ROI stabilisation, sub-pixel masks, timestamp resampling and spectral refinement are connected. `FaceUpscaler` now enlarges a padded crop around the previous face detection for MediaPipe landmark detection. Detected landmarks are mapped back to original-frame coordinates, while pulse RGB is still extracted from original, unscaled frames. The first frame, periodic reacquisition scans and crop-miss recovery use full-frame detection. Upscaling cannot recreate missing source detail.
- **Fallback:** the legacy POS/CHROM path remains available if the package cannot import.

## Layout
`facevitals_app.py` and `enhanced_session.py` stay at root. The seven modules live in `facevitals_enhancements/`. Root-level copies are retained temporarily for rollback and to avoid breaking other scripts.

## Automated tests
Install `requirements-dev.txt`, then run `python -m pytest -q`. Synthetic tests cover imports, adapter processing, skin-tone profiles, lighting, occlusion, resolution/timing and HR-band consistency. They do not prove real-world accuracy.

## Required device validation before merging
1. Launch the app and confirm the UI says `Enhanced: ...`, not `Enhancements OFF`.
2. Verify webcam BPM appears after the signal window fills and camera auto-controls restore on STOP.
3. Verify uploaded video follows the enhancement path and CSV contains enhanced fields.
4. Test varied skin tones, dim/flickering/uneven light, glasses, masks, hair/hand occlusion and small faces.
5. Compare with a synchronised reference HR device. Report MAE, RMSE and bias by skin-tone group and condition.
6. Have a teammate repeat the tests before merging.

FaceVitals is a research prototype, not a medical device.
