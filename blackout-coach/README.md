# RF-Augmented Biomechanical Exercise Coaching Under Visual Occlusion

CSE893 final project, Michigan State University. Joonwoo Kwon.

**Live demo:** https://kwonjoon.cv/blackout-coach/

![Lunge with the camera blacked out](assets/05_hero_lunge_blackout.gif)

## What this is

A camera is the cheapest way to watch someone exercise, but it fails when the room is dark or
the body is hidden. I combine 2D keypoints from an RGB camera with a 60 GHz mmWave radar
(TI IWR6843) and test WiFi CSI as a third input. The fusion model keeps the camera pose and adds
a radar correction through a learned gate, `pose = pose_rgb + sigmoid(gate) * delta`. When the
camera keypoints get worse, the gate lets more of the radar correction through.

## The demo

The page replays recorded MM-Fi clips and runs the fusion network in the browser.

- Pick a clip and a camera condition (clean, legs hidden, dark).
- Hold on the camera view to cover it and watch the camera-only pose fall apart while the fused pose holds.
- Turn on the router to switch to the radar-centered model when the camera confidence drops.
- The page checks its own output against the saved PyTorch output when it loads.

The radar branch output is precomputed per clip. Nothing is sensed live from your device.
To run it locally, serve the folder (`python -m http.server`) and open `index.html`.

## Results

MPJPE in mm (lower is better). The number in brackets is the change of ours relative to camera only.
"Blackout 75%" means 75% of the camera frames are set to zero.

Pose accuracy (`t1_main.csv`):

| Split | Camera | Camera only | Radar only | Ours |
|---|---|---|---|---|
| New people | Clean | 46.7 | 60.8 | 46.0 (-1.7%) |
| New people | Dark | 109.5 | 60.8 | 68.4 (-37.5%) |
| New people | Blackout 75% | 74.6 | 60.8 | 53.7 (-28.0%) |
| New room | Clean | 52.6 | 77.7 | 53.3 (+1.3%) |
| New room | Dark | 133.7 | 77.7 | 99.4 (-25.7%) |
| New room | Blackout 75% | 80.5 | 77.7 | 67.0 (-16.9%) |

Per-repetition knee range error in degrees (`t2_rep.csv`):

| Camera | Camera only | Radar only | Ours | Ours centered |
|---|---|---|---|---|
| Clean | 11.8 | 17.1 | 10.6 (-10.8%) | 10.2 (-13.9%) |
| Dark | 36.1 | 17.1 | 15.9 (-55.8%) | 12.9 (-64.3%) |
| Blackout 75% | 31.0 | 17.1 | 13.9 (-55.3%) | 11.9 (-61.6%) |

Radar-side failures for new people, clean camera, MPJPE in mm. RF-aug is trained with radar deletion, drops and clutter.

| Radar condition | Camera only | Radar only | Ours | Ours RF-aug |
|---|---|---|---|---|
| None | 46.7 | 60.8 | 46.0 (-1.7%) | 45.7 (-2.2%) |
| Cover 4 dB (close to a real cover) | 46.7 | 80.7 | 46.6 (-0.4%) | 45.8 (-1.9%) |
| Missing on all steps | 46.7 | 146.5 | 55.1 (+17.9%) | 46.7 (0.0%) |
| Clutter points added | 46.7 | 143.1 | 51.2 (+9.6%) | 46.2 (-1.1%) |
| Camera and radar both blocked | 113.6 | 146.5 | 140.8 (+23.9%) | 113.7 (+0.1%) |

Failure cases:

![Failure cases](assets/fig3_failure_cases.png)

People stand at a different place relative to the radar in room E04, which is one reason the new-room split is harder:

![Radar density per room](assets/fig7_room_radar_density.png)

## Code

```
code/
  features/       2D keypoint extraction, radar and WiFi feature caches, person-centered radar
  train/          gated fusion training (step3, step4, step9 scale-up, step10 centered, step11 causal)
  eval/           per-repetition coaching metrics, bootstrap intervals, router and final system evaluation
  rf_occlusion/   radar-side failures (covers, drops, clutter, mounting offsets), RF-aug training, gate AUROC
  demo/           export of model weights and clips for the web page, page builder
  figures/        report figures
```

Setup:

```
pip install -r code/requirements.txt
export MMFI_ROOT=/path/to/MMFi        # default data/MMFi
export OUT_DIR=/path/to/out           # default out
export CACHE_DIR=/path/to/cache       # optional, default $OUT_DIR/scaleup_crossenv/cache
```

Rough order:

1. `code/features/step1_extract_kp2d.py` extracts 2D keypoints from the RGB frames.
2. `code/features/step9a_build_cache.py` and `code/features/step10a_build_centered.py` build the feature caches.
3. `code/train/step9_scaleup_crossenv.py` and `code/train/step10_centered.py` train the fusion models.
4. `code/eval/step13_extra_eval.py` and `code/eval/step14_final_system.py` produce the main numbers.
5. `code/rf_occlusion/e8a_build_rf_variants.py`, `e8b_eval_rf_occlusion.py`, `e8c_train_rf_aug.py` run the radar occlusion study.
6. `code/rf_occlusion/e10a_build_variants.py`, `e10b_eval.py` and `e11_train_rf_aug.py` test radar covers matched to real
   materials and mounting offsets. `code/eval/e12c_privacy_probe.py`, `e12d_radar_rep_count.py` and `e14_tempo_accel.py`
   cover privacy, radar repetition counting, tempo and joint acceleration error.

Scripts import each other through the `code/` subfolders, so run them from anywhere with
`python code/<folder>/<script>.py`. Model checkpoints and caches are not included.

## Data

All data come from MM-Fi:

> J. Yang, H. Huang, Y. Zhou, X. Chen, Y. Xu, S. Yuan, H. Zou, C. X. Lu, L. Xie.
> MM-Fi: Multi-Modal Non-Intrusive 4D Human Dataset for Versatile Wireless Sensing.
> NeurIPS 2023 Datasets and Benchmarks. arXiv:2305.10345.

MM-Fi is released under CC BY-NC 4.0. Please check the MM-Fi repository for the license terms.
Download the dataset from the MM-Fi project and point `MMFI_ROOT` at it.

## License

Code is MIT. The demo data (the data embedded in `index.html`, `rgb/`, and the figures in `assets/`)
are derived from MM-Fi and stay under CC BY-NC 4.0. See `LICENSE`.
