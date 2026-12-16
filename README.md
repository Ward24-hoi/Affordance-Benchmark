# Affordance-Benchmark

Reproducibility, efficiency and robustness benchmark for six visual affordance models, with a Gradio dashboard, a live demo and a job orchestrator.

## Models

| Model | Task setting | Official code |
|---|---|---|
| AffKernel | Image-only segmentation | [anh0001/affkernel](https://github.com/anh0001/affkernel) |
| AffordanceNet (Aff-seg, 2024) | Image-only segmentation | [apicis/aff-seg](https://github.com/apicis/aff-seg) |
| LOCATE | Label-conditioned grounding | [Reagan1311/LOCATE](https://github.com/Reagan1311/LOCATE) |
| OOAL | Label-conditioned grounding | [Reagan1311/OOAL](https://github.com/Reagan1311/OOAL) |
| UAD | Instruction-conditioned grounding | [TangYihe/unsup-affordance](https://github.com/TangYihe/unsup-affordance) |
| Afford-X | Instruction-conditioned grounding | [ZhuXMMM/Afford-X](https://github.com/ZhuXMMM/Afford-X) |

## Reproduction sources

| Model | Repository | Commit | Dataset / split | Evaluation protocol |
|---|---|---|---|---|
| AffKernel | [anh0001/affkernel](https://github.com/anh0001/affkernel) | `1f01ca89` | IIT-AFF (test, seed 42) | `tools/infer.py` for inference; `tools/train.py --test-only` or `tools/eval.py` for evaluation, with the repository's prescribed dataset protocol and scoring |
| AffordanceNet | [apicis/aff-seg](https://github.com/apicis/aff-seg) | `2abf898` | UMD part-affordance, unoccluded split (`split_UMD.py`) | `src/demo.py` for inference (SoftMax mask output, `min_size=480`, `max_size=640`); aff-seg-eval toolkit (Jaccard), cross-checked against `assets/results/affnet_UMD_jaccard.csv` |
| LOCATE | [Reagan1311/LOCATE](https://github.com/Reagan1311/LOCATE) | `8db3d01` | AGD20K, Seen and Unseen | `test.py` with `utils/evaluation.py` (KLD, SIM, NSS); resize 256, crop 224; CAM-based inference |
| OOAL | [Reagan1311/OOAL](https://github.com/Reagan1311/OOAL) | `b65857c` | AGD20K, Seen and Unseen | `test.py` with `utils/evaluation.py` (KLD, SIM, NSS); input resized to 224 |
| UAD | [TangYihe/unsup-affordance](https://github.com/TangYihe/unsup-affordance) | `c3cbd60` | AGD20K, Unseen only | `src/eval_agd.py` with `configs/eval_agd.yaml`; standard AGD20K metrics plus NSS-0.5 (ground-truth binarization threshold 0.5) |
| Afford-X | [ZhuXMMM/Afford-X](https://github.com/ZhuXMMM/Afford-X) | `73c057d` | COCO-Tasks, all 14 categories (`task_1_test.json` to `task_14_test.json`) | `scripts/pronoun/eval_pronoun.sh` (student/pronoun) and `scripts/pronoun/eval_pronoun_mask.sh` (mask-based); box and mask mAP |

## Evaluation protocol

Each model was reproduced with its official implementation, configuration, pretrained checkpoint and dataset protocol. A dedicated worker per model standardized model loading, inference, evaluation, logging, result storage and visualization. The runtime measurements were performed with a seperate profiling script.

### Reproduction fidelity

Reproduced results were compared with the values reported by the original authors under the same evaluation protocol:

```math
\Delta_{rel} = \frac{M_{reproduced} - M_{reported}}{M_{reported}} \times 100\%
```

A reproduction was considered successful when |Δrel| < 1%. Success and failure cases were also assessed qualitatively.

### Computational efficiency

Efficiency was measured on an NVIDIA A1000 using 100 images from the [Knife Dataset](https://www.kaggle.com/datasets/shank885/knife-dataset), preceded by a 10-image warm-up.

**Model-only latency** is the pure GPU execution time inside the network, recorded with CUDA events around the outermost model call (`forward`, `test_forward`, `get_intermediate_layers` or `forward_features`). It excludes preprocessing, resizing, post-processing, result storage and separate text-embedding encoders.

### Robustness

Inputs were perturbed with blur, brightness variation, occlusion and scale variation at multiple severity levels. Performance was compared with the unperturbed baseline using the model-specific metric (IoU or SIM).

Robustness to scene clutter was assessed qualitatively on predefined combinations of mugs, knives and bowls, by checking whether additional objects affected the predicted affordances of individual objects.

### Generalization

Generalization was assessed with paired samples:

- **Interpolated:** object categories represented in, or closely related to, the training distribution.
- **Extrapolated:** objects that differ in category, shape or appearance but keep a related functional property.

| Interpolated | Extrapolated |
|---|---|
| Knife | Pizza cutter |
| Mug | Teapot |
| Bowl | Lunchbox |

## Live demo and orchestrator

Besides the offline benchmark, the repository includes a live demo and an orchestrator, both driven from the Gradio dashboard.

- **Live demo:** the dashboard has a Live demo tab. It shows a QR code so the demo can be opened on a phone, where the camera stream is sent to the selected model worker and the predicted affordances are shown in real time.
- **Orchestrator:** the job manager schedules and tracks the benchmark runs and live sessions, and the launcher starts the model workers, the gateway and the public tunnel.

![Live demo of the affordance benchmark dashboard](Screenshot%202026-12-14%20180324.png)

*Live demo in the Gradio dashboard.*

### Demo videos

- [AffKernel](https://youtu.be/D61JEd0EQak)
- [LOCATE](https://www.youtube.com/watch?v=2xfs7l2EM8A)
- [UAD](https://www.youtube.com/watch?v=XHIHNypQq0M)
- [OOAL](https://youtu.be/n1PXpwR7x8U)

| File | Role |
|---|---|
| `live_start.py` | Launcher: starts the model workers, the cloudflared tunnel and the gateway |
| `live_gateway.py` | Gateway between the phone/browser clients and the model workers |
| `live_proto.py` | Message protocol shared by gateway, workers and clients |
| `job_manager.py` | Orchestrator: job queue and status tracking for benchmark and live runs |
| `live_camera.html` | Phone page that captures the camera stream |
| `live_viewer.html` | Viewer page that shows the live predictions |
| `live_embed.js` | Script to embed the live view in the dashboard |

## Results

### Reproduced and reported metrics

| Model | Split | Metric | Paper | Reproduced | Δrel (%) |
|---|---|---|---:|---:|---:|
| AffKernel | Test (2,651) | F_β^w (β² = 1.0) | 0.8685 | 0.8663 | -0.3 |
| AffKernel | Test (2,651) | F_β^w (β² = 0.3) | 0.8582 | 0.8585 | 0.0 |
| AffordanceNet | Test (14,020) | mIoU | 0.633 | 0.633 | 0.0 |
| AffordanceNet | Test (14,020) | F_β^w | 0.698 | 0.698 | 0.0 |
| LOCATE | Seen (1,675) | KLD ↓ | 1.226 | 1.226 | 0.0 |
| LOCATE | Seen (1,675) | SIM ↑ | 0.401 | 0.401 | 0.0 |
| LOCATE | Seen (1,675) | NSS ↑ | 1.177 | 1.177 | 0.0 |
| LOCATE | Unseen (540) | KLD ↓ | 1.405 | 1.406 | +0.1 |
| LOCATE | Unseen (540) | SIM ↑ | 0.372 | 0.372 | 0.0 |
| LOCATE | Unseen (540) | NSS ↑ | 1.157 | 1.157 | 0.0 |
| OOAL | Seen (1,675) | KLD ↓ | 0.740 | 0.740 | 0.0 |
| OOAL | Seen (1,675) | SIM ↑ | 0.577 | 0.577 | 0.0 |
| OOAL | Seen (1,675) | NSS ↑ | 1.745 | 1.745 | 0.0 |
| OOAL | Unseen (540) | KLD ↓ | 1.070 | 1.070 | 0.0 |
| OOAL | Unseen (540) | SIM ↑ | 0.461 | 0.461 | 0.0 |
| OOAL | Unseen (540) | NSS ↑ | 1.503 | 1.503 | 0.0 |
| UAD | Unseen (540) | KLD ↓ | 1.878 | 1.878 | 0.0 |
| UAD | Unseen (540) | SIM ↑ | 0.407 | 0.407 | 0.0 |
| UAD | Unseen (540) | NSS ↑ | 1.092 | 1.092 | 0.0 |
| UAD | Unseen (540) | NSS-0.5 ↑ | 2.050 | 2.050 | 0.0 |
| Afford-X | COCO-task¹ | mAP box@0.5 | 0.453 | 0.452 | -0.2 |
| Afford-X | COCO-task¹ | mAP mask@0.5 | 0.392 | 0.390 | -0.5 |

¹ 9,505 unique images, 12,600 task-image evaluations.

### Computational efficiency

| Model | Total parameters (M) | FLOPs (G) | Peak VRAM (MB) | Median latency (ms) | Mean throughput (images/s) |
|---|---:|---:|---:|---:|---:|
| AffKernel | 50.5 | 145.8 | 395 | 85.1 | 11.9 |
| AffordanceNet (Aff-seg, 2024) | 43.3 | 117.4 | 493 | 75.3 | 13.4 |
| LOCATE | 28.2 | – | 114 | 22.4 | 45.2 |
| OOAL | 136.0 | 263.1 | 2099 | 122.5 | 8.2 |
| UAD | 23.3 | 9.8 | 191 | 15.9 | 61.8 |
| Afford-X | 189.1 | 446.9 | 2408 | 618.7 | 1.6 |

### Robustness

![Relative performance of the six affordance models under blur, brightness, occlusion and scale perturbations](Combined_relative_updated.png)

*Relative performance trajectories of all six affordance models. 100% is the unperturbed condition. AffKernel, AffordanceNet and Afford-X use IoU; LOCATE, OOAL and UAD use SIM, so compare trends rather than absolute values across metrics.*

![Absolute performance of the six affordance models under blur, brightness, occlusion and scale perturbations](Combined_absolute_updated.png)
*Absolute performance trajectories of all six affordance models. AffKernel, AffordanceNet and Afford-X use IoU; LOCATE, OOAL and UAD use SIM.*

### Models
An interactive overview of the model pipelines is available at [affordance_pipelines](https://jolly-dieffenbachia-ddbf80.netlify.app) ([source](https://github.com/Ward24-hoi/Affordance-Benchmark/blob/main/affordance_pipelines.html)).

## License

The code written for this benchmark is released under the [MIT License](LICENCE). This does not cover the third-party models, weights and datasets, which keep their own terms. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
