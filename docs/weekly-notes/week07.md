# Week 7 Notes — Teach AI to Infer Physical State

**Goal:** Train a video-based model to estimate gripper position and velocity and determine whether temporal context improves reconstruction.

*Reconstructed recap from previous experiment results and the internship roadmap. Day headings group topics; exact daily chronology is not verified.*

## Day 1 — Dataset and machine-learning concepts

**What I worked on**
- Defined the learning problem: predict physical-state quantities from RGB images using simulator ground truth as labels.
- Distinguished model inputs, targets, training, validation and test data.

**Biggest takeaway**
- Ground truth is useful for supervision and evaluation, but must not leak into the model's video-only inputs.

## Day 2 — Prepare the dataset

**What I worked on**
- Prepared single-frame and temporal datasets, with separate training, validation and test files.
- Used image-derived features and corresponding physical-state labels.

**What I learned**
- Frames close together in an episode are highly correlated; episode-level separation is important for reliable evaluation.
- Synchronization matters because incorrect frame-to-state labels teach the model the wrong physical relationship.

**Limitations**
- Exact episode split counts and preprocessing settings were not recovered for these notes.

## Day 3 — Train the single-frame model

**What I worked on**
- Developed a single-frame state-estimation baseline.
- Retained the selected checkpoint at epoch 38.

**Biggest takeaway**
- A single image can provide information about position, but instantaneous motion is less directly observable.

## Day 4 — Evaluate prediction errors

**What I worked on**
- Evaluated position and velocity predictions using held-out test examples.
- Used both average errors and 95th-percentile errors to characterize typical performance and larger errors.

**Limitations**
- The individual best/worst frames and their visual failure causes were not recovered; no specific failure-case inspection is claimed here.

## Day 5 — Add temporal information

**What I worked on**
- Compared a single-frame model against a four-frame temporal model.
- Retained the selected temporal checkpoint at epoch 35.
- Evaluated the final comparison on 957 test sequences.

**Final results**

| Model | Mean position error (cm) | Mean velocity error (m/s) | Position P95 (cm) | Velocity P95 (m/s) |
|---|---:|---:|---:|---:|
| Single frame | 2.00 | 0.140 | 4.10 | 0.356 |
| Four frames | 2.22 | 0.087 | 4.18 | 0.231 |

**What I learned**
- Temporal context reduced mean velocity error by about 37.9%, but increased mean position error by about 11.0%.
- More frames help describe movement over time, but do not automatically improve every predicted quantity.

## Files I created or used

- `results/week7/train_features.npz`
- `results/week7/test_features.npz`
- `results/week7/train_temporal.npz`
- `results/week7/test_temporal.npz`
- Corresponding validation datasets
- `results/week7/week7_final_comparison.json`

## Week 7 — Overall reflection

**Deliverable:** Video → Physical State Model v1.

I established a learned video-based state estimator and a quantitative comparison of single-frame and temporal inputs. The next step is to measure how capture quality and additional signals change estimation accuracy. The exact training configuration and individual daily troubleshooting history should be checked against the original scripts and logs before treating this recap as a complete experimental record.
