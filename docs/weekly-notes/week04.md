# Week 4 — INSIGHTS ↔ MuJoCo Synchronization Benchmark

**Project:** INSIGHTS Physical AI Capture Benchmark  
**Week:** 4  
**Status:** Initial benchmark completed

## Weekly Objective

Evaluate how accurately INSIGHTS captures a MuJoCo robot simulation, focusing on synchronization, frame timing, recording completeness, and image quality.

## Day 1 — Synchronization Setup

**Goal:** Establish a way to align INSIGHTS recordings with simulator events.

**Work completed:**
- Used the FetchPickAndPlace-v4 simulation environment.
- Developed a benchmark using 100 predetermined robot actions.
- Used random seed 42 for reproducibility.
- Introduced a synchronization event and a visible simulation step counter.

**Key takeaway:** Synchronization requires identifiable events or timestamps that connect recorded video with simulator activity.

## Day 2 — Detect Synchronization Events

**Goal:** Identify synchronization events in recorded footage.

**Work completed:**
- Examined INSIGHTS recordings containing synchronization markers.
- Developed frame-inspection and event-detection methods.
- Used visual evidence to locate synchronization events.

**Key takeaway:** A visible event can help align recordings, but its accuracy depends on how reliably the event is detected.

## Day 3 — Measure Alignment Error

**Goal:** Quantify timing differences between simulator events and recorded video.

**Work completed:**
- Worked with simulator timestamps and recorded video frame indices.
- Investigated converting frame positions into video timestamps.
- Explored timing and alignment measurements.

**Key takeaway:** Timing accuracy should be expressed numerically in milliseconds rather than described simply as synchronized or unsynchronized.

## Day 4 — Repeat Synchronization

**Goal:** Evaluate whether synchronization remains consistent across repeated recordings.

**Planned measurements:**
- Mean alignment error
- Median alignment error
- Standard deviation
- 95th-percentile alignment error
- Maximum alignment error

**Status:** A complete, verified 20-trial summary is not available in these notes. Do not claim repeatability has been established without those measurements.

## Day 5 — Measure Capture Behavior

**Goal:** Compare pristine simulator output with an INSIGHTS recording to evaluate capture completeness and image quality.

### Experiment setup

- Environment: FetchPickAndPlace-v4
- Random seed: 42
- Benchmark actions: 100
- Simulator target rate: 25 Hz
- INSIGHTS recording rate: 30 FPS
- Simulator execution time: 3.975 seconds
- Average simulator execution rate: 25.16 Hz
- Reference resolution: 480 × 480
- INSIGHTS recording resolution: 1152 × 720

### Work completed

1. Generated 100 pristine simulator reference frames.
2. Recorded the same benchmark through INSIGHTS.
3. Identified video frames 65–184 as the simulation interval.
4. Cropped the simulator from the recorded desktop.
5. Excluded the visible step counter from image comparisons.
6. Calculated image difference using MAE and PSNR.
7. Investigated apparent missing simulation steps.
8. Validated visual frame matching using independent comparisons.

### Final measurements

| Metric | Result |
|---|---|
| Expected simulation steps | 100 |
| INSIGHTS frames during simulation | 120 |
| Distinct displayed step numbers | 98 |
| Missing displayed step numbers | 51, 52 |
| Independently matched visual states | 100 |
| Estimated missing visual states | 0 |
| Average pixel MAE | 6.977 |
| Median pixel MAE | 6.952 |
| Average PSNR | 26.60 dB |
| Backward visual transitions | 0 |
| Forward visual jumps | 0 |

### Biggest challenge

The step counter unexpectedly jumped from Step 50 to Step 53.

Initially, we assumed that INSIGHTS failed to capture Steps 51 and 52.

Further investigation showed:

| Video frame | Displayed counter | Closest visual state |
|---|---|---|
| 126 | 53 | 51 |
| 127 | 53 | 52 |
| 128 | 53 | 53 |

We discovered that counting frames or reading step-counter labels alone could produce misleading conclusions about capture completeness.

### How we investigated

- Inspected all 120 video frames.
- Created step-counter contact sheets.
- Compared individual images with reference frames.
- Used visual similarity to identify likely simulation states.
- Performed an independent nearest-reference matching test without chronological constraints.

The final test identified all 100 visual states in chronological order, with no skipped matches.

### Key findings

- All 100 expected simulator states were identified by independent visual matching.
- The step-counter labels did not always correspond to the closest matching visual state.
- The recording contained additional frames because its FPS exceeded the simulator's target rate.
- Image differences remained generally stable, aside from a spike near Step 53.
- Pixel differences may reflect scaling, alignment, rendering, and compression, not solely recording quality.

**Limitation:** Visual matching provides strong evidence of coverage but does not definitively prove zero capture loss or identify the source of synchronization irregularities.

## Biggest Lessons From Week 4

1. **Frame count does not equal captured state count.** More video frames do not automatically mean all simulator states were recorded.
2. **Synchronization must be verified.** A displayed step number may not perfectly represent the visual state in the same frame.
3. **Visual similarity can help recover alignment.** We used image comparisons to identify states missing from the counter sequence.
4. **Metrics require careful interpretation.** MAE and PSNR measure image differences, but not necessarily compression alone.
5. **Unexpected results are valuable.** Investigating the missing step labels revealed a potential synchronization problem that a simple FPS analysis would have missed.

## Files Created or Used

**Scripts:**
- `record_insights_day5.py`
- `check_day5_crop.py`
- `compare_day5_frames.py`
- `inspect_day5_step.py`
- `verify_day5_steps.py`
- `inspect_step53.py`
- `check_step53_alignment.py`
- `check_day5_visual_coverage.py`
- `validate_day5_coverage.py`

**Important results:**
- `pristine_benchmark.mp4`
- `insights_day5.mp4`
- `image_quality_verified.csv`
- `image_quality_verified.png`
- `visual_coverage.csv`
- `visual_coverage.png`
- `visual_coverage_validation.csv`

## Week 4 Conclusion

The initial benchmark provides strong evidence that INSIGHTS preserved the 100 expected visual simulation states during the tested recording.

However, the experiment revealed a mismatch between displayed simulation step numbers and visually matched states near Steps 51–53.

The source of that mismatch remains unresolved.

Future improvements should include source-side render timestamps, capture timestamps, and repeated trials to quantify synchronization reliability.

**Main achievement:** Built a reproducible method for comparing simulator ground truth with INSIGHTS recordings and identifying potential capture and synchronization problems.