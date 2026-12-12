# INSIGHTS Week 10 — Final Deliverables

Prepared 2026-12-08. Three research artifacts synthesized from Weeks 8–9 experiments and Week 10 analyses:

1. **`01_physical_state_reconstruction_benchmark.md`** — six-configuration accuracy comparison, sensitivity tests, closed-loop evidence, and explicit unmeasured quantities.
2. **`02_physical_data_schema_v0_1.md`** — proposed hardware-agnostic stream, timestamp, provenance, calibration, and payload schema with mapping from existing recording files.
3. **`03_minimum_viable_physical_capture_envelope.md`** — five additional signal categories, evidence, real/estimated data rates, integration costs, and phased capture recommendation.

## How to use

Copy the three `.md` files into a documentation folder in the INSIGHTS repository (e.g. `docs/week10/`). Markdown files open in VS Code and on GitHub. The numeric findings and caveats are included directly; no external links are required.

## Research integrity note

The six-configuration table reports **RMSE**; the frame-rate, latency, and other sensitivity tests report different metrics and may use different evaluation setups. Video+actions improves motion estimation in that benchmark but not gripper position RMSE. The closed-loop controller still used some privileged state, so results are not a proof of fully vision-only autonomy. Orientation, object-position reconstruction, contact-force estimation, and exact clock-offset tolerance were **not** benchmarked.
