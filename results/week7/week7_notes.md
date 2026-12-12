# Week 7 — Video → Physical State Model v1

**Research question:** Can an AI reconstruct physical state from visual observations, and does temporal information improve accuracy?

**Method:**
- Generated 6,722 synchronized RGB image–gripper position pairs from 100 MuJoCo episodes.
- Separated episodes into training (70), validation (15), and test (15).
- Trained a single-frame model and a four-frame temporal model.
- Evaluated both on the same 957 held-out test sequences.
- Defined velocity as the change in gripper XYZ position over a 0.04-second simulation interval.

**Final results:**
- Single-frame position error: 2.00 cm
- Four-frame position error: 2.22 cm
- Single-frame velocity error: 0.140 m/s
- Four-frame velocity error: 0.087 m/s
- Temporal model reduced average velocity error by approximately 37.9%.

**Failure analysis:** Some episodes were significantly harder than others. Episode 075 showed particularly large prediction errors and a tendency to underestimate Y and Z coordinates. No single cause was established.

**Conclusion:** Multiple frames substantially improved velocity estimation but did not improve position estimation in this experiment. Temporal information therefore helped reconstruct motion, but added complexity was not universally beneficial.

**Limitations:** Results come from clean MuJoCo renders, not actual INSIGHTS screen recordings. Velocity labels represent average motion between simulation steps, not instantaneous velocity. Generalization to noisy recordings, different cameras, or unfamiliar robot behavior remains untested.