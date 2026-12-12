# Week 9 Notes — Build the AI Control Loop

**Goal:** Determine how estimated physical state affects robot-control performance in FetchPickAndPlace-v4.

*Reconstructed recap from earlier project results and Week 10 deliverables. Day headings organize topics rather than establish a verified calendar-day log.*

## Day 1 — Establish a privileged controller

**What I worked on**
- Used the scripted oracle as the reference for the pick-and-place task.
- Distinguished the privileged controller's simulator observations from information available to a learned state estimator.

**Biggest takeaway**
- A reference controller helps separate perception errors from control errors.

## Day 2 — Prepare the perception-to-control pipeline

**What I worked on**
- Developed the connection between RGB observations, estimated gripper state and controller actions.
- Evaluated the V2 vision estimator using 10,257 training, 1,276 validation and 1,280 test samples.

**Results**
- V2 test position RMSE: 1.7916 cm.
- V2 test velocity RMSE: 0.0960 m/s.

## Day 3 — Evaluate closed-loop behavior

**What I worked on**
- Evaluated the V2 RGB estimator in closed-loop control over seeds 2000–2099.

**Results**
- 80 successful episodes out of 100 (80%).

**Biggest takeaway**
- Low offline estimation error does not alone establish reliable control; the policy must also be evaluated in the environment.

## Day 4 — Record demonstrations and physical data

**What I worked on**
- Preserved episode recordings containing RGB video, control actions, virtual IMU, simulator state and outcome metadata.
- The dataset examined in Week 10 contained 200 episodes totaling 528.52 seconds of control time.

**Files used in each recording**
- `video.mp4`
- `actions.npy`
- `imu_100hz.csv`
- `states.csv`
- `outcome.json`

**Biggest takeaway**
- Recorded commands and state labels allow reproducible evaluation, provided privileged observations remain clearly distinguished from model inputs.

## Day 5 — Compare video and video + action-history control

**What I worked on**
- Evaluated the V3 RGB + action-history estimator on the same seeds and a new seed group.

| Closed-loop model | Evaluation seeds | Success rate |
|---|---|---:|
| V2 RGB | 2000–2099 | 80/100 (80%) |
| V3 RGB + actions | 2000–2099 | 95/100 (95%) |
| V3 RGB + actions | 2100–2199 | 91/100 (91%) |

**Problems and limitations**
- V3 also involved further training and model changes, so the 15-percentage-point improvement cannot be attributed solely to action history.
- The controller still received privileged object and goal information, and true gripper state for the first three steps.
- No independent IMU-only closed-loop benefit was measured.

**Biggest takeaway**
- Estimated gripper state can be used in a working control loop, and the action-aware model achieved higher measured task success. This is not a demonstration of fully video-only robot autonomy.

## Files I created or used

- `results/week9/day5/vision_v2/vision_model.pt`
- Recorded episode files listed above.
- Other script and checkpoint paths were not verified for this recap.

## Week 9 — Overall reflection

**Deliverable:** A measured connection between perception and robot-control performance.

I moved beyond offline state estimation by using model predictions during robot execution. Future evaluation should isolate the effect of actions under matched training conditions and remove the remaining privileged runtime inputs before claiming fully observation-driven autonomy. Exact daily chronology, teacher evaluation details and other training hyperparameters remain unverified in this reconstruction.
