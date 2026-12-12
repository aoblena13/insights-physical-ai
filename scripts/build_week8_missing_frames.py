
from pathlib import Path
import numpy as np

week7 = Path("results/week7")
week8 = Path("results/week8")
out = week8 / "missing_frames"
out.mkdir(parents=True, exist_ok=True)

full = np.load(week7 / "test_temporal.npz")
baseline = np.load(week8 / "test_25fps.npz")

episodes = np.unique(full["episode"])
frames = {}

# Reconstruct each episode's full sequence of 512-D features.
for ep in episodes:
    ids = np.where(full["episode"] == ep)[0]
    ids = ids[np.argsort(full["step"][ids])]

    steps = full["step"][ids]
    assert steps[0] == 3
    assert np.all(np.diff(steps) == 1)

    first_three = full["features"][ids[0]].reshape(4, 512)[:3]
    remaining = full["features"][ids, -512:]

    frames[str(ep)] = np.vstack(
        [first_three, remaining]
    ).astype(np.float32)

# Never drop the first frame of an episode:
# it initializes the held-frame display.
eligible = [
    (ep, t)
    for ep, f in frames.items()
    for t in range(1, len(f))
]

total_frames = sum(len(f) for f in frames.values())

# Verify our recovered features reproduce the Week 8 baseline.
for i, (ep, steps) in enumerate(
    zip(baseline["episode"], baseline["source_steps"])
):
    reconstructed = frames[str(ep)][steps].reshape(-1)
    np.testing.assert_array_equal(
        reconstructed,
        baseline["features"][i]
    )

print("Original feature alignment: PASSED")
print("Total original frames:", total_frames)
print("Evaluation moments:", len(baseline["step"]))

def choose_drops(rate, mode, seed):
    rng = np.random.default_rng(seed)
    target = round(total_frames * rate / 100)

    if mode == "random":
        selected = rng.choice(
            len(eligible), size=target, replace=False
        )
        return {eligible[int(i)] for i in selected}

    # Bursts normally contain 3-6 consecutive frames.
    # A final partial burst may be shorter.
    dropped = set()

    for attempt in range(100000):
        if len(dropped) == target:
            return dropped

        ep = str(rng.choice(episodes))
        remaining = target - len(dropped)

        length = min(
            int(rng.integers(3, 7)),
            remaining
        )

        n = len(frames[ep])

        start = int(rng.integers(1, n - length + 1))
        block = {(ep, t) for t in range(start, start + length)}

        if not (block & dropped):
            dropped.update(block)

    raise RuntimeError("Could not generate burst mask")

def apply_drops(dropped):
    held = {}

    for ep, original in frames.items():
        result = original.copy()

        for t in range(1, len(result)):
            if (ep, t) in dropped:
                result[t] = result[t - 1]

        held[ep] = result

    inputs = np.empty_like(baseline["features"])

    for i, (ep, steps) in enumerate(
        zip(baseline["episode"], baseline["source_steps"])
    ):
        inputs[i] = held[str(ep)][steps].reshape(-1)

    return inputs

for rate in [1, 5, 10, 20]:
    for mode in ["random", "bursty"]:
        for trial in range(1, 6):

            seed = (
                2026 + rate * 100 + trial
                + (10000 if mode == "bursty" else 0)
            )

            dropped = choose_drops(rate, mode, seed)
            inputs = apply_drops(dropped)

            path = out / (
                f"{mode}_{rate}pct_trial{trial}.npz"
            )

            np.savez_compressed(
                path,
                features=inputs,
                position=baseline["position"],
                velocity=baseline["velocity"],
                episode=baseline["episode"],
                step=baseline["step"],
                drop_episode=np.array(
                    [ep for ep, t in sorted(dropped)]
                ),
                drop_step=np.array(
                    [t for ep, t in sorted(dropped)]
                )
            )

        print(
            f"{mode:7s} | {rate:2d}% loss | "
            f"{len(dropped)} dropped frames | "
            "5 trials saved"
        )

print("\nAll missing-frame datasets created.")
