"""INSIGHTS Physical AI | Physical-state reconstruction demonstration.

Research question:
    How much of the true physical state can we reconstruct from each level
    of information?

This presentation shows a real INSIGHTS video, tracked trajectories, and
benchmark measurements from Week 6 Day 5. It loads the current project's
results/week6/benchmark_results.csv when present; otherwise it uses the
bundled benchmark snapshot. It does NOT silently recompute any experiment.

Run from C:\\Projects\\insights-physical-ai with Miniforge Prompt:
    python insights_demo\\insights_demo.py
    python insights_demo\\insights_demo.py --check
    python insights_demo\\insights_demo.py --export-previews insights_demo\\previews

Controls: Space/Right/N next; Left/B back; P pause/resume video; Q/Esc quit;
          R optional MuJoCo replay if episode_002.npz is available.

Requirements: opencv-python and numpy. Optional live replay: Gymnasium Robotics.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

W, H = 1280, 720
BG = (30, 28, 25)
SURFACE = (51, 46, 40)
SURFACE2 = (67, 58, 49)
WHITE = (241, 240, 237)
MUTED = (183, 178, 168)
ACCENT = (229, 177, 71)
BLUE = (239, 169, 97)
GREEN = (141, 200, 137)
PURPLE = (196, 157, 229)
TEAL = (175, 213, 195)
FONT = cv2.FONT_HERSHEY_SIMPLEX
SCRIPT_DIR = Path(__file__).resolve().parent
ASSETS = SCRIPT_DIR / 'demo_assets'
VIDEO_START_SECONDS = 9.5

# Information levels are distinct experimental input conditions. The fifth
# row is a calibrated version of Level 2, not a fifth sensor/information level.
METHODS = [
    {
        'key': 'Video only', 'level': 'LEVEL 1', 'short': 'Video only',
        'inputs': '2D video tracking', 'color': ACCENT,
        'approach': [
            'OpenCV tracks the gripper in pixel coordinates.',
            'Single-camera video does not directly reveal distance from camera.',
            'Our initial 3D estimate assumed the depth stayed constant.',
        ],
        'limitation': 'Fixed-depth assumption cannot follow real changes in camera distance.',
    },
    {
        'key': 'Video + Actions', 'level': 'LEVEL 2', 'short': 'Video + actions',
        'inputs': 'Video plus BASIC action-based motion estimates', 'color': BLUE,
        'approach': [
            'Action commands add X/Y/Z motion information that video lacks.',
            'This version used basic commanded-displacement estimates.',
            'Action commands are requests, not guaranteed actual movements.',
        ],
        'limitation': 'This is the uncalibrated action estimate, not the learned model.',
    },
    {
        'key': 'Video + IMU', 'level': 'LEVEL 3', 'short': 'Video + virtual IMU',
        'inputs': 'Video plus simulated acceleration', 'color': GREEN,
        'approach': [
            'Virtual IMU data were created from simulator positions plus noise.',
            'We integrated acceleration to estimate velocity and position.',
            'Assuming zero initial velocity caused large trajectory drift.',
        ],
        'limitation': 'Virtual IMU is a simulated acceleration proxy, not a physical sensor.',
    },
    {
        'key': 'Video + Actions + IMU', 'level': 'LEVEL 4',
        'short': 'Video + actions + IMU',
        'inputs': 'Video plus BASIC actions plus virtual acceleration',
        'color': PURPLE,
        'approach': [
            'This was our original three-input fusion experiment.',
            'It combines visual tracking, basic actions, and virtual acceleration.',
            'Extra inputs did not guarantee lower position error.',
        ],
        'limitation': 'Basic three-input fusion and calibrated fusion are NOT the same method.',
    },
    {
        'key': 'Calibrated Fusion', 'level': 'CALIBRATED VARIANT',
        'short': 'Video + calibrated actions',
        'inputs': 'Video plus LEARNED action-to-displacement model',
        'color': TEAL,
        'approach': [
            'Train linear regression on 6,552 samples from 99 other episodes.',
            'Use current and previous commands to predict actual 3D movement.',
            'Predict from known initial XYZ; include tracked-video corrections.',
        ],
        'limitation': 'Requires action commands and known initial XYZ: not video-only.',
    },
]

SLIDES = [
    ('The research question', 'intro'),
    ('Four levels of information', 'levels'),
    ('Our robot benchmark and INSIGHTS capture', 'video'),
    ('Ground truth: what actually happened', 'truth'),
    ('Tracking the gripper from video', 'tracking'),
    ('Aligning recorded frames to true states', 'alignment'),
    ('Level 1: video alone', 'method0'),
    ('Level 2: video + action commands', 'method1'),
    ('Level 3: video + virtual IMU', 'method2'),
    ('Level 4: video + actions + IMU', 'method3'),
    ('Improvement: calibrated actions', 'method4'),
    ('Week 6 Day 5: quantitative results', 'table'),
    ('What the benchmark tells us', 'conclusion'),
]


def find_asset(filename):
    paths = [
        ASSETS / filename,
        SCRIPT_DIR / filename,
        SCRIPT_DIR.parent / 'results' / 'week6' / filename,
        Path.cwd() / 'results' / 'week6' / filename,
    ]
    return next((p for p in paths if p.is_file()), None)


def find_episode():
    paths = [
        SCRIPT_DIR.parent / 'results' / 'week5' / 'dataset' / 'episode_002.npz',
        Path.cwd() / 'results' / 'week5' / 'dataset' / 'episode_002.npz',
    ]
    return next((p for p in paths if p.is_file()), None)


def load_benchmark():
    """Read project's latest benchmark, otherwise the bundled console snapshot."""
    candidates = [
        SCRIPT_DIR.parent / 'results' / 'week6' / 'benchmark_results.csv',
        Path.cwd() / 'results' / 'week6' / 'benchmark_results.csv',
        ASSETS / 'benchmark_results.csv',
    ]
    needed = ['Method', 'Steps', 'Position MAE (m)', 'Position RMSE (m)',
              'Velocity MAE (m/s)', 'Velocity RMSE (m/s)',
              'Acceleration RMSE (m/s²)']
    for file in candidates:
        if not file.is_file():
            continue
        with file.open(newline='', encoding='utf-8-sig') as handle:
            reader = csv.DictReader(handle)
            headers = reader.fieldnames or []
            if any(field not in headers for field in needed):
                print('Skipping incomplete benchmark CSV:', file)
                continue
            rows = {}
            for entry in reader:
                key = entry.get('Method', '')
                if key not in [m['key'] for m in METHODS]:
                    continue
                try:
                    rows[key] = {
                        'n': int(entry['Steps']),
                        'p_mae': float(entry['Position MAE (m)']),
                        'p_rmse': float(entry['Position RMSE (m)']),
                        'v_mae': float(entry['Velocity MAE (m/s)']),
                        'v_rmse': float(entry['Velocity RMSE (m/s)']),
                        'a_rmse': float(entry['Acceleration RMSE (m/s²)']),
                    }
                except (ValueError, TypeError):
                    continue
            if all(m['key'] in rows for m in METHODS):
                return rows, file
            print('Skipping benchmark CSV with missing methods:', file)
    raise FileNotFoundError(
        'No complete benchmark_results.csv found in results/week6 or demo_assets.'
    )


def txt(im, message, x, y, size=.58, color=WHITE, thickness=1):
    cv2.putText(im, str(message), (int(x), int(y)), FONT, size, color,
                thickness, cv2.LINE_AA)


def lines(message, width, size=.56):
    chunks, current = [], ''
    for word in message.split():
        proposed = f'{current} {word}'.strip()
        if current and cv2.getTextSize(proposed, FONT, size, 1)[0][0] > width:
            chunks.append(current)
            current = word
        else:
            current = proposed
    if current:
        chunks.append(current)
    return chunks


def prose(im, messages, x, y, width, size=.55, line_step=27, paragraph_gap=15,
          color=WHITE):
    for message in messages:
        for row in lines(message, width, size):
            txt(im, row, x, y, size, color)
            y += line_step
        y += paragraph_gap
    return y


def rect(im, x, y, width, height, fill=SURFACE):
    cv2.rectangle(im, (int(x), int(y)),
                  (int(x + width), int(y + height)), fill, -1)


def placed(im, src, x, y, width, height):
    if src is None:
        return
    sh, sw = src.shape[:2]
    ratio = min(width / sw, height / sh)
    nw, nh = max(1, round(sw * ratio)), max(1, round(sh * ratio))
    resized = cv2.resize(src, (nw, nh), interpolation=cv2.INTER_AREA)
    x0, y0 = x + (width - nw)//2, y + (height - nh)//2
    im[y0:y0 + nh, x0:x0 + nw] = resized


def base(index):
    im = np.full((H, W, 3), BG, dtype=np.uint8)
    rect(im, 0, 0, W, 8, ACCENT)
    txt(im, 'INSIGHTS  /  PHYSICAL STATE RECONSTRUCTION', 29, 43, .60, ACCENT, 2)
    txt(im, SLIDES[index][0], 29, 91, .87, WHITE, 2)
    txt(im, f'{index + 1} / {len(SLIDES)}', 1169, 43, .53, MUTED)
    cv2.line(im, (29, 107), (1250, 107), SURFACE2, 1)
    cv2.line(im, (29, 671), (1250, 671), SURFACE2, 1)
    txt(im, 'SPACE / RIGHT: Next     LEFT: Back     P: Pause video     R: MuJoCo replay     Q: Quit',
        30, 698, .47, MUTED)
    return im


def notes(im, content, foot=''):
    rect(im, 908, 123, 342, 531)
    txt(im, 'PRESENTER NOTES', 928, 157, .58, ACCENT, 2)
    prose(im, content, 927, 199, 292, size=.51, line_step=26, paragraph_gap=17)
    if foot:
        prose(im, [foot], 928, 628, 293, size=.41, line_step=19,
              paragraph_gap=0, color=MUTED)


def media(im, filename, talk, frame=None, cap=None, paused=False):
    rect(im, 31, 123, 860, 531, (236, 234, 229))
    if filename.endswith('.mp4'):
        placed(im, frame, 31, 123, 860, 531)
        if cap is not None:
            fps = cap.get(cv2.CAP_PROP_FPS)
            t = cap.get(cv2.CAP_PROP_POS_FRAMES) / fps if fps > 0 else 0
            rect(im, 39, 619, 232, 29, BG)
            txt(im, f'{t:.1f}s  |  {"PAUSED" if paused else "PLAYING"}',
                50, 640, .51, WHITE, 2)
    else:
        path = find_asset(filename)
        img = cv2.imread(str(path)) if path else None
        if img is not None:
            placed(im, img, 31, 123, 860, 531)
        else:
            txt(im, 'Required source image not found:', 84, 326, .68, BG, 2)
            txt(im, filename, 85, 365, .54, BG)
    notes(im, talk, 'Ground truth and video are separate sources.')


def metric_card(im, x, y, w, title, number, units, color):
    rect(im, x, y, w, 144)
    txt(im, title, x + 18, y + 32, .57, MUTED, 2)
    txt(im, number, x + 19, y + 94, .97, color, 2)
    txt(im, units, x + 19, y + 123, .49, MUTED)


def intro(im):
    txt(im, 'THE QUESTION WE ARE TESTING', 52, 171, .60, ACCENT, 2)
    prose(im, [
        'How much of the true physical state can we reconstruct from each level of information?'
    ], 52, 226, 1130, size=.86, line_step=45, paragraph_gap=0)
    txt(im, 'PHYSICAL STATE', 54, 326, .57, MUTED, 2)
    txt(im, 'Position  /  Velocity  /  Acceleration  /  Orientation  /  Timing',
        54, 371, .61, WHITE)
    rect(im, 52, 404, 1175, 137)
    txt(im, 'NOW MEASURED ON OUR RECORDED EPISODE', 75, 438, .57, ACCENT, 2)
    txt(im, '3D position  +  derived velocity  +  derived acceleration',
        75, 479, .71, GREEN, 2)
    txt(im, 'Orientation + capture timing: metric functions tested, but not evaluated on real data.',
        75, 515, .51, MUTED)
    txt(im, '100 / 100 successful pick-and-place trials  |  held-out episode 002  |  69 aligned states',
        53, 615, .55, WHITE)


def levels(im):
    txt(im, 'Same robot task. More available information at each level.',
        52, 153, .64, WHITE)
    subtitles = [
        'Can video alone recover motion and unknown depth?',
        'Does knowing commands improve the reconstruction?',
        'Can measured acceleration help recover movement?',
        'What changes when all three are combined?',
    ]
    for i, m in enumerate(METHODS[:4]):
        y = 178 + i*104
        rect(im, 51, y, 1175, 92)
        rect(im, 51, y, 8, 92, m['color'])
        txt(im, m['level'], 80, y + 33, .61, m['color'], 2)
        txt(im, m['inputs'], 250, y + 33, .62, WHITE, 2)
        txt(im, subtitles[i], 251, y + 68, .55, MUTED)
    txt(im, 'Calibrated fusion is an improved method within video + actions, not a new input level.',
        53, 632, .53, TEAL)


def method_slide(im, idx, results):
    model = METHODS[idx]
    value = results[model['key']]
    color = model['color']
    txt(im, model['level'], 53, 159, .59, color, 2)
    txt(im, model['inputs'], 53, 192, .60, WHITE)
    metric_card(im, 53, 219, 361, 'POSITION MAE', f'{1000*value["p_mae"]:.2f} mm',
                'mean 3D distance error', color)
    metric_card(im, 431, 219, 360, 'VELOCITY MAE', f'{value["v_mae"]:.4f} m/s',
                'from aligned position differences', color)
    metric_card(im, 808, 219, 420, 'ACCELERATION RMSE', f'{value["a_rmse"]:.3f} m/s2',
                'from velocity differences', color)
    txt(im, 'HOW WE TESTED THIS METHOD', 53, 412, .64, ACCENT, 2)
    prose(im, model['approach'], 62, 447, 1099, size=.58,
          line_step=28, paragraph_gap=8)
    rect(im, 53, 607, 1175, 46, SURFACE2)
    prose(im, [model['limitation']], 67, 636, 1136, size=.49,
          line_step=18, paragraph_gap=0)


def metrics_table(im, results, csv_path):
    txt(im, 'LOWER = BETTER   |   SAME HELD-OUT EPISODE   |   69 ALIGNED STATES',
        45, 152, .53, MUTED, 2)
    colx = [52, 309, 390, 548, 703, 857, 1035]
    headers = ['METHOD', 'N', 'POS MAE', 'POS RMSE', 'VEL MAE', 'VEL RMSE', 'ACC RMSE']
    units = ['', '', 'mm', 'mm', 'm/s', 'm/s', 'm/s2']
    rect(im, 39, 183, 1198, 72, SURFACE2)
    for x, title, unit in zip(colx, headers, units):
        txt(im, title, x, 212, .49, ACCENT, 2)
        if unit:
            txt(im, unit, x, 237, .46, MUTED)
    for i, m in enumerate(METHODS):
        row = results[m['key']]
        y = 265 + i*67
        rect(im, 40, y, 1195, 58, SURFACE if i%2==0 else BG)
        rect(im, 39, y, 6, 58, m['color'])
        values = [
            m['short'], str(row['n']), f'{1000*row["p_mae"]:.2f}',
            f'{1000*row["p_rmse"]:.2f}', f'{row["v_mae"]:.4f}',
            f'{row["v_rmse"]:.4f}', f'{row["a_rmse"]:.3f}',
        ]
        for k, (x, value) in enumerate(zip(colx, values)):
            txt(im, value, x, y+35, .46 if k==0 else .51,
                m['color'] if k==0 else WHITE, 2 if k in (0, 2) else 1)
    txt(im, 'Position: 3D Euclidean errors  |  Velocity: step-aware first differences',
        51, 629, .47, MUTED)
    txt(im, 'Acceleration: step-aware second differences; sensitive to tracking noise',
        51, 654, .47, MUTED)


def conclusion(im):
    txt(im, 'WHAT WE CAN SAY', 51, 163, .63, ACCENT, 2)
    prose(im, [
        'Video-only position error was 106.95 mm; basic video + actions reduced it to 60.02 mm.',
        'Calibrated video + actions achieved 7.14 mm position MAE and 0.0483 m/s velocity MAE.',
        'The basic three-input method had the lowest measured acceleration RMSE (2.342 m/s2), but not the lowest position error.',
    ], 59, 205, 1155, size=.58, line_step=28, paragraph_gap=13)
    txt(im, 'WHAT THE RESULTS DO NOT PROVE', 51, 399, .63, ACCENT, 2)
    prose(im, [
        'More information is not automatically better. Model calibration, initial conditions, and fusion design matter.',
        'Calibrated methods know the starting XYZ and action commands: their accuracy is not evidence of video-only sufficiency.',
        'We have not measured real orientation or event-timing reconstruction; these metrics are implemented but need inputs.',
    ], 59, 438, 1155, size=.57, line_step=27, paragraph_gap=12)
    txt(im, 'NEXT: verify matched steps and extend the benchmark to other episodes.',
        52, 630, .58, GREEN, 2)


def replay_optional(window):
    episode = find_episode()
    if episode is None:
        print('Optional replay unavailable: results/week5/dataset/episode_002.npz not found.')
        return
    try:
        import gymnasium as gym
        import gymnasium_robotics
        gym.register_envs(gymnasium_robotics)
        with np.load(episode, allow_pickle=True) as arr:
            actions = np.asarray(arr['actions'], dtype=np.float64)
        if actions.ndim != 2 or actions.shape[1] != 4:
            raise ValueError('Expected a (steps, 4) action array.')
        cv2.destroyWindow(window)
        env = gym.make('FetchPickAndPlace-v4', render_mode='human',
                       target_in_the_air=False)
        try:
            env.reset(seed=1001)
            for action in actions:
                _ob, _r, term, trunc, _info = env.step(action)
                env.render()
                time.sleep(.05)
                if term or trunc:
                    break
            time.sleep(.7)
        finally:
            env.close()
    except Exception as exc:
        print('Optional replay failed; bundled recording remains available:', exc)


def preview_frame():
    video = find_asset('insights_episode_002.mp4')
    if not video:
        return None
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_POS_MSEC, 11500)
    ok, frame = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def render(idx, results, source, cap=None, frame=None, paused=False):
    im = base(idx)
    kind = SLIDES[idx][1]
    if kind == 'intro':
        intro(im)
    elif kind == 'levels':
        levels(im)
    elif kind == 'video':
        media(im, 'insights_episode_002.mp4', [
            'MuJoCo ran our automated pick-and-place controller.',
            'We saved ground-truth states and action commands from 100 episodes.',
            'This video is an actual INSIGHTS capture of episode 002.',
            'The simulator runs at 25 Hz; encoded screen video is 30 FPS.',
        ], frame, cap, paused)
    elif kind == 'truth':
        media(im, 'ground_truth_3d_trajectory.png', [
            'This is the actual XYZ path from MuJoCo.',
            'It provides the reference trajectory for calculating error.',
            'We keep simulator ground truth separate from reconstruction inputs.',
        ])
    elif kind == 'tracking':
        media(im, 'image_space_trajectory.png', [
            'OpenCV locates the gripper in pixel coordinates.',
            '2D tracking by itself cannot fully resolve camera depth.',
            'Every information level uses a different way to estimate missing state.',
        ])
    elif kind == 'alignment':
        media(im, 'alignment_check.png', [
            'We align video frames with simulator step labels.',
            'Our current aligned dataset contains 69 of 71 labeled states.',
            'Step labels 41 and 66 were not present in the matched dataset.',
            'Velocity / acceleration use real step gaps (0.04 or 0.08 seconds).',
        ])
    elif kind.startswith('method'):
        method_slide(im, int(kind[-1]), results)
    elif kind == 'table':
        metrics_table(im, results, source)
    elif kind == 'conclusion':
        conclusion(im)
    return im


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check', action='store_true',
                        help='verify video/images and show current benchmark file')
    parser.add_argument('--export-previews', type=Path, default=None,
                        help='export each slide as a PNG without opening a window')
    args = parser.parse_args()
    try:
        results, source = load_benchmark()
    except Exception as exc:
        parser.error(str(exc))

    required = ['insights_episode_002.mp4', 'ground_truth_3d_trajectory.png',
                'image_space_trajectory.png', 'alignment_check.png']
    if args.check:
        print('Research question: How much of the true physical state can we reconstruct from each level of information?')
        print('Benchmark data:', source)
        for method in METHODS:
            row = results[method['key']]
            print(f'  {method["short"]}: {row["n"]} states; position MAE {row["p_mae"]*1000:.2f} mm; velocity MAE {row["v_mae"]:.4f} m/s; acceleration RMSE {row["a_rmse"]:.3f} m/s2')
        print('Assets:')
        for name in required:
            print(' ', name, ':', find_asset(name) or 'MISSING')
        print('Optional replay:', find_episode() or 'not available')
        return

    if args.export_previews is not None:
        args.export_previews.mkdir(parents=True, exist_ok=True)
        still = preview_frame()
        for i in range(len(SLIDES)):
            im = render(i, results, source, frame=still, paused=True)
            dest = args.export_previews / f'slide_{i+1:02d}.png'
            if not cv2.imwrite(str(dest), im):
                raise RuntimeError(f'Failed to export slide: {dest}')
            print(dest)
        return

    idx, cap, frame, paused = 0, None, None, False
    window = 'INSIGHTS | Physical-State Reconstruction | Week 6 Day 5'
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, W, H)
    try:
        while True:
            kind = SLIDES[idx][1]
            if kind != 'video' and cap is not None:
                cap.release()
                cap, frame = None, None
            if kind == 'video' and cap is None:
                path = find_asset('insights_episode_002.mp4')
                cap = cv2.VideoCapture(str(path)) if path else None
                if cap is not None and cap.isOpened():
                    cap.set(cv2.CAP_PROP_POS_MSEC, VIDEO_START_SECONDS*1000)
                else:
                    if cap is not None:
                        cap.release()
                    cap = None
                paused = False
            if kind == 'video' and cap is not None and not paused:
                ok, new_frame = cap.read()
                if not ok:
                    cap.set(cv2.CAP_PROP_POS_MSEC, VIDEO_START_SECONDS*1000)
                    ok, new_frame = cap.read()
                if ok:
                    frame = new_frame
            cv2.imshow(window, render(idx, results, source, cap, frame, paused))
            key = cv2.waitKeyEx(30 if kind == 'video' and not paused else 55)
            if key in (27, ord('q'), ord('Q')):
                break
            if key in (32, 2555904, 83, ord('n'), ord('N')):
                idx = min(idx+1, len(SLIDES)-1)
            elif key in (2424832, 81, ord('b'), ord('B')):
                idx = max(idx-1, 0)
            elif key in (ord('p'), ord('P')) and kind == 'video':
                paused = not paused
            elif key in (ord('r'), ord('R')):
                if cap is not None:
                    cap.release()
                    cap = None
                replay_optional(window)
                cv2.namedWindow(window, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(window, W, H)
                frame = None
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
