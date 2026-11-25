"""Draw the report's charts from the ESC-50 evaluation.

Usage: python scripts/make_figures.py [path/to/ESC-50]

Needs the per-frame cache written by evaluate_app_task.py (data/esc50_frames.npz)
and the ESC-50 audio for the example clip. Recomputes the app-task results,
checks they match docs/evaluation/app-task-results.json, and writes PNG files
to docs/figures/.
"""

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "figures"
RESULTS = ROOT / "docs" / "evaluation" / "app-task-results.json"

# Colours: two categorical slots checked for colour-blind separation, a one-hue
# blue ramp for magnitudes, and neutral ink and grid colours.
LABELS_COLOUR, DETECTOR_COLOUR = "#2a78d6", "#eb6834"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
RAMP = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
        "font.size": 9,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": INK2,
        "xtick.labelcolor": INK2,
        "text.color": INK,
        "figure.dpi": 100,
        "savefig.dpi": 220,
    }
)

DISPLAY = {"clicking": "Clicking", "typing": "Typing", "chewing": "Chewing",
           "banging": "Banging", "alarms": "Alarms"}
ROWS = {"mouse_click": "Mouse click", "clock_tick": "Clock tick",
        "keyboard_typing": "Keyboard typing", "door_wood_knock": "Door knock",
        "clock_alarm": "Clock alarm"}
RESPONSES = ["Nothing", "Clicking", "Typing", "Banging", "Alarms", "Chewing", "2 or more"]


def pct(value, decimals=0):
    """A percentage rounded half up, so 22.5% shows as 23% as in the report."""
    scaled = np.floor(value * 100 * 10**decimals + 0.5 + 1e-9) / 10**decimals
    return f"{scaled:.{decimals}f}%"


def load_task_module():
    spec = importlib.util.spec_from_file_location(
        "evaluate_app_task", ROOT / "scripts" / "evaluate_app_task.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rounded_hbars(ax, ys, values, height, colours):
    """Horizontal bars, 4 px rounded at the data end and square at the baseline."""
    ax.figure.canvas.draw()
    box = ax.get_window_extent()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    per_px_x, per_px_y = (x1 - x0) / box.width, abs(y1 - y0) / box.height
    radius = 4 * per_px_x
    for y, value, colour in zip(ys, values, colours):
        if value <= 0:
            continue
        r = min(radius, value / 2)
        ax.add_patch(FancyBboxPatch(
            (0, y - height / 2), value, height, boxstyle=f"round,pad=0,rounding_size={r}",
            mutation_aspect=per_px_y / per_px_x, linewidth=0, facecolor=colour,
        ))
        ax.add_patch(Rectangle((0, y - height / 2), r, height, linewidth=0, facecolor=colour))


def percent_axis(ax, label=None):
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="both", length=0)
    if label:
        ax.set_xlabel(label)


def legend(fig, anchor_y=1.0):
    handles = [Patch(facecolor=LABELS_COLOUR, label="YAMNet labels"),
               Patch(facecolor=DETECTOR_COLOUR, label="Trained detector")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, anchor_y), ncol=2,
               frameon=False, handlelength=1.0, handleheight=1.0, columnspacing=1.6)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)
    print(f"Wrote docs/figures/{name}")


def figure_arms(arms):
    names = [
        ("A labels, default thresholds", "Labels, shipped thresholds", LABELS_COLOUR),
        ("A labels, tuned thresholds", "Labels, tuned thresholds", LABELS_COLOUR),
        ("B-closed trained, targets only", "Detector, targets only", DETECTOR_COLOUR),
        ("B-open trained, targets + other", "Detector, targets + other", DETECTOR_COLOUR),
    ]
    fig = plt.figure(figsize=(6.3, 2.3))
    fig.subplots_adjust(left=0.27, right=0.98, top=0.80, bottom=0.17, wspace=0.12)
    ys = np.arange(len(names))[::-1]
    for i, (key, title, fmt) in enumerate([
        ("mean_detection_rate", "Target clips detected", 0),
        ("false_alarm_rate", "Other clips with a false alarm", 1),
    ]):
        ax = fig.add_subplot(1, 2, i + 1)
        values = [arms[n][key] for n, _, _ in names]
        ax.set_ylim(-0.6, len(names) - 0.4)
        percent_axis(ax)
        rounded_hbars(ax, ys, values, 0.5, [c for _, _, c in names])
        for y, v in zip(ys, values):
            ax.text(v + 0.03, y, pct(v, fmt), va="center", color=INK2)
        ax.set_yticks(ys)
        ax.set_yticklabels([t for _, t, _ in names] if i == 0 else [])
        ax.set_title(title, loc="left", fontsize=9, color=INK, pad=4)
    legend(fig, anchor_y=1.04)
    save(fig, "app-task-by-approach.png")


def figure_categories(arms):
    labels = arms["A labels, default thresholds"]["detection_rate"]
    detector = arms["B-open trained, targets + other"]["detection_rate"]
    categories = ["clicking", "typing", "banging", "alarms"]
    fig = plt.figure(figsize=(6.3, 2.4))
    fig.subplots_adjust(left=0.14, right=0.98, top=0.86, bottom=0.16)
    ax = fig.add_subplot(1, 1, 1)
    ax.set_ylim(-0.6, len(categories) - 0.4)
    percent_axis(ax, "Target clips detected")
    height, offset = 0.34, 0.19
    ys = np.arange(len(categories))[::-1]
    rounded_hbars(ax, ys + offset, [labels[c] for c in categories], height,
                  [LABELS_COLOUR] * len(categories))
    rounded_hbars(ax, ys - offset, [detector[c] for c in categories], height,
                  [DETECTOR_COLOUR] * len(categories))
    for y, c in zip(ys, categories):
        ax.text(labels[c] + 0.015, y + offset, pct(labels[c]), va="center", color=INK2)
        ax.text(detector[c] + 0.015, y - offset, pct(detector[c]), va="center", color=INK2)
    ax.set_yticks(ys)
    ax.set_yticklabels([DISPLAY[c] for c in categories])
    legend(fig, anchor_y=1.02)
    save(fig, "detection-by-category.png")


def responses(triggered, category_ids):
    out = []
    for row in triggered:
        if row.sum() == 0:
            out.append("Nothing")
        elif row.sum() > 1:
            out.append("2 or more")
        else:
            out.append(DISPLAY[category_ids[int(np.argmax(row))]])
    return np.array(out)


def figure_confusion(task, data, labels, detector):
    targets = data["targets"]
    esc50 = task.ESC50_CATEGORIES
    row_masks = [targets == esc50.index(name) for name in ROWS]
    row_masks.append(~np.isin(targets, [esc50.index(name) for name in ROWS]))
    row_names = [f"{ROWS[n]} ({m.sum()})" for n, m in zip(ROWS, row_masks)]
    row_names.append(f"45 other classes ({row_masks[-1].sum():,})")
    correct = ["Clicking", "Clicking", "Typing", "Banging", "Alarms", "Nothing"]

    fig, axes = plt.subplots(2, 1, figsize=(6.3, 5.0))
    fig.subplots_adjust(left=0.25, right=0.98, top=0.95, bottom=0.04, hspace=0.42)
    for ax, (title, triggered) in zip(axes, [
        ("YAMNet labels (shipped thresholds)", labels),
        ("Trained detector (targets + other)", detector),
    ]):
        given = responses(triggered, task.CATEGORY_IDS)
        counts = np.array([[np.sum(given[m] == r) for r in RESPONSES] for m in row_masks])
        shares = counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(shares, cmap=RAMP, vmin=0, vmax=1, aspect="auto")
        for i in range(shares.shape[0]):
            for j in range(shares.shape[1]):
                if counts[i, j] == 0:
                    continue
                text = "<1%" if shares[i, j] < 0.005 else pct(shares[i, j])
                ax.text(j, i, text, ha="center", va="center", fontsize=8,
                        color="white" if shares[i, j] > 0.5 else INK)
            j = RESPONSES.index(correct[i])
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=INK,
                                   linewidth=1.2))
        ax.set_xticks(range(len(RESPONSES)))
        ax.set_xticklabels(RESPONSES)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(row_names)))
        ax.set_yticklabels(row_names)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(title, loc="left", fontsize=9, color=INK, pad=20)
    save(fig, "app-responses.png")


def log_mel(waveform, rate=16000):
    """A 64-band log-mel spectrogram like the one YAMNet computes (25 ms windows every 10 ms)."""
    window, hop, nfft = 400, 160, 512
    starts = hop * np.arange(1 + (len(waveform) - window) // hop)
    frames = waveform[starts[:, None] + np.arange(window)[None, :]] * np.hanning(window)
    magnitude = np.abs(np.fft.rfft(frames, nfft))
    mel = lambda f: 1127.0 * np.log1p(np.asarray(f) / 700.0)  # noqa: E731
    edges = np.linspace(mel(125.0), mel(7500.0), 66)
    bins = mel(np.linspace(0, rate / 2, nfft // 2 + 1))
    lower, centre, upper = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    weights = np.maximum(0, np.minimum((bins - lower) / (centre - lower),
                                       (upper - bins) / (upper - centre)))
    return np.log(magnitude @ weights.T + 0.001), len(waveform) / rate


def figure_rule(task, data, per_clip, dataset):
    from sensoryaware.audio import load_audio

    clips = task.load_metadata(dataset / "meta" / "esc50.csv")
    typing = task.CATEGORY_IDS.index("typing")
    target = task.ESC50_CATEGORIES.index("keyboard_typing")
    threshold, needed = task.CONFIG.min_score, task.MIN_FRAMES
    chosen = None
    for c in sorted(np.flatnonzero(data["targets"] == target), key=lambda c: clips[c].filename):
        trig = task.triggered_categories(per_clip[c], threshold, needed)
        counted = int(np.sum(per_clip[c][:, typing] >= threshold))
        if trig[typing] and trig.sum() == 1 and 5 <= counted <= len(per_clip[c]) - 2:
            chosen = c
            break
    if chosen is None:
        raise SystemExit("No suitable typing clip found")
    clip = clips[chosen]
    scores = per_clip[chosen][:, typing]
    counted = scores >= threshold
    spectrogram, seconds = log_mel(load_audio(dataset / "audio" / clip.filename))
    times = 0.48 * np.arange(len(scores)) + 0.48

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.3, 3.4), sharex=True,
                                      gridspec_kw={"height_ratios": [1, 1.1]})
    fig.subplots_adjust(left=0.1, right=0.98, top=0.97, bottom=0.13, hspace=0.12)
    top.imshow(spectrogram.T, origin="lower", aspect="auto", cmap=RAMP,
               extent=[0, seconds, 0, 64])
    top.set_ylabel("Mel band")
    top.set_yticks([0, 32, 64])
    top.tick_params(length=0)
    for spine in top.spines.values():
        spine.set_visible(True)
        spine.set_color(AXIS)

    bottom.axhline(threshold, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    bottom.text(seconds, threshold + 0.03, f"threshold {threshold:g}", ha="right",
                color=INK2, fontsize=8)
    bottom.plot(times, scores, color=LABELS_COLOUR, linewidth=1.5, zorder=2)
    bottom.plot(times[counted], scores[counted], "o", color=LABELS_COLOUR, markersize=6,
                markeredgecolor="white", markeredgewidth=1.5, zorder=3)
    bottom.plot(times[~counted], scores[~counted], "o", color="white", markersize=6,
                markeredgecolor=LABELS_COLOUR, markeredgewidth=1.5, zorder=3)
    bottom.set_ylim(0, 1.05)
    bottom.set_xlim(0, seconds)
    bottom.set_ylabel("Typing score")
    bottom.set_xlabel("Time (seconds)")
    bottom.grid(axis="y", color=GRID, linewidth=0.8)
    bottom.set_axisbelow(True)
    bottom.tick_params(length=0)
    bottom.text(0.985, 0.5, f"{counted.sum()} of {len(scores)} frames reach the threshold.\n"
                f"{needed} are needed, so Typing triggers.", color=INK2, va="center",
                ha="right", transform=bottom.transAxes)
    handles = [Line2D([], [], marker="o", linestyle="", color=LABELS_COLOUR,
                      markeredgecolor="white", markersize=6, label="frame counts"),
               Line2D([], [], marker="o", linestyle="", color="white",
                      markeredgecolor=LABELS_COLOUR, markersize=6, label="frame does not count")]
    bottom.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 0.98),
                  frameon=False, fontsize=8)
    save(fig, "decision-rule-example.png")
    return clip.filename


def main():
    dataset = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "ESC-50"
    task = load_task_module()
    data = dict(np.load(task.CACHE))
    class_names = tuple(str(n) for n in data["class_names"])
    expected = task.expected_categories(data["targets"])
    per_clip = [
        task.category_frame_scores(data["scores"][data["clip_index"] == c], class_names,
                                   task.CONFIG.categories)
        for c in range(len(expected))
    ]
    labels = np.array([task.triggered_categories(s, task.CONFIG.min_score, task.MIN_FRAMES)
                       for s in per_clip])
    print("Training the detector on four folds at a time...")
    detector = task.arm_trained(data, expected, data["folds"], open_set=True)

    # The charts must show exactly the published results.
    published = json.loads(RESULTS.read_text())["arms"]
    for name, triggered in [("A labels, default thresholds", labels),
                            ("B-open trained, targets + other", detector)]:
        mine = task.detection_summary(triggered, expected, task.CATEGORY_IDS)
        for key in ("mean_detection_rate", "false_alarm_rate", "wrong_category_rate"):
            assert np.isclose(mine[key], published[name][key]), (name, key)
    print("Recomputed results match docs/evaluation/app-task-results.json.")

    figure_arms(published)
    figure_categories(published)
    figure_confusion(task, data, labels, detector)
    print(f"Example clip: {figure_rule(task, data, per_clip, dataset)}")


if __name__ == "__main__":
    main()
