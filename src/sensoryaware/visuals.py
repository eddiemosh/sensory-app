"""Data and charts for "Sound over time" and "Your session".

The data functions turn predictions, a configuration and the session's
recording summaries into tidy pandas tables; the chart functions turn those
tables into Altair charts. Nothing here imports Streamlit, so all of it can be
tested without running the app; app.py only places the charts on the page.

A category's score in a frame is the score the rule uses: the highest of its
labels present in the predictions (YAMNet labels, or the trained detector's).
"""

import json
from collections import Counter
from dataclasses import dataclass

import altair as alt
import numpy as np
import pandas as pd

from sensoryaware.config import DEFAULT_CONFIG, ESCALATION_ORDER
from sensoryaware.decision import Decision, EngineConfig
from sensoryaware.predictions import FramePredictions

FRAME_SECONDS = 0.48  # YAMNet scores one frame every 0.48 s

# Categorical colours in a fixed order, one set per theme (validated for
# colour-vision deficiency against Streamlit's light and dark backgrounds).
# A category keeps its colour when others are deselected.
SERIES = {
    "light": ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"),
    "dark": ("#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767"),
}
INK = {  # single-series lines, and reference lines with their labels
    "light": {"series": "#52514e", "reference": "#898781", "surface": "#ffffff"},
    "dark": {"series": "#c3c2b7", "reference": "#898781", "surface": "#0e1117"},
}
CATEGORY_ORDER = tuple(category.name for category in DEFAULT_CONFIG.categories)
NO_INTERVENTION = "No intervention"


def _mode(dark: bool) -> str:
    return "dark" if dark else "light"


def frame_seconds(num_frames: int) -> np.ndarray:
    """Start time of each frame, in seconds."""
    return np.arange(num_frames) * FRAME_SECONDS


# --- Sound over time --------------------------------------------------------


def category_scores(predictions: FramePredictions, config: EngineConfig) -> pd.DataFrame:
    """One row per selected category per frame: its score, its threshold, and
    whether the frame counted towards the rule (score at or above the
    threshold and, for a category with a loudness minimum, loud enough).

    Categories with none of their labels in the predictions are left out, as
    the rule cannot score them.
    """
    indices = {name: i for i, name in enumerate(predictions.class_names)}
    seconds = frame_seconds(predictions.num_frames)
    tables = []
    for category in config.categories:
        columns = [indices[label] for label in category.labels if label in indices]
        if not columns or predictions.num_frames == 0:
            continue
        score = predictions.scores[:, columns].max(axis=1).astype(float)
        threshold = config.score_threshold(category)
        counted = score >= threshold
        if category.min_level_db is not None:
            if predictions.levels_db is None:
                counted[:] = False
            else:
                counted &= predictions.levels_db >= category.min_level_db
        tables.append(
            pd.DataFrame(
                {
                    "seconds": seconds,
                    "category": category.name,
                    "score": score,
                    "threshold": threshold,
                    "counted": counted,
                }
            )
        )
    if not tables:
        return pd.DataFrame(columns=["seconds", "category", "score", "threshold", "counted"])
    return pd.concat(tables, ignore_index=True)


def threshold_lines(scores: pd.DataFrame) -> pd.DataFrame:
    """One reference line per distinct threshold. The threshold most categories
    share is labelled plainly; any other names its categories."""
    by_threshold = (
        scores.drop_duplicates("category").groupby("threshold", sort=False)["category"].apply(list)
    )
    if by_threshold.empty:
        return pd.DataFrame(columns=["threshold", "label"])
    common = max(by_threshold.index, key=lambda t: len(by_threshold[t]))
    rows = [
        {
            "threshold": float(threshold),
            "label": f"Threshold {threshold:.2f}"
            if threshold == common
            else f"{', '.join(names)} threshold {threshold:.2f}",
        }
        for threshold, names in by_threshold.items()
    ]
    return pd.DataFrame(rows)


def frame_levels(predictions: FramePredictions) -> pd.DataFrame:
    """Loudness of each frame in dBFS; empty when it was not measured."""
    if predictions.levels_db is None:
        return pd.DataFrame(columns=["seconds", "level_db"])
    return pd.DataFrame(
        {
            "seconds": frame_seconds(predictions.num_frames),
            "level_db": predictions.levels_db.astype(float),
        }
    )


def loudness_minimums(config: EngineConfig) -> pd.DataFrame:
    """The loudness minimum of each selected category that has one (loud speech)."""
    rows = [
        {"level_db": category.min_level_db, "label": f"{category.name} minimum {category.min_level_db:.0f} dBFS"}
        for category in config.categories
        if category.min_level_db is not None
    ]
    return pd.DataFrame(rows, columns=["level_db", "label"])


def _seconds_axis(seconds: pd.Series) -> alt.X:
    end = max(float(seconds.max()), FRAME_SECONDS) if len(seconds) else FRAME_SECONDS
    return alt.X("seconds:Q", title="Seconds into the clip", scale=alt.Scale(domain=[0, end], nice=False))


def _category_colours(names, dark: bool):
    order = list(CATEGORY_ORDER) + sorted(set(names) - set(CATEGORY_ORDER))
    domain = [name for name in order if name in set(names)]
    palette = SERIES[_mode(dark)]
    colours = [
        palette[order.index(name)] if order.index(name) < len(palette) else INK[_mode(dark)]["reference"]
        for name in domain
    ]
    return domain, colours


def _reference(data: pd.DataFrame, field: str, ink: dict) -> alt.LayerChart:
    rule = alt.Chart(data).mark_rule(strokeDash=[4, 4], strokeWidth=1, color=ink["reference"])
    text = alt.Chart(data).mark_text(
        align="left", baseline="bottom", dx=4, dy=-3, fontSize=11, color=ink["reference"]
    )
    return rule.encode(y=f"{field}:Q") + text.encode(y=f"{field}:Q", x=alt.value(0), text="label:N")


def score_chart(scores: pd.DataFrame, dark: bool = False) -> alt.LayerChart:
    """Each category's score per frame as a line; a dot marks every frame that
    counted towards the rule; dashed lines show the thresholds."""
    ink = INK[_mode(dark)]
    domain, colours = _category_colours(scores["category"].unique(), dark)
    base = alt.Chart(scores).encode(
        x=_seconds_axis(scores["seconds"]),
        y=alt.Y("score:Q", title="Score", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color(
            "category:N",
            title="Sound",
            scale=alt.Scale(domain=domain, range=colours),
            legend=alt.Legend(orient="bottom", columns=3, symbolType="stroke"),
        ),
    )
    lines = base.mark_line(strokeWidth=2)
    counted = base.transform_filter("datum.counted").mark_circle(
        size=64, opacity=1, stroke=ink["surface"], strokeWidth=1.5
    )
    hover = base.transform_calculate(counts="datum.counted ? 'Yes' : 'No'").mark_circle(
        size=250, opacity=0
    ).encode(
        tooltip=[
            alt.Tooltip("category:N", title="Sound"),
            alt.Tooltip("seconds:Q", title="Seconds", format=".2f"),
            alt.Tooltip("score:Q", title="Score", format=".2f"),
            alt.Tooltip("counts:N", title="Counted"),
        ]
    )
    reference = _reference(threshold_lines(scores), "threshold", ink)
    return (reference + lines + counted + hover).properties(height=380)


def loudness_chart(levels: pd.DataFrame, minimums: pd.DataFrame, dark: bool = False) -> alt.LayerChart:
    """Loudness per frame in dBFS, with any loudness minimum as a dashed line."""
    ink = INK[_mode(dark)]
    lowest = min([levels["level_db"].min(), *minimums["level_db"]])
    floor = max(10 * np.floor((lowest - 5) / 10), -100.0)
    base = alt.Chart(levels).encode(
        x=_seconds_axis(levels["seconds"]),
        y=alt.Y("level_db:Q", title="Loudness (dBFS)", scale=alt.Scale(domain=[floor, 0])),
    )
    line = base.mark_line(strokeWidth=2, color=ink["series"], clip=True)
    hover = base.mark_circle(size=250, opacity=0).encode(
        tooltip=[
            alt.Tooltip("seconds:Q", title="Seconds", format=".2f"),
            alt.Tooltip("level_db:Q", title="Loudness (dBFS)", format=".1f"),
        ]
    )
    layers = [line, hover]
    if not minimums.empty:
        layers.insert(0, _reference(minimums, "level_db", ink))
    return alt.layer(*layers).properties(height=230)


# --- Your session -----------------------------------------------------------


@dataclass(frozen=True)
class RecordingSummary:
    """What the app keeps about one analysed recording or live period: derived
    values only, never audio."""

    intervention_id: str | None
    triggered: tuple[str, ...]
    median_level_db: float | None


def summarise_recording(decision: Decision, predictions: FramePredictions) -> RecordingSummary:
    level = None
    if predictions.levels_db is not None and predictions.num_frames:
        level = round(float(np.median(predictions.levels_db)), 1)
    return RecordingSummary(
        decision.intervention.id if decision.intervention else None,
        tuple(decision.triggered_categories),
        level,
    )


def strength(intervention_id: str | None) -> int:
    """0 for no intervention, then 1, 2, 3 in ESCALATION_ORDER."""
    return 0 if intervention_id is None else ESCALATION_ORDER.index(intervention_id) + 1


def _name(intervention_id: str | None, config: EngineConfig) -> str:
    return NO_INTERVENTION if intervention_id is None else config.intervention(intervention_id).name


def strength_names(config: EngineConfig) -> list[str]:
    """Names of the strength levels, weakest first."""
    return [NO_INTERVENTION] + [config.intervention(i).name for i in ESCALATION_ORDER]


def session_history(summaries, config: EngineConfig) -> pd.DataFrame:
    """One row per recording or live period, in the order analysed."""
    rows = [
        {
            "number": number,
            "strength": strength(summary.intervention_id),
            "recommendation": _name(summary.intervention_id, config),
            "sounds": ", ".join(summary.triggered) or "None",
            "median_level": "Not measured"
            if summary.median_level_db is None
            else f"{summary.median_level_db:.0f} dBFS",
        }
        for number, summary in enumerate(summaries, start=1)
    ]
    return pd.DataFrame(
        rows, columns=["number", "strength", "recommendation", "sounds", "median_level"]
    )


def recommendation_counts(summaries, config: EngineConfig) -> pd.DataFrame:
    """How often each recommendation came up, weakest first; only those that did."""
    counts = Counter(summary.intervention_id for summary in summaries)
    rows = [
        {"Recommendation": _name(i, config), "Times": counts[i]}
        for i in (None, *ESCALATION_ORDER)
        if counts[i]
    ]
    return pd.DataFrame(rows, columns=["Recommendation", "Times"])


def category_counts(summaries) -> pd.DataFrame:
    """In how many recordings each category met the rule, most first."""
    counts = Counter(name for summary in summaries for name in summary.triggered)
    rows = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return pd.DataFrame(rows, columns=["Sound", "Recordings where it met the rule"])


def strength_chart(history: pd.DataFrame, config: EngineConfig, dark: bool = False) -> alt.LayerChart:
    """Recommendation strength across the session's recordings, in order."""
    ink = INK[_mode(dark)]
    names = json.dumps(strength_names(config))
    base = alt.Chart(history).encode(
        x=alt.X("number:O", title="Recording or live period, in order", axis=alt.Axis(labelAngle=0)),
        y=alt.Y(
            "strength:Q",
            title=None,
            scale=alt.Scale(domain=[0, len(ESCALATION_ORDER)]),
            axis=alt.Axis(
                values=list(range(len(ESCALATION_ORDER) + 1)),
                labelExpr=f"{names}[datum.value]",
                labelLimit=200,
            ),
        ),
    )
    line = base.mark_line(strokeWidth=2, color=ink["series"])
    points = base.mark_circle(
        size=64, opacity=1, color=ink["series"], stroke=ink["surface"], strokeWidth=1.5
    )
    hover = base.mark_circle(size=250, opacity=0).encode(
        tooltip=[
            alt.Tooltip("number:O", title="Number"),
            alt.Tooltip("recommendation:N", title="Recommendation"),
            alt.Tooltip("sounds:N", title="Sounds that met the rule"),
            alt.Tooltip("median_level:N", title="Median loudness"),
        ]
    )
    return (line + points + hover).properties(height=260)
