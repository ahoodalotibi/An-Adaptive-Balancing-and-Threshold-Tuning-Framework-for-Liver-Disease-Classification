"""Charts: interactive Altair versions for the app, matplotlib PNGs for the PDF report.

Colour roles (diverging pair for SHAP polarity, status red for the High-risk zone):
    increases risk  -> red   #dc3c3d     decreases risk -> blue  #257de0
    Low-risk zone   -> neutral gray       High-risk zone -> light tint of status red
Signs (+/-) and text labels are always shown, so colour never carries meaning alone.
"""

from __future__ import annotations

import io

import altair as alt
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

RED = "#dc3c3d"
BLUE = "#257de0"
NEUTRAL = "#d9d9d9"
HIGH_ZONE = "#f6c9c9"
TEXT = "#191919"
TEXT_2 = "#666666"
MID = "#8a8a8a"  # rules/markers in the app: readable on light and dark themes


# ------------------------------------------------------------------ SHAP data
def shap_frame(contributions: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(contributions)
    df["direction"] = df["shap"].apply(lambda v: "Increases risk" if v > 0 else "Decreases risk")
    df["label"] = df["shap"].map(lambda v: f"{v:+.3f}")
    df["value_fmt"] = df["value"].map(lambda v: f"{v:,.4g}")
    df["abs"] = df["shap"].abs()
    return df.sort_values("abs", ascending=False).reset_index(drop=True)


def shap_chart(contributions: list[dict]) -> alt.Chart:
    df = shap_frame(contributions)
    order = df["display_name"].tolist()
    lim = max(0.05, float(df["abs"].max()) * 1.35)
    base = alt.Chart(df).encode(
        y=alt.Y("display_name:N", sort=order, title=None, axis=alt.Axis(labelLimit=320)),
        x=alt.X("shap:Q", title="Contribution to the risk score", scale=alt.Scale(domain=[-lim, lim]),
                axis=alt.Axis(format="+.2f", grid=True, gridOpacity=0.4)),
        tooltip=[alt.Tooltip("display_name:N", title="Feature"), alt.Tooltip("value_fmt:N", title="Value used"),
                 alt.Tooltip("label:N", title="SHAP contribution"), alt.Tooltip("direction:N", title="Effect")],
    )
    bars = base.mark_bar(cornerRadiusEnd=4, height=22).encode(
        color=alt.Color("direction:N", scale=alt.Scale(domain=["Increases risk", "Decreases risk"], range=[RED, BLUE]),
                        legend=alt.Legend(title=None, orient="top")),
    )
    pos = base.transform_filter("datum.shap > 0").mark_text(align="left", dx=5).encode(text="label:N")
    neg = base.transform_filter("datum.shap <= 0").mark_text(align="right", dx=-5).encode(text="label:N")
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=MID).encode(x="x:Q")
    return (bars + pos + neg + zero).properties(height=48 * len(df) + 30)


def shap_png(contributions: list[dict], base_value: float, score: float) -> bytes:
    df = shap_frame(contributions).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 0.55 * len(df) + 1.3), dpi=200)
    colors = [RED if v > 0 else BLUE for v in df["shap"]]
    ax.barh(df["display_name"], df["shap"], color=colors, height=0.55)
    lim = max(0.05, float(df["abs"].max()) * 1.4)
    ax.set_xlim(-lim, lim)
    for i, v in enumerate(df["shap"]):
        ax.text(v + (lim * 0.02 if v > 0 else -lim * 0.02), i, f"{v:+.3f}", va="center",
                ha="left" if v > 0 else "right", fontsize=8, color=TEXT)
    ax.axvline(0, color=TEXT_2, linewidth=0.8)
    ax.set_xlabel("Contribution to the risk score (red = increases, blue = decreases)", fontsize=8, color=TEXT_2)
    ax.set_title(f"Average score of the reference sample {base_value:.3f}  →  this patient {score:.3f}", fontsize=9, color=TEXT)
    ax.tick_params(labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


# --------------------------------------------------------------- risk gauge
def gauge_chart(score: float, threshold: float, low_label: str, high_label: str) -> alt.Chart:
    low_zone, high_zone = f"{low_label} (score < {threshold:.2f})", f"{high_label} (score ≥ {threshold:.2f})"
    zones = pd.DataFrame([
        {"start": 0.0, "end": threshold, "zone": low_zone},
        {"start": threshold, "end": 1.0, "zone": high_zone},
    ])
    z = alt.Chart(zones).mark_bar(height=34).encode(
        x=alt.X("start:Q", scale=alt.Scale(domain=[0, 1]), title="Model risk score", axis=alt.Axis(format=".0%", values=[0, .2, .4, .6, .8, 1])),
        x2="end:Q",
        # Explicit domain: colour must follow the zone, not the alphabetical order of its name.
        color=alt.Color("zone:N", scale=alt.Scale(domain=[low_zone, high_zone], range=[NEUTRAL, HIGH_ZONE]),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=[alt.Tooltip("zone:N", title="Zone")],
    )
    thr_df = pd.DataFrame({"x": [threshold], "t": [f"Threshold {threshold:.2f}"]})
    thr = alt.Chart(thr_df).mark_rule(color=TEXT_2, strokeDash=[5, 3], strokeWidth=2.5, size=2.5).encode(
        x="x:Q", tooltip=alt.Tooltip("t:N", title=""))
    thr_label = alt.Chart(thr_df).mark_text(yOffset=30, fontSize=11, color=MID).encode(x="x:Q", text="t:N")
    marker_df = pd.DataFrame({"x": [score], "t": [f"This patient: {score:.1%}"]})
    marker = alt.Chart(marker_df).mark_point(shape="triangle-down", size=260, filled=True, color=MID, yOffset=-24).encode(
        x="x:Q", tooltip=alt.Tooltip("t:N", title=""))
    label = alt.Chart(marker_df).mark_text(yOffset=-42, fontSize=13, fontWeight="bold").encode(x="x:Q", text="t:N")
    return (z + thr + thr_label + marker + label).properties(height=120)


def gauge_png(score: float, threshold: float, low_label: str, high_label: str) -> bytes:
    fig, ax = plt.subplots(figsize=(7.2, 1.35), dpi=200)
    ax.barh([0], [threshold], left=0, color=NEUTRAL, height=0.5)
    ax.barh([0], [1 - threshold], left=threshold, color=HIGH_ZONE, height=0.5)
    ax.text(threshold / 2, 0, low_label, ha="center", va="center", fontsize=8, color=TEXT)
    ax.text(threshold + (1 - threshold) / 2, 0, high_label, ha="center", va="center", fontsize=8, color=TEXT)
    ax.axvline(threshold, color=TEXT, linestyle="--", linewidth=1.2)
    ax.text(threshold + 0.01, -0.42, f"threshold {threshold:.2f}", ha="left", va="top", fontsize=7, color=TEXT_2)
    ax.plot([score], [0.42], marker="v", markersize=11, color=TEXT)
    ax.text(score, 0.62, f"{score:.1%}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=TEXT)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.75, 1.0)
    ax.set_yticks([])
    ax.set_xticks([0, .2, .4, .6, .8, 1])
    ax.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=7)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


# ------------------------------------------------------------- trend & counts
def trend_chart(history: pd.DataFrame) -> alt.Chart:
    """``history`` columns: created_at, risk_score, threshold, predicted_class, risk_level, model_version."""
    h = history.copy()
    h["score_pct"] = h["risk_score"].map(lambda v: f"{v:.1%}")
    span_days = (h["created_at"].max() - h["created_at"].min()).days if len(h) > 1 else 0
    fmt = "%d %b %Y" if span_days >= 2 else "%d %b %Y %H:%M"
    base = alt.Chart(h).encode(
        x=alt.X("created_at:T", title="Assessment date (UTC)",
                axis=alt.Axis(format=fmt, labelAngle=-30, tickCount=6)),
        y=alt.Y("risk_score:Q", title="Model risk score", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
    )
    tooltip = [alt.Tooltip("created_at:T", title="Date", format="%Y-%m-%d %H:%M"), alt.Tooltip("score_pct:N", title="Score"),
               alt.Tooltip("predicted_class:N", title="Class"), alt.Tooltip("risk_level:N", title="Risk level"),
               alt.Tooltip("model_version:N", title="Model")]
    line = base.mark_line(color=BLUE, strokeWidth=2)
    pts = base.mark_point(color=BLUE, filled=True, size=90, stroke="white", strokeWidth=2).encode(tooltip=tooltip)
    thr = alt.Chart(h).mark_rule(color=MID, strokeDash=[4, 3]).encode(
        y="threshold:Q", tooltip=alt.Tooltip("threshold:Q", title="Threshold", format=".2f"))
    return (thr + line + pts).properties(height=280)


def count_bars(counts: dict, title: str) -> alt.Chart:
    df = pd.DataFrame({"category": list(counts.keys()), "count": list(counts.values())})
    base = alt.Chart(df).encode(
        y=alt.Y("category:N", title=None, sort="-x"),
        x=alt.X("count:Q", title=title, axis=alt.Axis(tickMinStep=1)),
        tooltip=[alt.Tooltip("category:N", title=""), alt.Tooltip("count:Q", title="Assessments")],
    )
    return (base.mark_bar(color=BLUE, cornerRadiusEnd=4, height=26) +
            base.mark_text(align="left", dx=5).encode(text="count:Q")).properties(height=60 * max(1, len(df)) + 20)
