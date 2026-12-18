"""FailureRadar — Single-screen Grafana/Tremor-inspired light monitoring replay for C-MAPSS FD001."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

from src.data import add_warning_labels, load_fd001_dataset
from src.features import build_causal_features

ARTIFACTS_DIR = Path("artifacts")
BUNDLE_PATH = ARTIFACTS_DIR / "model_bundle.joblib"
REPORT_PATH = ARTIFACTS_DIR / "evaluation_report.json"

DEFAULT_ENGINE_ID = 42
DEFAULT_REPLAY_CYCLE = 150

SENSOR_META: dict[str, tuple[str, str]] = {
    "sensor_2": ("LPC outlet temperature", "°R"),
    "sensor_3": ("HPC outlet temperature", "°R"),
    "sensor_4": ("LPT outlet temperature", "°R"),
    "sensor_6": ("Bypass-duct pressure", "psia"),
    "sensor_7": ("HPC outlet total pressure", "psia"),
    "sensor_8": ("Physical fan speed", "rpm"),
    "sensor_9": ("Physical core speed", "rpm"),
    "sensor_11": ("HPC outlet static pressure", "psia"),
    "sensor_12": ("Fuel flow ratio", "pps/psi"),
    "sensor_13": ("Corrected fan speed", "rpm"),
    "sensor_14": ("Corrected core speed", "rpm"),
    "sensor_15": ("Bypass ratio", "ratio"),
    "sensor_17": ("Bleed enthalpy", "BTU/lbm"),
    "sensor_20": ("HPT coolant bleed", "lbm/s"),
    "sensor_21": ("LPT coolant bleed", "lbm/s"),
}


@st.cache_resource(max_entries=1)
def load_bundle() -> dict[str, Any]:
    if not BUNDLE_PATH.is_file():
        raise FileNotFoundError(
            f"Missing {BUNDLE_PATH}. Run `python -m src.train_eval` first."
        )
    return joblib.load(BUNDLE_PATH)


@st.cache_data(max_entries=1)
def load_report() -> dict[str, Any]:
    if not REPORT_PATH.is_file():
        raise FileNotFoundError(
            f"Missing {REPORT_PATH}. Run `python -m src.train_eval` first."
        )
    with REPORT_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_data(max_entries=1)
def prepare_holdout_replay_data() -> pd.DataFrame:
    """Compute causal features and risk scores for untouched holdout engines only."""
    bundle = load_bundle()
    dataset = load_fd001_dataset("data")
    train_raw_all: pd.DataFrame = dataset["train_df"]  # type: ignore[assignment]
    holdout_ids: list[int] = bundle["splits"]["holdout"]

    holdout_raw = train_raw_all[train_raw_all["engine_id"].isin(holdout_ids)].copy()
    holdout_labeled = add_warning_labels(
        holdout_raw, horizon_cycles=int(bundle["horizon_cycles"])
    )
    featured, _ = build_causal_features(holdout_labeled, bundle["active_sensors"])
    # Exclude the failure cycle itself from model scoring, matching training/eval rules
    non_failure = featured[~featured["is_failure_cycle"]].reset_index(drop=True)
    model = bundle["selected_model"]
    feature_cols = bundle["feature_cols"]
    non_failure["risk_score"] = model.predict_proba(non_failure[feature_cols])[:, 1]
    return non_failure


def format_sensor_option(sensor_col: str) -> str:
    label, unit = SENSOR_META.get(sensor_col, (sensor_col, "units"))
    num = sensor_col.replace("sensor_", "S")
    return f"{num} — {label} ({unit})"


def get_sensor_name_and_unit(sensor_col: str) -> tuple[str, str]:
    return SENSOR_META.get(sensor_col, (sensor_col, "units"))


def build_stacked_monitoring_option(
    plot_df: pd.DataFrame,
    sensor_col: str,
    threshold: float,
    selected_cycle: int,
    retrospective_mode: bool,
    failure_cycle: int,
    first_alert_cycle: int | None,
    x_min: int,
    x_max: int,
) -> dict[str, Any]:
    """Build a single ECharts spec with two stacked linked panels (risk + sensor)."""
    sensor_label, sensor_unit = get_sensor_name_and_unit(sensor_col)
    rm_col = f"{sensor_col}_rm15"

    source_df = pd.DataFrame(
        {
            "cycle": plot_df["cycle"].astype(int),
            "risk_score": plot_df["risk_score"].astype(float).round(4),
            "sensor_raw": plot_df[sensor_col].astype(float).round(4),
            "sensor_rm15": (
                plot_df[rm_col].astype(float).round(4)
                if rm_col in plot_df.columns
                else plot_df[sensor_col].astype(float).round(4)
            ),
        }
    )

    risk_name = "Risk score"
    raw_name = f"{sensor_col} raw ({sensor_unit})"
    rm_name = f"{sensor_col} 15-cyc mean ({sensor_unit})"

    risk_mark_lines: list[dict[str, Any]] = [
        {
            "yAxis": float(threshold),
            "name": "Alert threshold",
            "lineStyle": {"type": "dashed", "width": 1.5, "color": "#DC2626"},
            "label": {
                "formatter": f"Threshold {threshold:.3f}",
                "position": "insideStartTop",
                "color": "#B91C1C",
                "fontSize": 11,
            },
        },
        {
            "xAxis": int(selected_cycle),
            "name": "Replay cursor",
            "lineStyle": {"type": "dotted", "width": 1.5, "color": "#334155"},
            "label": {
                "formatter": f"Cursor {selected_cycle}",
                "position": "insideStartBottom",
                "color": "#334155",
                "fontSize": 11,
            },
        },
    ]

    sensor_mark_lines: list[dict[str, Any]] = [
        {
            "xAxis": int(selected_cycle),
            "name": "Replay cursor",
            "lineStyle": {"type": "dotted", "width": 1.5, "color": "#334155"},
            "label": {"show": False},
        }
    ]

    risk_mark_areas: list[list[dict[str, Any]]] = []
    if retrospective_mode:
        warn_start = max(x_min, failure_cycle - 20)
        warn_end = max(warn_start, failure_cycle - 1)
        if warn_end >= x_min and warn_start <= x_max:
            risk_mark_areas.append(
                [
                    {"name": "1-20 cyc warning window", "xAxis": int(warn_start)},
                    {"xAxis": int(min(warn_end, x_max))},
                ]
            )
        if x_min <= failure_cycle <= x_max:
            risk_mark_lines.append(
                {
                    "xAxis": int(failure_cycle),
                    "name": "Simulated failure",
                    "lineStyle": {"type": "solid", "width": 2, "color": "#DC2626"},
                    "label": {
                        "formatter": f"Failure {failure_cycle}",
                        "position": "insideEndTop",
                        "color": "#B91C1C",
                        "fontSize": 11,
                    },
                }
            )
            sensor_mark_lines.append(
                {
                    "xAxis": int(failure_cycle),
                    "name": "Simulated failure",
                    "lineStyle": {"type": "solid", "width": 2, "color": "#DC2626"},
                    "label": {"show": False},
                }
            )

    risk_series: dict[str, Any] = {
        "type": "line",
        "name": risk_name,
        "xAxisIndex": 0,
        "yAxisIndex": 0,
        "showSymbol": False,
        "lineStyle": {"width": 2, "color": "#2563EB"},
        "itemStyle": {"color": "#2563EB"},
        "areaStyle": {"color": "#2563EB", "opacity": 0.06},
        "encode": {"x": "cycle", "y": "risk_score", "tooltip": ["risk_score"]},
        "markLine": {"silent": True, "symbol": "none", "data": risk_mark_lines},
    }
    if risk_mark_areas:
        risk_series["markArea"] = {
            "silent": True,
            "itemStyle": {"color": "#EF4444", "opacity": 0.09},
            "label": {"show": False},
            "data": risk_mark_areas,
        }

    series: list[dict[str, Any]] = [
        risk_series,
        {
            "type": "line",
            "name": raw_name,
            "xAxisIndex": 1,
            "yAxisIndex": 1,
            "showSymbol": False,
            "lineStyle": {"width": 1.2, "color": "#94A3B8"},
            "itemStyle": {"color": "#94A3B8"},
            "encode": {"x": "cycle", "y": "sensor_raw", "tooltip": ["sensor_raw"]},
            "markLine": {"silent": True, "symbol": "none", "data": sensor_mark_lines},
        },
        {
            "type": "line",
            "name": rm_name,
            "xAxisIndex": 1,
            "yAxisIndex": 1,
            "showSymbol": False,
            "lineStyle": {"width": 2.2, "color": "#0F766E"},
            "itemStyle": {"color": "#0F766E"},
            "encode": {"x": "cycle", "y": "sensor_rm15", "tooltip": ["sensor_rm15"]},
        },
    ]

    # Plot distinct alert point when first alert is within the visible range
    visible_max = int(source_df["cycle"].max())
    if first_alert_cycle is not None and x_min <= first_alert_cycle <= min(x_max, visible_max):
        alert_row = source_df[source_df["cycle"] == first_alert_cycle]
        if not alert_row.empty:
            alert_y = float(alert_row["risk_score"].iloc[0])
            series.append(
                {
                    "type": "scatter",
                    "name": f"First alert (cycle {first_alert_cycle})",
                    "xAxisIndex": 0,
                    "yAxisIndex": 0,
                    "symbolSize": 10,
                    "itemStyle": {
                        "color": "#DC2626",
                        "borderColor": "#FFFFFF",
                        "borderWidth": 2,
                    },
                    "label": {
                        "show": True,
                        "position": "left",
                        "distance": 8,
                        "formatter": f"Alert cyc {first_alert_cycle} ({alert_y:.3f})",
                        "color": "#991B1B",
                        "backgroundColor": "#FEF2F2",
                        "borderColor": "#FECACA",
                        "borderWidth": 1,
                        "borderRadius": 4,
                        "padding": [2, 6],
                        "fontSize": 11,
                    },
                    "data": [[int(first_alert_cycle), alert_y]],
                    "tooltip": {"show": False},
                    "z": 10,
                }
            )

    split_line_style = {"lineStyle": {"color": "#E2E8F0", "type": "dashed"}}

    return {
        "animation": False,
        "title": [
            {
                "text": "Failure risk score (0–1)",
                "left": 56,
                "top": 24,
                "textStyle": {"fontSize": 12.5, "fontWeight": 600, "color": "#0F172A"},
            },
            {
                "text": f"{sensor_col}: {sensor_label} ({sensor_unit})",
                "left": 56,
                "top": 208,
                "textStyle": {"fontSize": 12.5, "fontWeight": 600, "color": "#0F172A"},
            },
        ],
        "legend": {
            "type": "scroll",
            "top": 0,
            "left": 56,
            "right": 16,
            "itemWidth": 14,
            "itemHeight": 8,
            "textStyle": {"fontSize": 11, "color": "#475569"},
            "data": [risk_name, raw_name, rm_name],
        },
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "cross"},
            "confine": True,
        },
        "axisPointer": {
            "link": [{"xAxisIndex": "all"}],
            "lineStyle": {"color": "#64748B", "width": 1, "type": "dashed"},
        },
        "grid": [
            {"left": 60, "right": 24, "top": 48, "height": 134},
            {"left": 60, "right": 24, "top": 234, "height": 134},
        ],
        "dataset": {"source": source_df},
        "xAxis": [
            {
                "type": "value",
                "gridIndex": 0,
                "min": int(x_min),
                "max": int(max(x_min + 1, x_max)),
                "axisLabel": {"show": False},
                "axisTick": {"show": False},
                "axisLine": {"lineStyle": {"color": "#CBD5E1"}},
                "axisPointer": {"label": {"precision": 0}},
                "splitLine": split_line_style,
            },
            {
                "type": "value",
                "gridIndex": 1,
                "min": int(x_min),
                "max": int(max(x_min + 1, x_max)),
                "name": "Operating cycle",
                "nameLocation": "middle",
                "nameGap": 24,
                "nameTextStyle": {"fontSize": 11.5, "color": "#475569"},
                "axisLabel": {"fontSize": 11, "color": "#475569"},
                "axisLine": {"lineStyle": {"color": "#CBD5E1"}},
                "axisPointer": {"label": {"precision": 0}},
                "splitLine": split_line_style,
            },
        ],
        "yAxis": [
            {
                "type": "value",
                "gridIndex": 0,
                "min": 0.0,
                "max": 1.0,
                "interval": 0.25,
                "name": "Risk",
                "nameLocation": "middle",
                "nameGap": 38,
                "nameTextStyle": {"fontSize": 11, "color": "#475569"},
                "axisLabel": {"fontSize": 10.5, "color": "#475569"},
                "splitLine": split_line_style,
            },
            {
                "type": "value",
                "gridIndex": 1,
                "scale": True,
                "name": sensor_unit,
                "nameLocation": "middle",
                "nameGap": 42,
                "nameTextStyle": {"fontSize": 11, "color": "#475569"},
                "axisLabel": {"fontSize": 10.5, "color": "#475569"},
                "splitLine": split_line_style,
            },
        ],
        "series": series,
    }


st.set_page_config(
    page_title="FailureRadar — Simulation Engine Monitor",
    page_icon=":material/radar:",
    layout="wide",
)

bundle = load_bundle()
report = load_report()
holdout_df = prepare_holdout_replay_data()

holdout_engines = sorted(int(e) for e in holdout_df["engine_id"].unique())
active_sensors: list[str] = bundle["active_sensors"]
frozen_threshold = float(bundle["frozen_threshold"])
selected_model_name = str(bundle["selected_model_name"])

default_engine = DEFAULT_ENGINE_ID if DEFAULT_ENGINE_ID in holdout_engines else holdout_engines[0]
default_sensor = "sensor_11" if "sensor_11" in active_sensors else active_sensors[0]

st.session_state.setdefault("selected_engine", default_engine)
st.session_state.setdefault("selected_sensor", default_sensor)
st.session_state.setdefault("retrospective_mode", False)
st.session_state.setdefault("retro_zoom", "Full trajectory")


def _engine_bounds(engine_id: int) -> tuple[int, int]:
    sub = holdout_df[holdout_df["engine_id"] == engine_id]["cycle"]
    return int(sub.min()), int(sub.max())


def _on_engine_change() -> None:
    eid = int(st.session_state["selected_engine"])
    min_c, max_c = _engine_bounds(eid)
    st.session_state["cycle_slider"] = max(min_c, min(DEFAULT_REPLAY_CYCLE, max_c))
    st.session_state["retrospective_mode"] = False
    st.session_state["retro_zoom"] = "Full trajectory"


def _step_cycle(delta: int, min_c: int, max_c: int) -> None:
    cur = int(st.session_state.get("cycle_slider", DEFAULT_REPLAY_CYCLE))
    st.session_state["cycle_slider"] = max(min_c, min(cur + delta, max_c))


def _jump_to_first_alert(target_cycle: int) -> None:
    st.session_state["cycle_slider"] = int(target_cycle)


def _reset_replay(min_c: int, max_c: int) -> None:
    st.session_state["cycle_slider"] = max(min_c, min(DEFAULT_REPLAY_CYCLE, max_c))
    st.session_state["retrospective_mode"] = False
    st.session_state["retro_zoom"] = "Full trajectory"


selected_engine = int(st.session_state["selected_engine"])
engine_df = (
    holdout_df[holdout_df["engine_id"] == selected_engine]
    .sort_values("cycle", kind="mergesort")
    .reset_index(drop=True)
)
min_cycle = int(engine_df["cycle"].min())
max_replay_cycle = int(engine_df["cycle"].max())
actual_failure_cycle = int(engine_df["failure_cycle"].iloc[0])

default_cursor = max(min_cycle, min(DEFAULT_REPLAY_CYCLE, max_replay_cycle))
if "cycle_slider" not in st.session_state:
    st.session_state["cycle_slider"] = default_cursor
else:
    st.session_state["cycle_slider"] = max(
        min_cycle, min(int(st.session_state["cycle_slider"]), max_replay_cycle)
    )

crossed_all = engine_df[engine_df["risk_score"] >= frozen_threshold]
first_alert_for_engine = (
    int(crossed_all["cycle"].iloc[0]) if not crossed_all.empty else None
)

# Compact header
with st.container(horizontal=True, vertical_alignment="center"):
    st.title("FailureRadar", anchor=False)
    st.badge(
        "Simulation only · C-MAPSS FD001",
        icon=":material/science:",
        color="orange",
    )
    st.caption("Local AI-assisted prototype · Not for operational aircraft decisions")

# Replay control bar
with st.container(border=True):
    with st.container(horizontal=True, vertical_alignment="bottom"):
        st.selectbox(
            "Holdout engine",
            options=holdout_engines,
            format_func=lambda eid: f"Engine {eid}",
            key="selected_engine",
            on_change=_on_engine_change,
        )
        cur_cycle_val = int(st.session_state["cycle_slider"])
        st.button(
            "Previous",
            icon=":material/chevron_left:",
            key="btn_prev",
            disabled=cur_cycle_val <= min_cycle,
            on_click=_step_cycle,
            args=(-1, min_cycle, max_replay_cycle),
        )
        st.button(
            "Next",
            icon=":material/chevron_right:",
            key="btn_next",
            disabled=cur_cycle_val >= max_replay_cycle,
            on_click=_step_cycle,
            args=(1, min_cycle, max_replay_cycle),
        )
        st.button(
            "Jump to first alert",
            icon=":material/crisis_alert:",
            key="btn_jump_alert",
            disabled=first_alert_for_engine is None,
            on_click=_jump_to_first_alert,
            args=(first_alert_for_engine if first_alert_for_engine is not None else min_cycle,),
        )
        st.button(
            "Reset",
            icon=":material/restart_alt:",
            key="btn_reset",
            on_click=_reset_replay,
            args=(min_cycle, max_replay_cycle),
        )
        st.toggle(
            "Reveal simulated failure",
            key="retrospective_mode",
            help="Explicitly reveals the simulated failure cycle and 1–20 cycle warning window.",
        )
        with st.popover("Sensor & options", icon=":material/tune:"):
            st.selectbox(
                "Sensor trend channel",
                options=active_sensors,
                format_func=format_sensor_option,
                key="selected_sensor",
            )
            st.caption(
                f"Model: {selected_model_name} · Frozen threshold: {frozen_threshold:.3f}"
            )

    selected_cycle = st.slider(
        "Replay operating cycle (causal cutoff)",
        min_value=min_cycle,
        max_value=max_replay_cycle,
        key="cycle_slider",
    )

retrospective_mode = bool(st.session_state["retrospective_mode"])
selected_sensor = str(st.session_state["selected_sensor"])

# Strictly causal visibility: in live replay mode, slice to <= selected_cycle only
visible_df = engine_df[engine_df["cycle"] <= selected_cycle].copy()
current_row = visible_df.iloc[-1]
current_risk = float(current_row["risk_score"])
current_sensor_val = float(current_row[selected_sensor])
alert_active = current_risk >= frozen_threshold
crossed_so_far = visible_df[visible_df["risk_score"] >= frozen_threshold]
first_alert_so_far = (
    int(crossed_so_far["cycle"].iloc[0]) if not crossed_so_far.empty else None
)

# Prominent text-plus-icon status banner
if alert_active:
    st.error(
        f"Engine {selected_engine} · Cycle {selected_cycle} · Risk score {current_risk:.3f} "
        f"vs threshold {frozen_threshold:.3f}.",
        icon=":material/notifications_active:",
        title="ALERT — Failure risk threshold crossed",
    )
elif first_alert_so_far is not None:
    st.warning(
        f"Engine {selected_engine} · Cycle {selected_cycle} · Current risk {current_risk:.3f} "
        f"below threshold ({frozen_threshold:.3f}), after earlier crossing at cycle {first_alert_so_far}.",
        icon=":material/history:",
        title="WATCH — Prior alert crossing in replay window",
    )
else:
    st.success(
        f"Engine {selected_engine} · Cycle {selected_cycle} · Risk score {current_risk:.3f} "
        f"is below threshold {frozen_threshold:.3f}.",
        icon=":material/check_circle:",
        title="NORMAL — Within operating baseline",
    )

# Primary KPI strip (Engine, Cycle, Risk score, First alert)
first_alert_display = (
    f"Cycle {first_alert_so_far}"
    if first_alert_so_far is not None
    else (
        f"Cycle {first_alert_for_engine}"
        if retrospective_mode and first_alert_for_engine is not None
        else "None yet"
    )
)

with st.grid(4, min_column_width=155):
    st.metric(
        "Engine",
        f"Engine {selected_engine}",
        delta="Untouched holdout",
        delta_color="off",
        border=True,
        height="stretch",
    )
    st.metric(
        "Cycle",
        f"{selected_cycle}",
        delta=f"Causal cutoff ≤ {selected_cycle}",
        delta_color="off",
        border=True,
        height="stretch",
    )
    st.metric(
        "Risk score",
        f"{current_risk:.3f}",
        delta=f"{current_risk - frozen_threshold:+.3f} vs {frozen_threshold:.3f}",
        delta_color="inverse",
        border=True,
        height="stretch",
    )
    st.metric(
        "First alert",
        first_alert_display,
        delta=(
            f"Score {float(engine_df.loc[engine_df['cycle'] == first_alert_so_far, 'risk_score'].iloc[0]):.3f}"
            if first_alert_so_far is not None
            else (
                f"Score {float(engine_df.loc[engine_df['cycle'] == first_alert_for_engine, 'risk_score'].iloc[0]):.3f}"
                if retrospective_mode and first_alert_for_engine is not None
                else f"Threshold {frozen_threshold:.3f}"
            )
        ),
        delta_color="off",
        border=True,
        height="stretch",
    )

# Retrospective callout summary (only when Reveal simulated failure is ON)
zoom_start_default = max(min_cycle, actual_failure_cycle - 36)
zoom_label = f"Late-life ({zoom_start_default}–{actual_failure_cycle})"
if retrospective_mode:
    win_df = engine_df[engine_df["label"] == 1]
    pre_df = engine_df[engine_df["label"] == 0]
    win_alerts = win_df[win_df["risk_score"] >= frozen_threshold]
    pre_alerts = pre_df[pre_df["risk_score"] >= frozen_threshold]

    detected = not win_alerts.empty
    first_win_cycle = int(win_alerts["cycle"].iloc[0]) if detected else None
    lead_time = int(win_alerts["cycles_to_failure"].iloc[0]) if detected else None
    n_fp_cycles = int(len(pre_alerts))

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(
                f"**Retrospective summary — Engine {selected_engine}**  \n"
                + (
                    f":blue-badge[First alert: cycle {first_alert_for_engine}] "
                    if first_alert_for_engine is not None
                    else ":gray-badge[First alert: none] "
                )
                + f":red-badge[Simulated failure: cycle {actual_failure_cycle}] "
                + (
                    f":green-badge[Lead time: {lead_time} cycles early] "
                    if detected and lead_time is not None
                    else ":red-badge[Warning window missed] "
                )
                + ":orange-badge[Shaded band: 1–20 cyc warning window]"
            )
            st.segmented_control(
                "Retrospective range",
                options=["Full trajectory", zoom_label],
                default="Full trajectory",
                required=True,
                key="retro_zoom",
                label_visibility="collapsed",
            )
        if n_fp_cycles > 0:
            st.caption(
                f"Pre-window false-alert cycles (>20 cycles before failure): {n_fp_cycles} "
                f"(first window alert cycle: {first_win_cycle})."
            )

# Determine chart domain and source strictly respecting live vs retrospective mode
if retrospective_mode:
    use_zoom = st.session_state.get("retro_zoom") == zoom_label
    x_min = zoom_start_default if use_zoom else min_cycle
    x_max = actual_failure_cycle
    plot_source = engine_df[engine_df["cycle"] >= x_min].copy()
    visible_alert_cycle = first_alert_for_engine
else:
    x_min = min_cycle
    x_max = max(min_cycle + 1, selected_cycle)
    plot_source = visible_df
    visible_alert_cycle = first_alert_so_far

with st.container(border=True):
    st.echarts_chart(
        build_stacked_monitoring_option(
            plot_df=plot_source,
            sensor_col=selected_sensor,
            threshold=frozen_threshold,
            selected_cycle=selected_cycle,
            retrospective_mode=retrospective_mode,
            failure_cycle=actual_failure_cycle,
            first_alert_cycle=visible_alert_cycle,
            x_min=x_min,
            x_max=x_max,
        ),
        height=410,
        key="monitoring_panels",
        alt=(
            f"Stacked failure risk score and {selected_sensor} trend for Engine {selected_engine} "
            f"through cycle {selected_cycle}, current risk {current_risk:.3f} vs threshold {frozen_threshold:.3f}"
        ),
    )

# Secondary detailed metrics & model benchmark
eval_exp = st.expander(
    "Detailed metrics & holdout benchmark (C-MAPSS FD001)",
    icon=":material/analytics:",
    on_change="rerun",
)
if eval_exp.open:
    with eval_exp:
        sensor_name, sensor_unit = get_sensor_name_and_unit(selected_sensor)
        st.caption(
            f"Current sensor channel: {selected_sensor} ({sensor_name}) = "
            f"{current_sensor_val:.3f} {sensor_unit} at cycle {selected_cycle}."
        )
        split = report["engine_split"]
        hold_sel = report["holdout_evaluation"]["selected_model"]
        val_comp = report["validation_comparison"]
        hold_comp = report["holdout_evaluation"]

        st.markdown(
            f"**Whole-engine split:** {split['train_count']} train ({split['train_rows']} rows), "
            f"{split['val_count']} validation ({split['val_rows']} rows), "
            f"{split['holdout_count']} untouched holdout ({split['holdout_rows']} rows). "
            "Failure cycle excluded from training and evaluation."
        )

        with st.grid(6, min_column_width=140):
            st.metric("Holdout precision", f"{hold_sel['precision']:.4f}", border=True, height="stretch")
            st.metric("Holdout recall", f"{hold_sel['recall']:.4f}", border=True, height="stretch")
            st.metric("Holdout avg precision", f"{hold_sel['average_precision']:.4f}", border=True, height="stretch")
            st.metric(
                "Engines missed",
                f"{hold_sel['engines_missed']} / {hold_sel['engines_total']}",
                border=True,
                height="stretch",
            )
            st.metric(
                "False alerts / engine",
                f"{hold_sel['false_alerts_per_engine']:.2f} cyc",
                border=True,
                height="stretch",
            )
            st.metric(
                "Median lead time",
                f"{hold_sel['median_first_alert_lead_time']:.1f} cyc"
                if hold_sel["median_first_alert_lead_time"] is not None
                else "N/A",
                border=True,
                height="stretch",
            )

        st.caption(f"False-alert definition: {report['label_definition']['false_alert_definition']}")

        comp_rows = [
            {
                "Model": "Single-sensor baseline (sensor_11)",
                "Val AP": round(val_comp["baseline_single_sensor"]["average_precision"], 4),
                "Val F1": round(val_comp["baseline_single_sensor"]["f1"], 4),
                "Frozen threshold": val_comp["baseline_single_sensor"]["rule"],
                "Holdout AP": round(hold_comp["baseline_single_sensor_frozen"]["average_precision"], 4),
                "Holdout Precision": round(hold_comp["baseline_single_sensor_frozen"]["precision"], 4),
                "Holdout Recall": round(hold_comp["baseline_single_sensor_frozen"]["recall"], 4),
                "Holdout Missed": hold_comp["baseline_single_sensor_frozen"]["engines_missed"],
                "Holdout FP cyc/eng": hold_comp["baseline_single_sensor_frozen"]["false_alerts_per_engine"],
            },
            {
                "Model": "LogisticRegression",
                "Val AP": round(val_comp["logistic_regression"]["average_precision"], 4),
                "Val F1": round(val_comp["logistic_regression"]["f1"], 4),
                "Frozen threshold": f"{val_comp['logistic_regression']['threshold']:.3f}",
                "Holdout AP": round(hold_comp["logistic_regression_frozen"]["average_precision"], 4),
                "Holdout Precision": round(hold_comp["logistic_regression_frozen"]["precision"], 4),
                "Holdout Recall": round(hold_comp["logistic_regression_frozen"]["recall"], 4),
                "Holdout Missed": hold_comp["logistic_regression_frozen"]["engines_missed"],
                "Holdout FP cyc/eng": hold_comp["logistic_regression_frozen"]["false_alerts_per_engine"],
            },
            {
                "Model": "HistGradientBoosting (selected)",
                "Val AP": round(val_comp["hist_gradient_boosting"]["average_precision"], 4),
                "Val F1": round(val_comp["hist_gradient_boosting"]["f1"], 4),
                "Frozen threshold": f"{frozen_threshold:.3f}",
                "Holdout AP": round(hold_sel["average_precision"], 4),
                "Holdout Precision": round(hold_sel["precision"], 4),
                "Holdout Recall": round(hold_sel["recall"], 4),
                "Holdout Missed": hold_sel["engines_missed"],
                "Holdout FP cyc/eng": hold_sel["false_alerts_per_engine"],
            },
        ]
        st.dataframe(
            pd.DataFrame(comp_rows),
            hide_index=True,
            width="stretch",
            alt="Validation and untouched holdout comparison of baseline, logistic regression, and selected gradient boosting model",
        )
