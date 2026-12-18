"""Streamlit AppTest checks for FailureRadar replay controls, stacked charts, and causality guards."""

from __future__ import annotations

import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_app_replay_workflow_and_causality() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert not at.exception

    # Default Engine 42 at cycle 150 -> NORMAL, no future data, no failure marker
    assert at.success
    assert not at.error
    assert at.metric[0].value == "Engine 42"
    assert at.metric[1].value == "150"
    assert at.metric[2].value == "0.000"
    assert at.metric[3].value == "None yet"

    chart = at.echarts_chart(key="monitoring_panels")
    src = chart.spec["dataset"]["source"]
    assert len(chart.datasets[src["name"]]) == 150
    spec_text = json.dumps(chart.spec)
    assert "Simulated failure" not in spec_text
    assert "warning window" not in spec_text

    # Next / Previous buttons step by 1 cycle
    at.button(key="btn_next").click().run()
    assert not at.exception
    assert at.metric[1].value == "151"

    at.button(key="btn_prev").click().run()
    assert not at.exception
    assert at.metric[1].value == "150"

    # Jump to first alert -> Engine 42 cycle 181, ALERT (score 0.504 vs 0.350)
    at.button(key="btn_jump_alert").click().run()
    assert not at.exception
    assert at.error
    assert at.metric[1].value == "181"
    assert at.metric[2].value == "0.504"
    assert at.metric[3].value == "Cycle 181"

    chart_181 = at.echarts_chart(key="monitoring_panels")
    src_181 = chart_181.spec["dataset"]["source"]
    assert len(chart_181.datasets[src_181["name"]]) == 181
    assert "Simulated failure" not in json.dumps(chart_181.spec)

    # Reveal simulated failure -> shows 181, 196, 15 cycles early
    at.toggle(key="retrospective_mode").set_value(True).run()
    assert not at.exception
    chart_retro = at.echarts_chart(key="monitoring_panels")
    retro_text = json.dumps(chart_retro.spec)
    assert "Simulated failure" in retro_text
    assert "1-20 cyc warning window" in retro_text
    assert any("15 cycles early" in m.value for m in at.markdown)

    # Reset -> back to cycle 150, NORMAL, and reveal toggle OFF
    at.button(key="btn_reset").click().run()
    assert not at.exception
    assert at.metric[1].value == "150"
    assert at.success
    assert at.toggle(key="retrospective_mode").value is False
    assert "Simulated failure" not in json.dumps(at.echarts_chart(key="monitoring_panels").spec)
