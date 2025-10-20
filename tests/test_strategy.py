"""Unit tests for the Market Cipher B strategy agent."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys

import pytest

pytest.importorskip("pydantic")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.chartanalysis_agent import ChartAnalysis
from src.agents.strategy_agent import StrategyAgent, decide


def _chart(
    interval: str,
    *,
    money_flow_color: str = "green",
    money_flow_slope: str = "rising",
    vwap_pos: str = "above",
    vwap_slope: str = "up",
    momentum_state: str = "rising",
    momentum_extreme: str = "none",
    trigger_dot: str = "none",
    peaks: tuple[float, float] = (0.0, 0.0),
    troughs: tuple[float, float] = (0.0, 0.0),
    price_structure: str = "HH",
    divergence: str = "none",
    div_strength: str = "none",
    bar_bias: str = "green",
    captured_at: datetime | None = None,
) -> ChartAnalysis:
    """Helper to build :class:`ChartAnalysis` instances with defaults."""

    captured_at = captured_at or datetime.utcnow()
    return ChartAnalysis(
        interval=interval,
        money_flow={"color": money_flow_color, "slope": money_flow_slope},
        vwap={"pos": vwap_pos, "slope": vwap_slope},
        momentum={
            "state": momentum_state,
            "extreme_touch": momentum_extreme,
            "trigger_dot": trigger_dot,
            "peaks": {"prev": peaks[0], "last": peaks[1]},
            "troughs": {"prev": troughs[0], "last": troughs[1]},
        },
        price_structure=price_structure,
        divergence=divergence,
        div_strength=div_strength,
        bar_bias=bar_bias,
        captured_at=captured_at,
    )


def test_strategy_a_preferred_over_bullish_divergence_long_bias():
    """Bullish divergence with supportive bias should select Strategy A."""

    now = datetime.utcnow()
    analyses = [
        _chart("1d", captured_at=now, money_flow_slope="rising", vwap_pos="above", vwap_slope="up"),
        _chart("4h", captured_at=now, money_flow_slope="rising", vwap_pos="above", vwap_slope="up"),
        _chart("1h", captured_at=now, money_flow_color="green", vwap_slope="flat"),
        _chart(
            "15m",
            captured_at=now,
            money_flow_slope="rising",
            vwap_pos="above",
            vwap_slope="flat",
            momentum_state="rising",
            momentum_extreme="below_-60",
            trigger_dot="buy",
            divergence="bullish",
            div_strength="strong",
        ),
    ]

    agent = StrategyAgent()
    result = agent.decide(analyses)

    assert result["decision"] == "LONG"
    assert result["chosen_strategy"] == "A"
    assert result["scores"]["A"] > result["scores"]["B"]


def test_strategy_b_vwap_recapture_dominates_with_strong_bias():
    """VWAP re-capture conditions should prefer Strategy B when consensus is strong."""

    now = datetime.utcnow()
    analyses = [
        _chart("1d", captured_at=now),
        _chart("4h", captured_at=now),
        _chart("1h", captured_at=now, money_flow_color="green", vwap_slope="up"),
        _chart(
            "15m",
            captured_at=now,
            money_flow_slope="rising",
            vwap_pos="below",
            vwap_slope="up",
            trigger_dot="buy",
            divergence="none",
        ),
    ]

    result = decide(analyses)

    assert result["decision"] == "LONG"
    assert result["chosen_strategy"] == "B"
    assert result["scores"]["B"] > result["scores"]["A"]


def test_strategy_fail_safe_missing_interval_returns_hold():
    """Missing timeframe triggers the HOLD fail-safe."""

    now = datetime.utcnow()
    analyses = [
        _chart("1d", captured_at=now),
        _chart("1h", captured_at=now),
        _chart("15m", captured_at=now),
    ]

    result = StrategyAgent().decide(analyses)

    assert result["decision"] == "HOLD"
    assert result["scores"] == {"A": 0, "B": 0}
