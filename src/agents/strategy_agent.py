"""Decision engine for Market Cipher B strategies A and B."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Optional

from .chartanalysis_agent import ChartAnalysis

try:
    from typing import Literal
except ImportError:  # pragma: no cover
    from typing_extensions import Literal

DecisionLiteral = Literal["LONG", "SHORT", "HOLD"]
ConfidenceLiteral = Literal["low", "medium", "high"]
StrategyLiteral = Literal["A", "B"]
BiasLiteral = Literal["long", "short", "neutral"]


@dataclass
class StrategyScore:
    """Container for strategy evaluation results."""

    direction: Optional[DecisionLiteral]
    score: int
    strategy: StrategyLiteral
    details: str = ""


class StrategyAgent:
    """Evaluate Market Cipher B analyses across multiple timeframes."""

    def __init__(self, hold_threshold: int = 5) -> None:
        """Create a strategy agent with an optional score threshold."""

        self.hold_threshold = hold_threshold

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def decide(self, analyses: List[ChartAnalysis]) -> Dict[str, object]:
        """Return a trading decision from a bundle of chart analyses."""

        mapping = _map_by_interval(analyses)
        missing = _missing_intervals(mapping)
        if missing:
            return _hold_response(f"Missing intervals: {', '.join(sorted(missing))}")

        analysis_1d = mapping["1d"]
        analysis_4h = mapping["4h"]
        analysis_1h = mapping["1h"]
        analysis_15m = mapping["15m"]

        if _is_stale(analysis_1d, analysis_4h, analysis_1h, analysis_15m):
            return _hold_response("One or more analyses are stale (>30 minutes)")

        if any(analysis.has_unknown_fields() for analysis in analyses):
            return _hold_response("Vision output contains unknown fields")

        bias = _determine_bias(analysis_1d, analysis_4h)

        strategy_a = _evaluate_strategy_a(bias, analysis_1h, analysis_15m)
        strategy_b = _evaluate_strategy_b(bias, analysis_1d, analysis_4h, analysis_1h, analysis_15m)

        chosen = _choose_strategy(strategy_a, strategy_b, self.hold_threshold)
        if not chosen:
            return _hold_response("No strategy reached the activation threshold")

        decision = chosen.direction or "HOLD"
        score_a = strategy_a.score
        score_b = strategy_b.score

        confidence = _confidence_from_score(max(score_a, score_b))
        reason = _build_reason(decision, chosen, strategy_a, strategy_b, bias)

        payload: Dict[str, object] = {
            "decision": decision,
            "confidence": confidence,
            "reason": reason,
            "chosen_strategy": chosen.strategy,
            "scores": {"A": score_a, "B": score_b},
        }
        payload.update(_risk_template(decision, analysis_15m, analysis_1h))
        return payload


def decide(analyses: List[ChartAnalysis]) -> Dict[str, object]:
    """Module-level helper mirroring :meth:`StrategyAgent.decide`."""

    return StrategyAgent().decide(analyses)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def _map_by_interval(analyses: List[ChartAnalysis]) -> Dict[str, ChartAnalysis]:
    mapping: Dict[str, ChartAnalysis] = {}
    for analysis in analyses:
        mapping[analysis.interval] = analysis
    return mapping


def _missing_intervals(mapping: Dict[str, ChartAnalysis]) -> List[str]:
    expected = {"1d", "4h", "1h", "15m"}
    return [interval for interval in expected if interval not in mapping]


def _is_stale(*analyses: ChartAnalysis) -> bool:
    now = datetime.utcnow()
    for analysis in analyses:
        if analysis.captured_at and now - analysis.captured_at > timedelta(minutes=30):
            return True
    return False


def _determine_bias(analysis_1d: ChartAnalysis, analysis_4h: ChartAnalysis) -> BiasLiteral:
    long_condition = (
        analysis_1d.money_flow.color == "green"
        and analysis_4h.money_flow.color == "green"
        and (
            analysis_1d.vwap.pos == "above"
            or analysis_1d.vwap.slope == "up"
            or analysis_4h.vwap.pos == "above"
            or analysis_4h.vwap.slope == "up"
        )
        and analysis_1d.bar_bias != "red"
        and analysis_4h.bar_bias != "red"
    )

    short_condition = (
        analysis_1d.money_flow.color == "red"
        and analysis_4h.money_flow.color == "red"
        and (
            analysis_1d.vwap.pos == "below"
            or analysis_1d.vwap.slope == "down"
            or analysis_4h.vwap.pos == "below"
            or analysis_4h.vwap.slope == "down"
        )
        and analysis_1d.bar_bias != "green"
        and analysis_4h.bar_bias != "green"
    )

    if long_condition:
        return "long"
    if short_condition:
        return "short"
    return "neutral"


def _evaluate_strategy_a(
    bias: BiasLiteral, analysis_1h: ChartAnalysis, analysis_15m: ChartAnalysis
) -> StrategyScore:
    divergence = analysis_15m.divergence
    direction: Optional[DecisionLiteral] = None

    long_candidate = (
        divergence == "bullish"
        and analysis_15m.div_strength != "weak"
        and (
            analysis_15m.momentum.trigger_dot == "buy"
            or (
                analysis_15m.momentum.extreme_touch == "below_-60"
                and analysis_15m.momentum.state == "rising"
            )
        )
        and (
            analysis_1h.money_flow.color == "green"
            or analysis_1h.vwap.slope == "up"
        )
    )

    short_candidate = (
        divergence == "bearish"
        and analysis_15m.div_strength != "weak"
        and (
            analysis_15m.momentum.trigger_dot == "sell"
            or (
                analysis_15m.momentum.extreme_touch == "above_+60"
                and analysis_15m.momentum.state == "falling"
            )
        )
        and (
            analysis_1h.money_flow.color == "red"
            or analysis_1h.vwap.slope == "down"
        )
    )

    if long_candidate:
        direction = "LONG"
    elif short_candidate:
        direction = "SHORT"

    if not direction:
        return StrategyScore(direction=None, score=0, strategy="A", details="Strategy A inactive")

    score = 0

    if bias == "long" and direction == "LONG":
        score += 2
    elif bias == "short" and direction == "SHORT":
        score += 2
    elif bias != "neutral":
        score -= 2

    strength_bonus = {"weak": 0, "medium": 1, "strong": 2}
    score += strength_bonus.get(analysis_15m.div_strength, 0)

    if direction == "LONG" and analysis_15m.momentum.trigger_dot == "buy":
        score += 1
    if direction == "SHORT" and analysis_15m.momentum.trigger_dot == "sell":
        score += 1

    if direction == "LONG" and analysis_15m.momentum.extreme_touch == "below_-60":
        score += 1
    if direction == "SHORT" and analysis_15m.momentum.extreme_touch == "above_+60":
        score += 1

    if direction == "LONG" and analysis_15m.money_flow.slope != "falling":
        score += 1
    if direction == "SHORT" and analysis_15m.money_flow.slope != "rising":
        score += 1

    if direction == "LONG" and analysis_15m.vwap.slope != "down":
        score += 1
    if direction == "SHORT" and analysis_15m.vwap.slope != "up":
        score += 1

    return StrategyScore(direction=direction, score=score, strategy="A", details="Divergence + trigger")


def _evaluate_strategy_b(
    bias: BiasLiteral,
    analysis_1d: ChartAnalysis,
    analysis_4h: ChartAnalysis,
    analysis_1h: ChartAnalysis,
    analysis_15m: ChartAnalysis,
) -> StrategyScore:
    if bias == "neutral":
        return StrategyScore(direction=None, score=0, strategy="B", details="Strategy B inactive (neutral bias)")

    direction: DecisionLiteral = "LONG" if bias == "long" else "SHORT"
    score = 0

    if bias != "neutral":
        score += 3

    if (bias == "long" and analysis_1h.money_flow.color == "green") or (
        bias == "short" and analysis_1h.money_flow.color == "red"
    ):
        score += 2

    if (bias == "long" and analysis_1h.vwap.slope == "up") or (
        bias == "short" and analysis_1h.vwap.slope == "down"
    ):
        score += 2

    recapture = _is_vwap_recapture(bias, analysis_15m)
    if recapture:
        score += 3

    if (bias == "long" and analysis_15m.money_flow.slope == "rising") or (
        bias == "short" and analysis_15m.money_flow.slope == "falling"
    ):
        score += 1

    if (bias == "long" and analysis_15m.momentum.trigger_dot == "buy") or (
        bias == "short" and analysis_15m.momentum.trigger_dot == "sell"
    ):
        score += 1

    return StrategyScore(direction=direction, score=score, strategy="B", details="VWAP re-capture + regime")


def _is_vwap_recapture(bias: BiasLiteral, analysis_15m: ChartAnalysis) -> bool:
    if bias == "long":
        return analysis_15m.vwap.pos in {"below", "near_zero"} and analysis_15m.vwap.slope == "up"
    if bias == "short":
        return analysis_15m.vwap.pos in {"above", "near_zero"} and analysis_15m.vwap.slope == "down"
    return False


def _choose_strategy(
    strategy_a: StrategyScore,
    strategy_b: StrategyScore,
    threshold: int,
) -> Optional[StrategyScore]:
    viable = [
        strategy
        for strategy in (strategy_a, strategy_b)
        if strategy.direction and strategy.score >= threshold
    ]

    if not viable:
        return None

    viable.sort(key=lambda item: item.score, reverse=True)
    return viable[0]


def _confidence_from_score(score: int) -> ConfidenceLiteral:
    if score >= 8:
        return "high"
    if score >= 6:
        return "medium"
    return "low"


def _build_reason(
    decision: DecisionLiteral,
    chosen: StrategyScore,
    strategy_a: StrategyScore,
    strategy_b: StrategyScore,
    bias: BiasLiteral,
) -> str:
    parts = [
        f"Bias: {bias}",
        f"Strategy A score={strategy_a.score}",
        f"Strategy B score={strategy_b.score}",
        f"Decision: {decision}",
    ]
    if chosen.strategy == "A":
        parts.append("Strategy A (divergence + trigger) selected")
    elif chosen.strategy == "B":
        parts.append("Strategy B (VWAP re-capture) selected")
    return "; ".join(parts)


def _risk_template(
    decision: DecisionLiteral,
    analysis_15m: ChartAnalysis,
    analysis_1h: ChartAnalysis,
) -> Dict[str, object]:
    if decision == "HOLD":
        return {}

    return {
        "risk": {
            "sl": "15m swing ± ATR(14)*1.5",
            "tp1": "RR 1.3",
            "tp1_size": 0.5,
            "tp2": "1h key level / RR 2.0+",
            "trailing": "Flip on 15m VWAP slope reversal",
        }
    }


def _hold_response(reason: str) -> Dict[str, object]:
    return {
        "decision": "HOLD",
        "confidence": "low",
        "reason": reason,
        "chosen_strategy": "A",
        "scores": {"A": 0, "B": 0},
    }


__all__ = ["StrategyAgent", "decide"]
