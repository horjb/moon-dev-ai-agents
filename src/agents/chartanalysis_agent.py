"""Market Cipher B vision analysis utilities."""

from __future__ import annotations

import base64
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Union

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    def load_dotenv(*_args, **_kwargs):  # type: ignore
        """Fallback loader when python-dotenv is unavailable."""

        return False
from pydantic import BaseModel, Field

from src.models import model_factory

try:
    from typing import Literal
except ImportError:  # pragma: no cover
    from typing_extensions import Literal


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


class Peaks(BaseModel):
    """Relative highs (peaks) for Market Cipher momentum waves."""

    prev: float = Field(0.0, description="Previous relative peak value")
    last: float = Field(0.0, description="Most recent relative peak value")


class Troughs(BaseModel):
    """Relative lows (troughs) for Market Cipher momentum waves."""

    prev: float = Field(0.0, description="Previous relative trough value")
    last: float = Field(0.0, description="Most recent relative trough value")


class Momentum(BaseModel):
    """Momentum wave state derived from Market Cipher B."""

    state: Literal["rising", "falling", "flat", "none"] = Field(
        "none", description="Current slope of the momentum wave"
    )
    extreme_touch: Literal["above_+60", "below_-60", "none"] = Field(
        "none", description="Whether the wave touched ±60 recently"
    )
    trigger_dot: Literal["buy", "sell", "none"] = Field(
        "none", description="Last printed trigger dot direction"
    )
    peaks: Peaks = Field(default_factory=Peaks, description="Momentum peaks")
    troughs: Troughs = Field(default_factory=Troughs, description="Momentum troughs")


class MoneyFlow(BaseModel):
    """Money flow bar analysis."""

    color: Literal["green", "red", "none"] = Field(
        "none", description="Dominant color of the money flow bars"
    )
    slope: Literal["rising", "falling", "flat", "none"] = Field(
        "none", description="Slope direction of the money flow"
    )


class VWAP(BaseModel):
    """VWAP wave relative to the zero line."""

    pos: Literal["above", "below", "near_zero", "none"] = Field(
        "none", description="VWAP position vs. the zero line"
    )
    slope: Literal["up", "down", "flat", "none"] = Field(
        "none", description="VWAP slope direction"
    )


class ChartAnalysis(BaseModel):
    """Structured Market Cipher B interpretation returned by the vision model."""

    interval: Literal["15m", "1h", "4h", "1d"]
    money_flow: MoneyFlow
    vwap: VWAP
    momentum: Momentum
    price_structure: Literal["HH", "HL", "LH", "LL", "sideways", "none"]
    divergence: Literal["bullish", "bearish", "none"]
    div_strength: Literal["weak", "medium", "strong", "none"]
    bar_bias: Literal["green", "red", "mixed", "none"]
    captured_at: Optional[datetime] = Field(
        default=None,
        description="Timestamp of the screenshot capture in ISO format",
    )

    class Config:
        """Pydantic configuration."""

        allow_population_by_field_name = True

    def has_unknown_fields(self) -> bool:
        """Return ``True`` if any categorical field is unknown or empty."""

        categorical_values = [
            self.money_flow.color,
            self.money_flow.slope,
            self.vwap.pos,
            self.vwap.slope,
            self.momentum.state,
            self.momentum.extreme_touch,
            self.momentum.trigger_dot,
            self.price_structure,
            self.divergence,
            self.div_strength,
            self.bar_bias,
        ]
        return any(value in {"none", ""} for value in categorical_values)

    @classmethod
    def from_response(
        cls,
        raw: Union[str, Mapping[str, Any], "ChartAnalysis"],
        interval_hint: Optional[str] = None,
    ) -> "ChartAnalysis":
        """Create an instance from raw JSON text or mapping."""

        if isinstance(raw, ChartAnalysis):
            return raw

        payload: Mapping[str, Any]
        if isinstance(raw, Mapping):
            payload = raw
        else:
            payload = _parse_json_payload(raw)

        normalized = _normalize_payload(payload, interval_hint=interval_hint)
        return cls(**normalized)


# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

VISION_PROMPT_TEMPLATE = """You are an expert Market Cipher B analyst.
Inspect the provided screenshot and describe each component strictly as JSON.

Money Flow:
- Identify the dominant colour of the lower histogram (green = inflow, red = outflow).
- Determine its short-term slope over the last 5-10 bars (rising, falling, or flat).

VWAP Wave:
- This is the yellow line near the zero baseline. Report if it is above, below, or hugging the zero line.
- Determine its slope direction (up, down, or flat) based on the latest curvature.

Momentum Waves (blue) and Trigger Dots:
- State whether the active momentum wave is rising, falling, or flat.
- Report if the wave recently touched above +60 or below -60.
- Detect the last trigger dot colour (green = buy, red = sell) near the latest candle.
- Estimate the last two relative peaks and troughs of the blue wave on a -100 .. +100 scale.

Price Structure:
- Determine the most recent swing structure: HH (higher high), HL, LH, LL, or sideways consolidation.

Divergence:
- Compare the last two price swings versus the corresponding momentum peaks/troughs.
  * Bearish: price makes a higher high while momentum makes a lower high.
  * Bullish: price makes a lower low while momentum makes a higher low.
- Provide divergence strength as weak, medium, or strong.

Bar Bias:
- Inspect the lower bar section and determine if the last 20 bars are mostly green, red, or mixed.

Return only valid JSON matching this schema:
{
  "interval": "15m|1h|4h|1d",
  "money_flow": {"color": "green|red", "slope": "rising|falling|flat"},
  "vwap": {"pos": "above|below|near_zero", "slope": "up|down|flat"},
  "momentum": {
    "state": "rising|falling|flat",
    "extreme_touch": "above_+60|below_-60|none",
    "trigger_dot": "buy|sell|none",
    "peaks": {"prev": "float", "last": "float"},
    "troughs": {"prev": "float", "last": "float"}
  },
  "price_structure": "HH|HL|LH|LL|sideways",
  "divergence": "bullish|bearish|none",
  "div_strength": "weak|medium|strong",
  "bar_bias": "green|red|mixed"
}
If anything is unclear, choose the closest option and keep the structure valid."""


# ---------------------------------------------------------------------------
# Vision call helpers
# ---------------------------------------------------------------------------

_MODEL_FACTORY: Optional[model_factory.ModelFactory] = None


def _get_model_factory() -> model_factory.ModelFactory:
    """Return a cached :class:`ModelFactory` instance."""

    global _MODEL_FACTORY
    if _MODEL_FACTORY is None:
        _MODEL_FACTORY = model_factory.ModelFactory()
    return _MODEL_FACTORY


def _parse_json_payload(raw: str) -> Mapping[str, Any]:
    """Parse JSON from a raw LLM response, tolerating code fences."""

    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text.rsplit("```", 1)[0]
    return json.loads(text)


def _normalize_literal(value: Any, allowed: Iterable[str], default: str) -> str:
    """Normalize string literals and fall back to ``default`` when needed."""

    if isinstance(value, str):
        sanitized = value.strip().lower().replace(" ", "_")
        if sanitized in allowed:
            return sanitized
    return default


def _normalize_price_structure(value: Any, default: str) -> str:
    """Normalize price structure values to uppercase choices."""

    if isinstance(value, str):
        sanitized = value.strip().upper()
        if sanitized in {"HH", "HL", "LH", "LL", "SIDEWAYS"}:
            return sanitized if sanitized != "SIDEWAYS" else "sideways"
    return default


def _normalize_payload(
    payload: Mapping[str, Any], interval_hint: Optional[str]
) -> Dict[str, Any]:
    """Create a normalized payload ready for :class:`ChartAnalysis`."""

    interval_value = payload.get("interval") or interval_hint or "15m"
    interval = _normalize_literal(
        interval_value,
        {"15m", "1h", "4h", "1d"},
        "15m",
    )

    money_flow = payload.get("money_flow", {}) or {}
    vwap = payload.get("vwap", {}) or {}
    momentum = payload.get("momentum", {}) or {}

    peaks = momentum.get("peaks", {}) or {}
    troughs = momentum.get("troughs", {}) or {}

    captured_at_raw = payload.get("captured_at") or payload.get("timestamp")
    captured_at = None
    if isinstance(captured_at_raw, str):
        try:
            captured_at = datetime.fromisoformat(captured_at_raw)
        except ValueError:
            captured_at = None
    elif isinstance(captured_at_raw, datetime):
        captured_at = captured_at_raw

    normalized: Dict[str, Any] = {
        "interval": interval,
        "money_flow": {
            "color": _normalize_literal(money_flow.get("color"), {"green", "red"}, "none"),
            "slope": _normalize_literal(
                money_flow.get("slope"), {"rising", "falling", "flat"}, "none"
            ),
        },
        "vwap": {
            "pos": _normalize_literal(
                vwap.get("pos"), {"above", "below", "near_zero"}, "none"
            ),
            "slope": _normalize_literal(
                vwap.get("slope"), {"up", "down", "flat"}, "none"
            ),
        },
        "momentum": {
            "state": _normalize_literal(
                momentum.get("state"), {"rising", "falling", "flat"}, "none"
            ),
            "extreme_touch": _normalize_literal(
                momentum.get("extreme_touch"), {"above_+60", "below_-60", "none"}, "none"
            ),
            "trigger_dot": _normalize_literal(
                momentum.get("trigger_dot"), {"buy", "sell", "none"}, "none"
            ),
            "peaks": {
                "prev": _safe_float(peaks.get("prev")),
                "last": _safe_float(peaks.get("last")),
            },
            "troughs": {
                "prev": _safe_float(troughs.get("prev")),
                "last": _safe_float(troughs.get("last")),
            },
        },
        "price_structure": _normalize_price_structure(
            payload.get("price_structure"), "none"
        ),
        "divergence": _normalize_literal(
            payload.get("divergence"), {"bullish", "bearish", "none"}, "none"
        ),
        "div_strength": _normalize_literal(
            payload.get("div_strength"), {"weak", "medium", "strong"}, "none"
        ),
        "bar_bias": _normalize_literal(
            payload.get("bar_bias"), {"green", "red", "mixed"}, "none"
        ),
        "captured_at": captured_at,
    }
    return normalized


def _safe_float(value: Any) -> float:
    """Return a float value, defaulting to ``0.0`` when parsing fails."""

    try:
        if value is None:
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _resolve_image_path(path: Optional[str]) -> Path:
    """Resolve an image path either from argument or ``SCREENSHOT_DIR``."""

    if path:
        return Path(path).expanduser().resolve()

    load_dotenv()
    base_dir = os.getenv("SCREENSHOT_DIR")
    if not base_dir:
        raise FileNotFoundError("SCREENSHOT_DIR not set and no image path provided")

    directory = Path(base_dir).expanduser().resolve()
    if not directory.exists():
        raise FileNotFoundError(f"Screenshot directory does not exist: {directory}")

    candidates = sorted(
        directory.glob("*.png"),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No PNG screenshots found in {directory}")
    return candidates[0]


def _build_vision_prompt(interval: Optional[str]) -> str:
    """Return the formatted prompt string for the requested interval."""

    if interval and interval in {"15m", "1h", "4h", "1d"}:
        return f"Interval: {interval}\n\n{VISION_PROMPT_TEMPLATE}"
    return VISION_PROMPT_TEMPLATE


def _call_openai_vision(model, prompt: str, image_bytes: bytes) -> str:
    """Call the OpenAI vision API via the repository's model abstraction."""

    client = getattr(model, "client", None)
    model_name = getattr(model, "model_name", "gpt-4o")
    if client is None:
        raise RuntimeError("OpenAI client not initialized")

    image_base64 = base64.b64encode(image_bytes).decode("ascii")

    response = client.responses.create(
        model=model_name,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {
                        "type": "input_image",
                        "image_url": f"data:image/png;base64,{image_base64}",
                    },
                ],
            }
        ],
        max_output_tokens=800,
    )

    text = getattr(response, "output_text", None)
    if text:
        return text

    if hasattr(response, "output"):
        parts = []
        for item in getattr(response, "output", []):
            content = getattr(item, "content", [])
            for chunk in content:
                text_part = getattr(chunk, "text", None)
                if text_part:
                    parts.append(text_part)
        if parts:
            return "".join(parts)

    raise RuntimeError("OpenAI response did not contain text output")


def _call_claude_vision(model, prompt: str, image_bytes: bytes) -> str:
    """Call Anthropic Claude vision endpoint using the shared client."""

    client = getattr(model, "client", None)
    model_name = getattr(model, "model_name", "claude-3-5-haiku-latest")
    if client is None:
        raise RuntimeError("Claude client not initialized")

    image_base64 = base64.b64encode(image_bytes).decode("ascii")

    response = client.messages.create(
        model=model_name,
        max_tokens=800,
        temperature=0.1,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": image_base64,
                        },
                    },
                ],
            }
        ],
    )

    if response.content:
        for block in response.content:
            text = getattr(block, "text", None)
            if text:
                return text
    raise RuntimeError("Claude vision response did not contain text output")


def _call_vision_model(
    image_path: Path,
    prompt: str,
    model_type: Optional[str] = None,
    model_name: Optional[str] = None,
) -> str:
    """Invoke the configured vision model and return the raw response text."""

    factory = _get_model_factory()

    env_pref = os.getenv("VISION_MODEL_PREFERENCE", "")
    candidates: list[str] = [item.strip() for item in env_pref.split(",") if item.strip()]

    if model_type:
        candidates.insert(0, model_type)

    for default in ("openai", "claude", "groq", "xai"):
        if default not in candidates:
            candidates.append(default)

    tried: set[str] = set()
    image_bytes = image_path.read_bytes()

    for candidate in candidates:
        if candidate in tried:
            continue
        tried.add(candidate)
        model = factory.get_model(candidate, model_name=model_name if candidate == model_type else None)
        if not model:
            continue

        try:
            if candidate == "openai":
                return _call_openai_vision(model, prompt, image_bytes)
            if candidate == "claude":
                return _call_claude_vision(model, prompt, image_bytes)
        except Exception:
            continue

    raise RuntimeError("No vision model could generate a response")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def analyze_chart_image(
    path: Optional[str] = None,
    interval: Optional[str] = None,
    model_type: Optional[str] = None,
    model_name: Optional[str] = None,
) -> ChartAnalysis:
    """Analyze a Market Cipher screenshot and return structured signals."""

    load_dotenv()
    image_path = _resolve_image_path(path)
    prompt = _build_vision_prompt(interval)
    raw_response = _call_vision_model(
        image_path,
        prompt,
        model_type=model_type,
        model_name=model_name,
    )
    return ChartAnalysis.from_response(raw_response, interval_hint=interval)


class ChartAnalysisAgent:
    """Compatibility wrapper around :func:`analyze_chart_image`."""

    def __init__(self, screenshot_dir: Optional[Union[str, Path]] = None) -> None:
        """Create a new agent instance."""

        load_dotenv()
        self.screenshot_dir = (
            Path(screenshot_dir).expanduser().resolve()
            if screenshot_dir is not None
            else (
                Path(os.getenv("SCREENSHOT_DIR", "")).expanduser().resolve()
                if os.getenv("SCREENSHOT_DIR")
                else None
            )
        )

    def _latest_image(self) -> Optional[Path]:
        """Return the most recent PNG screenshot from the configured directory."""

        if not self.screenshot_dir or not self.screenshot_dir.exists():
            return None
        candidates = sorted(
            self.screenshot_dir.glob("*.png"),
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        )
        return candidates[0] if candidates else None

    def analyze(
        self,
        path: Optional[str] = None,
        interval: Optional[str] = None,
        model_type: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> ChartAnalysis:
        """Run the Market Cipher analysis for the provided or latest screenshot."""

        target_path = path or (self._latest_image().as_posix() if self._latest_image() else None)
        if not target_path:
            raise FileNotFoundError("No screenshot available for analysis")
        return analyze_chart_image(
            path=target_path,
            interval=interval,
            model_type=model_type,
            model_name=model_name,
        )


__all__ = ["ChartAnalysis", "analyze_chart_image", "ChartAnalysisAgent"]
