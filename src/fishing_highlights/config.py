from __future__ import annotations

import os
from pathlib import Path

from .settings import AnalysisSettings


JSON_RESULTS_DIR = Path("json_results")
SECRETS_DIR = Path("secrets")
LOCAL_HIGHLIGHTS_DIR = Path("highlights")

DEFAULT_PRODUCT_ANALYZER = os.getenv("FISHING_HIGHLIGHTS_ANALYZER") or "gemini"

ANALYZER_ALIASES = {
    "rekog": "rekognition",
    "pegasus": "twelvelabs",
}

ANALYZER_OUTPUT_SUFFIXES = {
    "gemini": "gemini_result",
    "rekognition": "rekognition_result",
    "twelvelabs": "pegasus_fish_highlights",
}

# Gemini looks for whole catches, so each scan must be long enough to hold one
GEMINI_MIN_WINDOW_SECONDS = 120

ANALYZER_MODEL_DEFAULTS = {
    "gemini": "gemini-3.5-flash-lite",
    "twelvelabs": "pegasus1.5",
}


def normalize_analyzer(value: str | None) -> str:
    analyzer = value or DEFAULT_PRODUCT_ANALYZER
    return ANALYZER_ALIASES.get(analyzer, analyzer)


def default_output_path(video_path: Path, analyzer: str) -> Path:
    normalized = normalize_analyzer(analyzer)
    suffix = ANALYZER_OUTPUT_SUFFIXES[normalized]
    return JSON_RESULTS_DIR / f"{video_path.stem}_{suffix}.json"


def apply_analyzer_defaults(settings: AnalysisSettings) -> AnalysisSettings:
    set_analyzer_defaults(settings)
    if not 0 < settings.stride_seconds <= settings.window_seconds:
        raise ValueError(
            f"Moving ahead {settings.stride_seconds:g}s at a time with {settings.window_seconds:g}s "
            "windows would skip parts of the video. Use a stride no longer than the window."
        )
    return settings


def set_analyzer_defaults(settings: AnalysisSettings) -> AnalysisSettings:
    settings.analyzer = normalize_analyzer(settings.analyzer)

    if settings.analyzer == "gemini":
        settings.window_seconds = 240 if settings.window_seconds is None else settings.window_seconds
        if settings.window_seconds < GEMINI_MIN_WINDOW_SECONDS:
            raise ValueError(
                f"Gemini looks for whole catches, so it needs windows of at least "
                f"{GEMINI_MIN_WINDOW_SECONDS}s, not {settings.window_seconds:g}s."
            )
        if settings.stride_seconds is None:
            settings.stride_seconds = settings.window_seconds / 2
        settings.model_name = settings.model_name or ANALYZER_MODEL_DEFAULTS["gemini"]
        return settings

    if settings.analyzer == "rekognition":
        settings.window_seconds = 5 if settings.window_seconds is None else settings.window_seconds
        settings.stride_seconds = (
            settings.window_seconds if settings.stride_seconds is None else settings.stride_seconds
        )
        settings.min_score = 65 if settings.min_score is None else settings.min_score
        return settings

    if settings.analyzer == "twelvelabs":
        settings.window_seconds = 30 if settings.window_seconds is None else settings.window_seconds
        if settings.stride_seconds is None:
            settings.stride_seconds = min(15, settings.window_seconds)
        settings.min_score = 75 if settings.min_score is None else settings.min_score
        settings.model_name = settings.model_name or ANALYZER_MODEL_DEFAULTS["twelvelabs"]
        return settings

    raise RuntimeError(f"Unknown analyzer: {settings.analyzer}")
