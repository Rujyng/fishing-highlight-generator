from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AnalysisSettings:
    analyzer: str
    model_name: str | None = None
    window_seconds: float | None = None
    stride_seconds: float | None = None
    min_score: int | None = None
    max_windows: int | None = None
    max_candidate_duration: float = 20
    bucket: str | None = None
    region: str = "us-east-2"
    min_confidence: float = 45
    pad_seconds: int = 5
    asset_id: str | None = None
    video_url: str | None = None
    temperature: float = 0
    sleep_seconds: float = 1
    retries: int = 5


@dataclass
class TrimSettings:
    min_score: float = 60
    pad: float = 10
    merge_gap: float = 60
    max_duration: float = 90


@dataclass
class CatchSettings:
    lead_in: float = 3  # seconds shown before the bite
    result_seconds: float = 25  # most time spent on the landed fish
    landing_seconds: float = 6  # part of the result kept before jumping to the best look
    ending_seconds: float = 10  # part of the result kept for the release, when that is long after the best look
    lost_seconds: float = 3  # reaction shown after a fish gets away
    max_duration: float = 90
    min_cut: float = 3  # a shorter jump looks like a glitch


@dataclass
class CaptionSettings:
    model_name: str = "base"
    hold_seconds: float = 0.5
    margin_v: int = 30
