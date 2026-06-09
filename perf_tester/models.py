from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RequestMetrics:
    timestamp: str
    base_url: str
    model: str
    concurrent: int
    request_index: int
    scenario: str
    status: str
    ttft: float | None
    tpot: float | None
    total_time: float | None
    total_tokens: int
    itl_avg: float | None
    itl_p50: float | None
    itl_p99: float | None
    itl_values: list[float] = field(default_factory=list)
    input_text: str = ""
    output_text: str = ""
    error: str = ""
    start_at: str = ""
    first_token_at: str = ""
    end_at: str = ""