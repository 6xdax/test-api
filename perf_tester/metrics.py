from __future__ import annotations

import math
import re

import pandas as pd

from .models import RequestMetrics

try:
    import tiktoken
except ImportError:  # pragma: no cover - runtime fallback when dependency is unavailable.
    tiktoken = None


def get_token_encoder(model: str):
    if tiktoken is None:
        return None
    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:
        return tiktoken.get_encoding("cl100k_base")


def estimate_tokens(text: str, model: str) -> int:
    if not text:
        return 0
    encoder = get_token_encoder(model)
    if encoder is not None:
        return len(encoder.encode(text))

    # Fallback estimator when tiktoken is unavailable:
    # Chinese characters are treated as roughly one token each;
    # non-Chinese segments are approximated by whitespace-delimited words.
    cjk_chars = re.findall(r"[\u4e00-\u9fff]", text)
    non_cjk_text = re.sub(r"[\u4e00-\u9fff]", " ", text)
    words = re.findall(r"\b\w+\b", non_cjk_text)
    return max(len(cjk_chars) + len(words), 1)


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    series = pd.Series(values, dtype="float64")
    return float(series.quantile(q))


def mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return float(pd.Series(values, dtype="float64").mean())


def sec_per_token_to_token_per_s(values: list[float]) -> list[float]:
    return [1.0 / value for value in values if value is not None and value > 0]


def finalize_metrics(
    *,
    timestamp: str,
    base_url: str,
    model: str,
    concurrent: int,
    request_index: int,
    scenario: str,
    status: str,
    start_time: float,
    first_token_time: float | None,
    end_time: float,
    token_times: list[float],
    generated_text: str,
    input_text: str,
    completion_tokens: int | None,
    error: str,
    start_at: str,
    first_token_at: str,
    end_at: str,
) -> RequestMetrics:
    total_time = end_time - start_time
    ttft = first_token_time - start_time if first_token_time is not None else None
    total_tokens = estimate_tokens(generated_text, model) if completion_tokens is None else max(completion_tokens, 0)
    itl_values = [curr - prev for prev, curr in zip(token_times, token_times[1:])]
    tpot = None
    if first_token_time is not None and total_tokens > 0:
        tpot = (end_time - first_token_time) / total_tokens

    return RequestMetrics(
        timestamp=timestamp,
        base_url=base_url,
        model=model,
        concurrent=concurrent,
        request_index=request_index,
        scenario=scenario,
        status=status,
        ttft=ttft,
        tpot=tpot,
        total_time=total_time,
        total_tokens=total_tokens,
        itl_avg=mean_or_none(itl_values),
        itl_p50=percentile(itl_values, 0.50),
        itl_p99=percentile(itl_values, 0.99),
        itl_values=itl_values,
        input_text=input_text,
        output_text=generated_text,
        error=error,
        start_at=start_at,
        first_token_at=first_token_at,
        end_at=end_at,
    )


def summarize_metrics(results: list[RequestMetrics]) -> pd.DataFrame:
    if not results:
        return pd.DataFrame()

    successful = [row for row in results if row.status == "success"]
    rows: list[dict[str, object]] = []
    for model in sorted({row.model for row in results}):
        model_rows = [row for row in results if row.model == model]
        success_rows = [row for row in successful if row.model == model]

        def values_for(field_name: str) -> list[float]:
            values = [getattr(row, field_name) for row in success_rows]
            return [float(value) for value in values if value is not None and not math.isnan(float(value))]

        itl_values = [item for row in success_rows for item in row.itl_values]
        ttft_values = values_for("ttft")
        tpot_values = sec_per_token_to_token_per_s(values_for("tpot"))
        total_values = values_for("total_time")

        rows.append(
            {
                "Model": model,
                "Requests": len(model_rows),
                "Success Rate": round(len(success_rows) / len(model_rows), 4) if model_rows else 0.0,
                "TTFT Avg": mean_or_none(ttft_values),
                "TTFT P50": percentile(ttft_values, 0.50),
                "TTFT P99": percentile(ttft_values, 0.99),
                "Token/s Avg": mean_or_none(tpot_values),
                "Token/s P50": percentile(tpot_values, 0.50),
                "Token/s P99": percentile(tpot_values, 0.99),
                "Total Time Avg": mean_or_none(total_values),
                "Total Time P50": percentile(total_values, 0.50),
                "Total Time P99": percentile(total_values, 0.99),
                "ITL Avg": mean_or_none(itl_values),
                "ITL P50": percentile(itl_values, 0.50),
                "ITL P99": percentile(itl_values, 0.99),
            }
        )

    summary = pd.DataFrame(rows)
    numeric_columns = [column for column in summary.columns if column != "Model"]
    for column in numeric_columns:
        summary[column] = pd.to_numeric(summary[column], errors="coerce")
    return summary