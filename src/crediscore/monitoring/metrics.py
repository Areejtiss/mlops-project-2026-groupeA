"""Prometheus metrics of the API, exposed by `GET /metrics` (plan section 1).

Every `ApiMetrics` owns its own `CollectorRegistry` (never the global one), so
two apps, or two tests, never share counters.

- `crediscore_requests_total{endpoint,status}` and
  `crediscore_request_latency_seconds{endpoint}` (histogram): every request;
- `crediscore_decisions_total{decision}` (the 3 D4 codes, exposed at 0 from the
  start) and `crediscore_proba` (histogram of the unrounded probability);
- `crediscore_model_info{version}` = 1 for the served version (absent when no
  model is loaded);
- drift gauges re-read from the latest drift report (contract 4) on every
  scrape: `crediscore_drift_alert` (0/1), `crediscore_drift_share`,
  `crediscore_feature_psi{feature}` and `crediscore_auc_drop` (absent when the
  report has `null`). A missing or malformed report gives no drift gauge and
  no error: the alert rule is never re-implemented here, `drift.py` owns it.

Usage:
    from crediscore.monitoring.metrics import ApiMetrics

    metrics = ApiMetrics(drift_report=Path("reports/drift/latest.json"))
    metrics.observe_request("/predict", 200, 0.012)
    metrics.observe_predictions([0.07], ["ACCEPTE"])
    metrics.set_model_version("3")
    metrics.render()          # bytes in the Prometheus text format
"""

import json
import logging
import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from prometheus_client.core import GaugeMetricFamily, Metric
from prometheus_client.registry import Collector

from crediscore.models.cost import ACCEPT, REFUSE, REVIEW

logger = logging.getLogger(__name__)

DECISIONS = (ACCEPT, REVIEW, REFUSE)
PROBA_BUCKETS = (0.02, 0.05, 0.08, 0.1, 0.12, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0)
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 1.0, 2.5)


def _number(value: Any) -> float:
    """A finite JSON number (bool excluded), else ValueError."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"not a number: {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"not finite: {value!r}")
    return float(value)


def read_drift_gauges(path: Path) -> list[Metric]:
    """The drift gauges of a contract-4 report; [] if missing or malformed.

    Args:
        path: The drift report (`reports/drift/latest.json`).

    Returns:
        Gauge families for alert, drift share, PSI per feature and, when not
        null, the AUC drop. Empty if the file is absent or not a valid report.
    """
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(report, dict) or not isinstance(report.get("alert"), bool):
            raise ValueError("alert must be a boolean")
        share = _number(report["drift_share"])
        if not isinstance(report["psi"], dict):
            raise ValueError("psi must be an object")
        psi = {str(k): _number(v) for k, v in report["psi"].items()}
        drop = report.get("auc_drop")
        auc_drop = None if drop is None else _number(drop)
    except FileNotFoundError:
        return []
    except (OSError, ValueError, KeyError) as exc:  # JSONDecodeError is a ValueError
        logger.warning("drift report %s ignored: %s", path, exc)
        return []
    families: list[Metric] = [
        GaugeMetricFamily(
            "crediscore_drift_alert",
            "1 if the latest drift report raised the alert (contract 4)",
            value=float(report["alert"]),
        ),
        GaugeMetricFamily(
            "crediscore_drift_share",
            "Share of model features whose KS / chi2 p-value is below alpha",
            value=share,
        ),
    ]
    by_feature = GaugeMetricFamily(
        "crediscore_feature_psi",
        "PSI of each model feature, latest drift report",
        labels=["feature"],
    )
    for feature, value in psi.items():
        by_feature.add_metric([feature], value)
    families.append(by_feature)
    if auc_drop is not None:
        families.append(
            GaugeMetricFamily(
                "crediscore_auc_drop",
                "Reference AUC minus current AUC, latest drift report",
                value=auc_drop,
            )
        )
    return families


class DriftCollector(Collector):
    """Custom collector: re-reads the drift report at each scrape."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def collect(self) -> Iterable[Metric]:
        """Yield the drift gauges of the report (none if absent)."""
        return read_drift_gauges(self.path)


class ApiMetrics:
    """The API's metrics, in a registry of their own."""

    def __init__(self, drift_report: Path) -> None:
        """Create every metric of plan section 1.

        Args:
            drift_report: Drift report read at each scrape (contract 4).
        """
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "crediscore_requests",
            "HTTP requests by endpoint and status code",
            ["endpoint", "status"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "crediscore_request_latency_seconds",
            "Request latency in seconds, by endpoint",
            ["endpoint"],
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.decisions = Counter(
            "crediscore_decisions",
            "Decisions served, by D4 code",
            ["decision"],
            registry=self.registry,
        )
        for decision in DECISIONS:
            self.decisions.labels(decision=decision)
        self.proba = Histogram(
            "crediscore_proba",
            "Calibrated default probability served (unrounded)",
            buckets=PROBA_BUCKETS,
            registry=self.registry,
        )
        self.model_info = Gauge(
            "crediscore_model_info",
            "1 for the model version being served",
            ["version"],
            registry=self.registry,
        )
        self.registry.register(DriftCollector(drift_report))

    def observe_request(self, endpoint: str, status: int, seconds: float) -> None:
        """Count one request and record its latency.

        Args:
            endpoint: Route path (bounded set, see the API).
            status: HTTP status code.
            seconds: Wall-clock duration.
        """
        self.requests.labels(endpoint=endpoint, status=str(status)).inc()
        self.latency.labels(endpoint=endpoint).observe(seconds)

    def observe_predictions(
        self, probas: Sequence[float], decisions: Sequence[str]
    ) -> None:
        """Count the decisions and record the probabilities of served rows.

        Args:
            probas: Unrounded probabilities.
            decisions: One D4 code per probability.
        """
        for p, d in zip(probas, decisions, strict=True):
            self.decisions.labels(decision=d).inc()
            self.proba.observe(p)

    def set_model_version(self, version: str | None) -> None:
        """Expose `crediscore_model_info{version}` = 1, or nothing if None.

        Args:
            version: The served version, None when no model is loaded.
        """
        self.model_info.clear()
        if version is not None:
            self.model_info.labels(version=version).set(1)

    def render(self) -> bytes:
        """The registry in the Prometheus text exposition format."""
        return generate_latest(self.registry)
