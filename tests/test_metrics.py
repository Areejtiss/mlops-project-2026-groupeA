"""Tests for the Prometheus metrics of the API (plan section 1, contract 4)."""

import json
from pathlib import Path

import pytest
from prometheus_client.parser import text_string_to_metric_families

from crediscore.monitoring.metrics import ApiMetrics


def samples(
    metrics: ApiMetrics,
) -> dict[tuple[str, tuple[tuple[str, str], ...]], float]:
    """Every exposed sample, keyed by (name, sorted labels)."""
    out = {}
    for family in text_string_to_metric_families(metrics.render().decode("utf-8")):
        for s in family.samples:
            out[(s.name, tuple(sorted(s.labels.items())))] = s.value
    return out


def names(metrics: ApiMetrics) -> set[str]:
    return {name for name, _ in samples(metrics)}


def write_report(path: Path, **overrides: object) -> Path:
    report: dict[str, object] = {
        "timestamp": "2026-11-25T00:14:29+00:00",
        "drift_share": 0.1707,
        "psi": {"AMT_INCOME_TOTAL": 0.2624, "AMT_CREDIT": 0.2314},
        "ks": {"AMT_INCOME_TOTAL": 0.0},
        "chi2": {},
        "auc_drop": 0.0091,
        "alert": True,
        "prediction": None,
        "fairness": None,
    }
    report.update(overrides)
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


def test_request_counter_and_latency_histogram(tmp_path: Path) -> None:
    m = ApiMetrics(drift_report=tmp_path / "none.json")
    m.observe_request("/predict", 200, 0.012)
    m.observe_request("/predict", 200, 0.020)
    m.observe_request("/predict", 422, 0.001)
    s = samples(m)
    assert (
        s[("crediscore_requests_total", (("endpoint", "/predict"), ("status", "200")))]
        == 2
    )
    assert (
        s[("crediscore_requests_total", (("endpoint", "/predict"), ("status", "422")))]
        == 1
    )
    assert (
        s[("crediscore_request_latency_seconds_count", (("endpoint", "/predict"),))]
        == 3
    )
    assert s[
        ("crediscore_request_latency_seconds_sum", (("endpoint", "/predict"),))
    ] == pytest.approx(0.033)


def test_decisions_and_proba_histogram(tmp_path: Path) -> None:
    m = ApiMetrics(drift_report=tmp_path / "none.json")
    m.observe_predictions([0.01, 0.2, 0.9], ["ACCEPTE", "A_ETUDIER", "REFUSE"])
    m.observe_predictions([0.02], ["ACCEPTE"])
    s = samples(m)
    assert s[("crediscore_decisions_total", (("decision", "ACCEPTE"),))] == 2
    assert s[("crediscore_decisions_total", (("decision", "A_ETUDIER"),))] == 1
    assert s[("crediscore_decisions_total", (("decision", "REFUSE"),))] == 1
    assert s[("crediscore_proba_count", ())] == 4
    assert s[("crediscore_proba_sum", ())] == pytest.approx(1.13)


def test_the_three_decisions_are_exposed_at_zero_before_any_request(
    tmp_path: Path,
) -> None:
    s = samples(ApiMetrics(drift_report=tmp_path / "none.json"))
    for d in ("ACCEPTE", "A_ETUDIER", "REFUSE"):
        assert s[("crediscore_decisions_total", (("decision", d),))] == 0


def test_model_info_gauge_keeps_only_the_current_version(tmp_path: Path) -> None:
    m = ApiMetrics(drift_report=tmp_path / "none.json")
    m.set_model_version("3")
    m.set_model_version("4")
    s = samples(m)
    assert s[("crediscore_model_info", (("version", "4"),))] == 1
    assert ("crediscore_model_info", (("version", "3"),)) not in s
    m.set_model_version(None)
    assert "crediscore_model_info" not in names(m)


def test_drift_gauges_come_from_the_report(tmp_path: Path) -> None:
    m = ApiMetrics(drift_report=write_report(tmp_path / "latest.json"))
    s = samples(m)
    assert s[("crediscore_drift_alert", ())] == 1
    assert s[("crediscore_drift_share", ())] == pytest.approx(0.1707)
    assert s[
        ("crediscore_feature_psi", (("feature", "AMT_INCOME_TOTAL"),))
    ] == pytest.approx(0.2624)
    assert s[("crediscore_feature_psi", (("feature", "AMT_CREDIT"),))] == (
        pytest.approx(0.2314)
    )
    assert s[("crediscore_auc_drop", ())] == pytest.approx(0.0091)


def test_drift_gauges_are_reread_on_every_scrape(tmp_path: Path) -> None:
    path = write_report(tmp_path / "latest.json", alert=True)
    m = ApiMetrics(drift_report=path)
    assert samples(m)[("crediscore_drift_alert", ())] == 1
    write_report(path, alert=False, drift_share=0.05)
    s = samples(m)
    assert s[("crediscore_drift_alert", ())] == 0
    assert s[("crediscore_drift_share", ())] == pytest.approx(0.05)


def test_null_auc_drop_leaves_its_gauge_absent(tmp_path: Path) -> None:
    m = ApiMetrics(drift_report=write_report(tmp_path / "r.json", auc_drop=None))
    got = names(m)
    assert "crediscore_auc_drop" not in got
    assert "crediscore_drift_alert" in got


@pytest.mark.parametrize("content", [None, "{not json", "[]", '{"alert": "yes"}'])
def test_missing_or_broken_report_gives_no_drift_gauge_and_no_error(
    tmp_path: Path, content: str | None
) -> None:
    path = tmp_path / "latest.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    got = names(ApiMetrics(drift_report=path))
    for gauge in (
        "crediscore_drift_alert",
        "crediscore_drift_share",
        "crediscore_feature_psi",
        "crediscore_auc_drop",
    ):
        assert gauge not in got
    assert "crediscore_decisions_total" in got


def test_registries_are_independent(tmp_path: Path) -> None:
    a = ApiMetrics(drift_report=tmp_path / "none.json")
    b = ApiMetrics(drift_report=tmp_path / "none.json")
    a.observe_request("/health", 200, 0.001)
    assert (
        "crediscore_requests_total",
        (("endpoint", "/health"), ("status", "200")),
    ) not in samples(b)
