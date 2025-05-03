"""Tests for analytics module."""

from datetime import datetime, timedelta

import pytest

from optimizer.analytics import (
    AnomalyDetector,
    AnomalyType,
    HistoricalAnalyzer,
    ReportGenerator,
    TrendAnalyzer,
    TrendDirection,
)
from tests.factories import make_spike_series, make_time_series


class TestHistoricalAnalyzer:
    """Test historical metrics analyzer."""

    def test_add_and_get_stats(self):
        """Should calculate stats for time period."""
        analyzer = HistoricalAnalyzer()
        base = datetime(2025, 1, 1, 10, 0, 0)

        for i in range(10):
            analyzer.add_point(
                timestamp=base + timedelta(minutes=i),
                cpu=50.0 + i,
                memory=60.0,
                replicas=2,
            )

        stats = analyzer.get_period_stats(base, base + timedelta(minutes=9))
        assert stats is not None
        assert stats.total_points == 10
        assert stats.cpu_mean == 54.5

    def test_empty_period_returns_none(self):
        """Should return None for empty period."""
        analyzer = HistoricalAnalyzer()
        base = datetime(2025, 1, 1, 10, 0, 0)

        stats = analyzer.get_period_stats(base, base + timedelta(hours=1))
        assert stats is None

    def test_hourly_pattern(self):
        """Should calculate average by hour."""
        analyzer = HistoricalAnalyzer()
        base = datetime(2025, 1, 1, 0, 0, 0)

        analyzer.add_point(base, cpu=50.0, memory=60.0, replicas=2)
        analyzer.add_point(base.replace(hour=12), cpu=80.0, memory=60.0, replicas=2)

        pattern = analyzer.get_hourly_pattern()
        assert pattern[0] == 50.0
        assert pattern[12] == 80.0

    def test_size_property(self):
        """Should track number of points."""
        analyzer = HistoricalAnalyzer()
        assert analyzer.size == 0

        analyzer.add_point(datetime.now(), cpu=50.0, memory=60.0, replicas=2)
        assert analyzer.size == 1


class TestAnomalyDetector:
    """Test anomaly detection."""

    def test_detect_spike(self):
        """Should detect spike anomaly."""
        detector = AnomalyDetector(std_threshold=2.0)
        values = make_spike_series(length=11, base=50.0, spike_value=100.0, spike_position=-1)

        anomalies = detector.detect(values.tolist())
        spikes = [a for a in anomalies if a.type == AnomalyType.SPIKE]

        assert len(spikes) >= 1
        assert spikes[0].value == 100.0

    def test_detect_drop(self):
        """Should detect drop anomaly."""
        detector = AnomalyDetector(std_threshold=2.0)
        values = make_spike_series(length=11, base=50.0, spike_value=10.0, spike_position=-1)

        anomalies = detector.detect(values.tolist())
        drops = [a for a in anomalies if a.type == AnomalyType.DROP]

        assert len(drops) >= 1

    def test_no_anomaly_stable_data(self):
        """Should not detect anomalies in stable data."""
        detector = AnomalyDetector()
        values = make_time_series(length=20, base=50.0)

        anomalies = detector.detect(values.tolist())
        assert len(anomalies) == 0

    def test_insufficient_data(self):
        """Should return empty for insufficient data."""
        detector = AnomalyDetector()
        assert detector.detect([50.0, 60.0]) == []


class TestTrendAnalyzer:
    """Test trend analysis."""

    @pytest.mark.parametrize(
        ("values", "expected_direction"),
        [
            ([10.0, 20.0, 30.0, 40.0, 50.0], TrendDirection.INCREASING),
            ([50.0, 40.0, 30.0, 20.0, 10.0], TrendDirection.DECREASING),
            ([50.0, 50.1, 49.9, 50.0, 50.2], TrendDirection.STABLE),
        ],
        ids=["increasing", "decreasing", "stable"],
    )
    def test_trend_direction(self, values, expected_direction):
        """Should detect correct trend direction."""
        analyzer = TrendAnalyzer(stability_threshold=0.5)
        result = analyzer.analyze(values)

        assert result is not None
        assert result.direction == expected_direction

    def test_increasing_trend_has_positive_slope(self):
        """Increasing trend should have positive slope."""
        analyzer = TrendAnalyzer(stability_threshold=0.5)
        result = analyzer.analyze([10.0, 20.0, 30.0, 40.0, 50.0])
        assert result.slope > 0

    def test_insufficient_data(self):
        """Should return None for < 3 values."""
        analyzer = TrendAnalyzer()
        assert analyzer.analyze([50.0, 60.0]) is None

    def test_moving_average(self):
        """Should calculate moving average."""
        analyzer = TrendAnalyzer()
        values = [10.0, 20.0, 30.0, 40.0, 50.0]

        ma = analyzer.get_moving_average(values, window=3)

        assert len(ma) == 3
        assert ma[0] == 20.0


class TestReportGenerator:
    """Test report generation."""

    def test_generate_report(self):
        """Should generate report from analysis."""
        analyzer = HistoricalAnalyzer()
        base = datetime(2025, 1, 1, 10, 0, 0)
        for i in range(10):
            analyzer.add_point(
                timestamp=base + timedelta(minutes=i),
                cpu=50.0 + i,
                memory=60.0,
                replicas=2,
            )

        stats = analyzer.get_period_stats(base, base + timedelta(minutes=9))
        trend = TrendAnalyzer().analyze([50.0 + i for i in range(10)])

        generator = ReportGenerator()
        report = generator.generate(stats, [], trend)

        assert report.total_points == 10
        assert report.trend == "increasing"

    def test_to_json(self):
        """Should export to JSON."""
        analyzer = HistoricalAnalyzer()
        base = datetime(2025, 1, 1)
        analyzer.add_point(base, cpu=50.0, memory=60.0, replicas=2)
        stats = analyzer.get_period_stats(base, base + timedelta(hours=1))

        generator = ReportGenerator()
        report = generator.generate(stats, [], None)
        json_str = generator.to_json(report)

        assert "cpu_stats" in json_str

    def test_to_html_uses_bootstrap(self):
        """Should use Bootstrap in HTML output."""
        analyzer = HistoricalAnalyzer()
        base = datetime(2025, 1, 1)
        analyzer.add_point(base, cpu=50.0, memory=60.0, replicas=2)
        stats = analyzer.get_period_stats(base, base + timedelta(hours=1))

        generator = ReportGenerator()
        report = generator.generate(stats, [], None)
        html = generator.to_html(report)

        assert "bootstrap" in html

    def test_generate_with_no_data(self):
        """Should handle None stats gracefully."""
        generator = ReportGenerator()
        report = generator.generate(None, [], None)

        assert report.total_points == 0
        assert report.trend == "unknown"
