"""Report generation for analytics."""

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader

logger = logging.getLogger(__name__)

TEMPLATES_DIR = Path(__file__).parent / "templates"
DATE_FORMAT = "%d %b %Y, %H:%M"


def _format_datetime(dt: datetime | None) -> str:
    """Format datetime for display."""
    if dt is None:
        return ""
    return dt.strftime(DATE_FORMAT)


@dataclass
class AnalyticsReport:
    """Generated analytics report."""

    generated_at: str
    period_start: str
    period_end: str
    total_points: int
    cpu_stats: dict[str, float]
    memory_stats: dict[str, float]
    anomalies_count: int
    trend: str


class ReportGenerator:
    """Generate reports in various formats."""

    def __init__(self) -> None:
        """Initialize with Jinja2 environment."""
        self._env = Environment(
            loader=FileSystemLoader(TEMPLATES_DIR),
            autoescape=True,
        )

    def generate(
        self,
        period_stats: Any,
        anomalies: list,
        trend_result: Any,
    ) -> AnalyticsReport:
        """Generate report from analysis results."""
        return AnalyticsReport(
            generated_at=_format_datetime(datetime.now()),
            period_start=_format_datetime(period_stats.start) if period_stats else "",
            period_end=_format_datetime(period_stats.end) if period_stats else "",
            total_points=period_stats.total_points if period_stats else 0,
            cpu_stats={
                "mean": round(period_stats.cpu_mean, 2) if period_stats else 0,
                "std": round(period_stats.cpu_std, 2) if period_stats else 0,
                "min": round(period_stats.cpu_min, 2) if period_stats else 0,
                "max": round(period_stats.cpu_max, 2) if period_stats else 0,
            },
            memory_stats={
                "mean": round(period_stats.memory_mean, 2) if period_stats else 0,
                "std": round(period_stats.memory_std, 2) if period_stats else 0,
            },
            anomalies_count=len(anomalies),
            trend=trend_result.direction.value if trend_result else "unknown",
        )

    def to_json(self, report: AnalyticsReport) -> str:
        """Export report to JSON."""
        return json.dumps(asdict(report), indent=2)

    def to_html(self, report: AnalyticsReport) -> str:
        """Export report to HTML using Jinja2 template."""
        template = self._env.get_template("report.html")
        return template.render(**asdict(report))
