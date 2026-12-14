from __future__ import annotations

import psutil


def get_ram_rss_mb() -> float:
    """Return current process resident set size (RSS) in MiB."""
    rss_bytes = psutil.Process().memory_info().rss
    return round(rss_bytes / (1024 * 1024), 2)
