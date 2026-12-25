"""Lightweight progress-bar helper with automatic tqdm / Jupyter / ASCII fallback."""

from __future__ import annotations

import sys
import time
from typing import Any


class _NoOpProgress:
    """Zero-overhead dummy progress bar when progress reporting is disabled."""

    def update(self, n: int = 1) -> None:
        pass

    def set_postfix(self, ordered_dict: dict[str, Any] | None = None, **kwargs: Any) -> None:
        pass

    def close(self) -> None:
        pass

    def __enter__(self) -> _NoOpProgress:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


class _FallbackProgress:
    """Zero-dependency single-line stderr progress bar when ``tqdm`` is unavailable."""

    def __init__(
        self,
        total: int | None,
        desc: str = "",
        unit: str = "it",
        leave: bool = True,
    ) -> None:
        self.total = total
        self.desc = desc
        self.unit = unit
        self.leave = leave
        self.n = 0
        self._t0 = time.perf_counter()
        self._last_render = 0.0
        self._postfix = ""
        self._render(force=True)

    def update(self, n: int = 1) -> None:
        self.n += n
        now = time.perf_counter()
        if (now - self._last_render) >= 0.1 or (self.total is not None and self.n >= self.total):
            self._render(force=True)

    def set_postfix(self, ordered_dict: dict[str, Any] | None = None, **kwargs: Any) -> None:
        items = dict(ordered_dict or {})
        items.update(kwargs)
        parts = []
        for k, v in items.items():
            if isinstance(v, float):
                parts.append(f"{k}={v:.4f}")
            else:
                parts.append(f"{k}={v}")
        self._postfix = ", ".join(parts)

    def _render(self, *, force: bool = False) -> None:
        if not force:
            return
        self._last_render = time.perf_counter()
        elapsed = max(self._last_render - self._t0, 1e-6)
        rate = self.n / elapsed
        prefix = f"{self.desc}: " if self.desc else ""
        suffix = f" | {self._postfix}" if self._postfix else ""

        if self.total and self.total > 0:
            frac = min(1.0, self.n / self.total)
            width = 24
            filled = int(round(width * frac))
            bar = "#" * filled + "-" * (width - filled)
            eta = (self.total - self.n) / rate if rate > 0 else 0.0
            line = (
                f"\r{prefix}[{bar}] {self.n}/{self.total} ({100.0 * frac:5.1f}%) "
                f"[{elapsed:5.1f}s<{eta:4.1f}s, {rate:5.1f}{self.unit}/s]{suffix}"
            )
        else:
            line = f"\r{prefix}{self.n} {self.unit} [{elapsed:5.1f}s, {rate:5.1f}{self.unit}/s]{suffix}"

        sys.stderr.write(line)
        sys.stderr.flush()

    def close(self) -> None:
        self._render(force=True)
        if self.leave:
            sys.stderr.write("\n")
        else:
            sys.stderr.write("\r" + " " * 100 + "\r")
        sys.stderr.flush()

    def __enter__(self) -> _FallbackProgress:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


class _TqdmProgressWrapper:
    """Thin wrapper normalizing ``tqdm.auto.tqdm`` postfix formatting."""

    def __init__(self, bar: Any) -> None:
        self._bar = bar

    def update(self, n: int = 1) -> None:
        self._bar.update(n)

    def set_postfix(self, ordered_dict: dict[str, Any] | None = None, **kwargs: Any) -> None:
        items = dict(ordered_dict or {})
        items.update(kwargs)
        formatted = {
            k: (f"{v:.4f}" if isinstance(v, float) else v)
            for k, v in items.items()
        }
        self._bar.set_postfix(formatted, refresh=False)

    def close(self) -> None:
        self._bar.close()

    def __enter__(self) -> _TqdmProgressWrapper:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def make_progress(
    total: int | None,
    *,
    desc: str = "",
    enabled: bool = False,
    unit: str = "it",
    leave: bool = True,
) -> Any:
    """Create a progress bar (``tqdm.auto`` if installed, else ASCII fallback).

    Returns a zero-overhead no-op handle when ``enabled=False``.
    """
    if not enabled:
        return _NoOpProgress()

    try:
        from tqdm.auto import tqdm
    except ImportError:
        return _FallbackProgress(total=total, desc=desc, unit=unit, leave=leave)

    bar = tqdm(
        total=total,
        desc=desc,
        unit=unit,
        leave=leave,
        dynamic_ncols=True,
    )
    return _TqdmProgressWrapper(bar)
