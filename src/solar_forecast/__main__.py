"""Module entrypoint for `python -m solar_forecast`."""

from __future__ import annotations

from solar_forecast.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
