"""Client for downloading hourly solar irradiance datasets from the NREL NSRDB API."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Iterable

import requests

from solar_forecast.config import NRELConfig

logger = logging.getLogger(__name__)


class NRELDownloadError(RuntimeError):
    """Raised when the NREL NSRDB API returns an error or invalid payload."""


class NRELClient:
    """HTTP client for querying and downloading NREL NSRDB solar datasets."""

    def __init__(self, config: NRELConfig, session: requests.Session | None = None) -> None:
        if not config.api_key:
            raise ValueError(
                "NREL API key is required. Set the NREL_API_KEY environment variable."
            )
        if not config.email:
            raise ValueError(
                "NREL email is required. Set the NREL_EMAIL environment variable."
            )
        self.config = config
        self.session = session or requests.Session()

    def _parse_response_json(self, response: requests.Response) -> dict:
        """Validate HTTP status and JSON error fields from an NREL response."""
        if response.status_code != 200:
            raise NRELDownloadError(
                f"NREL API request failed ({response.status_code} {response.reason}): "
                f"{response.text[:300]}"
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise NRELDownloadError(
                f"Failed to parse NREL response as JSON: {response.text[:300]}"
            ) from exc

        errors = payload.get("errors") or []
        if errors:
            raise NRELDownloadError(f"NREL API returned errors: {'; '.join(map(str, errors))}")
        return payload

    def _request_with_retry(self, method: str, url: str, **kwargs) -> requests.Response:
        """Execute an HTTP request with exponential backoff on transient failures."""
        last_exc: Exception | None = None
        for attempt in range(1, self.config.max_retries + 1):
            try:
                response = self.session.request(
                    method,
                    url,
                    timeout=self.config.request_timeout_s,
                    **kwargs,
                )
                if response.status_code >= 500 and attempt < self.config.max_retries:
                    logger.warning(
                        "Transient NREL server error (%s) on attempt %d/%d; retrying...",
                        response.status_code,
                        attempt,
                        self.config.max_retries,
                    )
                    time.sleep(2 ** (attempt - 1))
                    continue
                return response
            except requests.RequestException as exc:
                last_exc = exc
                if attempt == self.config.max_retries:
                    break
                logger.warning(
                    "Network error on attempt %d/%d (%s); retrying...",
                    attempt,
                    self.config.max_retries,
                    exc,
                )
                time.sleep(2 ** (attempt - 1))
        raise NRELDownloadError(f"Request to {url} failed after retries: {last_exc}") from last_exc

    def download_year(self, year: str, location_id: str, output_dir: Path) -> Path:
        """Request and download a single year/location archive from NREL NSRDB."""
        output_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "attributes": self.config.attributes,
            "interval": self.config.interval,
            "to_utc": "false",
            "include_leap_day": "true",
            "api_key": self.config.api_key,
            "email": self.config.email,
            "names": [year],
            "location_ids": location_id,
        }
        headers = {"x-api-key": self.config.api_key}

        logger.info("Requesting NREL data for year=%s location_id=%s", year, location_id)
        api_resp = self._request_with_retry("POST", self.config.base_url, data=payload, headers=headers)
        meta = self._parse_response_json(api_resp)

        download_url = meta.get("outputs", {}).get("downloadUrl")
        if not download_url:
            raise NRELDownloadError("NREL response did not include outputs.downloadUrl")

        file_resp = self._request_with_retry("GET", download_url)
        if file_resp.status_code != 200:
            raise NRELDownloadError(
                f"Failed to download NREL payload ({file_resp.status_code}) from {download_url}"
            )

        suffix = ".zip" if file_resp.content[:2] == b"PK" else ".csv"
        dest = output_dir / f"solar_{location_id}_{year}{suffix}"
        dest.write_bytes(file_resp.content)
        logger.info("Saved %s (%d bytes)", dest, len(file_resp.content))
        return dest

    def download_all(
        self,
        output_dir: Path,
        years: Iterable[str] | None = None,
        points: Iterable[str] | None = None,
    ) -> list[Path]:
        """Download all configured years and location IDs into output_dir."""
        target_years = list(years or self.config.years)
        target_points = list(points or self.config.points)
        saved_paths: list[Path] = []

        for year in target_years:
            for point in target_points:
                path = self.download_year(year=str(year), location_id=str(point), output_dir=output_dir)
                saved_paths.append(path)
                if self.config.rate_limit_delay_s > 0:
                    time.sleep(self.config.rate_limit_delay_s)

        return saved_paths
