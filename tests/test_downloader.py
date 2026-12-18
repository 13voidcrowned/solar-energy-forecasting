"""Unit tests for the NREL NSRDB API client (with mocked HTTP responses)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from solar_forecast.config import NRELConfig
from solar_forecast.data.downloader import NRELClient, NRELDownloadError


class TestDownloader(unittest.TestCase):
    def test_missing_credentials_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            NRELClient(NRELConfig(api_key="", email="user@example.com"))
        with self.assertRaises(ValueError):
            NRELClient(NRELConfig(api_key="test-key", email=""))

    def test_download_year_saves_zip_archive(self) -> None:
        mock_session = MagicMock()
        post_resp = MagicMock()
        post_resp.status_code = 200
        post_resp.json.return_value = {
            "errors": [],
            "outputs": {"downloadUrl": "https://example.com/solar.zip", "message": "ok"},
        }
        get_resp = MagicMock()
        get_resp.status_code = 200
        get_resp.content = b"PK\x03\x04fakezippayload"

        mock_session.request.side_effect = [post_resp, get_resp]

        cfg = NRELConfig(api_key="dummy-key", email="dev@example.com", rate_limit_delay_s=0.0)
        client = NRELClient(cfg, session=mock_session)

        with tempfile.TemporaryDirectory() as tmp:
            out_path = client.download_year("2020", "20632", Path(tmp))
            self.assertTrue(out_path.is_file())
            self.assertEqual(out_path.suffix, ".zip")
            self.assertEqual(out_path.read_bytes(), b"PK\x03\x04fakezippayload")

    def test_nrel_error_payload_raises_download_error(self) -> None:
        mock_session = MagicMock()
        post_resp = MagicMock()
        post_resp.status_code = 200
        post_resp.json.return_value = {"errors": ["Invalid API key"]}
        mock_session.request.return_value = post_resp

        cfg = NRELConfig(api_key="bad-key", email="dev@example.com")
        client = NRELClient(cfg, session=mock_session)

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(NRELDownloadError):
                client.download_year("2020", "20632", Path(tmp))


if __name__ == "__main__":
    unittest.main()
