from io import BytesIO
import json
from pathlib import Path
import socket
import ssl
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from traffic_sensing.apify_runtime import error_details, run_dataset
from traffic_sensing.network import verified_context


class NetworkTests(unittest.TestCase):
    def test_trusted_roots_exist_and_tls_verification_remains_enabled(self):
        context = verified_context()
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(context.check_hostname)
        self.assertGreater(context.cert_store_stats()["x509_ca"], 0)

    def test_certificate_and_dns_errors_are_distinguished(self):
        certificate = URLError(ssl.SSLCertVerificationError(1, "unable to get local issuer certificate"))
        self.assertEqual(error_details(certificate, "")["kind"], "tls_certificate")
        dns = URLError(socket.gaierror(8, "name not known"))
        self.assertEqual(error_details(dns, "")["kind"], "dns_error")

    def test_provider_error_is_actionable_and_credentials_are_redacted(self):
        secret = "apify_api_exampleSecret123"
        body = json.dumps({"error": {"type": "invalid-token", "message": f"Invalid {secret}; Bearer {secret}"}})
        error = HTTPError("https://api.apify.com", 401, "Unauthorized", {}, BytesIO(body.encode()))
        details = error_details(error, secret)
        self.assertEqual(details["http_status"], 401)
        self.assertEqual(details["provider_error_type"], "invalid-token")
        self.assertNotIn(secret, json.dumps(details))

    def test_start_failure_reports_reason_and_does_not_retry(self):
        error = URLError(ssl.SSLCertVerificationError(1, "unable to get local issuer certificate"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.json"
            with patch("traffic_sensing.apify_runtime.api_request", side_effect=error) as request:
                with self.assertRaisesRegex(RuntimeError, "tls_certificate"):
                    run_dataset("actor", {}, path, "secret")
                self.assertEqual(request.call_count, 1)
            saved = json.loads(path.with_suffix(".metadata.json").read_text())
            self.assertEqual(saved["request_phase"], "start_run")
            self.assertEqual(saved["client_error"]["kind"], "tls_certificate")
            self.assertNotIn("run_id", saved)


if __name__ == "__main__":
    unittest.main()
