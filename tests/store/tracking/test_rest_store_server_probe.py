from unittest import mock

import pytest
from packaging.version import Version

from mlflow.store.tracking.rest_store import RestStore
from mlflow.utils.rest_utils import MlflowHostCreds


@pytest.mark.parametrize(
    ("env_vars", "expected_timeout", "expected_max_retries"),
    [
        ({}, 3, 0),
        (
            {
                "MLFLOW_SERVER_PROBE_TIMEOUT": "8.5",
                "MLFLOW_SERVER_PROBE_MAX_RETRIES": "2",
            },
            8.5,
            2,
        ),
    ],
)
def test_server_version_check_uses_probe_timeout_and_retries(
    monkeypatch, env_vars, expected_timeout, expected_max_retries
):
    monkeypatch.delenv("MLFLOW_SERVER_PROBE_TIMEOUT", raising=False)
    monkeypatch.delenv("MLFLOW_SERVER_PROBE_MAX_RETRIES", raising=False)
    for key, value in env_vars.items():
        monkeypatch.setenv(key, value)
    creds = MlflowHostCreds("https://configured-probe-host")
    response = mock.MagicMock(status_code=200, text="3.5.0")
    RestStore._get_server_version.cache_clear()
    try:
        with mock.patch(
            "mlflow.store.tracking.rest_store.http_request",
            return_value=response,
        ) as mock_http:
            assert RestStore._get_server_version(creds) == Version("3.5.0")

        mock_http.assert_called_once_with(
            host_creds=creds,
            endpoint="/version",
            method="GET",
            timeout=expected_timeout,
            max_retries=expected_max_retries,
            retry_timeout_seconds=1,
            raise_on_status=True,
        )
    finally:
        RestStore._get_server_version.cache_clear()
