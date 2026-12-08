# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Secure secret retrieval with Google Cloud Secret Manager and local `.env` fallback.

Zero hardcoded API keys or credentials:
- Locally, secrets are read from environment variables loaded from `.env` (gitignored).
- In GCP (when `USE_SECRET_MANAGER=true`), secrets are fetched from Secret Manager.
- Only non-empty secrets are cached so transient RPC errors are never cached forever.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger("order_guard.secrets")

_SECRET_CACHE: dict[tuple[str, str, str, str], str] = {}


def clear_secret_cache() -> None:
    """Clear the in-process secret cache (useful in tests or after rotation)."""
    _SECRET_CACHE.clear()


def get_secret(
    secret_name: str,
    *,
    env_var: str | None = None,
    project_id: str | None = None,
    version: str = "latest",
    default: str | None = None,
) -> str | None:
    """Retrieve a secret from local env or Google Cloud Secret Manager.

    Args:
        secret_name: Secret ID in Google Cloud Secret Manager.
        env_var: Local environment variable name checked first (defaults to uppercased `secret_name`).
        project_id: GCP project ID (defaults to `GOOGLE_CLOUD_PROJECT`).
        version: Secret version to access in Secret Manager.
        default: Fallback value when neither env nor Secret Manager provides a value.

    Returns:
        The secret string if available, otherwise `default`.
    """
    target_env = env_var or secret_name.upper().replace("-", "_")
    use_sm = os.environ.get("USE_SECRET_MANAGER", "").lower() in {"1", "true", "yes"}
    resolved_project = project_id or os.environ.get("GOOGLE_CLOUD_PROJECT") or ""
    cache_key = (secret_name, target_env, resolved_project, version)

    if cache_key in _SECRET_CACHE:
        return _SECRET_CACHE[cache_key]

    if not use_sm:
        local_value = os.environ.get(target_env)
        if local_value:
            _SECRET_CACHE[cache_key] = local_value
            return local_value
        return default

    if resolved_project and resolved_project != "your-gcp-project-id":
        try:
            from google.cloud import secretmanager

            client = secretmanager.SecretManagerServiceClient()
            resource_name = (
                f"projects/{resolved_project}/secrets/{secret_name}/versions/{version}"
            )
            response = client.access_secret_version(request={"name": resource_name})
            payload = response.payload.data.decode("utf-8").strip()
            if payload:
                _SECRET_CACHE[cache_key] = payload
                return payload
        except Exception as exc:
            logger.warning(
                "Secret Manager lookup failed for '%s' (%s); falling back to env.",
                secret_name,
                type(exc).__name__,
            )

    fallback = os.environ.get(target_env) or default
    if fallback:
        _SECRET_CACHE[cache_key] = fallback
    return fallback
