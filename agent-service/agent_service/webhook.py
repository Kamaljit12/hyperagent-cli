"""
HMAC-signed async webhook client.

Posts WebhookPayload to callback_url with header:
  X-Agent-Signature: sha256=<hmac-hex>

Your app verifies the signature with the shared WEBHOOK_HMAC_SECRET.
"""

import hashlib
import hmac
import json
import logging
from typing import Optional

import httpx

from .config import settings
from .llm.router import docker_safe_api_base
from .schemas.webhooks import WebhookPayload

log = logging.getLogger(__name__)

_MAX_RETRIES = 3
_TIMEOUT = 10.0


def _sign(payload_bytes: bytes) -> str:
    mac = hmac.new(
        settings.webhook_hmac_secret.encode(),
        payload_bytes,
        hashlib.sha256,
    )
    return f"sha256={mac.hexdigest()}"


async def send_webhook(callback_url: str, payload: WebhookPayload) -> None:
    """Fire-and-forget signed webhook with exponential-backoff retries."""
    # Rewrite localhost/127.0.0.1 → host.docker.internal so webhooks sent
    # from inside Docker reach the caller's server on the host machine.
    callback_url = docker_safe_api_base(callback_url)
    body = payload.model_dump_json().encode()
    signature = _sign(body)

    headers = {
        "Content-Type": "application/json",
        "X-Agent-Signature": signature,
        "User-Agent": "agent-service/1.0",
    }

    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                resp = await client.post(callback_url, content=body, headers=headers)
                resp.raise_for_status()
                log.info(
                    "Webhook %s → %s [%d] attempt=%d",
                    payload.event, callback_url, resp.status_code, attempt,
                )
                return
            except httpx.HTTPError as exc:
                log.warning(
                    "Webhook attempt %d/%d failed for %s: %s",
                    attempt, _MAX_RETRIES, payload.event, exc,
                )
                if attempt == _MAX_RETRIES:
                    log.error("Webhook %s permanently failed after %d attempts", payload.event, _MAX_RETRIES)


def verify_signature(body: bytes, signature_header: Optional[str]) -> bool:
    """
    Helper your app can use to verify incoming webhook signatures.
    Returns True if the signature matches.
    """
    if not signature_header:
        return False
    expected = _sign(body)
    return hmac.compare_digest(expected, signature_header)
