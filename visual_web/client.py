"""Authenticated session client. API address is deployment configuration."""

import os
from urllib.parse import quote, urlsplit

import httpx


class APIError(Exception):
    def __init__(self, status):
        self.status = status
        super().__init__(f"Visual API request failed ({status})")


def backend_url():
    url = os.getenv("VISUAL_WEB_API_URL", "http://127.0.0.1:8080").rstrip("/")
    parsed = urlsplit(url)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.path
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Invalid backend address")
    return url


class Client:
    def __init__(self, token):
        if not isinstance(token, str) or not 1 <= len(token) <= 1024:
            raise APIError(401)
        self.token = token

    def request(self, method, path, *, binary=False, **kwargs):
        if not path.startswith("/api/v1/") and path not in ("/health", "/ready"):
            raise ValueError("Unsupported API path")
        try:
            with httpx.Client(
                base_url=backend_url(),
                headers={"Authorization": "Bearer " + self.token},
                follow_redirects=False,
                trust_env=False,
                timeout=httpx.Timeout(120, connect=5),
            ) as client:
                response = client.request(method, path, **kwargs)
        except httpx.RequestError:
            raise APIError("unreachable") from None
        if not response.is_success:
            raise APIError(response.status_code)
        if binary:
            if (
                len(response.content) > 256 * 1024
                or response.headers.get("content-type") != "image/jpeg"
            ):
                raise APIError("invalid preview")
            return response.content
        return {} if response.status_code == 204 else response.json()

    def get(self, path, **kwargs):
        return self.request("GET", "/api/v1/" + path, **kwargs)

    def post(self, path, **kwargs):
        return self.request("POST", "/api/v1/" + path, **kwargs)

    def media(self, id):
        return self.get("media/" + quote(id, safe=""))

    def preview(self, id):
        return self.get("media/" + quote(id, safe="") + "/preview", binary=True)
