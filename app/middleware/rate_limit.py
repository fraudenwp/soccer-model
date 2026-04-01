"""Simple in-memory IP-based rate limiter middleware (sliding window).

No external dependencies — uses only stdlib + starlette.
Default: 60 requests / 60 seconds per IP.
"""

import time
from collections import defaultdict
from threading import Lock

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse


class RateLimitMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, max_requests: int = 60, window_seconds: int = 60):
        super().__init__(app)
        self._max = max_requests
        self._window = window_seconds
        self._hits: dict[str, list[float]] = defaultdict(list)
        self._lock = Lock()

    async def dispatch(self, request: Request, call_next):
        # Health endpoint is exempt — Docker healthchecks should not burn quota
        if request.url.path == "/health":
            return await call_next(request)

        ip = request.client.host if request.client else "unknown"
        now = time.time()
        cutoff = now - self._window

        with self._lock:
            hits = self._hits[ip]
            # Evict timestamps outside the current window
            while hits and hits[0] < cutoff:
                hits.pop(0)
            if len(hits) >= self._max:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Too many requests. Slow down."},
                    headers={"Retry-After": str(self._window)},
                )
            hits.append(now)

        return await call_next(request)
