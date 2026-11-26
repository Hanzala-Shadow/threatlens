import asyncio
import time

from scanner.supervisor import REQUEST_SECONDS

MAX_REQUEST_BYTES = 16384


class RequestLimits:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] != "/v1/scanner/scan":
            return await self.app(scope, receive, send)
        from scanner.app import error_response
        started = time.monotonic()
        scope.setdefault("state", {})["deadline"] = started + REQUEST_SECONDS
        total = 0
        sent = False

        async def limited_receive():
            nonlocal total
            message = await receive()
            total += len(message.get("body", b""))
            if total > MAX_REQUEST_BYTES:
                raise BodyLimit
            return message

        async def tracked_send(message):
            nonlocal sent
            if message["type"] == "http.response.start":
                sent = True
            await send(message)

        try:
            await asyncio.wait_for(self.app(scope, limited_receive, tracked_send), REQUEST_SECONDS)
        except (asyncio.TimeoutError, BodyLimit) as exc:
            if sent:
                return
            limited = isinstance(exc, BodyLimit)
            response = error_response(None, None, "LIMIT_EXCEEDED" if limited else "TIMEOUT",
                "Request body exceeds the byte limit." if limited else "Scanner exceeded the whole-request time limit.",
                http=413 if limited else 200, duration=int((time.monotonic() - started) * 1000))
            response.headers["connection"] = "close"
            await response(scope, receive, send)


class BodyLimit(BaseException):
    pass
