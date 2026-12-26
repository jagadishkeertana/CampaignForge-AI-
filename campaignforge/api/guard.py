"""Checks on requests that must happen before the body is read.

* Size: once an upload to /companies has sent more than its limit, nothing more of it is kept, so a huge file never
  fills the disk (the form parser would first write all of it to a temporary file). What still
  arrives is thrown away, up to DISCARD times the limit, because a client that is cut off while it
  sends only sees a broken connection and not the message. Beyond that it is cut off.
* Origin: the API has no login, and a browser lets any website post a form to localhost. On every
  path, a request that can change something or start a paid run (any method but GET, HEAD and
  OPTIONS) is refused when a page of another site sent it; programs such as curl send no Origin.
"""
from __future__ import annotations

import re
from urllib.parse import urlsplit

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from campaignforge.company.uploads import MAX_LOGO_BYTES, MAX_PDF_BYTES, MAX_WORDS_BYTES, too_large

LIMITS = {"documents": (MAX_PDF_BYTES, "PDF"), "logo": (MAX_LOGO_BYTES, "logo"),
          "allowed-words": (MAX_WORDS_BYTES, "word list")}
FORM_BYTES = 64 * 1024       # room for the form around the file; the exact limit is checked later
DISCARD = 5
_UPLOAD = re.compile(r"/companies/[^/]+/(documents|logo|allowed-words)/?")


class _TooLarge(Exception):
    pass


class CompanyGuard:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] in ("GET", "HEAD", "OPTIONS"):
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        origin = headers.get("origin")
        if origin is not None and urlsplit(origin).netloc.lower() != headers.get("host", "").lower():
            await _refuse(403, "this request cannot be sent from another website")(scope, receive, send)
            return
        upload = _UPLOAD.fullmatch(scope["path"])
        if upload is None:
            await self.app(scope, receive, send)
            return
        limit, what = LIMITS[upload[1]]
        refusal = _refuse(422, too_large("the file", limit, what))
        length = headers.get("content-length", "")
        got, started, more = 0, False, True

        async def refuse() -> None:
            nonlocal got, more
            while more and got <= DISCARD * limit:
                message = await receive()
                got += len(message.get("body", b""))
                more = message.get("more_body", False)      # False also when the client has gone
            await refusal(scope, receive, send)

        if length.isdecimal() and int(length) > limit + FORM_BYTES:
            if int(length) > DISCARD * limit:
                more = False                                # far too much: do not even start reading
            await refuse()
            return

        async def counted() -> Message:
            nonlocal got, more
            message = await receive()
            got += len(message.get("body", b""))
            more = message.get("more_body", False)
            if got > limit + FORM_BYTES:
                raise _TooLarge
            return message

        async def watched(message: Message) -> None:
            # The form parser turns _TooLarge into its own 400: that answer is replaced below.
            nonlocal started
            if got <= limit + FORM_BYTES:
                started = True
                await send(message)

        try:
            await self.app(scope, counted, watched)
        except _TooLarge:
            pass
        if got > limit + FORM_BYTES and not started:
            await refuse()


def _refuse(status: int, detail: str) -> JSONResponse:
    return JSONResponse({"detail": detail}, status_code=status, headers={"Connection": "close"})
