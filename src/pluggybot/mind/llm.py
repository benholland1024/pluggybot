"""OpenAI-compatible chat endpoints as the overseer's client (issues #15, #19).

The overseer's injection seam has always been "anything with
`.messages.create(**kwargs)` returning an object with `.content` and
`.usage`" -- the Anthropic client's shape, and the seam every fake in
tests/test_overseer.py already speaks. This module adapts an OpenAI-style
`/chat/completions` endpoint to THAT seam, so `Overseer._call`, its
validation, its metering and its fallback machinery do not know or care which
vendor -- or which machine -- answered.

Three endpoints wear the one adapter, because the protocol is the same one:

  huggingface        the HF Inference Providers router. Where candidate models
                     are MEASURED (`scripts/overseer_probe.py --model
                     Qwen/...`) and where per-provider pricing comes from, so
                     the cost report has honest numbers instead of a hardcoded
                     table. Needs `$HF_TOKEN`.
  local              a model on this machine -- ollama, llama.cpp's server,
                     anything speaking the same protocol on `$PLUGGY_OVERSEER_
                     URL` (default `http://localhost:11434/v1`, ollama's).
                     No token, no network, no bill.
  openai-compatible  the same shape pointed at somebody else's endpoint, with
                     `$PLUGGY_OVERSEER_KEY` if it wants one.

...and `anthropic` is the fourth backend, which is the SDK rather than this
module. `build_client` is the one place that knows all four, so nothing above
it has a vendor branch. `resolve_backend("auto", model)` keeps issue #15's
rule -- every HF id is `org/name` and no Anthropic id contains a slash -- so
a deployment that only ever set `$PLUGGY_MODEL` is routed exactly as it was.

Differences from the Anthropic path, and how they are handled:

  - No prompt caching. The router bills full input tokens every call; the
    stable/volatile prompt split is kept anyway (some providers, and every
    local runtime, reuse the KV cache for LATENCY), and the usage shim
    reports the cache fields as 0, so `cacheHitRate: 0` is the HONEST
    reading here rather than the 4096-token floor the Anthropic path
    documents.
  - Structured outputs are endpoint-dependent. The request carries the same
    JSON schema as OpenAI-style `response_format`, which is what makes a
    small model safe here: `action` is an ENUM of the menu, so a decoder
    honouring the schema cannot emit an action that does not exist. An
    endpoint that rejects the field (a 4xx naming it) gets ONE retry with
    the schema spelled out in the system text instead -- and `constrained`
    goes False, because "the menu is enforced at the decoder" and "the menu
    is enforced only by validate() after the fact" are different guarantees
    and the operator should be told which one is running. The overseer's
    `_extract_json` + `validate` remain the last word either way.
  - A missing token fails at CONSTRUCTION, not on the first request (the
    opposite of `anthropic.Anthropic()`, whose late failure is why the
    cool-off exists). The overseer's client property already catches this and
    resolves to `fallback:no-client`, which is the right story: there is
    nothing to back off from when nothing could ever have been dialled.
  - Reasoning models may prefix their answer with a `<think>` block. It is
    stripped before parsing, because "the model reasoned first" and "the
    model did not answer JSON" are different events and only the second
    should become `fallback:garbled`.

Stdlib `urllib` on purpose: the serving image installs six pinned packages
(deploy/requirements-serve.txt) and this backend should not grow that list to
talk to one HTTP endpoint sixty times an hour -- least of all to talk to one
on localhost.
"""

import http.client
import json
import os
import urllib.error
import urllib.request
from time import monotonic
from types import SimpleNamespace

#: Which backend decides. `auto` is the default and infers from the model id,
#: which is what every deployment written before issue #19 relies on.
BACKENDS = ("auto", "anthropic", "huggingface", "local", "openai-compatible")
#: The backends this module serves; `anthropic` is the SDK, in `build_client`.
CHAT_BACKENDS = ("huggingface", "local", "openai-compatible")

TOKEN_ENV = "HF_TOKEN"
#: A key for a THIRD-PARTY OpenAI-compatible endpoint. Separate from
#: `$HF_TOKEN` on purpose: they are different secrets for different hosts, and
#: one variable holding "whichever one is in play" is how the wrong one gets
#: sent to the wrong place.
KEY_ENV = "PLUGGY_OVERSEER_KEY"
#: Where the local / third-party endpoint lives. Not a flag on the serving
#: image, like every other deploy knob.
URL_ENV = "PLUGGY_OVERSEER_URL"

ROUTER = "https://router.huggingface.co/v1"
#: ollama's OpenAI-compatible endpoint, which is what `--overseer-backend
#: local` means on a box with nothing else configured.
LOCAL_URL = "http://localhost:11434/v1"
#: The default local model, and the reason is the card rather than a
#: preference: an 8B at Q4 is ~4.5-5 GB, which fits a 6 GB GTX 1660 Super with
#: room for KV cache, and a 4B instruct leaves considerably more. Instruct
#: rather than thinking -- a thinking model spends its `max_tokens` budget on
#: `<think>` and truncates before the answer (docs/Overseer.md §6, measured).
LOCAL_MODEL = "qwen3:4b-instruct"
#: ⚠ A LOCAL DECISION IS NOT AN API DECISION, and the difference is the model
#: LOAD. Measured here (GTX 1660 Super, 6 GB, qwen3:4b-instruct, the real
#: 11 kB prompt): a warm decision is 3.4-5.5 s, and the first one after the
#: weights are out of VRAM is **27.3 s**. The Anthropic path's 8 s deadline
#: therefore turned every mission's opening decision into a guaranteed
#: `fallback:timeout` -- measured, three for three, before this constant
#: existed -- and ollama unloads an idle model after five minutes, so a robot
#: coming back from a long errand pays it again. The budget, the cool-off and
#: the fallback are untouched; only the number they are measured against
#: moves, and it moves because the endpoint is genuinely different.
#:
#: ⚠ It is now a FLOOR rather than the local answer (see `default_timeout`).
#: Since issue #117 the API deadline is 90 s and covers the cold load on its
#: own, so this number stops being the one that bites -- but it is kept, and
#: kept measured, because it is the only thing in the tree that knows how
#: long a model takes to reach VRAM. If the API deadline ever comes back
#: down, the local path must not come down with it.
LOCAL_TIMEOUT_S = 45.0

#: What every request says it is. ⚠ NOT DECORATION (issue #225): a
#: Cloudflare WAF in front of at least one of the router's providers answers
#: urllib's default `Python-urllib/3.x` with a 403 HTML page and the same
#: body under any other name with a 200 -- measured on gpt-oss-120b and
#: Qwen3.5-9B, every call, and the 4B on nscale never met it. The router
#: picks the provider per request, so without this a served robot is one
#: re-route away from `fallback:offline` on every decision.
USER_AGENT = "pluggybot/0.1 (+https://github.com/benholland1024/pluggybot)"

#: Answer-format instructions for the one-retry path when an endpoint rejects
#: `response_format`. Kept terse: the schema itself rides along, and the
#: overseer's validate() is what actually enforces it.
FORMAT_NOTE = ("\n\nANSWER FORMAT\n\nAnswer with a single JSON object and "
               "nothing else -- no prose around it, no code fences. It must "
               "match this JSON schema exactly:\n")


#: The picture's media type, wherever a request carries one (issue #275).
IMAGE_MEDIA_TYPE = "image/jpeg"


def image_part(backend: str, b64: str) -> dict:
  """One picture as a content part of a user turn, in the backend's own
  shape (issue #275): the Anthropic SDK's `image` block with a base64
  source, and the OpenAI-style `image_url` data URL everywhere else --
  the router, a local runtime and a stranger's endpoint all speak the
  latter. MEASURED on the router (2026-09-21): the deployed model takes
  the data URL beside the structured-output schema on the providers
  `:cheapest` lands on. The one place a vendor's image shape is known,
  on `build_client`'s terms.
  """
  if backend == "anthropic":
    return {"type": "image", "source": {"type": "base64",
                                        "media_type": IMAGE_MEDIA_TYPE,
                                        "data": b64}}
  return {"type": "image_url",
          "image_url": {"url": f"data:{IMAGE_MEDIA_TYPE};base64,{b64}"}}


def is_hf_model(model: str) -> bool:
  """Every HF id is `org/name`; no Anthropic id contains a slash."""
  return "/" in (model or "")


def resolve_backend(backend: str | None, model: str = "") -> str:
  """A backend name (or `auto`, or nothing) -> one of `BACKENDS` minus auto.

  `auto` is issue #15's rule, kept verbatim so nothing that worked before
  issue #19 routes anywhere new: a model id with a slash is a HuggingFace id
  and goes to the router, and anything else is Anthropic's. A backend named
  explicitly always wins -- a local runtime is perfectly happy to serve a
  model called `qwen3:4b-instruct`, and an id shape cannot tell you which
  machine you meant.
  """
  name = (backend or "auto").strip().lower()
  if name not in BACKENDS:
    raise ValueError(f"unknown overseer backend {backend!r}; "
                     f"pick one of {', '.join(BACKENDS)}")
  if name != "auto":
    return name
  return "huggingface" if is_hf_model(model) else "anthropic"


def default_timeout(backend: str, anthropic_s: float) -> float:
  """Wall seconds one decision may take on this backend.

  `anthropic_s` is the caller's own default (`overseer.CALL_TIMEOUT_S`) --
  passed in rather than imported so this module stays free of the overseer,
  which imports it.

  ⚠ A FLOOR, NOT AN OVERRIDE (issue #117). This used to hand the local
  backend `LOCAL_TIMEOUT_S` outright, which was the same thing while that
  number was the larger one (45 against 8). At a 90 s API deadline it would
  invert the constant's own reason for existing -- the local path is the one
  with a MEASURED slow case, a 27.3 s cold model load, so it must never be
  given LESS patience than an endpoint on the far side of the internet.
  `max` says both facts at once and stays right whichever number moves.
  """
  if backend in ("local", "openai-compatible"):
    return max(LOCAL_TIMEOUT_S, anthropic_s)
  return anthropic_s


def default_url(backend: str) -> str:
  """Where a chat backend lives when nothing says otherwise."""
  if backend == "huggingface":
    return ROUTER
  return os.environ.get(URL_ENV, "").strip() or LOCAL_URL


def _who(named, header: str | None) -> str | None:
  """Who answered: the answer's own word where it gives a name, else the
  router's header (`x-inference-provider`), which may name only a router
  behind it (Overseer.md §6, "Who answered"). One rule for both fetches."""
  if isinstance(named, str) and named.strip():
    return named.strip()
  return header


#: WHAT A REFUSAL KEEPS OF ITS RESPONSE'S HEADERS (#790's option 2): every
#: header's NAME, and the VALUES of only these -- how long to wait, how the
#: router reached whoever refused (as `route` is an answer's), and whose no
#: it was in OpenRouter's own headers (a success's expose list names
#: `x-openrouter-error-origin` and `x-provider-name`: measured, 11-30) --
#: each cut to `KEPT_VALUE_CHARS`. Never a cookie's value, never a request's.
KEPT_HEADERS = ("retry-after", "x-inference-provider", "x-error-code",
                "x-openrouter-error-origin", "x-provider-name")
#: ...and every header that begins so: a limit a router states (OpenRouter's
#: `X-RateLimit-*` come only with its own free-model or key limits; the
#: IETF draft's `RateLimit` and `RateLimit-Policy`).
KEPT_PREFIXES = ("x-ratelimit-", "ratelimit")
KEPT_NAMES = 40
KEPT_VALUE_CHARS = 64
#: Where a fetch puts what a refusal's headers said (`kept_headers`): a key
#: of our own in the payload it returns, never read as the endpoint's words.
HEADERS_KEY = "httpHeaders"
#: ...and the mark on an error a stream sent before any delta, returned as
#: status 500 (`stream_fetch`): the exchange said 200, and the error's own
#: `code` is the refusal's status (`CallRefused`).
STREAMED_KEY = "streamedError"
#: The error body's small fields a refusal keeps beside its `code`:
#: OpenRouter's word on who refused and whose limit it was, read off
#: `error.metadata` (else `error`), each cut to `KEPT_VALUE_CHARS`. ⚠ The
#: router's 429 body names the provider's code `provider_error_code`, not
#: the docs' `provider_code`, and carries no `error_type`, which a stream's
#: mid-answer error does (both measured 12-01): both codes are read.
ERROR_FIELDS = ("provider_name", "provider_code", "provider_error_code", "error_type",
                "limit_source")


def kept_headers(headers) -> dict:
  """A refusal's response headers as kept (#790's option 2): `names`, every
  name lower-cased and sorted, at most `KEPT_NAMES`, those of `KEPT_HEADERS`
  and `KEPT_PREFIXES` the last to go; `values`, those alone, each cut to
  `KEPT_VALUE_CHARS`."""
  pairs = [(str(k).strip().lower(), str(v))
           for k, v in (headers.items() if headers is not None else ())]
  names = sorted({k for k, _ in pairs})
  kept = [k for k in names if k in KEPT_HEADERS or k.startswith(KEPT_PREFIXES)]
  rest = [k for k in names if k not in kept]
  return {"names": sorted(kept + rest[:max(0, KEPT_NAMES - len(kept))])[:KEPT_NAMES],
          "values": {k: v[:KEPT_VALUE_CHARS] for k, v in pairs
                     if k in KEPT_HEADERS or k.startswith(KEPT_PREFIXES)}}


def refusal_fields(payload) -> dict:
  """An error body's small fields (#790's option 2): its own `code`, and
  `ERROR_FIELDS` -- never its `raw` payload, nor its message, which the
  error's text already says (`_error_line`)."""
  err = payload.get("error") if isinstance(payload, dict) else None
  if not isinstance(err, dict):
    return {}
  meta = err.get("metadata") if isinstance(err.get("metadata"), dict) else {}
  out = {}
  for key in ("code", *ERROR_FIELDS):
    # `metadata`'s first, else the error's own: a null or empty one is none
    for value in ((err.get(key),) if key == "code" else (meta.get(key), err.get(key))):
      if isinstance(value, bool) or not isinstance(value, (int, str)):
        continue
      if isinstance(value, str):
        value = value.strip()[:KEPT_VALUE_CHARS]
        if not value:
          continue
      out[key] = value
      break
  return out


def _endpoints(payload):
  """An endpoint's own payload with any key of ours it carried taken out:
  only a fetch says what a refusal's headers were, or that a stream sent it
  (`HEADERS_KEY`, `STREAMED_KEY`)."""
  if isinstance(payload, dict):
    payload.pop(HEADERS_KEY, None)
    payload.pop(STREAMED_KEY, None)
  return payload


def _refusal_payload(e: urllib.error.HTTPError) -> dict:
  """What both fetches return for an HTTP refusal: its body's JSON (its
  reason where the body is not JSON: an HTML page), and what its headers
  said beside it (`HEADERS_KEY`, #790's option 2)."""
  try:
    payload = _endpoints(json.loads(e.read().decode()))
  except Exception:                       # noqa: BLE001 -- body may be HTML
    payload = {"error": {"message": str(e)}}
  if not isinstance(payload, dict):       # JSON, but no object: a bare "rate limited"
    payload = {"error": payload}
  payload[HEADERS_KEY] = kept_headers(e.headers)
  return payload


def _theirs(payload) -> dict:
  """The payload as the endpoint sent it, our own keys left out."""
  if not isinstance(payload, dict):
    return payload
  return {k: v for k, v in payload.items() if k not in (HEADERS_KEY, STREAMED_KEY)}


def _default_fetch(url: str, body: dict | None, headers: dict,
                   timeout: float) -> tuple[int, dict]:
  """One HTTP exchange: (status, parsed JSON). The injection seam for tests.

  An HTTP error status is RETURNED rather than raised, because a 4xx body is
  data this module reads (the retry decision, the endpoint's error message);
  only transport-level failures raise. An answer keeps who sent it, as
  `stream_fetch`'s does (`_who`, the header kept as `route`; issue #604:
  the deployed mind's empty answers could not say).
  """
  data = json.dumps(body).encode() if body is not None else None
  req = urllib.request.Request(url, data=data, headers=headers,
                               method="POST" if body is not None else "GET")
  try:
    with urllib.request.urlopen(req, timeout=timeout) as resp:
      payload = _endpoints(json.loads(resp.read().decode()))
      if isinstance(payload, dict) and "error" in payload:
        # an error in a 200's body is a refusal too (`CallRefused`)
        payload[HEADERS_KEY] = kept_headers(resp.headers)
      route = resp.headers.get("x-inference-provider")
      if isinstance(payload, dict) and (route or "provider" in payload):
        payload["provider"] = _who(payload.get("provider"), route)
        payload["route"] = route
      return resp.status, payload
  except urllib.error.HTTPError as e:
    return e.code, _refusal_payload(e)


def stream_fetch(url: str, body: dict | None, headers: dict,
                 timeout: float, wall_s: float | None = None) -> tuple[int, dict]:
  """`_default_fetch` over a STREAM, for an answer longer than a gateway
  waits: the request asks for `stream`, and the deltas are put back
  together as the one JSON a request not streamed is answered with (its
  reasoning before its answer, in `<think>`, as `_answer_text` reads it),
  why it ended (`finish_reason`: "length" where the tokens ran out) and
  who answered (`provider`, `_who`: the one its chunks name, else the
  router's header, kept as `route`).
  `timeout` is each read's, and `wall_s`, where given, the whole
  exchange's: no read waits past it (a worker still reading makes the next
  decision `busy`), and a stream still going at it ends "deadline", its
  answer as far as it got (`deadline_fetch`). MEASURED (#466): the
  router's gateway answers 504 to a request silent for 120 s, and the
  deployed model, shown a picture, reasoned past it. ⚠ A stream that ends
  with no `[DONE]` and no `finish_reason` was closed by the far side
  mid-answer, and ends "closed": the router closes a stream at 20 minutes,
  and three of #560's table answers, still thinking at 1,200.3 s, read as
  ended and empty. ⚠ WITH A WALL (the robots' calls), a stream that fails
  after its first delta -- an error chunk, a read silent for its whole
  `timeout`, a reset -- ends "failed", what it streamed and who sent it
  kept (`streamError` says how), and one whose count never came is booked
  at an estimate (`_estimated_usage`, `usageEstimated`), never at none:
  each was billed. Without one (practice's), as it always was."""
  if body is None:
    return _default_fetch(url, body, headers, timeout)
  data = json.dumps({**body, "stream": True,
                     "stream_options": {"include_usage": True}}).encode()
  req = urllib.request.Request(url, data=data, headers=headers, method="POST")
  content, reasoning, usage = [], [], {}
  provider = route = finish = failed = None
  done = streamed = False
  end = None if wall_s is None else monotonic() + wall_s
  try:
    with urllib.request.urlopen(req, timeout=timeout if wall_s is None
                                else min(timeout, wall_s)) as resp:
      provider = route = resp.headers.get("x-inference-provider")
      sock = _socket_of(resp) if end is not None else None
      if sock is not None:
        # from the headers on: the first line may wait too
        sock.settimeout(max(0.001, min(timeout, end - monotonic())))
      try:
        for raw in resp:
          if end is not None:
            now = monotonic()
            if now >= end:
              finish = "deadline"
              break
            if sock is not None:
              sock.settimeout(min(timeout, end - now))
          line = raw.decode("utf-8", "replace").strip()
          if not line.startswith("data:"):
            continue
          chunk = line[len("data:"):].strip()
          if chunk == "[DONE]":
            done = True
            break
          d = json.loads(chunk)
          if "error" in d:
            if end is None or not streamed:
              # before any delta, the stream's own no, read as a 500: its
              # code is the refusal's (`CallRefused`, #790's option 2)
              if isinstance(_endpoints(d), dict) and not streamed:
                d[STREAMED_KEY] = True
                d[HEADERS_KEY] = kept_headers(resp.headers)
              return 500, d
            err = d["error"]
            said = err.get("message") if isinstance(err, dict) else err
            failed = f"the stream failed mid-answer: {str(said or d)[:160]}"
            break
          provider = _who(d.get("provider"), provider)
          usage = d.get("usage") or usage
          for choice in d.get("choices") or ():
            delta = choice.get("delta") or {}
            reasoning.append(str(delta.get("reasoning_content") or delta.get("reasoning") or ""))
            content.append(str(delta.get("content") or ""))
            streamed = streamed or bool(reasoning[-1] or content[-1])
            finish = choice.get("finish_reason") or finish
      except TimeoutError:
        # a read the wall cut short is the deadline; one silent for its
        # whole `timeout` before it, a stream nobody is writing
        if end is not None and monotonic() >= end - WALL_SLACK_S:
          finish = "deadline"
        elif end is None or not streamed:
          raise
        else:
          failed = f"the stream was silent for {timeout:g} s mid-answer"
      except (OSError, http.client.HTTPException, ValueError) as e:
        # ...and one that broke mid-answer (a reset, a cut chunk, a line
        # that was not JSON) was billed for what it streamed
        if end is None or not streamed:
          raise
        failed = f"the stream broke mid-answer: {type(e).__name__}: {e}"[:200]
  except urllib.error.HTTPError as e:
    return e.code, _refusal_payload(e)
  thought = "".join(reasoning)
  text = (f"<think>{thought}</think>" if thought else "") + "".join(content)
  if failed:
    finish = "failed"
  elif finish is None and not done:
    finish = "closed"
  payload = {"choices": [{"message": {"content": text}, "finish_reason": finish}],
             "usage": usage, "provider": provider, "route": route}
  if failed:
    payload["streamError"] = failed
  if not usage and end is not None:
    payload.update(usage=_estimated_usage(body, thought + "".join(content)),
                   usageEstimated=True)
  return 200, payload


#: How near the wall a read's timeout must come to be read as the
#: deadline rather than as a silent stream (`stream_fetch`), s.
WALL_SLACK_S = 0.5
#: Characters a token, MEASURED on the live turns (#604's follow-up
#: review): 2.9-3.8 of a streamed answer, its reasoning included, and 3.5
#: of a request, on baseten and deepinfra. The low end, so a stream whose
#: count never came is booked on the dear side, as a cap should be.
CHARS_PER_TOKEN = 3.0
#: ...and a picture's, measured on the deployed model (#541: about 510 a
#: 640 x 480 JPEG) -- never its base64's characters.
IMAGE_TOKENS = 510


def _estimated_usage(body: dict, streamed: str) -> dict:
  """What a stream whose count never came is booked at: its request's text
  and what it streamed, at `CHARS_PER_TOKEN`, each picture `IMAGE_TOKENS`.
  An ESTIMATE, and the payload says so (`usageEstimated`): billed is billed
  (#225), and a stream stopped at its deadline, booked at none, would read
  free to the purse it was billed against."""
  chars = pictures = 0
  for message in body.get("messages") or ():
    parts = message.get("content")
    if isinstance(parts, str):
      chars += len(parts)
      continue
    for part in parts or ():
      if isinstance(part, dict) and part.get("type") == "text":
        chars += len(part.get("text") or "")
      elif isinstance(part, dict):
        pictures += 1
  return {"prompt_tokens": round(chars / CHARS_PER_TOKEN) + pictures * IMAGE_TOKENS,
          "completion_tokens": round(len(streamed) / CHARS_PER_TOKEN)}


def _socket_of(resp):
  """The socket under a urllib response (`http.client` keeps it at
  `fp.raw._sock`), so a read can be held to the wall's time left; None
  where it cannot be had, and each read then waits its whole `timeout`."""
  try:
    return resp.fp.raw._sock
  except AttributeError:
    return None


#: The longest a robot's stream may go silent before it is given up, s
#: (`deadline_fetch`): each read's timeout, and never past the call's own
#: deadline (`stream_fetch`). As long as a call not streamed waited for its
#: first byte (#604's 115 s): the slowest first byte measured on the live
#: turns was 13 s, and a provider that never answers costs this, not the
#: deadline.
STREAM_SILENCE_S = 115.0


def deadline_fetch(url: str, body: dict | None, headers: dict,
                   timeout: float) -> tuple[int, dict]:
  """The robots' calls, STREAMED and held to `timeout` IN ALL (#604's
  follow-up): `stream_fetch` with the call's deadline as its wall, and a
  read silent for `STREAM_SILENCE_S` given up. Not streamed, a call could
  not outlive the router's gateway (a 504 at 120 s of silence), and a
  provider that held a non-streamed answer to the end never came back."""
  return stream_fetch(url, body, headers, min(timeout, STREAM_SILENCE_S),
                      wall_s=timeout)


class ChatClient:
  """An OpenAI-compatible endpoint, wearing the Anthropic client's shape.

  `fetch` is the test seam: (url, body, headers, timeout) -> (status, json).
  `label` is what an error line calls this endpoint, because "HF router 401"
  and "local backend 401" send an operator to different places.
  """

  #: Set False the first time an endpoint makes us drop `response_format`.
  #: Read by the overseer, which says so once in its error list: the decoder
  #: is no longer refusing to name an action off the menu, and only
  #: `validate()` stands between a small model and a fallback per call.
  constrained = True

  def __init__(self, base_url: str = LOCAL_URL, token: str | None = None,
               timeout: float = 8.0, fetch=None,
               label: str = "chat backend",
               reasoning_effort: str | None = None) -> None:
    self.base_url = (base_url or LOCAL_URL).rstrip("/")
    self.token = (token or "").strip()
    self.timeout = timeout
    #: How hard a reasoning model thinks, sent as the request's
    #: `reasoning_effort` where set (`overseer.EFFORT_ENV`), the model's
    #: own words ("low", "high"): unset, the PROVIDER's default, and the
    #: same model thinks 1.5k tokens on one and 18k on another (#604's
    #: follow-up; Overseer.md §6).
    self.reasoning_effort = (reasoning_effort or "").strip() or None
    self.label = label
    self.fetch = fetch or _default_fetch
    #: Who answered, from the name an answer gives (case aside) to the id
    #: a model id pins ("BaseTen" -> `baseten`). ⚠ Filled by `pricing()`
    #: alone, off the catalogue: a client whose catalogue read failed says
    #: every name as the answer gives it (and its run reads unpriced).
    self.provider_ids: dict[str, str] = {}
    # `.messages.create(...)` -- the seam, shaped like the SDK's.
    self.messages = SimpleNamespace(create=self._create)

  def _headers(self) -> dict:
    # No Authorization header at all when there is no token: a local runtime
    # does not want one, and sending `Bearer ` empty is a request some
    # servers reject outright.
    headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
    if self.token:
      headers["Authorization"] = f"Bearer {self.token}"
    return headers

  def _create(self, model: str, max_tokens: int, system, output_config=None,
              messages=(), timeout: float | None = None) -> SimpleNamespace:
    """`messages.create`, translated: Anthropic call shape in, shim out.
    `timeout` is this call's patience where it is not the client's, as the
    SDK takes one per request (the interrupt's, `INTERRUPT_TIMEOUT_S`)."""
    timeout = self.timeout if timeout is None else timeout
    # The system prompt arrives as Anthropic content blocks (the cached-prefix
    # shape); the endpoint wants one system message. cache_control is dropped
    # -- there is nothing here for it to mark.
    sys_text = "\n\n".join(b["text"] for b in (system or ())
                           if isinstance(b, dict) and b.get("text"))
    schema = ((output_config or {}).get("format") or {}).get("schema")
    body = {
      "model": model,
      "max_tokens": max_tokens,
      "messages": [{"role": "system", "content": sys_text},
                   *[dict(m) for m in messages]],
    }
    if self.reasoning_effort:
      body["reasoning_effort"] = self.reasoning_effort
    if schema is not None:
      body["response_format"] = {
        "type": "json_schema",
        "json_schema": {"name": "decision", "schema": schema, "strict": True},
      }
    url = f"{self.base_url}/chat/completions"
    asked = monotonic()
    status, payload = self.fetch(url, body, self._headers(), timeout)
    if (400 <= status < 500 and schema is not None
        and _blames_format(payload)):
      # This endpoint does not do constrained decoding. Spell the schema out
      # in the system text instead and ask once more -- validate() remains
      # the enforcement either way, and `constrained` records that it is now
      # the ONLY enforcement.
      self.constrained = False
      retry = dict(body)
      retry.pop("response_format")
      retry["messages"] = [{"role": "system",
                            "content": sys_text + FORMAT_NOTE
                            + json.dumps(schema, sort_keys=True)},
                           *[dict(m) for m in messages]]
      # ...in the time the call has left: a second whole `timeout` would
      # outlive the overseer's deadline, and the next decision be `busy`
      left = max(0.001, timeout - (monotonic() - asked))
      status, payload = self.fetch(url, retry, self._headers(), left)
    if status != 200 or "error" in payload:
      raise CallRefused(self.label, status, payload)
    text = _answer_text(payload)
    usage = payload.get("usage") or {}
    finish = ((payload.get("choices") or [{}])[0] or {}).get("finish_reason")
    named = payload.get("provider")
    provider = (self.provider_ids.get(named.casefold(), named)
                if isinstance(named, str) else None)
    return SimpleNamespace(
      content=[SimpleNamespace(type="text", text=text)],
      usage=SimpleNamespace(
        input_tokens=int(usage.get("prompt_tokens") or 0),
        output_tokens=int(usage.get("completion_tokens") or 0),
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
      ),
      # the SDK's word for an answer its tokens ran out on (#493), and ours
      # for one whose stream closed before it ended (`stream_fetch`, #560)
      # or was still going at its deadline (`deadline_fetch`)
      stop_reason=("max_tokens" if finish == "length"
                   else finish if finish in ("closed", "deadline", "failed") else "end_turn"),
      provider=provider,
      # ...and the router's own word for how it reached it (its header)
      route=payload.get("route"),
      # how a stream that failed mid-answer failed (`stream_fetch`)
      stream_error=payload.get("streamError"),
      # ...and whether its usage is the provider's count or our estimate of
      # a stream whose count never came (`stream_fetch`)
      usage_estimated=bool(payload.get("usageEstimated")))


class HFClient(ChatClient):
  """The HF router: the same adapter, with a required token and a price list.

  Why the router: Ben's hardware runs ~8B models at a decent speed, so the
  plan is to MEASURE model quality over the API first
  (`scripts/overseer_probe.py --model Qwen/...`) and move a proven one on to
  the local backend. The router speaks one protocol for all of them and
  publishes per-provider pricing in `/v1/models`, which is where `pricing()`
  gets honest numbers for the cost-per-sim-hour report.
  """

  def __init__(self, token: str | None = None, timeout: float = 8.0,
               fetch=None, reasoning_effort: str | None = None) -> None:
    token = token or os.environ.get(TOKEN_ENV, "").strip()
    if not token:
      # Failing HERE is deliberate -- see the module docstring. The overseer
      # catches this at client construction and runs scripted with
      # `fallback:no-client`, exactly as it does for a missing SDK.
      raise ValueError(f"${TOKEN_ENV} is not set")
    super().__init__(base_url=ROUTER, token=token, timeout=timeout,
                     fetch=fetch, label="HF router",
                     reasoning_effort=reasoning_effort)

  def pricing(self, model: str) -> tuple[float, float] | None:
    """(USD per Mtok in, out) for a model, off the router's own catalogue.

    The catalogue is where HF publishes what each provider bills, and a
    hardcoded table here would be stale by the second model Ben tries. None
    when the catalogue does not answer, and the caller reports cost as
    unknown rather than as zero.

    ⚠ WHICH PROVIDER IS THE MODEL ID'S TO SAY (issue #225). The router
    accepts `org/name:<provider>` and the policies `:cheapest` / `:fastest`,
    and WITHOUT a suffix it routes by its own preference order -- measured:
    a bare `openai/gpt-oss-120b` went to Cerebras at $0.35/$0.75 while the
    catalogue's cheapest was DeepInfra at $0.037/$0.17, ten times apart on
    the same call. So a named provider is priced as itself, `:cheapest` and
    a bare id as the cheapest live provider (the bare id's number is an
    ESTIMATE the router need not honour, and a deployment that cares what
    it pays pins the policy in `$PLUGGY_MODEL`), and `:fastest` or any
    other policy as unknown, because nothing here can say who will answer.
    The same entry names each provider as its answers do: kept, so who
    answered is said in the pin's own words (`provider_ids`).
    """
    base, _, policy = model.partition(":")
    try:
      status, payload = self.fetch(f"{self.base_url}/models", None,
                                   self._headers(), self.timeout)
    except Exception:                       # noqa: BLE001 -- report, not gate
      return None
    if status != 200:
      return None
    for entry in payload.get("data", ()):
      if entry.get("id") != base:
        continue
      ids = [p for p in entry.get("providers", ()) if isinstance(p.get("provider"), str)]
      # every id first, so no provider's name can stand for another's id;
      # by its id too, where the catalogue names it otherwise or not at all
      for key in ("provider", "provider_name"):
        for p in ids:
          if isinstance(p.get(key), str):
            self.provider_ids.setdefault(p[key].casefold(), p["provider"])
      live = [p for p in entry.get("providers", ())
              if p.get("status") == "live" and p.get("pricing")]
      if policy and policy != "cheapest":
        named = [p for p in live if p.get("provider") == policy]
        if not named:
          return None
        return (named[0]["pricing"]["input"], named[0]["pricing"]["output"])
      rates = [(p["pricing"]["input"], p["pricing"]["output"]) for p in live]
      if rates:
        return min(rates)
    return None


def build_client(backend: str, model: str, timeout: float = 8.0,
                 base_url: str | None = None, token: str | None = None,
                 reasoning_effort: str | None = None):
  """The one place that knows which vendor is which (issue #19).

  Every caller above this is vendor-blind: the overseer holds a thing with
  `.messages.create`, and what kind of thing it is shows up in exactly two
  places -- the metering policy in `Overseer.client` (a local model has no
  bill; the router publishes one; a stranger's endpoint we cannot know) and
  the line in `stats()` that says which mind was deciding.

  Raises rather than returning None. The overseer catches everything here and
  degrades to `fallback:no-client` with the reason in `usage.errors`, which
  is how a missing key has always been reported and is more use than a silent
  scripted run. `reasoning_effort` is the chat backends' alone: the
  Anthropic path's `effort` is a 400 on Haiku 4.5 (Overseer.md §6).
  """
  if backend == "anthropic":
    # Lazy because `anthropic` is a runtime dependency of the SERVE path and
    # the import must not be a hard requirement of importing the mission
    # stack -- tests/test_deploy.py flies the robot with the image's package
    # set, and a module-level import would make the overseer's absence a
    # crash rather than a fallback.
    import anthropic
    return anthropic.Anthropic(timeout=timeout, max_retries=0)
  if backend == "huggingface":
    # STREAMED, and held to `timeout` in all (`deadline_fetch`): a call not
    # streamed could not outlive the router's gateway, 120 s of silence.
    return HFClient(timeout=timeout, token=token, fetch=deadline_fetch,
                    reasoning_effort=reasoning_effort)
  if backend not in CHAT_BACKENDS:
    raise ValueError(f"unknown overseer backend {backend!r}")
  if not model:
    # A local runtime has a sensible default (`LOCAL_MODEL`); somebody
    # else's endpoint does not, and guessing one produces a 404 from a
    # stranger's server rather than a sentence an operator can act on.
    raise ValueError(f"backend {backend!r} needs a model id "
                     "(--overseer-model / $PLUGGY_MODEL)")
  local = backend == "local"
  return ChatClient(
    base_url=base_url or default_url(backend), timeout=timeout,
    # A local endpoint takes no key and should not be sent one; a third-party
    # one usually wants its own, which is not $HF_TOKEN.
    token=None if local else (token or os.environ.get(KEY_ENV, "").strip()),
    label="local backend" if local else "openai-compatible backend",
    reasoning_effort=reasoning_effort)


class CallRefused(RuntimeError):
  """An endpoint's NO (#790's option 2): its text is `_error_line`'s, byte
  for byte, and it carries what the refusal said beside it -- `status` (an
  error in a 200's body, or one a stream sent before any delta, read as
  500: its own `code` where it carries one), `headers` (`kept_headers`)
  and `error` (`refusal_fields`). A RuntimeError, so `overseer.
  fallback_reason` reads it `offline` as it always read a refusal, and
  practice's retry, which reads " 429" in an error's text, is as it was."""

  def __init__(self, label: str, status: int, payload) -> None:
    if not isinstance(payload, dict):
      payload = {"error": payload}
    super().__init__(_error_line(label, status, payload))
    self.error = refusal_fields(payload)
    self.streamed = payload.get(STREAMED_KEY) is True
    own = self.error.get("code")
    if isinstance(own, str) and own.isdigit():
      own = int(own)                        # "429" is its own code too
    self.status = (own if (self.streamed or status == 200) and isinstance(own, int)
                   and 100 <= own <= 599 else status)
    kept = payload.get(HEADERS_KEY)
    shaped = (isinstance(kept, dict) and isinstance(kept.get("names"), list)
              and isinstance(kept.get("values"), dict))
    self.headers = kept if shaped else {"names": [], "values": {}}


def _blames_format(payload: dict) -> bool:
  # `error` is a dict on most providers and a bare STRING on some (the
  # router's own 4xx bodies): MEASURED as `AttributeError: 'str' object
  # has no attribute 'get'` filed as `fallback:offline` (issue #264).
  payload = _theirs(payload)
  err = payload.get("error")
  msg = str(err.get("message", payload) if isinstance(err, dict) else (err or payload))[:500].lower()
  return ("response_format" in msg or "json_schema" in msg
          or "structured" in msg or "grammar" in msg)


def _error_line(label: str, status: int, payload: dict) -> str:
  payload = _theirs(payload)
  err = payload.get("error")
  msg = err.get("message") if isinstance(err, dict) else err
  return f"{label} {status}: {str(msg or payload)[:160]}"


def _answer_text(payload: dict) -> str:
  choices = payload.get("choices") or []
  message = (choices[0].get("message") or {}) if choices else {}
  text = str(message.get("content") or "")
  # A reasoning model thinks out loud before answering. Keep the answer.
  if "</think>" in text:
    text = text.rsplit("</think>", 1)[-1]
  return text.strip()
