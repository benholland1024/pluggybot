"""Guards for the HuggingFace backend behind the overseer (issue #15).

The overseer's client seam is "anything with `.messages.create(**kwargs)`
returning `.content` and `.usage`"; `mind/llm.py` adapts the HF router to it
so `Overseer._call` cannot tell the vendors apart. Everything here runs
against a fake `fetch` -- a suite that needs a token and a network is a suite
that fails for reasons that are not about the code.
"""

import json
import time
from types import SimpleNamespace

import pytest

from pluggybot.mind import llm, overseer
from pluggybot.mind.llm import FORMAT_NOTE, HFClient, is_hf_model
from pluggybot.mind.overseer import Menu, Overseer


def fake_fetch(script):
  """A fetch that replays `script` (list of (status, payload)) and records
  every request it was asked to make."""
  calls = []

  def fetch(url, body, headers, timeout):
    calls.append({"url": url, "body": body, "headers": headers,
                  "timeout": timeout})
    return script.pop(0)

  fetch.calls = calls
  return fetch


def ok_payload(text, prompt_tokens=1200, completion_tokens=40):
  return (200, {
    "choices": [{"message": {"content": text}}],
    "usage": {"prompt_tokens": prompt_tokens,
              "completion_tokens": completion_tokens},
  })


SYSTEM = [{"type": "text", "text": "STABLE PREFIX",
           "cache_control": {"type": "ephemeral"}}]
SCHEMA = {"type": "object", "properties": {"action": {"type": "string"}},
          "required": ["action"], "additionalProperties": False}


def create(fetch, **over):
  client = HFClient(token="hf_test", fetch=fetch)
  kw = dict(model="org/model-8b", max_tokens=64, system=SYSTEM,
            output_config={"format": {"type": "json_schema",
                                      "schema": SCHEMA}},
            messages=[{"role": "user", "content": "state"}])
  kw.update(over)
  return client.messages.create(**kw)


def test_model_ids_route_by_slash():
  assert is_hf_model("Qwen/Qwen3-8B")
  assert not is_hf_model("claude-haiku-4-5")
  assert not is_hf_model("")


def test_the_request_wears_the_router_shape():
  """System blocks flatten to ONE system message (cache_control dropped --
  there is nothing on the router for it to mark) and the schema rides as
  OpenAI-style response_format."""
  fetch = fake_fetch([ok_payload('{"action": "idle"}')])
  create(fetch)
  body = fetch.calls[0]["body"]
  assert body["messages"][0] == {"role": "system", "content": "STABLE PREFIX"}
  assert body["messages"][1] == {"role": "user", "content": "state"}
  assert "cache_control" not in json.dumps(body)
  assert body["response_format"]["json_schema"]["schema"] == SCHEMA
  assert fetch.calls[0]["headers"]["Authorization"] == "Bearer hf_test"


def test_the_response_wears_the_anthropic_shape():
  """What comes back must satisfy `_extract_json` and `_meter` untouched."""
  resp = create(fake_fetch([ok_payload('{"action": "idle"}',
                                       prompt_tokens=999,
                                       completion_tokens=7)]))
  assert resp.content[0].type == "text"
  assert json.loads(resp.content[0].text) == {"action": "idle"}
  assert resp.usage.input_tokens == 999
  assert resp.usage.output_tokens == 7
  # No prompt cache on the router: zero is the honest reading, and it must
  # be PRESENT so the overseer's metering does not need a vendor branch.
  assert resp.usage.cache_read_input_tokens == 0
  assert resp.usage.cache_creation_input_tokens == 0


def test_a_provider_that_rejects_the_schema_gets_one_retry_in_prose():
  """Structured outputs are provider-dependent. A 4xx naming the field is
  retried ONCE with the schema spelled into the system text; validate() is
  the enforcement either way."""
  fetch = fake_fetch([
    (400, {"error": {"message": "response_format is not supported"}}),
    ok_payload('{"action": "idle"}'),
  ])
  resp = create(fetch)
  assert json.loads(resp.content[0].text) == {"action": "idle"}
  retry = fetch.calls[1]["body"]
  assert "response_format" not in retry
  assert FORMAT_NOTE.strip().splitlines()[0] in retry["messages"][0]["content"]
  assert '"properties"' in retry["messages"][0]["content"]


def test_any_other_error_raises_and_does_not_retry():
  """A 401 or a 5xx is the overseer's fallback path, not a format problem --
  a second identical request would just double the bill for the same no."""
  fetch = fake_fetch([(401, {"error": {"message": "Invalid credentials"}})])
  with pytest.raises(RuntimeError, match="HF router 401"):
    create(fetch)
  assert len(fetch.calls) == 1


def test_a_bare_string_error_body_is_still_the_providers_no():
  """Some providers' 4xx bodies are `{"error": "<text>"}`, not a dict:
  MEASURED (issue #264, ladder B) as `AttributeError: 'str' object has no
  attribute 'get'` out of the error path itself, filed as `fallback:
  offline` -- a crash in the handler, not the provider's answer."""
  assert not llm._blames_format({"error": "rate limit exceeded"})
  assert llm._blames_format({"error": "response_format is not supported"})
  fetch = fake_fetch([(429, {"error": "rate limit exceeded"})])
  with pytest.raises(RuntimeError, match="HF router 429"):
    create(fetch)
  assert len(fetch.calls) == 1


def refuse(monkeypatch, status, headers, body):
  """`urlopen` answering every request with an HTTP refusal: its status, its
  headers (name, value pairs) and its body (a JSON object, or raw bytes)."""
  import email.message
  import io

  def refused(req, timeout=None):
    msg = email.message.Message()
    for name, value in headers:
      msg[name] = value
    raw = body if isinstance(body, bytes) else json.dumps(body).encode()
    raise llm.urllib.error.HTTPError(req.full_url, status, "refused", msg, io.BytesIO(raw))
  monkeypatch.setattr(llm.urllib.request, "urlopen", refused)


#: A refusal's headers as the router might send them: kept by value, kept by
#: name only, and one whose value is never kept (a cookie).
REFUSAL_HEADERS = [("Retry-After", "30"), ("X-RateLimit-Remaining-Requests", "0"),
                   ("x-inference-provider", "openrouter"),
                   ("x-openrouter-error-origin", "upstream"), ("X-Provider-Name", "BaseTen"),
                   ("RateLimit-Policy", "p" * 100), ("Set-Cookie", "session=SECRET"),
                   ("X-Something-Else", "named only")]


def test_a_refusal_keeps_what_its_headers_say_and_no_more(monkeypatch):
  """#790's option 2: both fetches kept a refusal's body and dropped its
  headers, so nothing could say how long to wait or whose limit a 429 was.
  Every header's name is kept, the values of the few that say so alone,
  each cut, and never a cookie's."""
  for fetch in (llm._default_fetch, llm.stream_fetch, llm.deadline_fetch):
    refuse(monkeypatch, 429, REFUSAL_HEADERS, {"error": {"message": "slow down"}})
    status, payload = fetch(llm.ROUTER + "/chat/completions", {"model": "m"}, {}, 5.0)
    kept = payload[llm.HEADERS_KEY]
    assert status == 429 and payload["error"] == {"message": "slow down"}
    assert kept["values"] == {"retry-after": "30", "x-ratelimit-remaining-requests": "0",
                              "x-inference-provider": "openrouter",
                              "x-openrouter-error-origin": "upstream", "x-provider-name": "BaseTen",
                              "ratelimit-policy": "p" * llm.KEPT_VALUE_CHARS}, fetch
    assert kept["names"] == sorted(name.lower() for name, _ in REFUSAL_HEADERS)
    assert "SECRET" not in json.dumps(payload)
  # ...a body that is not JSON (a gateway's page) is its reason, as before
  refuse(monkeypatch, 429, [("Retry-After", "5")], b"<html>busy</html>")
  status, payload = llm.stream_fetch(llm.ROUTER + "/chat/completions", {"model": "m"}, {}, 5.0)
  assert payload["error"] == {"message": "HTTP Error 429: refused"}
  assert payload[llm.HEADERS_KEY]["values"] == {"retry-after": "5"}


def test_a_refusal_is_said_as_it_always_was_and_carries_what_it_said():
  """#790's option 2: `_create` raises `CallRefused`, whose text is the line
  every refusal was said in, byte for byte (a log's filter, practice's
  retry on " 429"), and which carries the status, the headers kept and the
  error body's small fields: never its `raw`, nor our own keys."""
  payload = {"error": {"code": 429, "message": "Provider returned error",
                       "metadata": {"provider_name": "BaseTen", "provider_code": "rate_limited",
                                    "error_type": "rate_limit_exceeded",
                                    "limit_source": "upstream_provider_shared_pool",
                                    "raw": "r" * 900}},
             llm.HEADERS_KEY: {"names": ["retry-after"], "values": {"retry-after": "7"}}}
  with pytest.raises(llm.CallRefused) as caught:
    create(fake_fetch([(429, payload)]))
  e = caught.value
  assert str(e) == "HF router 429: Provider returned error"
  assert (e.status, e.headers["values"], e.streamed) == (429, {"retry-after": "7"}, False)
  assert e.error == {"code": 429, "provider_name": "BaseTen", "provider_code": "rate_limited",
                     "error_type": "rate_limit_exceeded",
                     "limit_source": "upstream_provider_shared_pool"}
  assert overseer.fallback_reason(e) == "offline" and isinstance(e, RuntimeError)
  # a body with no message is said in its own words, never ours
  for theirs in ({"detail": "nope"}, {"error": ""}, {"error": "rate limit exceeded"}):
    ours = {**theirs, llm.HEADERS_KEY: {"names": ["x"], "values": {}}}
    assert llm._error_line("HF router", 503, ours) == llm._error_line("HF router", 503, theirs)
    assert llm._blames_format(ours) == llm._blames_format(theirs)
  assert llm._error_line("HF router", 503, {"detail": "nope"}) == "HF router 503: {'detail': 'nope'}"


#: One of the router's 429 bodies as a probe teed them on 12-01 (its `error`,
#: `metadata` whole; the ten alike but for their Retry-After).
TEED_429 = {
  "code": 429, "message": "Provider returned error", "type": None,
  "metadata": {
    "headers": {"Retry-After": "2"}, "is_byok": False,
    "limit_source": "upstream_provider_shared_pool",
    "provider_error_code": "rate_limit_exceeded", "provider_name": "BaseTen",
    "raw": ("z-ai/glm-5.3-flash is temporarily rate-limited upstream. Please retry shortly,"
            " or add your own provider key to use your own limits:"
            " https://openrouter.ai/workspaces/prod/byok"),
    "remedy_hint": ("Retry shortly, add your own provider key to use your own limits"
                    " (https://openrouter.ai/workspaces/prod/byok), or route to another"
                    " provider with provider routing:"
                    " https://openrouter.ai/docs/features/provider-routing."),
    "retry_after_seconds": 2, "retry_after_seconds_raw": 2}}


def test_a_refusal_keeps_the_providers_code_by_the_name_the_router_sends(monkeypatch):
  """#790's follow-up: the router's 429 body names the provider's code
  `provider_error_code` (all ten a probe teed on 12-01), not the
  `provider_code` OpenRouter's docs name, so every real refusal's record
  kept none. Replayed through the robots' own fetch, it is the record's
  `providerCode`, and the body's `raw`, message and hint are kept in neither
  the record nor the error's small fields. A body that carries the docs'
  name is read as before, and where it carries both, wherever each sits,
  the docs' name wins and the router's own is kept beside it only where the
  two differ: no code a record kept before moves, and none is dropped.
  Shown failing before: the record had no `providerCode`."""
  refuse(monkeypatch, 429, [("Retry-After", "2"), ("x-inference-provider", "openrouter"),
                            ("x-openrouter-error-origin", "provider")], {"error": TEED_429})
  with pytest.raises(llm.CallRefused) as caught:
    create(llm.deadline_fetch)
  e = caught.value
  record = overseer._refused_record(e, 0.0)
  assert record["refusal"] == {"origin": "provider", "providerName": "BaseTen", "code": 429,
                               "providerCode": "rate_limit_exceeded",
                               "limitSource": "upstream_provider_shared_pool"}
  assert e.error == {"code": 429, "provider_name": "BaseTen",
                     "provider_error_code": "rate_limit_exceeded",
                     "limit_source": "upstream_provider_shared_pool"}
  kept = json.dumps(record) + json.dumps(e.error)
  for theirs in (TEED_429["message"], TEED_429["metadata"]["raw"],
                 TEED_429["metadata"]["remedy_hint"]):
    assert theirs[:20] not in kept            # under `KEPT_VALUE_CHARS`: a cut one too
  # the docs' name, read as before -- and where a body carries both, its word,
  # with the router's own beside it where they differ (#790's follow-up's review)
  both = {"provider_code": "rate_limited", "provider_error_code": "rate_limit_exceeded"}
  for error, said in (
      ({"metadata": {"provider_code": "rate_limited"}}, {"providerCode": "rate_limited"}),
      ({"metadata": {**both, "provider_error_code": "rate_limited"}},
       {"providerCode": "rate_limited"}),
      ({"metadata": both},
       {"providerCode": "rate_limited", "providerErrorCode": "rate_limit_exceeded"}),
      ({"provider_code": "generic", "metadata": {"provider_error_code": "rate_limit_exceeded"}},
       {"providerCode": "generic", "providerErrorCode": "rate_limit_exceeded"})):
    e = llm.CallRefused("HF router", 429, {"error": {"code": 429, **error}})
    assert overseer._refused_record(e, 0.0)["refusal"] == {"code": 429, **said}, error


def test_a_refusal_a_stream_sends_first_is_said_by_its_own_code(monkeypatch):
  """#790's option 2: an error a stream sends before any delta is returned
  as status 500, so a 429 arriving as the stream's first chunk read as a
  500 -- the case the status is kept to count. Its own `code` is the
  refusal's status; the line it is said in is as it always was."""
  class Answered:
    headers = {"x-inference-provider": "openrouter"}

    def __enter__(self):
      return self

    def __exit__(self, *a):
      return False

    def __iter__(self):
      yield (b'data: {"error": {"code": 429, "message": "Rate limit exceeded", '
             b'"metadata": {"error_type": "rate_limit_exceeded"}}}\n')
  monkeypatch.setattr(llm.urllib.request, "urlopen", lambda req, timeout: Answered())
  status, payload = llm.deadline_fetch(llm.ROUTER + "/chat/completions", {"model": "m"}, {}, 5.0)
  assert status == 500
  with pytest.raises(llm.CallRefused) as caught:
    create(fake_fetch([(status, payload)]))
  e = caught.value
  assert (e.status, e.streamed, str(e)) == (429, True, "HF router 500: Rate limit exceeded")
  assert e.headers["values"] == {"x-inference-provider": "openrouter"}
  # ...and an HTTP 500 that says another code in its body is a 500
  assert llm.CallRefused("HF router", 500, {"error": {"code": 429, "message": "x"}}).status == 500


def test_only_a_fetch_says_what_a_refusal_carried(monkeypatch):
  """#790's review: an endpoint's own body could carry our two keys, and
  `CallRefused` read them as ours -- a 200 with `streamedError` made its
  code the status, and an `httpHeaders` of the wrong shape broke the
  record inside the call's `except`. Every payload an endpoint sent has
  them taken out; a 200's error body, unstreamed, is its own code too
  (the probe's, a local endpoint's); and a stream that answered before its
  error (practice's, no wall) is a 500, never marked."""
  class Whole:
    status = 200
    headers = {}

    def __init__(self, body):
      self.body = body

    def __enter__(self):
      return self

    def __exit__(self, *a):
      return False

    def read(self):
      return json.dumps(self.body).encode()
  body = {"error": {"code": 429, "message": "slow"}, llm.HEADERS_KEY: {"values": []},
          llm.STREAMED_KEY: True}
  monkeypatch.setattr(llm.urllib.request, "urlopen", lambda req, timeout: Whole(dict(body)))
  status, payload = llm._default_fetch(llm.ROUTER + "/chat/completions", {"model": "m"}, {}, 5.0)
  # ours replaces theirs: the 200's own headers (none here), never its body's
  assert payload[llm.HEADERS_KEY] == {"names": [], "values": {}}
  assert llm.STREAMED_KEY not in payload
  e = llm.CallRefused("HF router", status, payload)
  assert (e.status, e.streamed, e.headers) == (429, False, {"names": [], "values": {}})
  refuse(monkeypatch, 429, [("Retry-After", "1")], dict(body))
  status, payload = llm.stream_fetch(llm.ROUTER + "/chat/completions", {"model": "m"}, {}, 5.0)
  assert llm.STREAMED_KEY not in payload and payload[llm.HEADERS_KEY]["values"] == {"retry-after": "1"}
  # a malformed record of ours is no record, never a crash
  assert llm.CallRefused("HF router", 429, {"error": "x", llm.HEADERS_KEY: {"values": []}}).headers == {
    "names": [], "values": {}}

  class Answered:
    headers = {}

    def __enter__(self):
      return self

    def __exit__(self, *a):
      return False

    def __iter__(self):
      yield b'data: {"choices": [{"delta": {"content": "{\\"act"}}]}\n'
      yield b'data: {"error": {"code": 502, "message": "upstream went away"}}\n'
  monkeypatch.setattr(llm.urllib.request, "urlopen", lambda req, timeout: Answered())
  status, payload = llm.stream_fetch(llm.ROUTER + "/chat/completions", {"model": "m"}, {}, 5.0)
  assert status == 500 and llm.STREAMED_KEY not in payload
  assert llm.CallRefused("HF router", status, payload).status == 500


def test_a_refusal_keeps_its_headers_whatever_its_body(monkeypatch):
  """#790's review, round 2: past 40 headers the kept ones' names went first
  (cut alphabetically, the `x-` names last); a 200's error body, unstreamed,
  kept no header; nor did a JSON body that is no object (a bare "rate
  limited"); a code sent as "429" was no code; and a null field in
  `metadata` hid the error's own."""
  many = [(f"a-header-{i:02d}", "v") for i in range(45)] + [("Retry-After", "30"),
                                                             ("X-Provider-Name", "BaseTen")]
  refuse(monkeypatch, 429, many, {"error": {"message": "slow"}})
  status, payload = llm.stream_fetch(llm.ROUTER + "/chat/completions", {"model": "m"}, {}, 5.0)
  names = payload[llm.HEADERS_KEY]["names"]
  assert len(names) == llm.KEPT_NAMES and {"retry-after", "x-provider-name"} <= set(names)
  assert names == sorted(names)
  refuse(monkeypatch, 429, [("Retry-After", "60")], "rate limited")
  status, payload = llm.stream_fetch(llm.ROUTER + "/chat/completions", {"model": "m"}, {}, 5.0)
  e = llm.CallRefused("HF router", status, payload)
  assert (e.status, str(e), e.headers["values"]) == (429, "HF router 429: rate limited",
                                                     {"retry-after": "60"})

  class Whole:
    status = 200
    headers = {"Retry-After": "30", "x-inference-provider": "openrouter"}

    def __enter__(self):
      return self

    def __exit__(self, *a):
      return False

    def read(self):
      return json.dumps({"error": {"code": "429", "message": "slow", "provider_name": "BaseTen",
                                   "metadata": {"provider_name": None}}}).encode()
  monkeypatch.setattr(llm.urllib.request, "urlopen", lambda req, timeout: Whole())
  status, payload = llm._default_fetch(llm.ROUTER + "/chat/completions", {"model": "m"}, {}, 5.0)
  e = llm.CallRefused("HF router", status, payload)
  assert (e.status, e.error["provider_name"]) == (429, "BaseTen")
  assert e.headers["values"] == {"retry-after": "30", "x-inference-provider": "openrouter"}


def test_the_probe_says_a_refused_call_apart_from_who_answered(capsys):
  """#790's review: a refusal has a call record now, and the probe -- what a
  candidate is measured with -- read it as an answer: "unnamed" among who
  answered, and the cost per call divided by calls nobody billed."""
  import importlib.util
  from pathlib import Path
  from types import SimpleNamespace as Bag
  path = Path(__file__).resolve().parent.parent / "scripts" / "overseer_probe.py"
  spec = importlib.util.spec_from_file_location("overseer_probe", path)
  probe = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(probe)
  calls = [{"provider": None, "route": "openrouter", "tokensIn": None, "tokensOut": None, "cut": False,
            "wallS": 0.8, "status": 429, "retryAfter": None},
           {"provider": "deepinfra", "tokensIn": 9, "tokensOut": 1500, "cut": False, "wallS": 12.0}]
  boss = Bag(decisions=[Bag(call=c) for c in calls], max_tokens=32768)
  probe.report_calls(boss)
  out = capsys.readouterr().out
  assert "refused (nobody answered, nothing billed): 429 x1" in out
  assert "unnamed" not in out and "deepinfra" in out
  assert probe.answered(boss) == [calls[1]]


def test_a_reasoning_models_thinking_is_not_a_malformed_answer():
  """`<think>` before the JSON is the model reasoning, not the model failing
  to answer -- only the second should ever become fallback:garbled."""
  resp = create(fake_fetch([ok_payload(
    '<think>hmm, the battery is fine\nso...</think>\n{"action": "idle"}')]))
  assert json.loads(resp.content[0].text) == {"action": "idle"}


def test_a_streamed_answer_says_who_answered(monkeypatch):
  """`:cheapest` ties four providers at one price, from 12 to 97 tokens/s,
  and one answered a trivial ask with no reasoning at all (#481's smoke
  call): the router names who answered in a header, and the answer keeps
  it."""
  class Answered:
    headers = {"x-inference-provider": "novita"}

    def __enter__(self):
      return self

    def __exit__(self, *a):
      return False

    def __iter__(self):
      yield b'data: {"choices": [{"delta": {"reasoning_content": "hm"}}]}\n'
      yield (b'data: {"choices": [{"delta": {"content": "{\\"action\\": \\"idle\\"}"}}], '
             b'"usage": {"prompt_tokens": 9, "completion_tokens": 3}}\n')
      yield b"data: [DONE]\n"
  monkeypatch.setattr(llm.urllib.request, "urlopen", lambda req, timeout: Answered())
  status, payload = llm.stream_fetch(llm.ROUTER + "/chat/completions", {"model": "m"}, {}, 5.0)
  assert status == 200 and payload["provider"] == "novita"
  resp = create(fake_fetch([(status, payload)]))
  assert resp.provider == "novita" and json.loads(resp.content[0].text) == {"action": "idle"}
  assert resp.usage.output_tokens == 3
  # a router that says nothing names nobody
  assert create(fake_fetch([ok_payload('{"action": "idle"}')])).provider is None


def test_who_answered_is_the_one_the_router_names_in_its_answer(monkeypatch):
  """Since 11-18 the router answers through another router, whose header
  names only itself (`openrouter`, whatever the pin) and whose every chunk
  names the provider that answered: read off the header alone, 303 of 303
  of the wake's calls said `openrouter`, and a pin answered by another
  provider could not be seen. The answer's own word wins, streamed or not,
  a stream stopped at its deadline included; where it names nobody, the
  header's stands, and the header is kept as the route either way. Shown
  to fail without the fix: `openrouter`. (The answer's name in the pin's
  own words is the next test's.)"""
  def stream(lines, headers):
    class Answered:
      def __init__(self):
        self.headers = headers

      def __enter__(self):
        return self

      def __exit__(self, *a):
        return False

      def __iter__(self):
        yield from lines
    return Answered()
  routed = {"x-inference-provider": "openrouter"}
  thinking = (b'data: {"id": "gen-1", "provider": "BaseTen", "model": "z-ai/glm", '
              b'"choices": [{"delta": {"reasoning": "hm"}}]}\n')
  answer = (b'data: {"id": "gen-1", "provider": "BaseTen", "choices": [{"delta": '
            b'{"content": "{\\"action\\": \\"idle\\"}"}, "finish_reason": "stop"}], '
            b'"usage": {"prompt_tokens": 9, "completion_tokens": 3}}\n')
  for lines, headers, provider in (([thinking, answer, b"data: [DONE]\n"], routed, "BaseTen"),
                                   ([thinking.replace(b'"provider": "BaseTen", ', b""),
                                     b"data: [DONE]\n"], routed, "openrouter")):
    monkeypatch.setattr(llm.urllib.request, "urlopen",
                        lambda req, timeout, s=stream(lines, headers): s)
    status, payload = llm.stream_fetch(llm.ROUTER + "/chat/completions", {"model": "m"}, {}, 5.0)
    assert status == 200 and payload["provider"] == provider
    resp = create(fake_fetch([(status, payload)]))
    assert resp.provider == provider and resp.route == "openrouter"
  # ...a stream still being written at its deadline names who was writing it
  now = [0.0]

  def tick():
    now[0] += 1.0
    return now[0]
  monkeypatch.setattr(llm, "monotonic", tick)
  monkeypatch.setattr(llm.urllib.request, "urlopen",
                      lambda req, timeout: stream([thinking] * 50, routed))
  status, payload = llm.deadline_fetch(llm.ROUTER + "/chat/completions", {"model": "m"}, {}, 10.0)
  assert payload["choices"][0]["finish_reason"] == "deadline"
  assert payload["provider"] == "BaseTen"

  # ...and an answer not streamed, as `_default_fetch` reads one -- by the
  # same rule: a name with its spaces off, and none (null, "", not a name)
  # the header's (the review's catch: `setdefault` kept a null)
  class Whole:
    status = 200
    headers = routed

    def __init__(self, named):
      self.named = named

    def __enter__(self):
      return self

    def __exit__(self, *a):
      return False

    def read(self):
      return json.dumps({"provider": self.named, "choices": [{"message": {
        "content": '{"action": "idle"}'}}]}).encode()
  for named, provider in ((" DeepInfra ", "DeepInfra"), (None, "openrouter"), ("", "openrouter"),
                          ({"name": "x"}, "openrouter")):
    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda req, timeout, n=named: Whole(n))
    status, payload = llm._default_fetch(llm.ROUTER + "/chat/completions", {"model": "m"}, {}, 5.0)
    resp = create(fake_fetch([(status, payload)]))
    assert resp.provider == provider and resp.route == "openrouter"


def test_who_answered_is_said_in_the_pins_own_words():
  """The answer names its provider as the router behind the router does
  ("BaseTen", "Fireworks"), where a model id pins it, and every row before
  11-18 named it, by the catalogue's id (`baseten`, `fireworks-ai`): read
  as given, one provider would be two in any reading across that day. The
  catalogue `pricing()` reads at the client's start lists both, so the
  answer is said in the pin's words, the route beside it -- in the call
  record and on the console line -- and a name the catalogue does not list
  is kept as the answer gives it, a client whose catalogue read failed
  keeping every name so."""
  catalogue = (200, {"data": [{"id": "org/model-8b", "providers": [
    {"provider": "baseten", "provider_name": "BaseTen", "status": "live",
     "pricing": {"input": 0.15, "output": 0.5}},
    {"provider": "fireworks-ai", "provider_name": "Fireworks", "status": "live",
     "pricing": {"input": 0.15, "output": 0.5}},
    {"provider": "together", "provider_name": "Together AI", "status": "live"},
    {"provider": "early", "provider_name": "Featherless-AI", "status": "live"},
    {"provider": "featherless-ai", "status": "live"}]}]})

  def answered(name):
    return (200, {"choices": [{"message": {"content": '{"action": "idle"}'}}],
                  "usage": {"prompt_tokens": 9, "completion_tokens": 3},
                  "provider": name, "route": "openrouter"})
  client = HFClient(token="hf_test", fetch=fake_fetch(
    [catalogue, answered("BaseTen"), answered("Fireworks"), answered("Somebody"),
     answered("Baseten"), answered("Together"), answered("Featherless-AI")]))
  assert client.pricing("org/model-8b:baseten") == (0.15, 0.5)
  kw = dict(model="org/model-8b:baseten", max_tokens=64, system=SYSTEM,
            messages=[{"role": "user", "content": "state"}])
  said = [client.messages.create(**kw) for _ in range(6)]
  # ...the name's case aside, and by the provider's id where the catalogue
  # names it otherwise or not at all -- an id before any provider's name
  # (the review's catch: listed first, "early"'s name stood for that id)
  assert [r.provider for r in said] == ["baseten", "fireworks-ai", "Somebody", "baseten",
                                        "together", "featherless-ai"]
  call = overseer._call_record(said[0], 12.0)
  assert call["provider"] == "baseten" and call["route"] == "openrouter"
  assert overseer.call_said(call).startswith("baseten via openrouter: 9 in, 3 out")
  # ...and where the router reached it directly, its one name says both,
  # in either's spelling
  assert overseer.call_said(dict(call, route="baseten")).startswith("baseten: 9 in")
  assert overseer.call_said(dict(call, provider="BaseTen", route="baseten")).startswith(
    "BaseTen: 9 in")
  # ...and a client whose catalogue read failed says every name as given
  unread = HFClient(token="hf_test", fetch=fake_fetch([(503, {}), answered("BaseTen")]))
  assert unread.pricing("org/model-8b:baseten") is None
  assert unread.messages.create(**kw).provider == "BaseTen"


def test_a_streamed_answer_its_tokens_ran_out_on_says_so(monkeypatch):
  """37 of #493's answers ran out of their tokens still thinking, and read
  as an answer that was not JSON: the stream's finish is kept, and the
  answer says it ran out in the SDK's word."""
  def stream(finish):
    class Answered:
      headers = {}

      def __enter__(self):
        return self

      def __exit__(self, *a):
        return False

      def __iter__(self):
        yield b'data: {"choices": [{"delta": {"reasoning_content": "hm, and hm"}}]}\n'
        yield ('data: {"choices": [{"delta": {}, "finish_reason": "%s"}]}\n' % finish).encode()
        yield b"data: [DONE]\n"
    return Answered()
  for finish, stop in (("length", "max_tokens"), ("stop", "end_turn")):
    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda req, timeout: stream(finish))
    status, payload = llm.stream_fetch(llm.ROUTER + "/chat/completions", {"model": "m"}, {}, 5.0)
    assert payload["choices"][0]["finish_reason"] == finish
    assert create(fake_fetch([(status, payload)])).stop_reason == stop


def test_a_stream_the_far_side_closed_mid_answer_says_so(monkeypatch):
  """#560's table smoke: the router closes a stream at 20 minutes, and three
  answers still thinking at 1,200.3 s read as ended -- empty, "not JSON" --
  and were asked again as if nothing had happened. A stream that ends with
  no `[DONE]` and no `finish_reason` was closed mid-answer; one that says
  `[DONE]` with no reason ended."""
  def stream(lines):
    class Answered:
      headers = {}

      def __enter__(self):
        return self

      def __exit__(self, *a):
        return False

      def __iter__(self):
        yield from lines
    return Answered()
  thinking = b'data: {"choices": [{"delta": {"reasoning_content": "hm, and hm"}}]}\n'
  for lines, finish, stop in (([thinking], "closed", "closed"),
                              ([thinking, b"data: [DONE]\n"], None, "end_turn")):
    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda req, timeout: stream(lines))
    status, payload = llm.stream_fetch(llm.ROUTER + "/chat/completions", {"model": "m"}, {}, 5.0)
    assert payload["choices"][0]["finish_reason"] == finish
    assert create(fake_fetch([(status, payload)])).stop_reason == stop


THINKING = b'data: {"choices": [{"delta": {"reasoning_content": "hm "}}]}\n'


def thinking_stream(monkeypatch, lines=1000, stall_at=None, clock=None):
  """A router answer thinking `lines` lines, under a clock ticking a second
  a read; `stall_at` makes a read past it time out, the clock jumped to
  `clock`. Returns what `urlopen` was asked, the socket's timeouts, and
  the order the timeouts and the lines came in (`order`)."""
  now = [0.0]

  def tick():
    now[0] += 1.0
    return now[0]
  monkeypatch.setattr(llm, "monotonic", tick)
  seen = {"socket": [], "order": []}

  class Socket:
    def settimeout(self, s):
      seen["socket"].append(s)
      seen["order"].append("timeout")

  class Thinking:
    headers = {"x-inference-provider": "baseten"}
    fp = SimpleNamespace(raw=SimpleNamespace(_sock=Socket()))

    def __enter__(self):
      return self

    def __exit__(self, *a):
      return False

    def __iter__(self):
      for i in range(lines):
        if stall_at is not None and i == stall_at:
          now[0] = clock
          raise TimeoutError("timed out")
        seen["order"].append("line")
        yield THINKING

  def urlopen(req, timeout):
    seen.update(timeout=timeout, body=json.loads(req.data))
    return Thinking()
  monkeypatch.setattr(llm.urllib.request, "urlopen", urlopen)
  return seen


def test_a_robots_stream_is_held_to_its_deadline_in_all(monkeypatch):
  """#604's follow-up: the robots' calls stream, so nothing but our own
  deadline ends a long think -- not streamed, none outlived the router's
  gateway (a 504 at 120 s of silence). A stream still going at the deadline
  ends "deadline", what it reasoned so far and who was answering kept; no
  read waits past the wall (a worker still reading makes the next decision
  `busy`: the review's catch), and one the wall cut short is the deadline;
  a stream silent its whole `STREAM_SILENCE_S` before it failed after its
  first delta, and brought nothing back before one (a timeout). Shown to
  fail without the wall: the stream was read to its end."""
  seen = thinking_stream(monkeypatch)
  status, payload = llm.deadline_fetch(llm.ROUTER + "/chat/completions", {"model": "m"},
                                       {}, 10.0)
  choice = payload["choices"][0]
  assert status == 200 and choice["finish_reason"] == "deadline"
  assert payload["provider"] == "baseten"
  assert 0 < choice["message"]["content"].count("hm") <= 10
  assert seen["body"]["stream"] is True and seen["timeout"] == 10.0
  assert seen["socket"] == sorted(seen["socket"], reverse=True) and seen["socket"][-1] <= 1.0
  assert seen["order"][0] == "timeout", "the first line waits no longer than the wall either"
  assert create(fake_fetch([(status, payload)])).stop_reason == "deadline"
  seen = thinking_stream(monkeypatch, lines=3)
  llm.deadline_fetch(llm.ROUTER + "/chat/completions", {"model": "m"}, {}, 300.0)
  assert seen["timeout"] == llm.STREAM_SILENCE_S < 300.0
  thinking_stream(monkeypatch, stall_at=3, clock=400.0)
  status, payload = llm.deadline_fetch(llm.ROUTER + "/chat/completions", {"model": "m"},
                                       {}, 300.0)
  assert payload["choices"][0]["finish_reason"] == "deadline"
  # silent its whole read before the wall: after deltas a stream that
  # failed (the next test), before any a timeout that brought nothing back
  thinking_stream(monkeypatch, stall_at=3, clock=120.0)
  status, payload = llm.deadline_fetch(llm.ROUTER + "/chat/completions", {"model": "m"},
                                       {}, 300.0)
  assert payload["choices"][0]["finish_reason"] == "failed"
  thinking_stream(monkeypatch, stall_at=0, clock=120.0)
  with pytest.raises(TimeoutError):
    llm.deadline_fetch(llm.ROUTER + "/chat/completions", {"model": "m"}, {}, 300.0)


def test_a_stream_whose_count_never_came_is_booked_at_an_estimate(monkeypatch):
  """#604's follow-up review: a stream stopped at its deadline (or by a
  provider that sends no count) bills what it streamed, and its usage comes
  at its end: booked at none it would read free to the purse. So it is
  booked at an ESTIMATE, said as one -- its request's text and what it
  streamed at `CHARS_PER_TOKEN` (2.9-3.8 a token measured, the low end), a
  picture at `IMAGE_TOKENS`, never its base64."""
  thinking_stream(monkeypatch)
  body = {"model": "m", "messages": [
    {"role": "system", "content": "x" * 3000},
    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:" + "A" * 9000}},
                                 {"type": "text", "text": "y" * 600}]}]}
  _, payload = llm.deadline_fetch(llm.ROUTER + "/chat/completions", body, {}, 10.0)
  streamed = len(payload["choices"][0]["message"]["content"]) - len("<think></think>")
  assert payload["usageEstimated"] is True
  assert payload["usage"] == {"prompt_tokens": round(3600 / llm.CHARS_PER_TOKEN) + llm.IMAGE_TOKENS,
                              "completion_tokens": round(streamed / llm.CHARS_PER_TOKEN)}
  resp = create(fake_fetch([(200, payload)]))
  assert resp.usage_estimated and resp.usage.output_tokens > 0
  # a provider's own count stands, and says nothing of an estimate
  assert not create(fake_fetch([ok_payload('{"action": "idle"}')])).usage_estimated


def test_the_robots_calls_stream(monkeypatch):
  """#604's follow-up, the one line of wiring: the router's client the
  overseer builds streams, held to the call's own deadline. Shown to fail
  before it: `_default_fetch`, a call not streamed."""
  monkeypatch.setenv(llm.TOKEN_ENV, "hf_test")
  monkeypatch.setattr(HFClient, "pricing", lambda self, model: (0.15, 0.5))
  client = llm.build_client("huggingface", "org/m", timeout=300.0)
  assert client.fetch is llm.deadline_fetch and client.timeout == 300.0
  boss = Overseer(Menu(zones=("garden",)), model="org/m")
  assert boss.client.fetch is llm.deadline_fetch
  assert boss.client.timeout == overseer.CALL_TIMEOUT_S


def test_how_hard_it_thinks_is_ours_to_say(monkeypatch):
  """#604's follow-up: unset, `reasoning_effort` is the PROVIDER's default,
  and on the live turns GLM-5.3-Flash thought 1.5k tokens a turn on
  deepinfra and 5.2k on baseten, DeepSeek-V4.1-Flash none on deepinfra and
  15-51k on baseten. `$PLUGGY_REASONING_EFFORT` names it: on every request
  where it is set and on none where not, and said in `stats()` and the
  header. Shown to fail before it: no request carried one."""
  from pluggybot.evaluation.identity import build_identity
  fetch = fake_fetch([ok_payload('{"action": "idle"}'), ok_payload('{"action": "idle"}')])
  create(fetch)
  assert "reasoning_effort" not in fetch.calls[0]["body"]
  HFClient(token="hf_test", fetch=fetch, reasoning_effort="low").messages.create(
    model="org/model-8b", max_tokens=64, system=SYSTEM,
    messages=[{"role": "user", "content": "state"}])
  assert fetch.calls[1]["body"]["reasoning_effort"] == "low"
  monkeypatch.setenv(llm.TOKEN_ENV, "hf_test")
  monkeypatch.setenv(overseer.EFFORT_ENV, "low")
  monkeypatch.setattr(HFClient, "pricing", lambda self, model: (0.15, 0.5))
  boss = overseer.build("home_humanoid", enabled=True, model="org/m")
  assert boss.reasoning_effort == boss.client.reasoning_effort == "low"
  assert boss.stats()["reasoningEffort"] == "low"
  header = dict(arm="autonomous", commit="x", hashes={})
  assert build_identity("home_humanoid", effort="low", **header)["reasoningEffort"] == "low"
  assert "reasoningEffort" not in build_identity("home_humanoid", **header)
  monkeypatch.delenv(overseer.EFFORT_ENV)
  assert overseer.build("home_humanoid", enabled=True, model="org/m").reasoning_effort is None


def test_an_answer_still_being_written_at_its_deadline_is_a_timeout(monkeypatch):
  """#604's follow-up: streamed, a long think can meet our own deadline
  mid-answer. It is `fallback:timeout`, our patience and a failure, never
  `garbled` (its text is half a think); it names who was answering, its
  row says no count came (`None`, never 0), it counts toward the cooloff
  as a timeout always did, and it is BOOKED at its estimate, as every
  billed call is (the review's catch: unbooked, the purse read it free).
  Its JSON whole before the stop, it is an answer; a stream the far side
  closed is `offline`. Shown to fail before the fix: `fallback:garbled`."""
  from pluggybot.mind.spend import SpendBook
  thinking_stream(monkeypatch)
  _, still = llm.deadline_fetch(llm.ROUTER + "/chat/completions",
                                {"model": "m", "messages": [{"role": "user", "content": "s"}]},
                                {}, 10.0)

  def payload(text, finish):
    choice = {"message": {"content": text}, "finish_reason": finish}
    return (200, {**still, "choices": [choice]})

  def decide(script):
    book = SpendBook(None)
    boss = Overseer(Menu(zones=("garden",)), spend=book, client=HFClient(
      token="hf_test", fetch=fake_fetch([script])))
    boss.usage.usd_per_mtok_in, boss.usage.usd_per_mtok_out = 0.15, 0.5
    return boss, book, boss.decide({"decisions": 0})
  boss, book, d = decide((200, still))
  assert d.source == "fallback:timeout" and overseer.fallback_class(d.source) == "failure"
  assert d.call["provider"] == "baseten" and not d.call["cut"]
  assert d.call["tokensIn"] is None and d.call["tokensOut"] is None
  assert boss.usage.output_tokens == still["usage"]["completion_tokens"] > 0
  assert len(book.entries) == 1 and book.spent > 0
  assert boss._errors_in_a_row == 1
  assert "? in, ? out" in overseer.call_said(d.call)
  # ...and the robot is told its think outlived its patience, as a cut-off
  # is: streamed and pinned, a timeout is mostly its own, not nobody's
  assert d.reason.endswith(f"your answer was still being written when its "
                           f"{overseer.CALL_TIMEOUT_S:.0f} s ran out")
  boss = Overseer(Menu(zones=("garden",)), client=HFClient(
    token="hf_test", fetch=fake_fetch([(200, still)])))
  boss.start_interrupt({}, "the drawer", "battery_below")
  while boss.interrupt_pending:
    time.sleep(0.005)
  late = boss.interrupt_result()
  assert (late["source"], late["continue"], late["call"]["provider"]) == (
    "fallback:timeout", False, "baseten")
  assert late["why"].startswith("the answer was still being written")
  boss, book, d = decide(payload("<think>hm</think>the stream went aw", "closed"))
  assert d.source == "fallback:offline" and len(book.entries) == 1
  assert "still being written" not in d.reason
  answered = json.dumps({"action": "explore", "zone": "garden", "reason": "mapping"})
  boss, book, d = decide(payload(answered, "deadline"))
  assert d.source == "llm" and d.action == "explore"


def scripted_stream(monkeypatch, items):
  """A router answer of `items`: each a line yielded, or an exception
  raised where the stream breaks."""
  class Answered:
    headers = {"x-inference-provider": "baseten"}

    def __enter__(self):
      return self

    def __exit__(self, *a):
      return False

    def __iter__(self):
      for item in items:
        if isinstance(item, BaseException):
          raise item
        yield item
  monkeypatch.setattr(llm.urllib.request, "urlopen", lambda req, timeout: Answered())


def test_a_stream_that_fails_mid_answer_is_booked_and_names_who_sent_it(monkeypatch):
  """#604's follow-up review: a stream that fails after its first delta --
  an error chunk ("Stream ended before generation completed", 1 in 12 of
  the probe's on baseten), a read silent for its whole `timeout`, a reset,
  a cut chunk -- was billed for what it streamed. With a wall, it ends
  "failed": what it streamed, who sent it and how it failed kept, booked at
  its estimate, `offline` to the overseer with its words in the error. One
  that fails before its first delta, and every stream without a wall
  (practice's), raise or answer 500 as they always did."""
  import http.client
  from pluggybot.mind.spend import SpendBook
  error = b'data: {"error": {"message": "Stream ended before generation completed"}}\n'
  url, body = llm.ROUTER + "/chat/completions", {"model": "m", "messages": []}
  for breaks, said in ((error, "Stream ended before generation completed"),
                       (TimeoutError("timed out"), "silent for"),
                       (http.client.IncompleteRead(b""), "IncompleteRead"),
                       (ConnectionResetError("reset"), "ConnectionResetError")):
    scripted_stream(monkeypatch, [THINKING, THINKING, breaks])
    status, payload = llm.deadline_fetch(url, body, {}, 300.0)
    choice = payload["choices"][0]
    assert (status, choice["finish_reason"], payload["provider"]) == (200, "failed", "baseten")
    assert said in payload["streamError"] and payload["usageEstimated"]
    assert choice["message"]["content"].count("hm") == 2
  # before its first delta, and without a wall, as it always was
  scripted_stream(monkeypatch, [error])
  assert llm.deadline_fetch(url, body, {}, 300.0)[0] == 500
  scripted_stream(monkeypatch, [TimeoutError("timed out")])
  with pytest.raises(TimeoutError):
    llm.deadline_fetch(url, body, {}, 300.0)
  scripted_stream(monkeypatch, [THINKING, error])
  assert llm.stream_fetch(url, body, {}, 300.0)[0] == 500
  scripted_stream(monkeypatch, [THINKING])
  unwalled = llm.stream_fetch(url, body, {}, 300.0)[1]
  assert unwalled["usage"] == {} and "usageEstimated" not in unwalled
  # through the overseer: offline, booked, and its words kept
  scripted_stream(monkeypatch, [THINKING, error])
  _, failed = llm.deadline_fetch(url, {"model": "m", "messages": [
    {"role": "user", "content": "s" * 30000}]}, {}, 300.0)
  book = SpendBook(None)
  boss = Overseer(Menu(zones=("garden",)), spend=book, client=HFClient(
    token="hf_test", fetch=fake_fetch([(200, failed)])))
  boss.usage.usd_per_mtok_in, boss.usage.usd_per_mtok_out = 0.15, 0.5
  d = boss.decide({"decisions": 0})
  assert d.source == "fallback:offline" and d.call["provider"] == "baseten"
  assert len(book.entries) == 1 and book.spent > 0
  assert any("Stream ended before generation completed" in e for e in boss.usage.errors)


def test_the_format_retry_waits_only_the_calls_time_left(monkeypatch):
  """#604's follow-up review: an endpoint that refuses the schema is asked
  again in prose -- in the time the call has LEFT, never a second whole
  `timeout`, which would outlive the overseer's deadline and make the next
  decision `busy`."""
  clock = iter([0.0, 5.0])
  monkeypatch.setattr(llm, "monotonic", lambda: next(clock))
  fetch = fake_fetch([(400, {"error": {"message": "response_format is not supported"}}),
                      ok_payload('{"action": "idle"}')])
  create(fetch)
  assert [c["timeout"] for c in fetch.calls] == [8.0, 3.0]


def test_the_anthropic_path_states_no_effort_it_never_sends():
  """#604's follow-up review: the Anthropic path sends no
  `reasoning_effort` (`effort` is a 400 on Haiku 4.5), so the mind names
  none -- the header, `stats()` and History say what RAN -- and the
  operator is told it was set and not sent."""
  boss = Overseer(Menu(zones=("garden",)), reasoning_effort="low")
  assert boss.backend == "anthropic" and boss.reasoning_effort is None
  assert any(e.startswith("effort:") for e in boss.usage.errors)
  assert Overseer(Menu(zones=("garden",)), model="org/m",
                  reasoning_effort="low").reasoning_effort == "low"


def test_the_probe_reports_a_call_whose_count_never_came(capsys):
  """#604's follow-up review: a call whose stream sent no count has null
  tokens (`_call_record`), and the probe's report of who answered says so
  with a `?` -- formatted as a number, it crashed after the paid calls,
  before the energy gate and the cost were printed."""
  import importlib.util
  from pathlib import Path
  from types import SimpleNamespace as Bag
  path = Path(__file__).resolve().parent.parent / "scripts" / "overseer_probe.py"
  spec = importlib.util.spec_from_file_location("overseer_probe", path)
  probe = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(probe)
  calls = [{"provider": "baseten", "tokensIn": None, "tokensOut": None, "cut": False, "wallS": 300.2},
           {"provider": "deepinfra", "tokensIn": 9, "tokensOut": 1500, "cut": False, "wallS": 12.0}]
  probe.report_calls(Bag(decisions=[Bag(call=c) for c in calls], max_tokens=32768))
  out = capsys.readouterr().out
  assert "?,300" in out and "1500" in out


def test_an_answer_not_streamed_says_who_answered(monkeypatch):
  """Issue #604: the deployed mind's answers are NOT streamed, and only the
  streamed path read the router's header, so a quarter of its answers
  coming back empty could not say who sent them. The header rides the
  answer either way; an endpoint that names nobody names nobody."""
  class Answered:
    status = 200

    def __init__(self, headers):
      self.headers = headers

    def __enter__(self):
      return self

    def __exit__(self, *a):
      return False

    def read(self):
      return json.dumps({"choices": [{"message": {"content": '{"action": "idle"}'}}],
                         "usage": {"prompt_tokens": 9, "completion_tokens": 3}}).encode()
  for headers, provider in (({"x-inference-provider": "baseten"}, "baseten"), ({}, None)):
    monkeypatch.setattr(llm.urllib.request, "urlopen",
                        lambda req, timeout, h=headers: Answered(h))
    status, payload = llm._default_fetch(llm.ROUTER + "/chat/completions", {"model": "m"},
                                         {}, 5.0)
    assert status == 200 and create(fake_fetch([(status, payload)])).provider == provider


def cut_payload(text="", finish="length"):
  """What the router answered the deployed mind a quarter of the time from
  04:00 UTC on 11-03 (issue #604): its reasoning took the budget, and the
  answer came back empty, billed in full."""
  return (200, {"choices": [{"message": {"content": text}, "finish_reason": finish}],
                "usage": {"prompt_tokens": 14000, "completion_tokens": 8192},
                "provider": "baseten"})


def test_an_answer_its_tokens_ran_out_on_is_a_cutoff_not_garbled():
  """Issue #604: a quarter of the deployed minds' answers came back EMPTY
  and read `fallback:garbled` ("decision was not JSON: ''"), while the
  adapter knew the tokens had run out. A cut-off is a FAILURE of its own,
  said to the robot as what it was -- both robots believed their JSON was
  being refused -- and the decision names who answered and what it billed.
  Shown to fail before the fix: `fallback:garbled`, and no `call`. The
  robot is told the tokens the provider says it spent, which one capping
  below the ask makes fewer than the budget (here 8,192 of 16,384)."""
  boss = Overseer(Menu(zones=("garden",)), client=HFClient(
    token="hf_test", fetch=fake_fetch([cut_payload()])))
  d = boss.decide({"decisions": 0})
  assert d.source == "fallback:cutoff" and d.scripted
  assert overseer.fallback_class(d.source) == "failure"
  assert overseer.MAX_TOKENS_AUTONOMOUS != 8192
  assert ("your answer was cut off: it ran out of its 8,192 tokens "
          "before it was written") in d.reason
  call = d.as_dict()["call"]
  assert (call["provider"], call["tokensIn"], call["tokensOut"], call["cut"]) == (
    "baseten", 14000, 8192, True)
  # ...and only a cut-off: an empty answer that says it FINISHED is
  # garbled, and one that ran out with its JSON whole is an answer
  answered = json.dumps({"action": "explore", "zone": "garden", "reason": "mapping"})
  for payload, source, cut in ((cut_payload(finish="stop"), "fallback:garbled", False),
                               (cut_payload(text=answered), "llm", True)):
    d = Overseer(Menu(zones=("garden",)), client=HFClient(
      token="hf_test", fetch=fake_fetch([payload]))).decide({"decisions": 0})
    assert d.source == source and "cut off" not in d.reason
    assert d.call["provider"] == "baseten" and d.call["cut"] is cut


def test_a_missing_token_fails_at_construction(monkeypatch):
  """The opposite of `anthropic.Anthropic()`, whose late failure is why the
  cool-off exists: with no token there is nothing to back off FROM, so the
  overseer resolves it to `fallback:no-client` at the first decision."""
  monkeypatch.delenv(llm.TOKEN_ENV, raising=False)
  with pytest.raises(ValueError, match="HF_TOKEN"):
    HFClient()
  boss = Overseer(Menu(zones=("garden",)), model="org/model-8b")
  decision = boss.decide({"decisions": 0})
  assert decision.source == "fallback:no-client"


def test_pricing_takes_the_cheapest_live_provider():
  catalogue = (200, {"data": [
    {"id": "other/model", "providers": [
      {"status": "live", "pricing": {"input": 9.0, "output": 9.0}}]},
    {"id": "org/model-8b", "providers": [
      {"status": "live", "pricing": {"input": 0.04, "output": 0.2}},
      {"status": "offline", "pricing": {"input": 0.001, "output": 0.001}},
      {"status": "live", "pricing": {"input": 0.02, "output": 0.1}},
      {"status": "live"},                  # no published rate: not a candidate
    ]},
  ]})
  client = HFClient(token="hf_test", fetch=fake_fetch([catalogue]))
  assert client.pricing("org/model-8b") == (0.02, 0.1)


def test_an_unanswered_catalogue_prices_as_unknown_not_zero():
  client = HFClient(token="hf_test", fetch=fake_fetch([(500, {})]))
  assert client.pricing("org/model-8b") is None


def test_a_slash_model_reaches_the_llm_through_the_same_seam(monkeypatch):
  """End to end through Overseer: an HF answer becomes an ordinary `llm`
  decision, metered with the router's own rates. ⚠ The robots' fetch is
  `deadline_fetch` since #604's follow-up, the catalogue's read included:
  a fake of `_default_fetch` alone let the decision out to the network."""
  fetch = fake_fetch([
    (200, {"data": [{"id": "org/model-8b", "providers": [
      {"status": "live", "pricing": {"input": 0.05, "output": 0.25}}]}]}),
    ok_payload(json.dumps({"action": "explore", "zone": "garden",
                           "reason": "mapping", "note": "", "respond_to": "",
                           "outcome": "", "reply": "", "task": ""}),
               prompt_tokens=2000, completion_tokens=50),
  ])
  monkeypatch.setattr(llm, "deadline_fetch", fetch)
  monkeypatch.setenv(llm.TOKEN_ENV, "hf_test")
  boss = Overseer(Menu(zones=("garden",)), model="org/model-8b")
  decision = boss.decide({"decisions": 0})
  assert decision.source == "llm"
  assert decision.action == "explore" and decision.zone == "garden"
  assert boss.usage.priced
  assert boss.usage.usd_per_mtok_in == 0.05
  assert boss.usage.usd == pytest.approx(
    (2000 * 0.05 + 50 * 0.25) / 1e6)


def test_build_reads_the_model_from_the_environment(monkeypatch):
  monkeypatch.setenv(overseer.MODEL_ENV, "Qwen/Qwen3-8B")
  boss = overseer.build("home_humanoid", enabled=True, client=object())
  assert boss.model == "Qwen/Qwen3-8B"
  monkeypatch.delenv(overseer.MODEL_ENV)
  boss = overseer.build("home_humanoid", enabled=True, client=object())
  assert boss.model == overseer.MODEL


def test_every_request_names_itself_and_not_urllib():
  """A Cloudflare WAF in front of at least one provider answers urllib's
  default `Python-urllib/3.x` with a 403 page (issue #225): the same body
  under any other name goes through. So every request carries our own
  User-Agent, and one that dropped it would be a served robot one re-route
  away from `fallback:offline` on every decision."""
  fetch = fake_fetch([ok_payload('{"action": "idle"}')])
  create(fetch)
  ua = fetch.calls[0]["headers"].get("User-Agent", "")
  assert ua.startswith("pluggybot/"), ua
  assert "urllib" not in ua.lower()


CATALOGUE = (200, {"data": [
  {"id": "org/model-8b", "providers": [
    {"provider": "fast-co", "status": "live",
     "pricing": {"input": 0.35, "output": 0.75}},
    {"provider": "cheap-co", "status": "live",
     "pricing": {"input": 0.04, "output": 0.2}},
    {"provider": "gone-co", "status": "offline",
     "pricing": {"input": 0.001, "output": 0.001}},
  ]},
]})


def test_a_named_provider_is_priced_as_itself():
  """The router routes a bare id by its own preference order (measured: a
  bare gpt-oss-120b went to Cerebras at ten times the cheapest rate), so a
  deployment pins `org/name:<provider>` and the bill is that provider's --
  the cheapest live rate would be a lie about a call that never went there."""
  client = HFClient(token="hf_test", fetch=fake_fetch([CATALOGUE]))
  assert client.pricing("org/model-8b:fast-co") == (0.35, 0.75)
  client = HFClient(token="hf_test", fetch=fake_fetch([CATALOGUE]))
  assert client.pricing("org/model-8b:cheap-co") == (0.04, 0.2)


def test_cheapest_and_bare_price_as_the_cheapest_live_provider():
  client = HFClient(token="hf_test", fetch=fake_fetch([CATALOGUE]))
  assert client.pricing("org/model-8b:cheapest") == (0.04, 0.2)
  client = HFClient(token="hf_test", fetch=fake_fetch([CATALOGUE]))
  assert client.pricing("org/model-8b") == (0.04, 0.2)


def test_a_policy_nobody_can_price_is_unknown_not_a_guess():
  """`:fastest` -- and an offline or unknown provider -- means nothing here
  can say who answers, and "unknown" is the report, never a number."""
  for suffix in ("fastest", "gone-co", "nobody"):
    client = HFClient(token="hf_test", fetch=fake_fetch([CATALOGUE]))
    assert client.pricing(f"org/model-8b:{suffix}") is None, suffix


def test_the_suffix_rides_to_the_router_untouched():
  """The suffix is the ROUTER's syntax: the request carries the id as
  given, and it is only `pricing()` that takes it apart."""
  fetch = fake_fetch([ok_payload('{"action": "idle"}')])
  create(fetch, model="org/model-8b:cheapest")
  assert fetch.calls[0]["body"]["model"] == "org/model-8b:cheapest"
