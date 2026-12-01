"""A Python exception is not something the robot says (issue #76).

Three places turned a CAUGHT exception into visitor-facing prose. All three
are paths where the code recovered correctly -- nothing crashed, the tool went
back to its bay, the fallback decided, the mission carried on -- so the only
thing broken was what the robot said about itself:

  DECIDE explore: ... [fallback:RuntimeError: Connection reset by peer]
  USE_TOOL FAILED: IndexError: list index out of range -- stowing the tool anyway
  VISITOR rating 7 ignored: 'pluggybot: no ledger entry 7'

The first of those is the worst, because it does not stop at the status line.
`Decision.summary()` carries `source`, `lifecycle._after_decision` puts the
summary through `_say` (every telemetry frame) AND `_remember` (`History.md`,
which the site badges as the robot's own paper trail) -- so a vendor's HTTP
error class became something the robot had written down about its day.

The rule these hold down, and it is one rule with three faces:

  WHAT THE ROBOT SAYS IS A SENTENCE; WHAT THE OPERATOR NEEDS IS EVIDENCE, AND
  THEY TRAVEL SEPARATELY. `_say(msg, detail=...)` is the seam -- `msg` reaches
  `status`, the frames and `say_hooks`; `detail` reaches the console and
  `self.log` and nothing else. On the overseer's side the same split is
  `FALLBACK_REASONS` (a closed vocabulary, on the wire) against `Usage.errors`
  (the class and the message, for whoever is debugging).

⚠ `ThoughtRefused` is deliberately NOT covered. Its message is authored prose
that says which file refused a write and why ("Main.md is written by a person
editing the file..."), the class docstring says the caller narrates it, and a
robot saying it out loud is the feature. The rule is about exception REPRS --
a class name, a re-quoted KeyError argument -- not about every value that
happens to arrive in an `except` clause.
"""

import re

import pytest

from pluggybot.economy.ledger import Ledger
from pluggybot.economy.scoring import evaluate
from pluggybot.mind import overseer as ov
from pluggybot.mind.inbox import Inbox
from pluggybot.mind.overseer import Overseer

from test_body import stub_life
from test_overseer import CutResponse, FakeClient, full


#: What a Python exception looks like when it reaches prose. Deliberately a
#: SHAPE rather than a list of the three known strings: the point is that the
#: next `except` clause somebody writes cannot quietly reintroduce this, and a
#: test enumerating today's offenders would not notice tomorrow's.
LOOKS_LIKE_AN_EXCEPTION = re.compile(
  r"""\b\w*(?:Error|Exception|Interrupt)\b   # RuntimeError, KeyError, ...
    | ^\s*Traceback
    | \bobject\ at\ 0x                       # a bare repr
  """, re.VERBOSE)


def narration(life) -> list[str]:
  """Every line the robot SAYS, captured off `say_hooks`.

  The honest instrument, and `life.status` is not: `status` holds only the
  most recent line, so an assertion against it silently checks whatever was
  said LAST rather than the line under test -- the use-phase failure below is
  followed immediately by `SWAP_RETURN`, and reading `status` passed happily
  against the unfixed code. `say_hooks` is what `publisher.event` consumes, so
  this is the wire.
  """
  said: list[str] = []
  life.say_hooks.append(lambda t, msg: said.append(msg))
  return said


def assert_sounds_like_a_robot(line: str) -> None:
  hit = LOOKS_LIKE_AN_EXCEPTION.search(line)
  assert hit is None, \
      f"a Python exception reached the robot's own voice: {line!r} " \
      f"(matched {hit.group(0)!r} at {hit.start()})"


# ---- 1. an API outage is not the robot's memory ------------------------------


def test_the_fallback_vocabulary_is_closed_and_documented():
  """Pinning the set is what makes "closed" enforceable rather than a wish --
  and it is what caught `busy`, a ninth token issue #76 did not list and
  docs/Overseer.md had never had.

  ⚠ NOT a two-repo vocabulary in the `VISUAL_HINTS` sense, which the issue
  slightly overstates and which is worth being exact about: `source` reaches
  a reader as TEXT inside the status line and inside `History.md`, and the
  site's observatory reads it off the DECIDE line's `[fallback:...]` tail,
  any token alike. So adding a token needs no website change -- but renaming
  one is still near-irreversible, because every committed RECORDING keeps
  saying the old token forever and a rename migrates none of them. Add
  freely, rename almost never (`cutoff`, issue #604, was added).
  """
  assert ov.FALLBACK_REASONS == (
    "timeout", "offline", "garbled", "budget", "cooloff", "busy",
    "idle-run", "no-client", "scripted-mode", "allowance", "cutoff")
  # No duplicates, and every one of them is a token a human could read rather
  # than a class name: lowercase, no colons, no spaces.
  assert len(set(ov.FALLBACK_REASONS)) == len(ov.FALLBACK_REASONS)
  for why in ov.FALLBACK_REASONS:
    assert re.fullmatch(r"[a-z][a-z-]*", why), why
  # ...and the table in the doc lists all of them, because a closed set
  # nobody wrote down is an open one.
  from pathlib import Path
  doc = (Path(__file__).parent.parent / "docs" / "Overseer.md").read_text()
  for why in ov.FALLBACK_REASONS:
    assert f"`fallback:{why}`" in doc, f"{why} is not in docs/Overseer.md"


@pytest.mark.parametrize("boom, expect", [
  (RuntimeError("Connection reset by peer"), "offline"),
  (OSError("[Errno 111] Connection refused"), "offline"),
  (TimeoutError("timed out"), "timeout"),
  (ValueError("no JSON object could be decoded"), "garbled"),
  (KeyError("content"), "garbled"),
  (ov.CutOff("its tokens ran out before the answer was written: ''"), "cutoff"),
  (ov.llm.CallRefused("HF router", 429, {"error": {"message": "slow down"}}), "offline"),
])
def test_every_transport_failure_buckets_to_a_token(boom, expect):
  assert ov.fallback_reason(boom) == expect
  assert expect in ov.FALLBACK_REASONS


def test_an_api_outage_is_not_what_the_robot_remembers():
  """THE acceptance case. An endpoint that raises, and then the two things
  `_after_decision` does with the summary: the status line every frame carries
  and the line written into `History.md`.

  Shown to fail before the fix by restoring
  `slot = {"error": f"{type(e).__name__}: {e}"[:200]}` in `Overseer._call` --
  both assertions then read `... [fallback:RuntimeError: Connection reset by
  peer]`.
  """
  life = stub_life()
  life.max_sim_time = 0.0            # the fallback's errand ends where it starts
  life.overseer = Overseer(_menu(), client=FakeClient(
    RuntimeError("Connection reset by peer")))
  said = narration(life)
  life._decide()

  assert life.decisions[-1]["source"] == "fallback:offline"
  decided = [ln for ln in said if ln.startswith("DECIDE")]
  assert decided, said
  for line in said:
    assert_sounds_like_a_robot(line)
  # ...and the robot's own paper trail, which is the half that outlives the
  # run. `_remember` writes History.md through the same summary.
  for line in life.thoughts.lines("History.md"):
    assert_sounds_like_a_robot(line)


def test_the_operator_still_gets_the_class_and_the_message():
  """The other half of the split, and the reason the fix is not simply
  deleting the detail: `Usage.errors` is where somebody debugging a dead
  endpoint looks, and "offline" alone would not tell them it was a DNS
  failure rather than a 401."""
  boss = Overseer(_menu(), client=FakeClient(
    RuntimeError("Connection reset by peer")))
  boss.decide({"decisions": 0})
  assert any("RuntimeError" in e and "Connection reset by peer" in e
             for e in boss.usage.errors), boss.usage.errors
  # ...exactly once. `_call` writes the detailed line and `_record` skips the
  # bucket for these two, or two entries per failure would push the detail out
  # of the five `stats()` shows.
  assert len(boss.usage.errors) == 1, boss.usage.errors
  assert boss.stats()["fallbacks"] == 1


def test_a_decision_puts_its_call_on_the_wire_before_its_line():
  """Issue #604: the observatory files a decision off its DECIDE line, so
  the call behind it -- who answered, what it billed, whether it was cut
  off -- rides a `call` event just before that line and at its `t`, and the
  record keeps it. The console has it beside the line, as evidence; the
  robot's own voice carries none of it."""
  life = stub_life()
  life.max_sim_time = 0.0
  life.overseer = Overseer(_menu(), client=FakeClient(CutResponse("")))
  seen = []
  life.on_event.append(seen.append)
  life.say_hooks.append(lambda t, line: seen.append(
    {"type": "line", "t": round(t, 3), "line": line}))
  life._decide()
  i = next(k for k, m in enumerate(seen) if m["type"] == "call")
  call, line = seen[i], seen[i + 1]
  assert line["type"] == "line" and line["line"].startswith("DECIDE")
  assert line["line"].endswith("[fallback:cutoff]") and "baseten" not in line["line"]
  assert (call["t"], call["robot"]) == (line["t"], life.root)
  assert (call["source"], call["provider"], call["cut"]) == ("fallback:cutoff", "baseten", True)
  assert life.decisions[-1]["call"]["provider"] == "baseten"
  assert any("DECIDE" in ln and "[baseten: 1200 in, 60 out, cut off" in ln for ln in life.log)


def test_a_refused_call_rides_the_wire_by_its_status_and_the_console_by_whose_no():
  """Issue #790's option 2: a refused call puts one `call` event on the wire
  with its `status`, `retryAfter` and `route` -- never what the refusal said
  of whose limit it was, a limit a router stated or the headers it sent
  (`CALL_OFF_WIRE`: the console's and `decisions[]`'s) -- and the console's
  DECIDE line says all of it. The robot's own line and its History read as
  a plain offline call's, byte for byte."""
  llm = ov.llm
  refused = llm.CallRefused("HF router", 429, {
    "error": {"code": 429, "message": "Provider returned error",
              "metadata": {"provider_name": "BaseTen"}},
    llm.HEADERS_KEY: llm.kept_headers({"Retry-After": "30", "x-inference-provider": "openrouter",
                                       "X-RateLimit-Remaining-Requests": "0"})})

  def run(boom):
    life = stub_life()
    life.max_sim_time = 0.0
    life.overseer = Overseer(_menu(), client=FakeClient(boom))
    seen = []
    life.on_event.append(seen.append)
    said = narration(life)
    life._decide()
    return life, seen, said

  life, seen, said = run(refused)
  calls = [m for m in seen if m["type"] == "call"]
  assert len(calls) == 1
  assert ({k: calls[0][k] for k in ("source", "status", "retryAfter", "route", "provider")}
          == {"source": "fallback:offline", "status": 429, "retryAfter": "30",
              "route": "openrouter", "provider": None})
  assert not set(ov.CALL_OFF_WIRE) & set(calls[0])
  assert set(ov.CALL_OFF_WIRE) <= set(life.decisions[-1]["call"])
  assert any("DECIDE" in ln and "[refused 429 via openrouter: providerName BaseTen, code 429, "
             "retry-after 30, x-ratelimit-remaining-requests 0, " in ln for ln in life.log), life.log
  plain, plain_seen, plain_said = run(RuntimeError(str(refused)))
  assert not [m for m in plain_seen if m["type"] == "call"]
  assert said == plain_said
  # ...stamps aside: the sim clock a decision lands at is the worker's timing
  def unstamped(one):
    return [re.sub(r"^\[t=\d+s\] ", "", ln) for ln in one.thoughts.lines("History.md")]
  assert unstamped(life) == unstamped(plain) and unstamped(life)


def test_a_policy_fallback_is_still_not_an_incident():
  """The pre-existing rule, re-checked because #76 moved the list it lives in:
  `budget` and friends are the policy WORKING, and a run that filed every one
  of them as an error would read like an incident report."""
  boss = Overseer(_menu(), client=FakeClient(full(action="explore", reason=".")),
                  calls_per_hour=1)
  boss.decide({"decisions": 0})
  boss.decide({"decisions": 1})
  assert boss.decisions[-1].source == "fallback:budget"
  assert boss.usage.errors == []


# ---- 2. a recovered program failure is not a traceback -----------------------


def test_a_program_that_raises_is_narrated_as_a_sentence(monkeypatch):
  """Nothing crashed: the run ends, the evaluator grades the job honestly
  and the loop carries on. Shown to fail by narrating the run's `error`
  itself, which puts `IndexError: list index out of range` under the
  robot's portrait (the use-phase's `USE_TOOL FAILED`, before the
  quadruped's tools went, #559).
  """
  from pluggybot.lifecycle import world_facts
  from pluggybot.mission.errand import programmed_errand
  from pluggybot.procedure import steps as st

  def explodes(*a, **kw):
    raise IndexError("list index out of range")
    yield                                     # a routine, never stepped

  monkeypatch.setattr(st, "run_program_routine", explodes)
  life = stub_life()
  program = st.compile_program(
    st.Program.from_dict({"name": "test", "steps": [
      {"verb": "wait", "args": {"seconds": 1.0}}]}), world_facts("home_humanoid"))
  said = narration(life)
  result = life.run_errand(programmed_errand(program))

  spoken = [ln for ln in said if "PROCEDURE FAILED" in ln]
  assert spoken, said
  for line in said:
    assert_sounds_like_a_robot(line)
  # The machine record is untouched -- scoring and `errand_results` read it,
  # and it is a dict field rather than something the robot says.
  assert result["error"] == "IndexError: list index out of range"
  # ...and the operator's console line still carries it, in the detail slot
  # that reaches `self.log` and nothing else.
  logged = [ln for ln in life.log if "PROCEDURE FAILED" in ln]
  assert "IndexError: list index out of range" in logged[0]
  assert "IndexError" not in spoken[0], "the detail rode the wire"


# ---- 3. a visitor's rating that misses ---------------------------------------


def _rating(life, seq: int, quality: float = 0.8) -> list[str]:
  said = narration(life)
  life.inbox = Inbox()
  life.inbox.offer({"type": "rating", "seq": seq, "quality": quality}, t=0.0)
  life._visitor_step()
  return said


def test_a_rating_for_a_job_that_is_not_there_reads_as_a_sentence():
  """`str()` of a KeyError re-quotes its argument, so the old shared line read
  literally as `ignored: 'pluggybot: no ledger entry 7'` -- stray single quotes
  and the robot's own BODY name -- and it fires exactly when a person has just
  done something on the site. Shown to fail before the fix by restoring the
  single `except (KeyError, ValueError) as e: self._say(f"... {e}")`.
  """
  life = stub_life()
  life.ledger = Ledger()
  said = _rating(life, seq=7)

  spoken = [ln for ln in said if "ignored" in ln]
  assert spoken, said
  assert_sounds_like_a_robot(spoken[0])
  assert "'" not in spoken[0], f"re-quoted KeyError argument: {spoken[0]!r}"
  assert "pluggybot:" not in spoken[0], "the robot said its own body name"
  assert "7" in spoken[0], "the robot should still say which job it meant"
  # The evidence is still in the log, off the wire.
  logged = [ln for ln in life.log if "ignored" in ln]
  assert "KeyError" in logged[0] and "KeyError" not in spoken[0]


def test_a_rating_for_a_job_that_is_not_pending_says_so_differently():
  """The two misses are caught apart so the robot can say WHICH happened --
  'I have no job 7' and 'job 1 is not waiting on a rating' are different
  facts, and the website is holding a stale row in only one of them."""
  life = stub_life()
  life.ledger = Ledger()
  entry = life.ledger.award(evaluate("charge", {"startFrac": 0.2, "endFrac": 0.95,
                                                "gainedWh": 1.0, "seconds": 60.0}), t=1.0)
  said = _rating(life, seq=entry["seq"])   # a `charge` is auto-tiered, not pending

  spoken = [ln for ln in said if "ignored" in ln]
  assert spoken, said
  assert_sounds_like_a_robot(spoken[0])
  assert "not waiting on a rating" in spoken[0]
  logged = [ln for ln in life.log if "ignored" in ln]
  assert "ValueError" in logged[0] and "ValueError" not in spoken[0]


def _menu():
  from pluggybot.lifecycle import board_book
  return ov.Menu.for_world("home_humanoid", board_book("home_humanoid"))
