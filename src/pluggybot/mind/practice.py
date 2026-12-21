"""The robot's practice (issue #493): a mind writes a PROCEDURE for a job, the
procedure is tried from the job's start, the world grades the try, and the
mind is shown how its procedure ran and the grade, and writes it again --
trying and reacting, its own skill or none.

THE CONVERSATION (`Practice`): the first turn is the job and the head
camera's picture; each later one what the last procedure did -- every verb
it ran and what that verb said, where it stopped, its variables at the end
-- and the world's grade (`after`). A source that does not compile goes
back with every reason (`MAX_REPAIRS`), and costs tokens but no try.

⚠ IT IS TOLD THE JOB AS ITS GRADER MEASURES IT, AND NOTHING OF HOW: its
rules prescribe no way to open anything (a test reads them), the worked
example waves a hand, and the vocabulary is the body's (`procedure.steps`'
hand verbs, Ben's call 2: none of them knows the chest). What it learns of
the chest it learns from its tries -- graded practice (Ben, 2026-10-10).
The grade is the world's (`challenge/lid.py`), shown as its reason, never
its secret metrics.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
import textwrap
import time

from pluggybot.humanoid.mission import CARRY_LIFT_M, CARRY_LIFT_N
from pluggybot.perception.watch import WATCH_HZ
from pluggybot.procedure import lang
from pluggybot.procedure.steps import (HELD_SAID, UNSHOWN, Refused, WorldFacts,
                                       describe_vocabulary, language, signature)

#: The tokens an answer may take, its reasoning first: at 64,000, 37 of
#: #493's 537 answers ran out still thinking, and answered ones went to
#: 63,064 (the providers take 200,000). The mind is told to finish well
#: inside `AIM_TOKENS`, and an answer cut off is asked again, saying so.
MAX_TOKENS, AIM_TOKENS = 128000, 64000
#: A refused source goes back with its reasons this many times a try, and
#: an answer that never came is asked again this many times, this long
#: apart (s); an ask the router refused for its rate waits this long times
#: the waits so far, this many times (as the imagination's author did, #466).
MAX_REPAIRS, MAX_RETRIES, RETRY_WAIT_S = 2, 2, 20.0
RATE_WAIT_S, RATE_WAITS = 60.0, 5

WHAT_YOU_DO = """WHAT YOU ARE DOING

You are the mind of a humanoid robot, 1.4 m tall, standing where it was
put. You do a job by writing a PROCEDURE -- a small program in the language
below -- which your body then runs. Each try starts from the same place:
you standing as you stand now, everything in front of you as it is now.
When a try ends, the world grades the job, and you are shown how your
procedure ran -- every verb it called and what that verb said, what your
hand felt while each of its verbs ran (where its grip was, the force it
pushed with, whether it held), where it stopped, and its variables at the
end -- and the grade. Then you write the
procedure again for the next try: the same, changed, or new. You have a
few tries. The grade is the only judge of the job; what your procedure
says of itself is not graded."""

LANGUAGE = """THE LANGUAGE

A procedure is Python-SHAPED text, read and never executed, and it may use
only what is listed here. It is checked whole before anything moves and
refused, with the line at fault, if it uses anything else. Its source may
be at most %(cap)s characters.

  def wave():                         # one def, no arguments, a lowercase name
      budget(steps=40, seconds=60)    # optional, first; steps at most %(steps)d, seconds at most %(seconds)s
      n = 0
      reach("right", 0.25, -0.30, 1.30)
      for i in range(3):              # a literal count
          move_hand("right", 0.25, -0.20, 1.30)
          move_hand("right", 0.25, -0.40, 1.30)
          n += 1
      if read("right.z") > 1.0:
          withdraw("right")

Statements: a verb call, `name = expr`, `name += expr`, `if/elif/else`,
`for name in range(N)` (N at most %(rounds)d), `while` (stopped at %(rounds)d rounds),
`pass`, `return` (alone), and first in the def that runs, `budget(...)`:
the most verbs the run calls (`steps`) and the most seconds it runs
(`seconds`), %(default_steps)d verbs and %(default_s)s seconds without one.
Every name you choose is %(names)s.
Expressions: numbers, your variables,
`read("sensor")`, + - * /, comparisons, `and`/`or`/`not`. Nothing else: no
other calls, no strings but a verb's or a read's argument, no imports, no
trigonometry. A procedure runs until it ends, a verb fails, you fall, you
`read` a sensor that has no reading (it says why), you read a variable before
you set it, its budget runs out or it has run %(statements)s statements; a verb fails when the
world says it did not do what it said -- and then the procedure stops there. A verb's numbers come back only
through `read`, and your variables are your readout."""
#: ...where the world gives the maths (`WorldFacts.math`), what replaces
#: its "no trigonometry".
NO_TRIG = """no imports, no
trigonometry."""
MATH_TEXT = """no imports -- but
`sin(a)`, `cos(a)` (a in radians), `atan2(y, x)` and `sqrt(v)` may be used
in an expression."""
#: ...where a source may hold defs that call each other (`WorldFacts.calls`,
#: #560), what replaces the one def's words, keeping its "no arguments"
#: and saying it comes first (#640: 5 of 11 first table answers gave the
#: def that runs arguments, and with "no arguments" alone back, 5 of 11 that
#: wrote several defs still put their helpers first, as a Python script
#: does), and the calls: generic, its example nothing a job does.
ONE_DEF = "# one def, no arguments, a lowercase name"
FIRST_DEF = "# first in the source, the def that runs: no arguments, a lowercase name"
NO_CALLS = """no
other calls, no strings but a verb's or a read's argument,"""
SOME_CALLS = """no
other calls but your defs' (below), no strings but a name a verb, a read or
a def is given,"""
CALLS = """
A source may hold several defs, all within its %(cap)s characters. The
first is the procedure, and runs, so it goes above the defs it calls; each
def after it is one it may call by its name -- a statement of its own --
and they may call each other, with arguments as a verb takes them, in
order or by keyword, each a number or a name in quotes:

  def greet():
      sway("left", 0.30, 0.25)
      sway("right", 0.30, -0.25, 1.20)

  def sway(hand, x, y, z=1.30):       # z is 1.30 where a call leaves it out
      reach(hand, x, y, z)
      high = read(hand + ".z") + 0.05
      move_hand(hand, x, y + 0.10, high)
      withdraw(hand)

An argument a def uses where a verb or `read` takes a name holds a name,
and names join with + (`hand + ".z"`); any other holds a number. A call
does what its def does, and stops the procedure where its def stops short:
a verb in it failed, or its arithmetic did. A def's variables are its own,
and its last ones ride your readout after yours (`sway.high`). The first
def takes no argument without a default; a def may not call itself,
through another or not, and calls go at most %(depth)d deep. The run has the
first def's budget, and every call spends from it."""
#: ...and where a verb may be an `if`'s test (`WorldFacts.verb_tests`).
VERB_TESTS = """
A verb may also stand alone as the test of an `if` or an `elif` -- `if
move_hand("left", 0.3, 0.2, 0.9):` or `if not reach(...):` -- and then it
runs as the test: true when it did what it said, false when it did not or an
argument could not be computed (a `read` with no reading, say), and its
failing does not stop the procedure."""
#: ...a call too, where it may be one.
CALL_TESTS = """ So may a call: true when its def
ran to its end or a `return`, false where it stopped short (a `read` in it
with no reading, say)."""
#: ...and a fall, which no test reads (#671; `steps.run_verb`): it stops the
#: run as it fails a job's try.
FALL_TESTS = """ But if
you fall, the procedure stops there, in a test or not."""
#: ...and where a hand's move may stop on a reading (`WorldFacts.guarded`,
#: #554): generic, its example nothing a job does.
GUARD = """
A hand's move may stop on a sensor: `reach`, `move_hand` and `pull` each
take one stop condition, by keyword after their other arguments --
`until="<sensor>"` and `above=N` or `below=N`, N a number your procedure
may compute. The move then stops where the hand is the first time that
sensor reads more than N (`above`) or less than N (`below`), and holds
there -- at once, if it already does -- and the verb is ok; after it,
`reach.stopped`, `move_hand.stopped` or `pull.stopped` reads 1, and 0
after a move that ended otherwise. A move reads its sensor as often as
your body reads it, and no oftener: a hand's place, force and grip, and
the time, %(rate)d times a second%(watched)s. A hand's force it reads from
%(from)g s into the move: a move's start reads the move itself, and a hand
moving through the air reads up to %(moving)g N with nothing touched. What a
verb last reported (`spot.*`, `pull.*` and the like) no move changes, so no
move stops on it. A hand carried to your left that stops where it pushes on
something with %(n)g N:
    move_hand("right", 0.30, -0.05, 1.20, until="right.fy", above=%(n)g)"""
#: ...the force its example stops on, N: over what a hand moving through
#: free air reads (`axes.MOVING_N`, #631) -- the hand carried there read 4.4
#: N that way at its hardest (#554, flown from (0.30, -0.35, 1.20)) -- and
#: under what the standing body holds at a hand (`steps.PULL_MOST_N`).
GUARD_EXAMPLE_N = 15.0
#: ...and, where it has `watch` (#554's stage 2), that a watch's readings
#: are fresh at its camera's rate.
WATCHED = "; what `watch` reads, %(hz)g times a second"

#: What a walk does with a hand that is out (#669: `HumanoidMission.let_go_routine`)
#: -- and with one whose gripper says it holds something, which it CARRIES
#: (#682: `HumanoidMission.to_walk_routine`, `Reach.CARRY_POSE`), the lift's
#: pull said as the body pulls it (`_lift_routine`: "came with it" alone, 3 of
#: 12 asked doubted a held cup would) -- and a walk refused with a hand out
#: that could not come home, nor to its side (#678: `steps.ARM_KEPT_OFF`).
#: Said in YOUR BODY where the verbs it lists give a `step`.
WALK_LETS_GO = (" Before a `step` or any other walk moves your\n"
                "feet, a hand that is out comes home, its gripper opened as `withdraw`\n"
                "opens it -- but a hand that is out whose gripper says it holds something\n"
                "is first raised %(lift)g cm, pulling up with at most %(force)g N, and if what it holds\n"
                "came up with it, it is CARRIED: it comes back out along the way it went in,\n"
                "then its arm folds to your side, the forearm up and the hand at your hips,\n"
                "turned as it was against the floor, its gripper still shut. The walk carries\n"
                "it there, says so in its report (`carried`; `dropped`, any whose gripper\n"
                "says it holds nothing by the walk's end), and it stays there after, until\n"
                "you reach with that hand again or withdraw it. If what it holds did not come\n"
                "with it, the hand lets go and comes home.\n%(held)s\nNor does a `step` or any other\n"
                "walk move while a hand is out whose every way home -- or to your side,\n"
                "carried -- would meet the body of another robot standing near you: it reads\n"
                "false and says where that robot stands.") % {
  "lift": round(100 * CARRY_LIFT_M, 1), "force": CARRY_LIFT_N,
  # ...and an arm whose way home something holds (#693's family)
  "held": textwrap.fill(f"An arm that something holds on its way home {HELD_SAID}, pressing on "
                        "nothing: the walk goes with it there and says so in its report "
                        "(`armHeld`), and a `withdraw` or the next walk sends it home again.",
                        76)}

#: ...and that a walk's hand-over ends a hand being OUT (#774 (a): `Reach.out`
#: is a pose of its own, never `carried`, and `move_hand` and `pull` refuse a
#: carried hand; told only "until you withdraw it", a hand carried at the side
#: read as out). Said where WALK_LETS_GO is. ⚠ SENDS, never "takes": a way
#: home held is no hand out either ("held", #693), and the walk goes with it.
WALK_ENDS_OUT = " or a walk sends it home or to your side"

YOUR_BODY = """YOUR BODY

Every place is in your STANCE frame, in metres: from the floor between your
feet, x straight ahead, y to your left, z up. The frame moves with your
feet, and taking a posture to reach can move them a little: a place you
read before a reach may lie elsewhere in the frame after it. Your shoulders are 1.15 m up,
4 cm behind your feet's middle and 0.18 m either side of it; an arm held
straight puts its grip 0.58 m from its shoulder, and it reaches less far
with its hand turned some ways. Your trunk turns on a waist over your hips,
up to 60 degrees either way, your shoulders and your head with it. Your hands are "left" and "right": each ends in a two-jaw gripper
whose jaws close across the point between them (its grip), its fingers %(fingers)g cm
long, the grip halfway along them: their tips reach %(past)g cm past it.
Both grippers start shut. A hand that is OUT is one you have reached
with, until you withdraw it%(walk_ends)s.%(walks)s

VERBS (a statement each; arguments in this order, or by keyword)
%(verbs)s

SENSORS for `read("<sensor>")` -- one number each
%(sensors)s

AXES for `move("<axis>", target)` -- one arm joint's angle, rad, walked to
it at %(slew)g rad/s
%(axes)s"""

ANSWER = """YOUR ANSWER

One JSON object: "think" first -- your reasoning -- then "source": the
whole procedure, as text. Your reply, your thinking included, is cut off
at %(cap)s tokens, and a reply cut off is lost: take what thinking you
need, and finish well inside %(aim)s."""
#: What an answer asked again after it was cut off is told first...
CUT_NOTE = ("(Your last reply ran out of its {tokens:,} tokens, your thinking "
            "included, before you wrote your answer, and it was lost. Think less "
            "this time, and answer.)")
#: ...and one whose stream closed first (`llm.stream_fetch`'s "closed", #560:
#: the router closes a stream at 20 minutes, and asked again as if nothing
#: had happened, three table answers ran into it in turn).
CLOSED_NOTE = ("(Your last reply was cut off after {minutes:.0f} minutes and {tokens:,} "
               "tokens, your thinking included, before you wrote your answer, and it "
               "was lost. Think less this time, and answer.)")
#: ...and what was asked and never answered, however often it was asked
#: again, goes ahead of the next ask with this after it (#560's table arms:
#: lost, a first answer took the job out of the conversation, and every later
#: try was written for a job the mind was never shown).
LOST_NOTE = ("(Your reply to the above was lost each time it was asked: none came back "
             "as an answer.)")


def _fingers() -> dict:
  """How long a gripper's fingers are and how far their tips reach past the
  grip, cm, as YOUR BODY says them: off the part and its model's pads
  (`humanoid.model.fingers_past_grip`, #711: told only "8 cm long", a grip
  from straight above stopped with its pads on the cube's board 1.4 cm over
  the cube, and the robots could not tell why)."""
  from pluggybot.humanoid import model, parts
  return {"fingers": round(100 * parts.GRIPPER.finger_len, 1),
          "past": round(100 * model.fingers_past_grip(), 1)}


def system_sections(facts: WorldFacts) -> list[tuple[str, str]]:
  """The practice's system prompt, a section at a time: the body's verbs,
  sensors and axes off the registries and what `facts` lets it call."""
  from pluggybot.procedure import axes
  # ...the verbs as told: facts that name none are told `VERBS`, no `step`
  told = describe_vocabulary(facts.verbs, facts.guarded)
  verbs = "\n".join(f"  {signature(v)}  -- {v['doc']}" for v in told)
  docs = {s["name"]: s["doc"] for s in axes.describe()["sensors"]}
  sensors = "\n".join(f"  {n} -- {docs[n]}" for n in facts.sensors)
  ax = "\n".join(f"  {a.name}: {a.lo:g}..{a.hi:g} {a.unit} -- {a.doc}"
                 for a in (axes.AXES[n] for n in facts.axes))
  steps = any(v["verb"] == "step" for v in told)
  return [("what you do", WHAT_YOU_DO),
          ("the language", language_text(facts)),
          ("your body", YOUR_BODY % {"verbs": verbs, "sensors": sensors, "axes": ax,
                                     "slew": axes.HUMANOID_SLEW,
                                     "walks": WALK_LETS_GO if steps else "",
                                     "walk_ends": WALK_ENDS_OUT if steps else "",
                                     **_fingers()}),
          ("your answer", ANSWER % {"cap": f"{MAX_TOKENS:,}", "aim": f"{AIM_TOKENS:,}"})]


def language_text(facts: WorldFacts) -> str:
  """"The language" as `facts` give it: its cap, and where they say so the
  maths, defs that call each other (#560), a verb -- and a call -- as an
  `if`'s test, a fall stopping it all the same (#671), and a hand's move
  that stops on a reading."""
  from pluggybot.procedure import axes
  cap = f"{lang.MAX_SOURCE_CHARS:,}"
  text = LANGUAGE % {"cap": cap, "statements": f"{lang.MAX_STATEMENTS:,}",
                     "steps": lang.MAX_STEPS, "seconds": f"{lang.MAX_BUDGET_S:g}",
                     "rounds": lang.MAX_ITER, "default_steps": lang.DEFAULT_STEPS,
                     "default_s": f"{lang.DEFAULT_BUDGET_S:g}", "names": lang.name_rule()}
  if facts.math:
    text = text.replace(NO_TRIG, MATH_TEXT)
  if facts.calls:
    for old in (ONE_DEF, NO_CALLS):
      assert old in text, f"the language's text moved: {old!r}"
    text = (text.replace(ONE_DEF, FIRST_DEF).replace(NO_CALLS, SOME_CALLS)
            + CALLS % {"cap": cap, "depth": lang.MAX_CALL_DEPTH})
  if facts.verb_tests:
    text += VERB_TESTS + (CALL_TESTS if facts.calls else "") + FALL_TESTS
  if facts.guarded:
    text += GUARD % {"rate": round(1.0 / axes.HAND_EVERY_S), "n": GUARD_EXAMPLE_N,
                     "from": axes.FORCE_FROM_S, "moving": axes.MOVING_N,
                     "watched": (WATCHED % {"hz": WATCH_HZ}
                                 if "watch" in (facts.verbs or ()) else "")}
  return text


def system_prompt(facts: WorldFacts) -> str:
  return "\n\n".join(text for _, text in system_sections(facts))


def vocabulary_index(facts: WorldFacts) -> dict:
  """What "the language" and "your body" list, as data (rooftop-media-2026
  #441: a page's guide for people is checked against it): each verb with
  its arguments in order -- the list a name is one of (`choices`), and the
  default of one that may be left out, or that it is `optional`, the verb
  doing without it (#554) -- each sensor, each axis with its range, the
  hands, the maths an expression may call, whether a verb may be an
  `if`'s test and whether a source's defs may call each other (#560). Off
  the registries the sections are rendered from, so it lists what the
  robot is told and nothing it is not: no argument's bounds, which the
  robot meets only in a refusal."""
  from pluggybot.procedure import axes
  table = language(facts)
  docs = {s["name"]: s["doc"] for s in axes.describe()["sensors"]}

  def arg(verb: str, name: str, kind: str, defaults: dict) -> dict:
    out = {"name": name, "kind": kind}
    if table[verb].args[name].choices:
      out["choices"] = table[verb].args[name].choices
    if name in defaults:
      out["default"] = defaults[name]
    if table[verb].args[name].optional:
      out["optional"] = True
    return out
  return {"verbs": [{"verb": v["verb"], "doc": v["doc"],
                     "args": [arg(v["verb"], k, kind, v.get("defaults", {}))
                              for k, kind in v["args"].items()]}
                    for v in describe_vocabulary(facts.verbs, facts.guarded)],
          "sensors": [{"name": n, "doc": docs[n]} for n in facts.sensors],
          # + 0.0: a range's -0 (the right shoulder's roll) is 0 on the wire
          "axes": [{"name": a.name, "lo": a.lo + 0.0, "hi": a.hi + 0.0, "unit": a.unit,
                    "speed": a.speed, "doc": a.doc}
                   for a in (axes.AXES[n] for n in facts.axes)],
          "hands": list(facts.hands),
          "math": dict(lang.MATH) if facts.math else {},
          "verbTests": facts.verb_tests,
          "calls": facts.calls,
          # ...and how deep they go, the text's number (a page's guide says it)
          "callDepth": lang.MAX_CALL_DEPTH if facts.calls else 0}


#: What the robot carries to its next chest (#493, Ben, 2026-10-18: what a
#: person takes from a failed attempt): its notes, at most this long --
#: asked again once past it, then cut and said so -- and a draft procedure.
#: The thing it stands at is the job's word for it (`Practice.thing`: the
#: lid's "box", #535).
NOTES_CHARS = 1500
NOTES_ASK = """THIS {THING} IS DONE: {how}. Your next {thing} is another like it, and
you will start it as you started this one, with nothing of this
conversation but what you carry. Write what you will carry: "notes" -- what
worked, what did not, what you would try next, at most {cap} characters,
keeping what still holds from any notes you were given -- and "draft": the
procedure you would start the next {thing} from, the whole of it, or "" for
none. A procedure that passed is in your library already."""


NOTES_LONG = """Your notes are {n} characters, past the {cap} you may carry.
Write them again, at most {cap}, the most useful first; the draft as
before."""


def notes_schema() -> dict:
  return {"type": "object",
          "properties": {"think": {"type": "string"}, "notes": {"type": "string"},
                         "draft": {"type": "string"}},
          "required": ["think", "notes", "draft"], "additionalProperties": False}


def carried_text(carried: dict, thing: str = "box") -> str:
  """What the robot is shown of what it carried from its last chest -- its
  last `thing` -- its own notes and its draft, both its own words."""
  out = []
  if carried.get("notes"):
    out += [f"YOUR NOTES, written after your last {thing}:", "", carried["notes"].rstrip()]
  if carried.get("draft"):
    out += (["", ""] if out else []) + [
      f"YOUR DRAFT, the procedure you meant to start this {thing} from (it never passed):",
      "", carried["draft"].rstrip()]
  return "\n".join(out)


def answer_schema() -> dict:
  return {"type": "object",
          "properties": {"think": {"type": "string"}, "source": {"type": "string"}},
          "required": ["think", "source"], "additionalProperties": False}


def extract(response, key: str = "source") -> dict:
  """A response's first text block as a JSON object with `key` a string;
  ValueError otherwise."""
  text = ""
  for block in getattr(response, "content", ()) or ():
    if getattr(block, "type", None) == "text":
      text = block.text
      break
  text = text.strip()
  if text.startswith("```"):
    text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
  try:
    raw = json.loads(text)
  except json.JSONDecodeError as e:
    raise ValueError(f"the answer was not JSON: {text[:120]!r}") from e
  if not isinstance(raw, dict) or not isinstance(raw.get(key), str):
    raise ValueError(f"the answer had no {key}")
  return raw


def library_text(kept, thing: str = "box") -> str:
  """What the robot is shown of the procedures it KEPT (#493): each, the
  `thing` and the try whose pass admitted it, and its source -- a pass the
  world graded, never a word of how it did."""
  lines = ["YOUR LIBRARY", "",
           "Procedures you kept, each because the world graded a try of it a pass on "
           f"a {thing} like this one:"]
  for k in kept:
    lines += ["", f"{k['name']} -- passed {thing} {k['chest']} on its try {k['attempt']}:",
              k["source"].rstrip()]
  return "\n".join(lines)


def _joined(unanswered: list, content):
  """`content` after what was asked before it and never answered, each with
  `LOST_NOTE` after it: one user turn, its text or its parts."""
  if not unanswered:
    return content
  pieces = [x for asked in unanswered for x in (asked, LOST_NOTE)] + [content]
  if all(isinstance(x, str) for x in pieces):
    return "\n\n".join(pieces)
  return [part for x in pieces
          for part in ([{"type": "text", "text": x}] if isinstance(x, str) else x)]


def _noted(content, note: str):
  """`content` -- a user turn's text, or its parts -- with `note` first."""
  if not note:
    return content
  if isinstance(content, str):
    return f"{note}\n\n{content}"
  return [{"type": "text", "text": note}, *content]


@dataclass
class Turn:
  """One answer: what was asked (`kind`: first, after, repair, retry), the
  answer, the procedure it compiled to (or why it was refused), its tokens,
  how long it took and who answered."""
  kind: str
  answer: dict | None = None
  procedure: lang.Procedure | None = None
  refused: list[str] = field(default_factory=list)
  error: str = ""
  tokens: tuple[int, int] = (0, 0)
  wall_s: float = 0.0
  provider: str | None = None
  #: its tokens ran out before it was written, or its stream closed (`closed`)
  cut: bool = False
  closed: bool = False

  def as_dict(self) -> dict:
    return {"kind": self.kind, "think": (self.answer or {}).get("think"),
            "source": (self.answer or {}).get("source"), "refused": list(self.refused),
            "error": self.error, "tokensIn": self.tokens[0], "tokensOut": self.tokens[1],
            "wallS": round(self.wall_s, 1), "provider": self.provider, "cut": self.cut,
            "closed": self.closed}


class Practice:
  """The conversation (the module docstring). `client` is the overseer's
  seam: anything with `.messages.create(**kwargs)` (`mind.llm`); `thing`
  is what its texts call the thing the robot stands at, the job's own word
  (#535: the lid's "box", the door's "cupboard")."""

  def __init__(self, client, model: str, facts: WorldFacts, job: str,
               backend: str = "huggingface", max_tokens: int = MAX_TOKENS,
               retry_wait_s: float = RETRY_WAIT_S, rate_wait_s: float = RATE_WAIT_S,
               thing: str = "box", on_call=None) -> None:
    self.client, self.model_id, self.facts, self.job = client, model, facts, job
    self.thing = thing
    self.backend, self.max_tokens = backend, max_tokens
    self.retry_wait_s, self.rate_wait_s = retry_wait_s, rate_wait_s
    self.messages: list[dict] = []
    self.turns: list[Turn] = []
    self._last, self._notes = None, False
    #: what was asked and never answered (`_settled`), sent ahead of the next ask
    self._unanswered: list = []
    #: told of every call as it is asked, `on_call(turn, False)`, and as its
    #: turn is recorded, answered or failed, `on_call(turn, True)`: a caller's
    #: journal of what the calls cost, kept where a killed practice leaves it
    #: (`scripts/practice.py`, #560: the early stop's spend was lost with its
    #: set-outs)
    self.on_call = on_call

  def _ask(self, kind: str, content, note: str = "", notes: bool = False) -> Turn:
    """One answer to `content`, sent with `note` first where there is one
    (the content is what a retry asks again): a procedure, or with `notes`
    what the robot carries to its next chest (`notes_schema`)."""
    self._last, self._notes = content, notes
    self.messages.append({"role": "user",
                          "content": _noted(_joined(self._unanswered, content), note)})
    turn = Turn(kind=kind)
    if self.on_call is not None:
      self.on_call(turn, False)
    t0 = time.monotonic()
    try:
      response = self.client.messages.create(
        model=self.model_id, max_tokens=self.max_tokens,
        system=[{"type": "text", "text": system_prompt(self.facts)}],
        output_config={"format": {"type": "json_schema",
                                  "schema": notes_schema() if notes else answer_schema()}},
        messages=list(self.messages))
      usage = getattr(response, "usage", None)
      turn.tokens = (int(getattr(usage, "input_tokens", 0) or 0),
                     int(getattr(usage, "output_tokens", 0) or 0))
      turn.provider = getattr(response, "provider", None)
      turn.wall_s = time.monotonic() - t0
      stop = getattr(response, "stop_reason", None)
      turn.cut, turn.closed = stop in ("max_tokens", "closed"), stop == "closed"
      turn.answer = extract(response, "notes" if notes else "source")
    except Exception as e:                                # noqa: BLE001 -- said why
      turn.error = (f"cut off: its stream closed after {turn.wall_s:.0f} s, before the "
                    "answer was written" if turn.closed else
                    f"cut off: its {self.max_tokens:,} tokens ran out before the answer "
                    "was written" if turn.cut else f"{type(e).__name__}: {e}")
      turn.wall_s = time.monotonic() - t0
      self.messages.pop()
      return self._recorded(turn)
    self._unanswered = []
    self.messages.append({"role": "assistant", "content": json.dumps(turn.answer)})
    if not notes:
      try:
        turn.procedure = lang.compile_procedure(turn.answer["source"], self.facts)
      except Refused as e:
        turn.refused = list(e.reasons)
    return self._recorded(turn)

  def _recorded(self, turn: Turn) -> Turn:
    self.turns.append(turn)
    if self.on_call is not None:
      self.on_call(turn, True)
    return turn

  def _settled(self, turn: Turn) -> Turn:
    """`turn`, or the repairs and retries it took (`MAX_REPAIRS`,
    `MAX_RETRIES`, `RATE_WAITS`)."""
    repairs = retries = waits = 0
    while True:
      if turn.refused and repairs < MAX_REPAIRS:
        repairs += 1
        turn = self._ask("repair", "Your procedure was refused:\n"
                         + "\n".join(f"- {r}" for r in turn.refused)
                         + "\n\nWrite it again, the whole procedure, every reason answered.")
      elif turn.cut and turn.error and retries < MAX_RETRIES and self._last is not None:
        retries += 1
        note = (CLOSED_NOTE.format(minutes=turn.wall_s / 60, tokens=turn.tokens[1])
                if turn.closed else CUT_NOTE.format(tokens=self.max_tokens))
        turn = self._ask("retry", self._last, note=note, notes=self._notes)
      elif " 429" in turn.error and waits < RATE_WAITS and self._last is not None:
        waits += 1
        time.sleep(self.rate_wait_s * waits)
        turn = self._ask("retry", self._last, notes=self._notes)
      elif turn.error and retries < MAX_RETRIES and self._last is not None:
        retries += 1
        time.sleep(self.retry_wait_s)
        turn = self._ask("retry", self._last, notes=self._notes)
      else:
        if turn.answer is None and self._last is not None and not self._notes:
          # ⚠ a lost reply loses only itself: popped with it, a first ask took
          # the job out of the conversation (`LOST_NOTE`); a chest's notes are
          # its last ask, and nothing follows them
          self._unanswered.append(self._last)
        return turn

  def first(self, picture: bytes | None = None, kept=(), carried: dict | None = None) -> Turn:
    """The first procedure: the job, the navigation camera's picture, the
    procedures the robot KEPT (`library_text`), and the notes and draft it
    CARRIED from its last chest (`carried_text`), where it has any."""
    text = (f"THE JOB\n\n{self.job}\n\nThe picture is your navigation camera's, as you stand "
            "now. Write the procedure for your first try.") if picture is not None else \
      f"THE JOB\n\n{self.job}\n\nWrite the procedure for your first try."
    if carried and (carried.get("notes") or carried.get("draft")):
      text = f"{carried_text(carried, self.thing)}\n\n{text}"
    if kept:
      text = f"{library_text(kept, self.thing)}\n\n{text}"
    if picture is None:
      content = text
    else:
      from pluggybot.mind.llm import image_part
      content = [image_part(self.backend, base64.b64encode(picture).decode("ascii")),
                 {"type": "text", "text": text}]
    return self._settled(self._ask("first", content))

  def carry(self, passed_at: int | None) -> tuple[dict, Turn]:
    """What the robot carries to its next chest, written as this one ends
    (`NOTES_ASK`): {"notes", "draft"} -- the notes cut at `NOTES_CHARS`, and
    said so -- and the answer's turn. Nothing where no answer came."""
    how = (f"it passed on your try {passed_at}" if passed_at
           else "none of your tries passed")
    turn = self._settled(self._ask("notes", NOTES_ASK.format(
      how=how, cap=NOTES_CHARS, thing=self.thing, THING=self.thing.upper()), notes=True))
    if turn.answer is not None and len(str(turn.answer.get("notes") or "").strip()) > NOTES_CHARS:
      # asked again once, as a refused source is: cut, a smoke run's notes
      # lost their end -- what it meant to try next
      again = self._settled(self._ask("notes", NOTES_LONG.format(
        n=len(str(turn.answer["notes"]).strip()), cap=NOTES_CHARS), notes=True))
      turn = again if again.answer is not None else turn
    if turn.answer is None:
      return {"notes": "", "draft": ""}, turn
    notes = str(turn.answer.get("notes") or "").strip()
    if len(notes) > NOTES_CHARS:
      notes = notes[:NOTES_CHARS] + f" [cut at {NOTES_CHARS} characters]"
    return {"notes": notes, "draft": str(turn.answer.get("draft") or "").strip()}, turn

  def after(self, report: str) -> Turn:
    """The next procedure, off how the last try went (`report_text`)."""
    return self._settled(self._ask("after", report))

  def spent(self, since: int = 0) -> dict:
    """The tokens, calls and wall time of the turns from `since` on."""
    turns = self.turns[since:]
    return {"tokensIn": sum(t.tokens[0] for t in turns),
            "tokensOut": sum(t.tokens[1] for t in turns), "calls": len(turns),
            "llmWallS": round(sum(t.wall_s for t in turns), 1)}


def report_text(n: int, ran: dict | None, verdict: dict, sim_s: float, cut: bool,
                remaining: int) -> str:
  """What the mind is shown of try `n`: how its procedure ran (`ran`, the
  language's result, or None where it had none to run) and the world's
  grade -- its reason, never its secret metrics -- and what it does next."""
  return run_report(n, ran, verdict, sim_s, cut) + "\n\n" + (
    f"Write the procedure for try {n + 1} ({remaining} left)." if remaining
    else "That was your last try.")


def run_report(n: int, ran: dict | None, verdict: dict, sim_s: float, cut: bool) -> str:
  """`report_text` without its last line: how try `n` ran and its grade,
  the same words for a person who wrote the procedure (#530)."""
  lines = [f"TRY {n}", ""]
  if ran is None:
    lines.append("You had no procedure that compiled, so your body stood still.")
  else:
    head = (f"Your procedure `{ran.get('program')}` called {ran.get('total', 0)} verbs "
            f"in {ran.get('seconds', sim_s):.1f} s")
    stopped, cut_in = ran.get("stopped"), ran.get("inFlight")
    if "failedAt" in ran and ran["steps"]:
      bad = ran["steps"][-1]
      head += (f" and stopped at line {bad.get('line', '?')}, {bad.get('verb')}{_in(bad)}: "
               f"{bad.get('reason', 'it failed')}")
    elif stopped:
      head += f" and stopped: {lang.STOPS.get(stopped, stopped)}"
    elif cut and cut_in:
      head += f" and was at line {cut_in['line']}, {cut_in['verb']}, when the time ran out"
    else:
      head += " and ended"
    lines.append(head + ".")
    for step in ran.get("steps", [])[-40:]:
      word = ("ok" if step.get("ok") else
              "FAILED, read by its `if`, and the procedure went on" if step.get("tested")
              else "FAILED")
      said = {k: v for k, v in step.items()
              if k not in ("i", "verb", "line", "ok", "reason", "felt", "tested", "in",
                           "entry", "fell", *UNSHOWN)}
      lines.append(f"  line {step.get('line', '?')} {step.get('verb')}{_in(step)}: {word}"
                   + (f" -- {step['reason']}" if step.get("reason") else "")
                   + (f" {json.dumps(said, default=str)}" if said else ""))
      if step.get("felt"):
        lines.append("    felt -- s: grip x y z, m | force it pushed with x y z, N | holding")
        lines += [f"      {f['t']:.2f}: {f['at'][0]:.3f} {f['at'][1]:.3f} {f['at'][2]:.3f} | "
                  f"{f['force'][0]:+.1f} {f['force'][1]:+.1f} {f['force'][2]:+.1f} | "
                  f"{'yes' if f['held'] else 'no'}" for f in step["felt"]]
    if ran.get("locals"):
      lines.append("Its variables at the end: " + ", ".join(
        f"{k} = {v:g}" for k, v in ran["locals"].items()))
  if cut:
    lines.append(f"The try's time ran out after {sim_s:.0f} s.")
  lines += ["", f"THE GRADE: {'PASSED' if verdict['ok'] else 'failed'} -- {verdict['reason']}"]
  return "\n".join(lines)


def _in(step: dict) -> str:
  """The def a step ran in, where it ran inside a call (#560)."""
  return f" (in {step['in']})" if step.get("in") else ""
