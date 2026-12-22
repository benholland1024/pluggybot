"""The thought files: the robot's memory as named documents, each with an
owner (issue #38), read off the registry in `mind/text.py` (issue #217),
and since issue #221 VIEWS over one record store (`mind/memory.py`).

  Main.md          HUMAN   the CONSTITUTION: body, manner, and what the person
                           who looks after it hopes for it. A file, edited on
                           the volume; a robot that can rewrite who it is
                           defeats the point.
  Goals.md         ROBOT   what IT has decided to do (issue #154). Core:
                           always shown.
  Top_of_mind.md   ROBOT   its RAM: what it wants in front of it every turn,
                           kept short. Core: always shown.
  History.md       SYSTEM  what happened, append-only. A robot that can edit
                           its own history breaks the same principle that
                           stops it awarding itself points. The tail is
                           shown; the rest is there to `recall`.
  Findings.md      ROBOT   what it has MEASURED (issue #217): typed topics
                           `findings/<task>` in the notes tier, one finding
                           per line in a shape code reads back, so #227 is
                           graded off the record and never off a report.
  Notes.md         ROBOT   titled lines in topics it names. The INDEX is
                           always shown; a body is read by `recall`.

⚠ THE OWNERSHIP SPLIT IS THE POINT (issue #154): a human writes the
constitution and the robot writes its goals, so quality 5 of the mission --
goal creation and follow-through (docs/PluggyPlan.md) -- is read off a
document nobody else wrote.

"Written by" is enforced at the ONE gate (`text.admit`), never promised by
callers: a write by anyone but the document's owner raises `ThoughtRefused`
and is recorded in `refusals`, so a refusal is a visible event rather than
a silent no-op. Human documents have no write API at all.

⚠ THE SPLIT IS BY WRITER (docs/Overseer.md §7): `stable()` and `volatile()`
are one flag read twice, and the ONLY way a document reaches the prompt is
through one of them. A writable document in the cached prefix would not
cost cache hits -- `Overseer.system` is built ONCE -- it would cost the
memory working at all: the model shown its documents as they stood at
mission start.

⚠ THE STORE IS UNBOUNDED; THE VIEW IS CAPPED (issue #221). A removed line
is RETIRED, never deleted, and `recall` can still find it. History's ROLL
is the newest lines that fit its cap; the robot's documents REFUSE, loudly,
rather than silently truncating -- the remedy is the document's remove
verb. Append or remove, never rewrite: there is no verb that replaces a
document, because a full-rewrite verb lets one bad generation erase
everything the robot knows.

The views are written to the volume beside the store so an operator can
read them, and are streamed as `thought` messages (protocol 0.11.0)
whenever one changes, so the site's tab shows the same bytes the model is
shown. The site renders them read-only; nothing it can send changes one.
Since issue #238 the ROWS ride beside the views: a `record` event per write
and per retire, and a `records` snapshot when a stream opens, so the site
can show a row's id, its time, its `cites` and whether it was retired --
the storage as it is, which a rendered document cannot say.
"""

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from pluggybot.mind import changelog
from pluggybot.mind import constitution as constitutions
from pluggybot.mind import text as registry
from pluggybot.mind.constitution import Constitution
from pluggybot.mind.memory import ACTIVE, FIND_LIMIT, RecordStore
from pluggybot.mind.store import FileStore, MemoryStore, Store
from pluggybot.mind.text import (
  DEFAULT_MAIN, FINDINGS, GOALS, HISTORY, HUMAN, MAIN, NOTES, ROBOT, SYSTEM,
  TOP_OF_MIND, Surface, placeholder,
)
from pluggybot.telemetry.protocol import CONSTITUTION_CHANGE_WHYS, ROBOT_ROOT

__all__ = ["DEFAULT_MAIN", "FINDINGS", "GOALS", "HISTORY", "HUMAN",
           "TOP_OF_MIND", "NOTES", "MAIN", "ROBOT", "SYSTEM", "Spec", "FILES",
           "SPECS", "NAMES", "ThoughtFiles", "ThoughtRefused"]

#: Longest single line written through the API, in characters -- a goal, a
#: pin, a finding, a NOTE. An LLM handed an unbounded text field will
#: eventually write an essay into a document that is replayed into every
#: one of its future prompts; more on a subject is another note in the
#: topic.
MAX_LINE_CHARS = 400
#: How much of History the model is shown. The whole document is on the
#: wire and every line is in the store; the prompt gets the tail, because
#: the last dozen things that happened are context and the last hundred
#: are tokens. Each line carries its record id so a `pin` or a `note` can
#: cite it.
HISTORY_SHOWN = 12
#: A topic or a title: lowercase, `a-z 0-9 _ - /`, at most two levels,
#: this long. The robot names topics; the index is what it sees them by.
MAX_TOPIC_CHARS = 40
MAX_TITLE_CHARS = 60
#: How much of what the robot wrote a refusal quotes back to it: enough to
#: recognise, and short enough that the reason before it always fits a
#: History line (issue #409; #307 found a cap cutting from the end).
QUOTED_CHARS = 60
#: The science record's family of topics. `record` writes here and `note`
#: may not: the record is read by code, and code reads one shape.
FINDINGS_PREFIX = "findings/"
DEFAULT_FINDINGS_TOPIC = FINDINGS_PREFIX + "general"
#: The store's file, beside the views. `:memory:` without a root.
STORE_FILE = "memory.sqlite"
#: Which constitution the volume's `Main.md` was rendered from (issue
#: #263): its name and hash, beside the file. What tells a swap (the
#: environment names another) from a hand edit (the file no longer matches
#: what it was rendered from) from a pre-library volume (no sidecar: the
#: file WAS the source). Written by the store, never by the robot.
CONSTITUTION_FILE = "Constitution.json"
#: Why the constitution in force is not what the volume held: the
#: `constitution_changed` event's `why`, the wire's vocabulary.
CHANGE_WHYS = CONSTITUTION_CHANGE_WHYS
#: What a `recall` may put in front of the model (issue #221): one block's
#: lines, in characters, and the whole chain's -- paid for as input tokens
#: on every turn until an external action clears it. The oldest block goes
#: first when the chain is over; a block is cut at its cap and says so.
RECALLED_CHARS = 4000
RECALLED_CHAIN_CHARS = 8000
#: How many History lines `read history` returns: the tail beyond the
#: dozen the prompt always carries.
HISTORY_RECALLED = 40
#: What makes a History line the record of a recall, which no recall
#: brings back (`_about_recall`): the decision's `chose recall (...)` line
#: and its `recalled N lines -- ...`, as the lifecycle writes them.
RECALL_MARKS = ("] chose recall", "] recalled ")
#: THE CHAT IN HISTORY (issue #485): every line said in the robot's chat --
#: somebody's message (`CHAT_HEARD`), the robot's answer (`CHAT_ANSWERED`),
#: what it said unasked (`CHAT_SAID`) -- is a History row under this topic,
#: its role the row's title, so `read chat` widens the window a message
#: carries (`inbox.MAX_EARLIER` lines). A key like `history`, ahead of the
#: notes: a note topic called `chat` is read by `chat/<title>`.
CHAT = "chat"
CHAT_HEARD, CHAT_ANSWERED, CHAT_SAID = "heard", "answered", "said"
#: ...and how much of it `read chat` returns: the newest lines that fit the
#: chain's whole room, oldest first. One block's room would bring back a
#: chat of full-length messages barely longer than the window it widens.
CHAT_RECALLED = 60
CHAT_RECALLED_CHARS = RECALLED_CHAIN_CHARS
#: How many History rows the `records` snapshot opens a stream with (issue
#: #238): the newest `SNAPSHOT_HISTORY` -- what `History.md`'s roll holds is
#: about that many at typical line lengths -- and the thinks written inside
#: that window, so the interleaved diary a consumer builds is complete over
#: the span it shows. Core and note rows are few and ride whole.
SNAPSHOT_HISTORY = 100
#: How many of the newest History rows the view's roll reads first, doubled
#: until the cap is passed or the rows run out. ⚠ NEVER EVERY ROW: read whole,
#: each History line built every active row of the generation, ~9 us a row,
#: and at 10^5 rows held the physics loop 0.84 s a line (SimNotes, "The served
#: sim's speed").
HISTORY_VIEW_BATCH = 64

#: Env knob, resolved the way every other deploy setting is: a directory for
#: the documents and the store (`/var/lib/pluggybot` in the image).
ROOT_ENV = "PLUGGY_THOUGHTS"

#: The rows, under the names the rest of the repo reads them by.
Spec = Surface
FILES: tuple[Surface, ...] = registry.FILES
SPECS: dict[str, Surface] = {s.name: s for s in FILES}
NAMES: tuple[str, ...] = tuple(s.name for s in FILES)
#: The core documents: rendered from `core` records, one per line.
CORE = (GOALS, TOP_OF_MIND)


class ThoughtRefused(registry.Refused):
  """A write the table does not allow: wrong writer, full document, or a
  remove that quotes nothing on the page. Always visible -- the caller
  narrates it, and `ThoughtFiles.refusals` keeps it."""


def _now() -> str:
  return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def cut_mark(cap: int) -> str:
  """What a line cut at `cap` ends with (issue #433)."""
  return f" [line cut at {cap} characters]"


def _line(text, cap: int = MAX_LINE_CHARS) -> str:
  """One line, whitespace collapsed, capped. Empty in -> empty out.

  ⚠ A CUT SAYS SO, INSIDE THE CAP (issue #433): the mark replaces the end
  of what is kept, because a line is cut from the end and a mark after the
  cut would be the first thing lost (#307, one surface over). Cut silently,
  an operator's reply stopped at "nothing corrects your h" and was read as
  whole."""
  line = " ".join(str(text or "").split())
  if len(line) <= cap:
    return line
  mark = cut_mark(cap)
  return line[:cap - len(mark)].rstrip() + mark


def topic_name(text, default: str = "") -> str:
  """A topic the robot named, made safe to key by: lowercase, spaces to
  `_`, anything else dropped, at most two `/` levels, capped. "" -> the
  default."""
  raw = str(text or "").strip().lower().replace(" ", "_")
  parts = [re.sub(r"[^a-z0-9_-]", "", p) for p in raw.split("/")]
  parts = [p.strip("_-") for p in parts if p.strip("_-")]
  name = "/".join(parts[:2])[:MAX_TOPIC_CHARS].strip("/_-")
  return name or default


def title_name(text) -> str:
  return " ".join(str(text or "").split())[:MAX_TITLE_CHARS]


# ---- the science record's line ----------------------------------------------

#: `<quantity> = <value> <unit> -- <method>`: what was measured, the number,
#: its unit, how. The unit and the method are optional; the number is not,
#: because a finding without one is an opinion and belongs in
#: `Top_of_mind.md` or a note. `parse_finding` reads the same shape back,
#: which is what "code-checkable" means: a grader (#227) reads a quantity's
#: latest value off the record with no model in the loop.
_FINDING = re.compile(
  r"^(?P<quantity>.+?) = (?P<value>[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
  r"(?: (?P<unit>[^\s-][^\s]*))?(?: -- (?P<method>.+))?$")


def format_finding(finding) -> str:
  """A `record` field -> one line, or "" where it is not a finding (no
  quantity, or a value that is not a number)."""
  if not isinstance(finding, dict):
    return ""
  quantity = _line(finding.get("quantity")).replace(" = ", " ").replace(" -- ", " - ")
  try:
    value = float(finding.get("value"))
  except (TypeError, ValueError):
    return ""
  if not quantity or value != value or value in (float("inf"), float("-inf")):
    return ""
  unit = _line(finding.get("unit")).split(" ")[0] if finding.get("unit") else ""
  method = _line(finding.get("method")).replace(" -- ", " - ")
  line = f"{quantity} = {value:g}" + (f" {unit}" if unit else "")
  # The method is what gives at the line cap, never the shape: a line cut
  # inside `<quantity> = <value>` would not read back as a finding.
  room = MAX_LINE_CHARS - len(line) - len(" -- ")
  return line + (f" -- {method[:room]}" if method and room > 0 else "")


def parse_finding(line: str) -> dict | None:
  """One recorded line -> `{quantity, value, unit, method}`, or None where
  the line is not in the record's shape."""
  m = _FINDING.match(line.strip())
  if m is None:
    return None
  return {"quantity": m.group("quantity"), "value": float(m.group("value")),
          "unit": m.group("unit") or "", "method": m.group("method") or ""}


def findings_topic(text) -> str:
  """`mass_bench` or `findings/mass_bench` -> `findings/mass_bench`."""
  name = topic_name(text)
  if not name:
    return DEFAULT_FINDINGS_TOPIC
  if name.startswith(FINDINGS_PREFIX):
    return name
  return FINDINGS_PREFIX + name.split("/")[0]


class ThoughtFiles:
  """The `.md` documents, their permissions, their store and their views.

  `root=None` is in-memory: the defaults, a `:memory:` store, nothing on
  disk, which is what a unit test and a demo without a state directory
  want. With a root, `Main.md` lives at `root/Main.md`, RENDERED from the
  named constitution on every run (issue #263; `mind/constitution.py`) with
  `Constitution.json` beside it saying which; the store at
  `root/memory.sqlite`; and every other document is rendered there as a
  file an operator can read.

  ⚠ THE VOLUME'S `Main.md` IS A VIEW, NOT THE SOURCE (issue #263). Before
  the library it was copied once from the default and was the human's from
  then on -- which is why a change to the default never reached a deployed
  robot. Now the library file the environment names is what the robot
  reads, and what the volume held is compared against it once, at
  construction: a different constitution NAMED (`swapped`), a text from
  before the library (`replaced`), or a hand edit of the rendered file
  (`edited`) puts the old text aside (`Main.1.md`) and leaves
  `constitution_change` for the lifecycle to say out loud at mission start
  -- a History line and a `constitution_changed` event -- so the period is
  honest and the robot can see that who it is was changed. A hand edit is
  RETIRED, never honoured: the header names the constitution in force, and
  an override nobody can name would make that a lie.

  ⚠ AN OLD VOLUME STARTS BLANK (issue #221). A root with the pre-#221
  files and no store puts the robot's and the system's `.md` files aside
  (`Store.archive`, the true-death path: `History.1.md` beside the fresh
  one) and imports nothing, so an observation period holds only what was
  written through the new verbs. `Main.md` is untouched.
  """

  def __init__(self, root: str | os.PathLike | None = None,
               texts: dict | None = None,
               clock: Callable[[], str] = _now,
               robot: str = ROBOT_ROOT,
               records: RecordStore | None = None,
               constitution: Constitution | None = None) -> None:
    #: WHOSE documents these are on the wire (issue #167): the `thought`
    #: event's `robot`, and the store's key. The first robot's is the
    #: species name, as it always was.
    self.robot = robot
    self.root = Path(root) if root is not None else None
    self.clock = clock
    # The one path to the disk for FILES (issue #217): the constitution and
    # the rendered views.
    self.store: Store = FileStore(self.root) if self.root is not None else MemoryStore()
    fresh = self.root is None or not (self.root / STORE_FILE).exists()
    self.records: RecordStore = records or RecordStore(
      str(self.root / STORE_FILE) if self.root is not None else ":memory:",
      clock=clock)
    self.texts: dict[str, str] = {}
    self.on_event: list[Callable[[dict], None]] = []
    self.refusals: list[str] = []
    self.writes: dict[str, int] = {n: 0 for n in NAMES}
    self.dropped: dict[str, int] = {n: 0 for n in NAMES}
    self.archived_at_start: list[str] = []
    if self.root is not None and fresh and records is None:
      self.archived_at_start = self._start_blank()
    #: Which constitution this robot lives by (issue #263), and what the
    #: volume held instead, if anything -- consumed by the lifecycle at
    #: mission start, once.
    self.constitution: Constitution = self._load_main(texts, constitution)
    self.constitution_change: dict | None = None
    self.texts[MAIN] = self.constitution.text
    for name, text in (texts or {}).items():
      if name != MAIN:
        self._seed(name, text)
    for name in NAMES:
      if name != MAIN:
        self._render(name)
    if self.root is not None:
      self.constitution_change = self._render_main()

  @classmethod
  def open(cls, root: str | os.PathLike | None = None,
           robot: str = ROBOT_ROOT,
           constitution: Constitution | str | None = None,
           constitution_env: str = constitutions.NAME_ENV) -> "ThoughtFiles":
    """The deploy shape: an explicit root, else the environment, else
    memory; and the constitution likewise -- a `Constitution`, else a name,
    `$PLUGGY_CONSTITUTION` (`constitution_env` is the SECOND robot's
    variable in a pair) or the library's default."""
    root = root or os.environ.get(ROOT_ENV, "").strip() or None
    if not isinstance(constitution, Constitution):
      constitution = constitutions.resolve(constitution, env=constitution_env)
    return cls(root, robot=robot, constitution=constitution)

  # ---- starting ---------------------------------------------------------------

  def _start_blank(self) -> list[str]:
    """Put a pre-#221 volume's robot- and system-written files aside."""
    aside = []
    for name in [n for n in NAMES if n != MAIN] + ["Knowledge_and_Opinions.md"]:
      if self.store.read(name) is not None and self.store.archive(name):
        aside.append(name)
    return aside

  def _load_main(self, texts: dict | None,
                 constitution: Constitution | None) -> Constitution:
    """Which constitution: a text handed in (`inline`), else the one
    given, else the library's default. ⚠ NEVER the volume's file: that is
    a view now (issue #263), and `_render_main` is where it is compared."""
    spec = SPECS[MAIN]
    given = (texts or {}).get(MAIN)
    if given is not None:
      return Constitution.of(constitutions.INLINE, given.strip()[:spec.cap])
    if constitution is not None:
      return constitution
    return Constitution.of(constitutions.DEFAULT_NAME, spec.default)

  def _render_main(self) -> dict | None:
    """Write the constitution to the volume and say what was there.

    Three ways the volume can disagree with the constitution in force, told
    apart by the sidecar, and each one a `constitution_change` for the
    lifecycle to announce:

      no sidecar, a different text   `replaced`  a volume from before the
                                                 library (the file was the
                                                 source; Luca's went stale)
      sidecar names another          `swapped`   the environment or the
                                                 library moved -- a living
                                                 robot's constitution was
                                                 changed on purpose
      sidecar matches, text differs  `edited`    a hand edit of the rendered
                                                 file, set aside

    The old text is archived beside the new one (`Main.1.md`) -- nothing
    is deleted -- and the sidecar is written whenever it is missing or
    stale. A fresh volume and a volume already rendered from this
    constitution write the file and say nothing. A bootstrap, not a write:
    the counters and the hooks do not see it.
    """
    now = self.constitution
    held = self.store.read(MAIN)
    held = held.strip() if held is not None else None
    raw = self.store.read(CONSTITUTION_FILE)
    try:
      side = json.loads(raw) if raw else None
    except ValueError:
      side = None
    named = ({"name": side.get("name"), "sha": side.get("sha")}
             if isinstance(side, dict) else None)
    change = None
    if held is not None and named is None and held != now.text:
      change = {"why": "replaced", "from": {"name": None, "sha": constitutions.sha_of(held)}}
    elif named is not None and named != now.as_dict():
      change = {"why": "swapped", "from": named}
    elif held is not None and named is not None and held != now.text:
      change = {"why": "edited", "from": {"name": None, "sha": constitutions.sha_of(held)}}
    if change is not None:
      change["to"] = now.as_dict()
      if held is not None and held != now.text:
        change["archived"] = self.store.archive(MAIN)
    if held != now.text:
      self._write(MAIN)
    if named != now.as_dict():
      self.store.write(CONSTITUTION_FILE, json.dumps(
        {**now.as_dict(), "since": self.clock()}, indent=1) + "\n")
    return change

  def take_constitution_change(self) -> dict | None:
    """The change found at construction, once: the lifecycle announces
    it at mission start and the second reader gets None."""
    change, self.constitution_change = self.constitution_change, None
    return change

  def _seed(self, name: str, text: str) -> None:
    """A document given as text (a test's `texts=`), line by line."""
    for line in (text or "").splitlines():
      line = _line(line)
      if not line:
        continue
      if name in CORE:
        self.records.add(self.robot, "core", ROBOT, line, topic=name)
      elif name == HISTORY:
        self.records.add(self.robot, "history", SYSTEM, line)
      elif name == FINDINGS:
        parsed = parse_finding(line)
        if parsed:
          self.records.add(self.robot, "note", ROBOT, line,
                           topic=DEFAULT_FINDINGS_TOPIC,
                           title=parsed["quantity"], fields=parsed)

  # ---- reading --------------------------------------------------------------

  def read(self, name: str) -> str:
    return self.texts[name]

  def spec(self, name: str) -> Surface:
    return SPECS[name]

  def lines(self, name: str) -> list[str]:
    return [ln for ln in self.texts[name].splitlines() if ln.strip()]

  def _core(self, name: str) -> list:
    return self.records.active(self.robot, "core", topic=name)

  def _findings(self) -> list:
    return self.records.active(self.robot, "note", prefix=FINDINGS_PREFIX)

  def _notes(self) -> list:
    return [r for r in self.records.active(self.robot, "note")
            if not r.topic.startswith(FINDINGS_PREFIX)]

  def findings(self) -> list[dict]:
    """The science record, parsed: every finding, oldest first, each with
    its `topic` and the sim time `t` it was recorded at (a grader wants a
    finding made AFTER the job was claimed, #227). Read off the records,
    never off the rendered text."""
    return [dict(r.fields, topic=r.topic, t=r.t) for r in self._findings()]

  def index(self, name: str, rows=None) -> dict[str, list[str]]:
    """What the model is shown of a notes-tier document: every topic with
    its titles -- for findings, `quantity = value unit` (the method waits
    for a `recall`). `rows` are its records where the caller read them."""
    out: dict[str, list[str]] = {}
    if rows is None:
      rows = self._findings() if name == FINDINGS else self._notes()
    for r in rows:
      label = (r.text.split(" -- ")[0] if name == FINDINGS else r.title)
      out.setdefault(r.topic, []).append(label)
    return out

  def tier(self, name: str) -> dict:
    """What the turn shows of a notes-tier document: its index beside what
    it holds (#688), in its refusal's words (`text.held`), off one read."""
    rows = self._findings() if name == FINDINGS else self._notes()
    return {"holds": registry.held(SPECS[name], len(rows)),
            "index": self.index(name, rows)}

  def history_tail(self, n: int = HISTORY_SHOWN) -> list[str]:
    """The newest `n` History lines, each prefixed with its record id so
    it can be cited."""
    return [f"#{r.id} {r.text}" for r in self.records.tail(self.robot, "history", n)]

  def stable(self) -> dict[str, str]:
    """The documents that ride the cached prefix: the human-only ones."""
    return {s.name: self.texts[s.name] for s in FILES if s.stable}

  def volatile(self, menu=None) -> dict:
    """The documents that ride the user turn, keyed BY DOCUMENT NAME.

    ⚠ Derived from the SAME `stable` flag `stable()` reads, and inverted
    rather than listed: two hand-written lists can disagree, and the way
    they disagree is a document that reaches the model through NEITHER
    half -- which reads, from the outside, exactly like a robot that never
    learns anything.

    `menu` narrows it to the documents this arm is TOLD ABOUT
    (`text.offered`): a document whose verbs are not on the menu is not
    shown either. None shows every writable document, which is what the
    halves-agree test reads.

    Core documents are shown WHOLE; `History.md` is TAILED (with record
    ids); the notes-tier documents are shown as their INDEX -- the topics
    and the titles, which is what bounds the prompt whatever the robot
    has written, and a body is a `recall` away -- beside what each holds.
    """
    out = {}
    for s in FILES:
      if s.stable or (menu is not None and not registry.offered(s, menu)):
        continue
      if s.name == HISTORY:
        out[s.name] = self.history_tail()
      elif s.name in (FINDINGS, NOTES):
        # ...and what it holds of its cap beside it (#688): nothing said how
        # full a file was until a write failed, 1,292 times in 12 days
        out[s.name] = self.tier(s.name)
      else:
        out[s.name] = self.texts[s.name]
    return out

  # ---- writing --------------------------------------------------------------

  def _refuse(self, why: str) -> None:
    self.refusals.append(why)
    raise ThoughtRefused(why)

  def _admit(self, name: str, by: str, size: int, adds: int = 1) -> bool:
    """`text.admit` with the refusal counted here. True within the cap;
    False where History has to roll; raises otherwise."""
    spec = SPECS.get(name)
    if spec is None:
      self._refuse(f"{name}: no such thought file")
    try:
      return registry.admit(spec, by, size, adds=adds)
    except registry.Refused as e:
      self._refuse(str(e))

  def append(self, name: str, text: str, by: str, t: float = 0.0,
             cites=(), cap: int = MAX_LINE_CHARS, topic: str = "",
             title: str = "") -> str:
    """Add one line to a core document or to History. Returns the line
    written, "" if there was nothing to. `cap` is the line's own; only
    `remember` widens it, and only `remember` files a History row under a
    `topic` and `title` (the chat's, issue #485).

    History rolls (the view keeps the newest lines that fit); the robot's
    documents refuse when full -- the row says which.

    ⚠ A LINE ALREADY ON THE PAGE IS REFUSED (issue #409): a copy only fills
    the page. After the writer and before the cap, so a full page that holds
    it says so rather than "unpin one first".
    """
    line = _line(text, cap)
    held = [r.text for r in self._core(name)] if name in CORE and line else []
    if line in held:
      self._admit(name, by, 0)
      self._refuse(f"{name}: {line[:QUOTED_CHARS]!r} is already on the page")
    size = len("\n".join(held + [line])) if name in CORE and line else 0
    # the writer is checked regardless; what the line adds, its newline too
    self._admit(name, by, size, adds=size - len("\n".join(held)))
    if not line:
      return ""
    if name == HISTORY:
      rec = self.records.add(self.robot, "history", by, line, t=t,
                             topic=topic, title=title)
    elif name in CORE:
      rec = self.records.add(self.robot, "core", by, line, t=t, topic=name,
                             cites=_cites(cites))
    else:
      self._refuse(f"{name}: not a line document -- its verbs are "
                   f"{' / '.join(SPECS[name].verbs)}")
    self._commit(name, t, rec)
    return line

  def forget(self, name: str, text: str, by: str, t: float = 0.0) -> str:
    """Retire one line of a core document. The robot QUOTES what it wants
    gone; an exact line wins, else the one line containing the quote, else
    a refusal -- because a remove that matched loosely could take out a
    line the robot meant to keep, and a silent miss would leave it
    believing something it had decided not to."""
    self._admit(name, by, 0)
    quote = _line(text)
    if not quote:
      return ""
    if name not in CORE:
      self._refuse(f"{name}: not a line document")
    hit = _match(self._core(name), quote, name, self._refuse)
    self._commit(name, t, self.records.retire(hit.id, t=t))
    return hit.text

  # The robot's verbs, by name, and the one the SYSTEM has -- each names its
  # document in code, so a caller cannot get the writer wrong and no
  # parameter names a document.

  def pin(self, text: str, t: float = 0.0, cites=()) -> str:
    """Put one line in front of the robot every turn (issue #221)."""
    return self.append(TOP_OF_MIND, text, by=ROBOT, t=t, cites=cites)

  def unpin(self, text: str, t: float = 0.0) -> str:
    return self.forget(TOP_OF_MIND, text, by=ROBOT, t=t)

  def intend(self, text: str, t: float = 0.0) -> str:
    """Add one goal the robot set itself (issue #154)."""
    return self.append(GOALS, text, by=ROBOT, t=t)

  def drop_goal(self, text: str, t: float = 0.0) -> str:
    """Drop one goal the robot can quote -- finished, or thought better of.

    Deliberately the same verb shape as `unpin` and NOT a separate
    "completed" state: a goals document that distinguished done from
    abandoned would need the robot to be honest about which, and the
    reason it gives is already on the wire. What is measurable either way
    is that the line left the page and when.
    """
    return self.forget(GOALS, text, by=ROBOT, t=t)

  def record(self, finding, t: float = 0.0) -> str:
    """Add one finding to the science record (issue #217): `{quantity,
    value, unit?, method?, topic?}`, written in the one shape
    `parse_finding` reads into the topic `findings/<task>` it names
    (`findings/general` when it names none). Refused, not reshaped, when
    it is not a finding: a record that accepted prose would be a second
    opinions document."""
    line = format_finding(finding)
    if not line:
      if finding:
        self._refuse(f"{FINDINGS}: a finding is a quantity, a number and a "
                     f"unit, not {str(finding)[:QUOTED_CHARS]!r}")
      return ""
    self._admit(FINDINGS, ROBOT, len(self._findings()) + 1)
    parsed = parse_finding(line)
    rec = self.records.add(self.robot, "note", ROBOT, line, t=t,
                           topic=findings_topic(finding.get("topic")),
                           title=title_name(parsed["quantity"]), fields=parsed)
    self._commit(FINDINGS, t, rec)
    return line

  def retract(self, text: str, t: float = 0.0) -> str:
    """Take one finding off the record, quoted -- a retraction, out loud,
    which is what a record of measurements does with a wrong one."""
    self._admit(FINDINGS, ROBOT, 0)
    quote = _line(text)
    if not quote:
      return ""
    hit = _match(self._findings(), quote, FINDINGS, self._refuse)
    self._commit(FINDINGS, t, self.records.retire(hit.id, t=t))
    return hit.text

  def note(self, payload, t: float = 0.0, cites=()) -> str:
    """Add one note (issue #221): `{topic, title, text}`. The topic is the
    robot's to name; `findings/...` is not (that is `record`'s). A title
    already in the topic is refused -- `unnote` it first -- because there
    is no verb that replaces."""
    if not isinstance(payload, dict):
      self._refuse(f"{NOTES}: a note is a topic, a title and a text, not "
                   f"{str(payload)[:QUOTED_CHARS]!r}")
    topic = topic_name(payload.get("topic"))
    title = title_name(payload.get("title"))
    text = _line(payload.get("text"))
    if not (topic and title and text):
      self._refuse(f"{NOTES}: a note needs a topic, a title and a text")
    if topic.split("/")[0] == FINDINGS_PREFIX.rstrip("/"):
      self._refuse(f"{NOTES}: {topic!r} is the science record; write a "
                   f"finding with `record`")
    notes = self._notes()
    if any(r.topic == topic and r.title == title for r in notes):
      self._refuse(f"{NOTES}: {f'{topic}/{title}'!r} is already written; unnote it first")
    self._admit(NOTES, ROBOT, len(notes) + 1)
    rec = self.records.add(self.robot, "note", ROBOT, text, t=t, topic=topic,
                           title=title, cites=_cites(cites))
    self._commit(NOTES, t, rec)
    return f"{topic}/{title}: {text}"

  def unnote(self, text, t: float = 0.0) -> str:
    """Retire one note: `topic/title`, a title, or a quote of its text --
    one match, or a refusal."""
    self._admit(NOTES, ROBOT, 0)
    quote = _line(text)
    if not quote:
      return ""
    notes = self._notes()
    hits = [r for r in notes if f"{r.topic}/{r.title}" == quote]
    if not hits:
      hits = [r for r in notes if r.title == quote]
    if not hits:
      hits = [r for r in notes if r.text == quote]
    if not hits and _loose(quote):
      hits = [r for r in notes if quote in r.text or quote in r.title]
    if len(hits) != 1:
      self._refuse(f"{NOTES}: " + ("nothing matches" if not hits
                                   else f"{len(hits)} notes match")
                   + f" {quote[:QUOTED_CHARS]!r}")
    hit = hits[0]
    self._commit(NOTES, t, self.records.retire(hit.id, t=t))
    return f"{hit.topic}/{hit.title}: {hit.text}"

  def remember(self, text: str, t: float = 0.0, room: int = 0,
               chat: str = "") -> str:
    """The narrative record, the SYSTEM's. Prefixed with the sim clock,
    because a line of history with no "when" is an anecdote.

    `room` is how far past `MAX_LINE_CHARS` this one line may run (issue
    #433): a line that QUOTES a text bounded where it came from -- an
    operator's ticket reply, `MAX_TICKET_CHARS` -- keeps it whole, and the
    cap bounds the system's own words. The view rolls, so a long line costs
    the oldest lines their place, never its own end.

    `chat` files a line of the robot's chat under `CHAT` (issue #485), by
    its role: `CHAT_HEARD`, `CHAT_ANSWERED` or `CHAT_SAID`."""
    return self.append(HISTORY, f"[t={float(t):.0f}s] {text}", by=SYSTEM,
                       t=t, cap=MAX_LINE_CHARS + max(0, room),
                       topic=CHAT if chat else "", title=chat)

  def last_said(self) -> float | None:
    """When the robot last said something in its chat unasked (issue #485),
    in sim seconds, or None this life. Off the store, so a restart keeps it
    and a true death forgets it."""
    rows = self.records.tail(self.robot, "history", 1, topic=CHAT,
                             title=CHAT_SAID)
    return rows[0].t if rows else None

  def last_told(self, lines: tuple[str, ...]) -> str | None:
    """Which of `lines` this life's History told the robot last, whole and
    as written past its stamp, or None (#802's held half): a line quoting
    one -- a chat, a peer's `tell`, the robot's own words -- is no telling.
    Off the store, as `last_said`: a restart and a start-over keep it, and a
    true death forgets it."""
    for row in self.records.holding(self.robot, "history", lines):
      text = row.text.split("] ", 1)[-1]
      if text in lines:
        return text
    return None

  def think(self, text: str, t: float = 0.0, why: str = "") -> str:
    """The scratch the model wrote before a decision (issue #221): a
    `think` record, kept apart from History so its tail stays what
    happened rather than what was mused. Not a document -- nothing is
    rendered -- and it rides the wire as the `journal` message (0.7.0:
    `text`, and `why` is the decision it preceded), which the site kept
    for the `journal` action this replaced."""
    line = " ".join(str(text or "").split())
    if not line:
      return ""
    rec = self.records.add(self.robot, "think", ROBOT, line, t=t)
    self._publish(self.record_message(rec, t))
    msg = {"type": "journal", "t": round(float(t), 3), "at": self.clock(),
           "robot": self.robot, "text": line}
    if why:
      msg["why"] = " ".join(str(why).split())[:MAX_LINE_CHARS]
    self._publish(msg)
    return line

  def last_thoughts(self, n: int) -> list[str]:
    return [r.text for r in self.records.tail(self.robot, "think", n)]

  # ---- recall (issue #221) --------------------------------------------------

  def recall(self, read: str = "", find: str = "") -> dict:
    """Look something up. `read` is a KEY: `#123` a record by its number
    (as the History tail and a recalled line show it); `topic/title` one
    note; `topic` every note in it (`findings` reads every finding, a
    family by its first level); `history` the tail beyond what the prompt
    carries; `chat` the newest of the robot's chat (issue #485);
    `changelog` the newest page of the world's changelog and `changelog 2`
    the next (issue #617; `mind/changelog.py`), each line `[date] text`,
    the block saying its `page` and how many `pages` there are. `find`
    is WORDS: full-text over everything this robot has written or been
    told this life, retired lines included. Both may be set. Returns the
    block the next turn shows: `{read, find, hits, lines}`, each line
    `#id [where] text`, capped at `RECALLED_CHARS` (`chat`'s own room,
    `CHAT_RECALLED_CHARS`)."""
    keyed: list = []
    found: list = []
    seen: set[int] = set()
    key = " ".join(str(read or "").split())
    chat = key.lower() == CHAT
    page = changelog.page_of(key) if key else None
    if key and page is None:
      for r in self._read(key):
        if r.id not in seen and not _about_recall(r):
          keyed.append(r)
          seen.add(r.id)
    words = " ".join(str(find or "").split())
    if words:
      # its eight after what the read brought, which may match too (#739)
      for r in self.records.find(self.robot, words, history_without=RECALL_MARKS,
                                 limit=FIND_LIMIT + len(keyed)):
        if r.id not in seen and len(found) < FIND_LIMIT:
          found.append(r)
          seen.add(r.id)
    cap = CHAT_RECALLED_CHARS if chat else RECALLED_CHARS
    size = 0
    cut = 0

    def fit(rows: list, window: bool = False) -> list[str]:
      nonlocal size, cut
      out = []
      for i, r in enumerate(rows):
        line = self._recalled_line(r)
        if size + len(line) > cap:
          if window:                    # a window has no holes in it
            cut += len(rows) - i
            break
          cut += 1
          continue
        out.append(line)
        size += len(line) + 1
      return out

    if page is not None:
      # THE CHANGELOG IS PAGED, never cut (issue #617): a page is the
      # whole items that fit one block, newest first
      lines, pages = changelog.current().page(page, cap)
      size = sum(len(line) + 1 for line in lines)
      hits = len(lines)
    else:
      # ⚠ A WINDOW ONTO THE CHAT ENDS AT ITS LATEST LINE (issue #485): its
      # lines are fitted newest first, so what the cap cuts is the oldest.
      lines = fit(keyed[::-1], window=True)[::-1] if chat else fit(keyed)
      hits = len(keyed)
    lines += fit(found)
    block = {"read": key, "find": words, "hits": hits + len(found),
             "lines": lines}
    if page is not None:
      block |= {"page": page, "pages": pages}
    if cut:
      block["cut"] = cut
    return block

  def _read(self, key: str) -> list:
    """The rows a key names, or none."""
    if re.fullmatch(r"#?\d+", key):
      r = self.records.get(int(key.lstrip("#")))
      return [r] if r is not None and r.robot == self.robot \
        and r.generation == self.records.generation(self.robot) else []
    if key.lower() in ("history", HISTORY.lower()):
      return self.records.tail(self.robot, "history", HISTORY_RECALLED)
    if key.lower() == CHAT:
      return self.records.tail(self.robot, "history", CHAT_RECALLED, topic=CHAT)
    notes = self.records.active(self.robot, "note")
    exact = [r for r in notes if f"{r.topic}/{r.title}" == key]
    if exact:
      return exact
    topic = topic_name(key)
    hit = [r for r in notes if r.topic == topic]
    if hit:
      return hit
    return [r for r in notes if r.topic.startswith(topic + "/")]

  def _recalled_line(self, r) -> str:
    if r.kind == "note":
      where = f"{r.topic}/{r.title}" if not r.topic.startswith(FINDINGS_PREFIX) else r.topic
    elif r.kind == "history":
      # its text carries `[t=..s]` already
      where = CHAT if r.topic == CHAT else "history"
    else:
      where = f"{r.topic or r.kind} t={r.t:.0f}s"
    if not r.active:
      where += " retired"
    return f"#{r.id} [{where}] {r.text}"

  def apply(self, verb: str, payload, t: float = 0.0, cites=()) -> str:
    """The robot's verbs, BY NAME (issue #217): the registry says which
    document a verb is on and whether it adds or removes; this dispatches.
    `_reconsider` iterates `text.line_verbs()` over it, so a new document's
    verbs reach the mission by adding a row, not a branch. Returns the line
    written or removed, "" for nothing to do; raises `ThoughtRefused`."""
    surface = registry.BY_VERB.get(verb)
    if surface is None or surface.wire != "thought":
      self._refuse(f"{verb!r} is not a verb on any thought file")
    if surface.name == FINDINGS:
      return self.retract(payload, t=t) if verb == surface.remove else self.record(payload, t=t)
    if surface.name == NOTES:
      return self.unnote(payload, t=t) if verb == surface.remove else self.note(payload, t=t, cites=cites)
    if verb == surface.remove:
      return self.forget(surface.name, payload, by=ROBOT, t=t)
    return self.append(surface.name, payload, by=ROBOT, t=t, cites=cites)

  # ---- the views --------------------------------------------------------------

  def _render(self, name: str) -> None:
    if name in CORE:
      self.texts[name] = "\n".join(r.text for r in self._core(name))
    elif name == HISTORY:
      # The ROLL, as a view: the newest lines that fit the cap.
      n = HISTORY_VIEW_BATCH
      while True:
        rows = self.records.tail(self.robot, "history", n)
        kept: list[str] = []
        size, full = 0, False
        for r in reversed(rows):
          size += len(r.text) + (1 if kept else 0)
          if size > SPECS[HISTORY].cap:
            full = True
            break
          kept.append(r.text)
        if full or len(rows) < n:
          break
        n *= 2
      self.dropped[HISTORY] = (self.records.count(self.robot, "history", status=ACTIVE)
                               - len(kept))
      self.texts[name] = "\n".join(reversed(kept))
    elif name == FINDINGS:
      self.texts[name] = _grouped(self._findings(), lambda r: r.text)
    elif name == NOTES:
      self.texts[name] = _grouped(self._notes(), lambda r: f"- {r.title}: {r.text}")

  def _commit(self, name: str, t: float, rec=None) -> None:
    """A document changed: re-render, count, write the view out, and
    publish -- the ROW first (issue #238: the source), then the VIEW."""
    self._render(name)
    self.writes[name] += 1
    if self.root is not None:
      self._write(name)
    if rec is not None:
      self._publish(self.record_message(rec, t))
    self._publish(self.message(name, t))

  def _publish(self, msg: dict) -> None:
    for hook in self.on_event:
      hook(dict(msg))

  def _write(self, name: str) -> None:
    self.store.write(name, self.texts[name] + "\n")

  # ---- true death (issue #136) ----------------------------------------------

  def archive(self, t: float = 0.0) -> dict:
    """Put this robot's memory away and start the next one empty.

    Called only by `HubLifecycle._true_death`, when the hearts run out. What
    goes is what the ROBOT and the SYSTEM wrote -- History, its own
    unrevisable record of what happened to it; Top_of_mind, Notes and
    Findings, everything it worked out and measured; and since issue #154
    `Goals.md`, everything it meant to do. Per Evaluation.md section 6 that
    is the cheapest real cost there is, and it is the whole of what makes a
    true death different from an ordinary one.

    ⚠ THE GOALS GO WITH IT, and that follows from the writer table rather
    than from a list here: they are the ROBOT's, and the next robot is a NEW
    ROBOT. Inheriting a dead predecessor's goals would be the one thing a
    true death is supposed to cost -- carrying on its work -- handed back for
    free.

    ⚠ THE CONSTITUTION SURVIVES, and this is not softness. `Main.md` says who
    a robot here is and what the person who looks after it hopes for it; it
    is the library's (issue #263), rendered from whatever the environment
    names, and the next robot takes the same one -- a new robot, not a new
    species. There is no write API for it.

    ⚠ NOTHING IS DELETED: the store moves the robot on to its next
    GENERATION and keeps the rows (`RecordStore.archive`), and the rendered
    views are kept beside the new ones (`History.1.md`, `Store.archive`). A
    stake whose evidence is unlinked is a stake nobody can audit afterwards,
    and the volume is where the operator looks.
    """
    gone = [n for n in NAMES if SPECS[n].writer in (SYSTEM, ROBOT)]
    kept = {n: self.texts[n] for n in gone}
    rows = self.records.archive(self.robot, t=t)
    for name in gone:
      if self.root is not None:
        self.store.archive(name)
      self._render(name)
      if self.root is not None:
        self._write(name)
    # The next robot's tables, empty, under the next generation (issue
    # #238): a consumer holding the dead robot's rows is told to let go.
    self._publish(self.records_message(t))
    return {"cleared": gone, "records": rows,
            "chars": {n: len(v) for n, v in kept.items()}}

  # ---- the wire -------------------------------------------------------------

  def message(self, name: str, t: float = 0.0) -> dict:
    """One document as a `thought` message (0.11.0): the whole text, not a
    delta, because a document is small and "present means complete" is the
    rule that keeps a late joiner and a scrubbed recording honest."""
    spec = SPECS[name]
    return {"type": spec.wire, "t": round(float(t), 3), "robot": self.robot,
            "name": name, "text": self.texts[name], "writer": spec.writer,
            "cap": spec.cap}

  def messages(self, t: float = 0.0) -> list[dict]:
    """What a stream opens with: every document, then the rows they are
    rendered from (issue #238)."""
    return [self.message(n, t) for n in NAMES] + [self.records_message(t)]

  def record_message(self, rec, t: float = 0.0) -> dict:
    """One row as a `record` event (issue #238). `t` is the event's sim
    time, as on every message -- the write on a write, the retire on a
    retire -- and the row keeps its own `t` (when it was written) inside
    `record`, so a consumer that never saw the write can still place it."""
    return {"type": "record", "t": round(float(t), 3), "robot": self.robot,
            "record": rec.as_dict()}

  def snapshot_rows(self) -> list:
    """The rows a stream opens with: every active core and note row of the
    living generation, the newest `SNAPSHOT_HISTORY` History rows, and the
    thinks written since the oldest of those. Oldest first, by id."""
    history = self.records.tail(self.robot, "history", SNAPSHOT_HISTORY)
    since = history[0].id if history else None
    thinks = [r for r in self.records.active(self.robot, "think")
              if since is None or r.id >= since]
    rows = (self.records.active(self.robot, "core")
            + self.records.active(self.robot, "note") + history + thinks)
    return sorted(rows, key=lambda r: r.id)

  def records_message(self, t: float = 0.0) -> dict:
    """The rows, whole, as the `records` snapshot (issue #238): the `goals`
    slot, for the `goals` reason -- no keyframe re-ships one, so a late
    joiner learns the tables here or not at all. `generation` says which
    robot's they are: a true death sends a fresh one with none."""
    return {"type": "records", "t": round(float(t), 3), "robot": self.robot,
            "generation": self.records.generation(self.robot),
            "records": [r.as_dict() for r in self.snapshot_rows()]}

  def stats(self) -> dict:
    """Counters, plus the ROBOT'S OWN GOALS in full (issue #154).

    ⚠ ONE TEXT, AND ONLY THIS ONE. Quality 5 of the mission is read off what
    the robot was still holding at the end of a run, and a count of writes
    cannot answer it: three goals written and three abandoned looks identical
    to three written and kept. The other documents stay counters here --
    they are on the wire in full as `thought` messages, and a run record
    that embedded every document would carry the constitution in every row.
    """
    return {"root": str(self.root) if self.root is not None else "",
            # Which constitution, by name and hash (issue #263): what the
            # build identity carries, so a run record can say it too.
            "constitution": self.constitution.as_dict(),
            "chars": {n: len(self.texts[n]) for n in NAMES},
            "writes": dict(self.writes), "dropped": dict(self.dropped),
            "records": {"active": self.records.count(self.robot, status="active"),
                        "retired": self.records.count(self.robot, status="retired"),
                        "generation": self.records.generation(self.robot)},
            "goals": self.texts[GOALS],
            "refusals": list(self.refusals[-5:])}


def _about_recall(r) -> bool:
  """A recall never finds the record of a recall: the decision's own
  `chose recall (find ...)` line matches its own words every time, and a
  `read history` full of `recalled 3 lines` would be a robot reading
  about reading. A read leaves them out here, a find inside the store's
  query (`RecordStore.find`'s `history_without`)."""
  return r.kind == "history" and any(mark in r.text for mark in RECALL_MARKS)


def _cites(cites) -> tuple[int, ...]:
  out = []
  for c in cites or ():
    try:
      out.append(int(str(c).lstrip("#")))
    except ValueError:
      continue
  return tuple(out)


def attempted(verb: str, payload, refusal: str = "") -> str:
  """What a refused ADD tried to write, quoted short after its reason
  (issue #409): ` -- '<line>'`, a note's `topic/title`, a finding's line.
  "" for a REMOVE, for a payload that was not the shape its verb takes,
  and where the `refusal` quotes it already (as `repr`, the refusals'
  quoting) -- each says so itself."""
  surface = registry.BY_VERB.get(verb)
  if surface is None or verb == surface.remove:
    return ""
  if surface.name == NOTES:
    what = (f"{topic_name(payload.get('topic'))}/{title_name(payload.get('title'))}"
            if isinstance(payload, dict) and payload.get("title") else "")
  elif surface.name == FINDINGS:
    what = format_finding(payload) if isinstance(payload, dict) else ""
  else:
    what = _line(payload)
  what = what[:QUOTED_CHARS]
  return f" -- {what!r}" if what and repr(what) not in refusal else ""


def _loose(quote: str) -> bool:
  """May a quote pick out a line it is only part of? ⚠ Not a placeholder,
  nor fewer than three letters or digits (issue #462): as a substring,
  Rowan's `,` took out its goal and a pin, and Luca's `n` a pin and a note.
  Either still takes out a line that is exactly it."""
  return not placeholder(quote) and sum(c.isalnum() for c in quote) >= 3


def _match(rows, quote: str, name: str, refuse):
  """The one row a quote picks out: an exact text wins, else the one row
  containing it (where `_loose` allows), else a refusal. Hits that are all
  ONE text are one line written twice (issue #409): no quote could tell them
  apart, so the OLDEST goes -- the newest is the finding a grader reads
  (`_grade_mass`)."""
  hits = [r for r in rows if r.text == quote]
  if not hits and _loose(quote):
    hits = [r for r in rows if quote in r.text]
  if len({r.text for r in hits}) != 1:
    refuse(f"{name}: " + ("nothing on the page matches" if not hits
                          else f"{len(hits)} lines on the page match")
           + f" {quote[:QUOTED_CHARS]!r}")
  return hits[0]


def _grouped(rows, line) -> str:
  """A notes-tier document as text: `## topic` then its lines."""
  out: list[str] = []
  topic = None
  for r in rows:
    if r.topic != topic:
      if out:
        out.append("")
      out.append(f"## {r.topic}")
      topic = r.topic
    out.append(line(r))
  return "\n".join(out)
