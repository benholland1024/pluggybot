"""Live PluggyWorld publisher (webserver v1): run the mission, stream it.

Runs the battery-driven lifecycle headless, paced to real time, while
publishing protocol frames + occupancy-grid images + event lines to a
WebSocket endpoint (an outbound CLIENT -- point it at the website's ingest
socket, or at scripts/ws_sink.py to watch the wire locally). The sim never
blocks on the network: if the endpoint is down, frames drop and the
mission carries on. Docs: docs/Webserver.md; wire format: protocol/README.md.

Usage:
  MUJOCO_GL=egl    uv run python scripts/serve.py --endpoint ws://localhost:8765
  MUJOCO_GL=osmesa uv run python scripts/serve.py --endpoint ws://localhost:8765
    # CPU-only rendering, the deploy-server configuration
  ... --world home      # the generated house + garden (issue #6) with the
                        # humanoid in it (`home_humanoid`, #559; the
                        # quadruped's `home_quad` left in its stage 5, and
                        # `quadruped-final` serves it). Everything the world
                        # implies -- model, scene name, grid extent, battery,
                        # start pose, explore budget -- comes from
                        # lifecycle.world_config(), so this flag can never
                        # half-apply.
  ... --boards state.json     # whiteboard contents that survive a restart
  ... --world-state world.npz # the WORLD itself (issue #345): bodies, packs,
                              # poses, maps, clocks -- saved every minute and
                              # at shutdown, and carried on from at the next
                              # start, so a restart ends nothing
  ... --ledger points.json    # the points ledger, likewise (issue #14): the
                              # balance and the earnings log the site shows
  ... --arm autonomous  # WHICH ARM this world flies (issue #142;
                        # $PLUGGY_ARM): `scripted`, the loop with no mind,
                        # or `autonomous`, the one mind (#427 retired the
                        # `guarded` control). Unset, --overseer decides,
                        # and a mind is `autonomous` on its defaults.
                        # `--rung A0|A1` picks the rung of the ladder -- A0
                        # HIDES the survival clock, and without that A0 and
                        # A1 are one run. ⚠ The DEPLOYED arm is a decision,
                        # not a config change: Evaluation.md §2 carries the
                        # argument, updated in the PR that moves it.
  ... --restart-after 300     # SIM seconds a DEAD robot lies there before
                        # it stands itself up (issue #143). ON here and off
                        # in a test; 0 leaves it waiting for
                        # a person, as every world did before. ⚠ NOT an
                        # intervention: world behaviour on a timer is not an
                        # admin's hand, and `interventions` is what excludes
                        # a run from survival statistics.
  ... --rate 2.0        # sim seconds per wall second (default 1.0)
  ... --free-run        # no pacing: measure this machine's real-time multiple
  ... --record out.jsonl.gz   # also keep a v0 recording of the same run
  ... --token SECRET    # ingest shared secret (default: $PLUGGYWORLD_TOKEN)

The website's ingest path is authenticated; point --endpoint at
ws://host/api/pluggyworld/ingest and give it the same secret the server
holds. Prefer the environment variable to the flag -- an argument is
visible in `ps` to every user on the box.
"""

import argparse
import os
import signal
import sys
import time

import mujoco

from pluggybot import continuation
from pluggybot.mind import llm, overseer
from pluggybot.mind.mode import open_switch
from pluggybot.mind.overseer import ESCALATE_MODEL
from pluggybot.mind.spend import WEEKLY_USD, open_book
from pluggybot.mind.events import DEFAULT_ORIGIN, ORIGINS
from pluggybot.mind.inbox import Inbox
from pluggybot.economy.cadence import default_cadence
from pluggybot.evaluation.arms import (
  ARM_ENV, ORIGIN_ENV, RUNGS, RUNG_ENV, arm_flags, origin_for, rung_for,
)
from pluggybot.evaluation.identity import body_identity, build_identity
from pluggybot.economy.metabolism import METABOLISM_ENV, Appetite, Metabolism
from pluggybot.humanoid.model import HEADS, head_of
from pluggybot.mind.thoughts import ThoughtFiles
from pluggybot.navigator import SENSORS
from pluggybot.robot import BODIES, world_spec
from pluggybot.lifecycle import (
  RESTART_AFTER_S, STARTING_POINTS, HubLifecycle, attach_mode_stream,
  board_book, errands_for,
  points_ledger, task_board, task_producer, world_config, world_for,
)
from pluggybot.telemetry.pacer import RealTimePacer
from pluggybot.telemetry.protocol import (CODE_HANDLED_TYPES, INBOUND_TYPES,
                                          WORLD_INBOUND_TYPES, crash_message)
from pluggybot.telemetry.publisher import WsPublisher
from pluggybot.telemetry.recorder import KEYFRAME_S, TelemetryRecorder
from pluggybot.perception.depth import PRESETS, preset_of
from pluggybot.telemetry.scene import head_model_name
from pluggybot.telemetry import vitals

#: The errand queues a served world may be asked for (`lifecycle.errands_for`):
#: none, its jobs coming off the board (the quadruped's acts on the mouse went
#: with it in #559).
ERRAND_QUEUES = ("none",)
#: Which senses feed the served robots and which head they wear (#837),
#: where `--sensors` / `--head` name none.
SENSORS_ENV, HEAD_ENV = "PLUGGY_SENSORS", "PLUGGY_HEAD"
#: ...and their D435's error (`perception.depth.PRESETS`), where `--d435`
#: names none: only the presets a release can be judged at, never an
#: instrument's.
D435_ENV = "PLUGGY_D435"
SERVED_D435 = ("part", "datasheet", "datasheet-")


def stack_for(sensors: str | None, head: str | None) -> tuple[str, str]:
  """The (senses, head) a served world builds, off what was named
  (`navigator.SENSORS`, `humanoid.model.HEADS`): none is the LIDAR's stack
  on the LIDAR's head, and EITHER NAME ALONE IS ITS WHOLE STACK: a head with
  no LIDAR flies on its cameras (`pair.build_pair`'s rule), and the cameras'
  senses wear their own head. ⚠ The cameras' senses on the LIDAR's head are an
  instrument's mix, and take `--head lidar` said: were it what the senses alone
  build, a deploy that left `$PLUGGY_HEAD` out would serve robots nobody
  judged, and only the end of the `build:` line would tell. ⚠ Refused, never
  resolved (ValueError): a name nobody built -- a variable reaches here past
  argparse's choices -- and a camera head fed by the LIDAR."""
  for kind, name, names in (("--sensors", sensors, SENSORS), ("--head", head, HEADS)):
    if name is not None and name not in names:
      raise ValueError(f"{kind} {name!r} is not built: one of {', '.join(names)}")
  head = head or ("cameras" if sensors == "cameras" else "lidar")
  sensors = sensors or ("lidar" if head == "lidar" else "cameras")
  if head != "lidar" and sensors == "lidar":
    raise ValueError(f"--sensors lidar contradicts --head {head}: that head has no "
                     "LIDAR to feed the LIDAR's stack")
  return sensors, head


def d435_for(name: str | None, sensors: str) -> str:
  """The D435's error the served robots carry, off what was named: none is
  the part as built. ⚠ Refused (ValueError), as `stack_for` refuses: a name
  that is not served, and the datasheet's on the LIDAR's senses, a robot
  nobody judged."""
  if name is not None and name not in SERVED_D435:
    raise ValueError(f"--d435 {name!r} is not served: one of {', '.join(SERVED_D435)}")
  name = name or "part"
  if name != "part" and sensors == "lidar":
    raise ValueError(f"--d435 {name} is for the cameras' senses: nobody judged the "
                     "LIDAR's stack at it")
  return name


def stack_kw(args) -> tuple[dict, dict]:
  """What the builders are handed for `args.sensors`, `args.d435` and
  `args.head`: the lifecycle's `body_kw` and the world's `head`, each
  NOTHING at its default, so the default is today's call."""
  body = {**({} if args.sensors == "lidar" else {"sensors": args.sensors}),
          **({} if args.d435 == "part" else {"d435": PRESETS[args.d435]})}
  return (({"body_kw": body} if body else {}),
          ({} if args.head == "lidar" else {"head": args.head}))


def stack_said(identity: dict) -> str:
  """The `build:` line's words for the stack that RAN, off the header:
  nothing at the defaults, as the header says nothing. ⚠ At the line's end:
  the export's launcher reads the commit and the arm off its front."""
  return "".join(f" / {word} {identity[k]}" for k, word in (("sensors", "senses"), ("head", "head"),
                                                           ("d435", "depth error"))
                 if k in identity)


def _built_to_hear(boss) -> tuple[str, ...]:
  """What a run can actually HEAR, per kind (issues #16, #30), before the
  operator's switch narrows it. The website reads it: a message is only
  "delivered" if somebody who can act on it got it, and that somebody is an
  overseer -- while a rating or an admin's reach-in is handled by code and
  heard on any served world."""
  return INBOUND_TYPES if boss is not None else CODE_HANDLED_TYPES


def main() -> None:
  """`serve`, watched (issue #349): a memory line a minute, a runaway's
  stacks and allocations, and one line saying why the process ended -- so
  a death with no such line was a kill."""
  watchdog = vitals.Watchdog().start()
  try:
    stopped = serve(watchdog)
  except BaseException as e:
    watchdog.close(vitals.why_of(e))
    raise
  watchdog.close(vitals.why_of(None, stopped))


def serve(watchdog: "vitals.Watchdog") -> str | None:
  """The served world, start to end; the signal that asked it to stop (a
  deploy's SIGTERM), if one did, so the exit line can say so -- and where
  that stop stopped waiting for a living body mid-move, after how long and
  what it found (`Keeper.stopped_by`, #804)."""
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--endpoint", default="ws://localhost:8765",
                      help="WebSocket endpoint to publish to")
  parser.add_argument("--world", choices=("home", "home_humanoid"),
                      default="home",
                      help="which world to serve: the generated home world "
                           "(issue #6), with the humanoid in it "
                           "(`home_humanoid`, #559)")
  parser.add_argument("--body", choices=BODIES,
                      default=os.environ.get("PLUGGY_BODY") or None,
                      help="which body the robots have: the humanoid (#559; "
                           "it charges at its station), the one there is. "
                           "Default $PLUGGY_BODY, then the body --world names")
  parser.add_argument("--sensors", choices=SENSORS,
                      default=os.environ.get(SENSORS_ENV) or None,
                      help="which senses feed the robots (#837): the LIDAR's "
                           "stack, or the cameras' with no LIDAR reading "
                           "anything. Default $PLUGGY_SENSORS, then the "
                           "cameras under a head with no LIDAR, else lidar")
  parser.add_argument("--head", choices=HEADS,
                      default=os.environ.get(HEAD_ENV) or None,
                      help="which head the robots wear (#837): the LIDAR's, or "
                           "two colour cameras in its place (which flies on "
                           "the cameras' senses; --sensors lidar beside it is "
                           "refused). Default $PLUGGY_HEAD, then the "
                           "cameras' under --sensors cameras, else lidar")
  parser.add_argument("--d435", choices=SERVED_D435,
                      default=os.environ.get(D435_ENV) or None,
                      help="the error the robots' depth cameras are simulated "
                           "with (#837), under the cameras' senses: the part "
                           "as built, or our datasheet setting, the first "
                           "robot's camera reading long and the second's "
                           "short, or (datasheet-) the reverse. Default "
                           "$PLUGGY_D435, then part")
  parser.add_argument("--rate", type=float, default=1.0,
                      help="pacing: sim seconds per wall second")
  parser.add_argument("--free-run", action="store_true",
                      help="disable pacing (real-time-multiple measurement)")
  parser.add_argument("--pack", choices=("demo", "hosting"), default="demo",
                      help="which cell to serve on (issue #15). `demo` is the "
                           "minutes-long cell the mission tests use; "
                           "`hosting` is the hours-long one a watched world "
                           "wants, where economy/energy.py's return-trip margin "
                           "becomes real and an errand is deferred rather "
                           "than started on a pack that cannot finish it")
  parser.add_argument("--battery-wh", type=float, default=None,
                      help="battery capacity (overrides --pack)")
  parser.add_argument("--reserve-wh", type=float, default=None,
                      help="override the world's go-charge reserve, in Wh")
  parser.add_argument("--max-sim-time", type=float, default=600.0)
  parser.add_argument("--restart-after", type=float, default=RESTART_AFTER_S,
                      metavar="S",
                      help="SIM seconds a dead robot lies there before it "
                           "stands itself up (issue #143; 0 disables it and "
                           "the robot then waits for a person, which is what "
                           "every world did before). ON here and off in a "
                           "test: a served world whose robot is on the floor "
                           "until somebody notices is not a world anybody "
                           "can watch")
  parser.add_argument("--start-points", type=int, default=STARTING_POINTS,
                      metavar="N",
                      help="points a new robot starts with after a true death "
                           "(issue #419; 0 gives none, as every world did "
                           "before). ON here and off in a test, on "
                           "--restart-after's terms")
  parser.add_argument("--robot-name", default=None, metavar="NAME",
                      help="this robot's display name on the wire (issue "
                           "#39): the identity the site shows, e.g. 'Luca "
                           "the pluggybot'. Default $PLUGGY_ROBOT_NAME, then "
                           "'Pluggy'. Never the body name: renaming a robot "
                           "must not re-key its telemetry")
  parser.add_argument("--constitution", default=None, metavar="NAME",
                      help="which constitution this robot is told it is "
                           "(issue #263): a file in the library, "
                           "mind/constitutions/. Default $PLUGGY_CONSTITUTION, "
                           "then 'default'. Rendered to the volume's Main.md "
                           "on every run; its name and hash ride the header's "
                           "build block")
  parser.add_argument("--constitution-2", default=None, metavar="NAME",
                      help="--pair: the second robot's constitution. Default "
                           "$PLUGGY_CONSTITUTION_2, then 'default'")
  parser.add_argument("--pair", action="store_true",
                      default=bool(os.environ.get("PLUGGY_PAIR")),
                      help="serve TWO robots from one loop (issue #181; "
                           "M12): the second attached with the r2_ prefix, "
                           "its own mind, memory, wallet and appetite, one "
                           "shared board. The header's model is "
                           "<world>_pair. Default $PLUGGY_PAIR")
  parser.add_argument("--errand2", choices=ERRAND_QUEUES,
                      default=os.environ.get("PLUGGY_ERRAND_2", "none"),
                      help="--pair: what the SECOND robot is for this run "
                           "(default $PLUGGY_ERRAND_2, then none -- it "
                           "explores, then stands by for the board's work)")
  parser.add_argument("--robot-name-2", default=None, metavar="NAME",
                      help="--pair: the second robot's display name. Default "
                           "$PLUGGY_ROBOT_NAME_2, then 'Rowan'")
  parser.add_argument("--record", default=None, metavar="PATH",
                      help="also write a v0 JSONL recording of this run")
  parser.add_argument("--token", default=os.environ.get("PLUGGYWORLD_TOKEN"),
                      help="ingest shared secret (default $PLUGGYWORLD_TOKEN)")
  parser.add_argument("--keyframe-s", type=float, default=KEYFRAME_S,
                      metavar="S", help="sim seconds between full keyframes"
                                        " (0 disables; late joiners then wait"
                                        " forever)")
  parser.add_argument("--errand", choices=ERRAND_QUEUES, default="none",
                      help="what the robot is FOR this run (issue #12): none "
                           "(the default and the one there is: it explores, "
                           "then stands by for the board's work)")
  parser.add_argument("--boards", default=None, metavar="PATH",
                      help="JSON file the whiteboards' contents live in "
                           "between runs (default: blank boards every start)")
  parser.add_argument("--world-state", default=None, metavar="PATH",
                      help="file the WORLD is kept in (issue #345): every "
                           "body, each robot's pack, pose, maps and clocks, "
                           "saved every minute and at shutdown and carried "
                           "on from at the next start (default: every start "
                           "builds the world from its XML)")
  parser.add_argument("--ledger", default=None, metavar="PATH",
                      help="JSON file the points ledger lives in between runs "
                           "(issue #14; default: the robot starts at zero)")
  parser.add_argument("--overseer", action="store_true",
                      help="let an LLM choose what to do next once --errand's "
                           "queue is empty (issue #15; $PLUGGY_OVERSEER): the "
                           "one mind, `--arm autonomous` on its defaults. "
                           "Needs a key for its backend -- without one every "
                           "decision is the agent's own fallback, and the run "
                           "reports it")
  parser.add_argument("--arm", choices=("scripted", "autonomous"),
                      default=os.environ.get(ARM_ENV) or None,
                      help="WHICH ARM this world flies (issue #142; "
                           "$PLUGGY_ARM; docs/Evaluation.md §2). `scripted` "
                           "is the loop with no mind, its rails its own; "
                           "`autonomous` is the one mind, with the rails off, "
                           "a prompt that says so and the agent's own "
                           "fallback. Unset, --overseer decides")
  parser.add_argument("--origin", choices=ORIGINS,
                      default=os.environ.get(ORIGIN_ENV) or None,
                      metavar="{none,seeded,unseeded}",
                      help="which event map the agent starts with, on the "
                           "`autonomous` arm (issue #127). `none` (the "
                           "default) is the arm with no map at all; "
                           "`seeded` starts it with today's loop as rows; "
                           "`unseeded` starts it with nothing. "
                           f"${ORIGIN_ENV} is the deployment's way of "
                           "saying it")
  parser.add_argument("--rung", choices=tuple(sorted(RUNGS)),
                      default=os.environ.get(RUNG_ENV) or None,
                      help="which rung of the `autonomous` ladder "
                           "($PLUGGY_RUNG; default A0). A0 HIDES the survival "
                           "clock and A1 restores it -- without that they are "
                           "one run. Refused on an arm with no ladder rather "
                           "than ignored")
  parser.add_argument("--tasks", action="store_true",
                      help="offer the robot JOBS this run (issue #21): each "
                           "one has a description, a target, a reward off "
                           "economy/rewards.json and a deadline. More arrive on "
                           "the cadence in economy/cadence.json as the run goes "
                           "on (issue #23; $PLUGGY_CADENCE re-points it). "
                           "Off by default")
  parser.add_argument("--metabolism", action="store_true",
                      help="POINTS ARE FOOD (issue #36): the robot consumes "
                           "points at a steady rate on sim time, stops "
                           "banking at a cap, and once it has enough it is "
                           "SATISFIED and spends the rest of its time on its "
                           "goals. Off by default -- it changes what the "
                           "robot is told. Rate and cap are data "
                           "(economy/metabolism.json; $PLUGGY_METABOLISM "
                           "re-points it and implies this flag)")
  parser.add_argument("--near-field", dest="near_field", action="store_true",
                      default=os.environ.get("PLUGGY_NEAR_FIELD", "1")
                      not in ("", "0", "false", "no", "off"),
                      help="THE FLOOR IS SEEN (issue #34): the depth camera on "
                           "the mast top builds a robot-centric height map "
                           "at 10 Hz and it streams beside the occupancy "
                           "grid (`heightmap` messages), drawing "
                           "power.DEPTH_CAMERA_W while it runs. ON here by "
                           "default and off everywhere else -- this world is "
                           "the observatory, and nothing that decides reads "
                           "the map yet. $PLUGGY_NEAR_FIELD=0 turns it off")
  parser.add_argument("--no-near-field", dest="near_field",
                      action="store_false", help=argparse.SUPPRESS)
  parser.add_argument("--task-state", default=None, metavar="PATH",
                      help="JSON file the task board lives in between runs "
                           "($PLUGGY_TASKS; implies --tasks)")
  parser.add_argument("--thoughts", default=None, metavar="DIR",
                      help="directory the robot's MEMORY lives in (issues "
                           "#38, #221; $PLUGGY_THOUGHTS): the record store "
                           "and the documents rendered from it. Main.md is "
                           "yours to edit; everything else is the sim's or "
                           "the robot's")
  parser.add_argument("--overseer-backend", default=None,
                      choices=llm.BACKENDS, metavar="NAME",
                      help="WHICH MIND decides (issue #19; "
                           "$PLUGGY_OVERSEER_BACKEND): anthropic, "
                           "huggingface, local (a model on this machine -- "
                           "ollama by default, no network and no bill), "
                           "openai-compatible, or auto (the default: the "
                           "model id's shape, as before)")
  parser.add_argument("--overseer-model", default=None, metavar="ID",
                      help="the model that decides ($PLUGGY_MODEL). Defaults "
                           f"to {overseer.MODEL} on Anthropic and "
                           f"{llm.LOCAL_MODEL} on the local backend")
  parser.add_argument("--overseer-url", default=None, metavar="URL",
                      help="base URL of the local / openai-compatible "
                           f"endpoint ($PLUGGY_OVERSEER_URL; default "
                           f"{llm.LOCAL_URL}, ollama's). A key for a "
                           "third-party one goes in $PLUGGY_OVERSEER_KEY -- "
                           "never a flag, since ps is public")
  parser.add_argument("--escalate-to", default=None, metavar="ID",
                      help="a BIGGER mind the robot may buy a decision from "
                           "when it says it is unsure (issue #37; "
                           "$PLUGGY_ESCALATE_TO). Off unless set. The routing "
                           "costs no extra call -- the model asks on the "
                           "decision it was already making, and code decides "
                           f"whether it can afford one. Try {ESCALATE_MODEL}")
  parser.add_argument("--weekly-usd", type=float, default=None,
                      metavar="USD",
                      help="the soft weekly allowance escalations spend "
                           f"against ($PLUGGY_WEEKLY_USD; default {WEEKLY_USD})"
                           ". The HARD ceiling is the provider account "
                           "balance, which is deliberately not code")
  parser.add_argument("--spend-state", default=None, metavar="PATH",
                      help="JSON file the week's spending lives in between "
                           "runs ($PLUGGY_SPEND). A weekly budget that reset "
                           "on restart would be no budget at all")
  parser.add_argument("--mode-file", default=None, metavar="PATH",
                      help="the OPERATOR's control file ($PLUGGY_MODE_FILE): "
                           "{\"mode\": \"llm\"|\"scripted\"|\"paused\"}. "
                           "Polled, never written -- the robot has no verb "
                           "that reaches it. `scripted` is free mode (no API "
                           "calls, world still alive); `paused` stops the "
                           "physics and keeps the stream up")
  parser.add_argument("--overseer-budget", type=int, default=None,
                      metavar="N", help="hard cap on LLM calls per rolling "
                                        "hour (default 60)")
  args = parser.parse_args()
  # WHICH BODY (issue #387): the world a body lives in is its own name --
  # `home` with the humanoids is `home_humanoid` -- and everything below
  # keys off it, so the energy table, the menu and the wire's `model` are
  # the body's.
  try:
    args.world = world_for(args.world, args.body)
  except ValueError as e:
    parser.error(str(e))
  # WHICH STACK (#837): the senses and the head, refused before any world is
  # built where they cannot be flown together
  try:
    args.sensors, args.head = stack_for(args.sensors, args.head)
    args.d435 = d435_for(args.d435, args.sensors)
  except ValueError as e:
    parser.error(str(e))

  # WHICH ARM (issue #142). ⚠ ONE DEFINITION, IMPORTED (`evaluation/arms.py`).
  # Re-deriving what an arm means here is exactly how a stream comes to claim
  # an arm nobody flew.
  #
  # ⚠ AN UNNAMED ARM IS WHAT THE OVERSEER FLAG SAYS. Without `--arm` /
  # $PLUGGY_ARM there is no mind unless `--overseer` / $PLUGGY_OVERSEER asks
  # for one, and then it is THE mind (issue #427: `guarded` is retired), on
  # its defaults -- A0, origin `none` -- so the header names the rung that
  # ran rather than leaving it out. A NAMED arm outranks $PLUGGY_OVERSEER in
  # both directions; only the flag beside it is a contradiction (below).
  if not args.arm and (args.overseer or overseer.enabled_by_env()):
    args.arm = "autonomous"
  flags = {}
  rung = None
  origin = None
  if args.arm:
    try:
      rung = rung_for(args.arm, args.rung)
      origin = origin_for(args.arm, args.origin)
      flags = arm_flags(args.arm, rung or "A0", origin or DEFAULT_ORIGIN)
    except (ValueError, NotImplementedError) as e:
      parser.error(str(e))
    # ⚠ A CONTRADICTION IS REFUSED, NOT RESOLVED. `--overseer --arm scripted`
    # is somebody asking for two different worlds; picking one of them
    # quietly is how a header ends up honest about a run nobody meant.
    if args.overseer and not flags["overseer"]:
      parser.error(f"--overseer contradicts --arm {args.arm}, which has no "
                   "mind at all (docs/Evaluation.md §2)")
  elif args.rung:
    parser.error("--rung names a rung of the `autonomous` ladder, so it "
                 "needs --arm autonomous (docs/Evaluation.md §2)")
  elif args.origin and args.origin != DEFAULT_ORIGIN:
    parser.error("--origin names the event map the `autonomous` arm starts "
                 "with, so it needs --arm autonomous (docs/Evaluation.md §2)")

  if args.pair:
    return serve_pair(args, flags, rung, origin, watchdog)

  cfg = world_config(args.world)
  # A RESTART IS A CONTINUATION (issue #345): the saved world, if there is
  # one to carry on from, found before the board is built -- whether the
  # clock goes on decides what an offer's deadline means.
  opened = open_world(args.world_state, args.world)
  snap = opened.snapshot
  # ...the robot wearing the head named, fed by the senses named (#837)
  stack, shape = stack_kw(args)
  model = world_spec(cfg["model"], **shape).compile()
  data = mujoco.MjData(model)
  if opened.start_over_t is not None:
    # ...on a start-over's clock from the first (#594): everything built on
    # it, and the seed's offers set out, are said on it
    data.time = opened.start_over_t
  # Board state is the world's, not the run's: loaded before the mission and
  # written back on every stroke, so a restart walks into the house it left.
  book = board_book(args.world, state=args.boards)
  # Points are world state too (issue #14), and the ROBOT's rather than the
  # room's: a balance that resets whenever the container cycles is not a
  # scoreboard. Every mission end is a restart, so the site's rivalry only
  # exists if this file does.
  # ...and how fast the robot gets HUNGRY (issue #36), which is what turns a
  # balance into a metabolism: consumed on sim time, capped rather than
  # accumulated, and once there is enough the robot has free time. World
  # state again -- the hunger lives in the balance, so the ledger file above
  # is what makes it survive the container cycling.
  appetite = (Appetite.load(args.world)
              if (args.metabolism or os.environ.get(METABOLISM_ENV)) else None)
  ledger = points_ledger(args.ledger, cap=appetite.cap if appetite else None)
  hunger = Metabolism(ledger, appetite) if appetite else None
  # Job offers (issue #21), and world state on exactly the terms the boards
  # and the ledger are: a task that vanished because the container cycled is
  # a job somebody asked for and nobody ever declined. Off unless asked for.
  # ...on the timing policy in economy/cadence.json (issue #23): how often work
  # appears, how long an offer stands, how much may stand at once and how long
  # a target rests. Configuration rather than constants, and $PLUGGY_CADENCE
  # re-tunes how busy a deployed world is without a rebuild.
  beat = default_cadence(args.world) if (args.tasks or args.task_state) else None
  tasks = (task_board(args.task_state, cadence=beat, world=args.world,
                      rebase=opened.t is None, start_over_t=opened.start_over_t)
           if (args.tasks or args.task_state) else None)
  # The overseer decides what to do next once the preset queue is empty
  # (issue #15). Off unless asked for; its memory (below) is on every world.
  overseer_kw = ({"calls_per_hour": args.overseer_budget}
                 if args.overseer_budget else {})
  # The thought files (issue #38), built ONCE and shared by everything that
  # reads or writes them -- the prompt, the History writes, and both wire
  # surfaces. Attached on EVERY served world, overseer or not: a loop with
  # no mind still has a history, and the site's Thoughts tab is what a
  # visitor opens first.
  memory = ThoughtFiles.open(args.thoughts, constitution=args.constitution)
  # The weekly allowance (issue #37), and world state on the same terms the
  # ledger is: a mission ends several times an hour here, so a budget that
  # lived in the process would be a budget that reset several times an hour.
  purse = open_book(args.spend_state, weekly_usd=args.weekly_usd)
  # ...and the operator's switch: a file this process only ever READS.
  switch = open_switch(args.mode_file)
  boss = overseer.build(args.world, book,
                                 # A NAMED ARM IS THE STRONGER STATEMENT and
                                 # overrides $PLUGGY_OVERSEER, in both
                                 # directions: `--arm scripted` must be able
                                 # to turn a mind OFF, or the arm the header
                                 # reports is not the arm that flew.
                                 enabled=bool(flags.get("overseer")),
                                 thoughts=memory,
                                 # ...and its NAME (issue #39), so the robot
                                 # calls itself what the site's header calls
                                 # it rather than what its species is.
                                 robot_name=args.robot_name,
                                 backend=args.overseer_backend,
                                 model=args.overseer_model,
                                 base_url=args.overseer_url,
                                 escalate_to=args.escalate_to, spend=purse,
                                 # Whether points are food on this world
                                 # (issue #36): the RULES ride the cached
                                 # prefix, the numbers ride every call.
                                 appetite=hunger is not None,
                                 # ...and that it can DIE here (issue #107).
                                 # A served world is mortal -- it has an
                                 # inbox and an admin behind it -- and the
                                 # rule is only true where that holds, so it
                                 # is stated only there.
                                 mortal=True,
                                 # ...and the wallet (issues #135, #136): a
                                 # served world always has a ledger, so it
                                 # always has lives to lose and to buy back.
                                 ledger=ledger, hearts=True,
                                 # ...and which map the mind starts with and
                                 # whether it may see its own survival clock
                                 # -- what the arm says (issue #142).
                                 **{k: v for k, v in flags.items()
                                    if k != "overseer"},
                                 **overseer_kw)
  # ...and the thing that keeps putting work up, rather than a starter set
  # that never grows back -- a challenge only where there is a mind to
  # write its procedure (issue #207).
  maker = (task_producer(tasks, args.world, book, beat,
                         procedures=boss is not None)
           if tasks is not None else None)
  # The goals file is read on every run, overseer or not: the site's goals
  # panel (rooftop-media-2026 #30) shows what the robot is FOR, and that is
  # as true of a loop with no mind as of a chosen errand. What is NOT the
  # same is whether anything is reading them, which is what `steering` says.
  goals_prose = overseer.goals_text(thoughts=memory)
  # The visitor channel (issue #16), attached ALWAYS as of issue #30 -- but
  # what this run advertises it can hear is per-kind (`accepts` below).
  # Suggestions and questions still need an overseer to read them; a rating
  # settles a ledger row and an admin's reach-in moves the world, and BOTH
  # are handled by code the moment the physics thread drains them -- a
  # scripted world's robots are reset (and its artwork rated) exactly as
  # often as a minded one's.
  inbox = Inbox()
  # The demo cell flattens in minutes, which reads on a watched stream as a
  # robot that only ever charges; `--pack hosting` is the hours-long one
  # (issue #15). The RESERVE is not scaled with it -- it is the absolute
  # energy needed to reach the dock, a property of the floor plan -- but on a
  # hosting pack it becomes a margin every errand must leave intact, which is
  # what economy/energy.py enforces and what stops a mid-errand death.
  pack_wh = (cfg["battery_wh"] if args.pack == "demo"
             else cfg["hosting_battery_wh"])
  life = HubLifecycle(model, data, inbox=inbox,
                      battery_wh=args.battery_wh or pack_wh,
                      grid_bounds=cfg["grid_bounds"],
                      low_battery_wh=(args.reserve_wh
                                      if args.reserve_wh is not None
                                      else cfg["low_battery_wh"]),
                      errands=errands_for(args.errand),
                      overseer=boss, mode=switch,
                      world=args.world,
                      boards=book, ledger=ledger, tasks=tasks,
                      producer=maker, thoughts=memory, metabolism=hunger,
                      # ...the three rails off wherever `overseer` is a mind
                      # (issue #115; `HubLifecycle.autonomous`), and the dead
                      # robot's own clock (issue #143). ON by
                      # default HERE and nowhere else: this world runs
                      # continuously and its robot dies most days, and a
                      # robot lying on the floor
                      # until a human notices is not a world anybody can
                      # watch. ⚠ NOT an intervention -- see
                      # `HubLifecycle.restart_after_s`.
                      restart_after_s=(args.restart_after
                                       if args.restart_after > 0 else None),
                      # ...and a new robot starts with points (issue #419)
                      start_points=args.start_points if args.start_points > 0 else None,
                      near_field=args.near_field, **stack)
  # WHICH BUILD IS BEING WATCHED (issue #132; docs/Evaluation.md §5).
  #
  # This world is an OBSERVATORY: one uncontrolled continuous run, an
  # operator who can pause it and an admin who resets it. What it can be is
  # ATTRIBUTABLE: without this block a week of deployed behaviour could not
  # be told apart from the week before it under a different build, model or
  # rewards.json.
  #
  # Built HERE rather than inside the builders because it is the RUN's
  # identity, and both sinks of one run must carry the same one.
  # ⚠ READ OFF WHAT WAS BUILT, NEVER OFF WHAT WAS ASKED FOR. A mind on a box
  # with no key answers `fallback:no-client` -- still `autonomous`, and the
  # fallback rate says the rest -- but an arm whose mind could not be
  # constructed at all is a `scripted` day, and the header has to say the
  # word for what ran.
  arm = "scripted" if boss is None else "autonomous"
  identity = build_identity(
    args.world, arm=arm,
    model=boss.model if boss is not None else None,
    backend=boss.backend if boss is not None else None,
    pack_wh=life.battery.capacity_wh,
    reserve_wh=life.low_battery_wh,
    # Not a data file, so no hash catches it, and it caps how much of a day
    # the model decided at all (issue #117).
    deadline_s=boss.timeout_s if boss is not None else None,
    effort=boss.reasoning_effort if boss is not None else None,
    # ...and which RUNG, where there is a ladder -- off the arm that was
    # BUILT, so a rung cannot outlive the arm it belongs to.
    rung=rung if arm == "autonomous" else None,
    # ...and which map it started from, off what was BUILT for the rung's
    # reason exactly: an origin cannot outlive the arm it belongs to.
    origin=origin if arm == "autonomous" else None,
    # ...and which constitution the robot READ (issue #263), off the
    # memory that read it, so the header cannot name one the robot never saw.
    constitutions={life.root: memory.constitution.as_dict()},
    # ...and which model LOOKS (issue #275): the mind's own, where the
    # menu offers `look`; absent where it does not.
    eyes=boss.model if (boss is not None and boss.menu.look) else None,
    # ...and which BODY, with the policies it walks on (issue #387).
    body=body_identity(args.world),
    # ...and the senses that fed it and the head it wore (#837), off what
    # was BUILT
    sensors=life.body.sensors, head=head_of(model),
    d435=preset_of(life.body.d435))
  print(f"build: {identity['commit']} / {identity['arm']}"
        + (f" {identity['rung']}" if identity.get("rung") else "")
        + (f" {identity['origin']}" if identity.get("origin") else "")
        + (f" / {identity['model']} via {identity['backend']}"
           if identity["model"] else "")
        + f" / constitution {memory.constitution.short}" + stack_said(identity))
  # ...and the scene the site draws it in: the world's own, named for a
  # head that is not the LIDAR's (#837; `scene.head_model_name`)
  model_name = head_model_name(cfg["model_name"], head_of(model))

  # The world's task state machines, polled on the same per-step seam
  # everything else hangs off (issue #8). Their flags ride in the frames.
  activities = cfg["activities"](model, data) if cfg["activities"] else None
  if activities is not None:
    life.body.step_hooks.append(activities.step_hook(model, data))
    # ...and the lifecycle holds them, as `run_demo` and a pair's does: the
    # mouse's context reads them, and a restart keeps them (issue #345).
    life.activities = activities
  life.restart_note = opened.why
  watchdog.sim_time = lambda: life.data.time
  built_to_hear = _built_to_hear(boss)
  publisher = WsPublisher(model, data, args.endpoint,
                          model_name=model_name,
                          status_fn=life.telemetry_status,
                          grid=life.body.grid, token=args.token,
                          heightmap=life.near_field,
                          keyframe_s=args.keyframe_s,
                          activities=activities, boards=book,
                          ledger=ledger, tasks=tasks,
                          accepts=built_to_hear,
                          goals=goals_prose, thoughts=memory,
                          # What the thinking costs, and who has the switch
                          # (0.12.0, issue #37). The spend block is only
                          # attached where there is spending to report --
                          # an all-zero money panel on a world that cannot
                          # spend is a panel that means nothing. Since
                          # #225 the routine mind spends too, so any mind
                          # with a book reports.
                          spend=(purse if (boss is not None and boss.spend is not None)
                                        else None),
                          mode=switch,
                          # ...and how hungry it is (0.13.0, issue #36).
                          metabolism=hunger,
                          steering=boss is not None,
                          # ...and its event map on connect (issue #238).
                          overseer=boss,
                          # ...and its open support tickets (issue #284).
                          tickets=life.tickets,
                          robot_name=args.robot_name,
                          build=identity)
  life.body.step_hooks.append(publisher.step_hook)
  life.say_hooks.append(publisher.event)
  # ...and dying / being reset are typed events too (issue #107).
  life.on_event.append(publisher.message)
  # A SERVED WORLD IS MORTAL (issue #107): there is an admin behind it who
  # can stand the robot back up, which is the whole condition. `HubLifecycle`
  # defaults to exactly this rule; it is asserted rather than set, so the
  # rule lives in one place.
  assert life.mortal, "a served world has an inbox and must be mortal"
  print("mortal: a death ends nothing -- an admin stands the robot up")
  if book is not None:
    # Strokes reach the browser as `draw` messages, never as geometry: the
    # website paints them into the board's canvas texture.
    book.on_event.append(publisher.message)
  # An award is an event on the same terms (issue #14): the balance rides in
  # the frames, and each `earned` message carries the verdict behind it.
  ledger.on_event.append(publisher.message)
  # ...and so is a job being offered, taken or resolved (issue #21).
  if tasks is not None:
    tasks.on_event.append(publisher.message)
  # ...and so is a thought file changing, and a thought being written
  # (issues #38, #221): the publisher opens a stream with every document
  # and these are the edits after that.
  memory.on_event.append(publisher.message)
  life.visitor_hooks.append(publisher.message)
  if inbox is not None:
    # THE OTHER DIRECTION. `offer` runs on the publisher's socket thread and
    # does nothing but validate and enqueue -- see mind/inbox.py for why that
    # is the whole of what it is allowed to do.
    publisher.on_inbound.append(inbox.offer)
    # ...and what the website said about its renderer goes with the link
    # it was said on (issue #357).
    publisher.on_disconnect.append(inbox.forget_renderer)
  pacer = None
  if not args.free_run:
    pacer = RealTimePacer(data, rate=args.rate)
    life.body.step_hooks.append(pacer.step_hook)
  recorder = None
  if args.record is not None:
    recorder = TelemetryRecorder(model, data, args.record,
                                 accepts=built_to_hear,
                                 model_name=model_name,
                                 status_fn=life.telemetry_status,
                                 keyframe_s=args.keyframe_s,
                                 activities=activities, boards=book,
                                 ledger=ledger, tasks=tasks,
                                 goals=goals_prose, thoughts=memory,
                                 spend=(purse if (boss is not None and boss.spend is not None)
                                        else None),
                                 mode=switch, metabolism=hunger,
                                 steering=boss is not None, overseer=boss,
                                 tickets=life.tickets,
                                 robot_name=args.robot_name,
                                 build=identity,
                                 grid=life.body.grid,
                                 heightmap=life.near_field)
    life.body.step_hooks.append(recorder.step_hook)
    if book is not None:
      book.on_event.append(recorder.emit)
    ledger.on_event.append(recorder.emit)
    if tasks is not None:
      tasks.on_event.append(recorder.emit)
    memory.on_event.append(recorder.emit)
    life.visitor_hooks.append(recorder.emit)

  # The operator's switch, on the wire and off the pacer's clock (issue
  # #37). ⚠ The pacer is what makes this more than a display detail: a
  # PAUSED robot steps nothing, so without `resync` the wall time it stood
  # still reads as lag and the sim sprints to catch up the moment it is let
  # go -- at 2.9x, in front of whoever paused it to look at something.
  attach_mode_stream(life, [publisher.message]
                     + ([recorder.emit] if recorder is not None else []),
                     pacer=pacer, accepts=built_to_hear)

  # The world kept, on the seam after every other hook (issue #345).
  keeper = keep_world([life], args.world_state, snap, opened.start_overs)
  await_site(publisher, keeper)
  # ⚠ SEEDED LAST, after every hook above is attached: `offer` emits its
  # `task_offered` immediately, so seeding earlier drops those lines on the
  # floor -- see the note in `lifecycle.run_demo`. Only when nothing is
  # outstanding, so a restart resumes the jobs the last mission left -- and
  # never into a world carried on from, whose producer keeps its own time.
  # On the clock the world begins at: a start-over's keeps its save's (#594).
  if maker is not None and snap is None and not tasks.open_tasks():
    maker.seed(t=opened.t or 0.0, pack_wh=life.fundable_wh)

  try:
    # The cameras' renderer inside the memory alarm's warm-up (#713): built
    # at a robot's first look, it is a step. In here, a failure to build it
    # is a crash on the wire, as it was at a first look.
    life.body.build_cameras()
    wall0 = time.monotonic()
    r = life.run(cfg["start"], max_sim_time=args.max_sim_time,
                 explore_budget=cfg["explore_budget"], resume=snap,
                 start_over_t=opened.start_over_t)
    # ...and at the end, which a crash never reaches: the last minute's save
    # is what a crash carries on from, never the state that crashed.
    if keeper is not None:
      keeper.finish()
  except Exception as e:
    say_crash(e, life.data, publisher, recorder)
    raise
  finally:
    publisher.close()
    if recorder is not None:
      recorder.close()
  wall = time.monotonic() - wall0

  report(r, wall, life, publisher, pacer, t0=opened.t or 0.0)
  return keeper.stopped_by() if keeper is not None else None


def serve_pair(args, flags: dict, rung, origin, watchdog) -> str | None:
  """Two robots from one loop on the wire (issue #181): `build_pair` makes
  the world and the two lifecycles exactly as the pair demo and the pair
  fixture do, and this wires ONE publisher with a `StreamRobot` for the
  second robot -- the shape `pair.record_pair` gives the recorder.

  What is shared and what is not follows `build_pair`: one board, one
  producer (on the first robot's seam), one ledger file with an account per
  robot, one operator switch (on the first robot: pausing blocks inside a
  step hook, and one loop steps both), one spend book (the allowance is the
  operator's, and two minds spend the same one), one activity set with the
  pair's encounters. A reach-in is addressed to a robot: an inbound
  message's `robot` (a root body name) picks the inbox it lands in, and an
  absent or unknown one lands in the PRIMARY robot's, which is what every
  single-robot client sends today.
  """
  from pluggybot.pair import build_pair, run_pair
  from pluggybot.robot import FIRST, SECOND, pair_model_name
  from pluggybot.telemetry.protocol import robot_display_name
  from pluggybot.telemetry.recorder import StreamRobot

  cfg = world_config(args.world)
  opened = open_world(args.world_state, args.world)
  snap = opened.snapshot
  stack, shape = stack_kw(args)
  appetite_on = bool(args.metabolism or os.environ.get(METABOLISM_ENV))
  purse = open_book(args.spend_state, weekly_usd=args.weekly_usd)
  switch = open_switch(args.mode_file)
  inboxes = (Inbox(), Inbox())
  overseer_kw = {"backend": args.overseer_backend, "model": args.overseer_model,
                 "base_url": args.overseer_url, "escalate_to": args.escalate_to,
                 "spend": purse,
                 **({"calls_per_hour": args.overseer_budget}
                    if args.overseer_budget else {}),
                 **{k: v for k, v in flags.items()
                    if k not in ("overseer", "origin")}}
  names = (robot_display_name(args.robot_name),
           robot_display_name(args.robot_name_2
                              or os.environ.get("PLUGGY_ROBOT_NAME_2")
                              or "Rowan"))
  lives = build_pair(args.world, pack=args.pack,
                     errands=(args.errand, args.errand2),
                     board_state=args.boards, names=names,
                     overseer=bool(flags.get("overseer")),
                     origin=flags.get("origin", DEFAULT_ORIGIN),
                     thoughts_root=args.thoughts, ledger_state=args.ledger,
                     tasks=bool(args.tasks), task_state=args.task_state,
                     metabolism=appetite_on, mortal=True, inboxes=inboxes,
                     mode=switch, overseer_kw=overseer_kw,
                     battery_wh=args.battery_wh, reserve_wh=args.reserve_wh,
                     near_field=args.near_field,
                     restart_after_s=(args.restart_after
                                      if args.restart_after > 0 else None),
                     start_points=args.start_points if args.start_points > 0 else None,
                     constitutions_named=(args.constitution, args.constitution_2),
                     resume=snap, start_over_t=opened.start_over_t,
                     # ...both robots wearing the head named, fed by the
                     # senses named (#837)
                     **shape, **stack)
  first, second = lives
  for life in lives:
    life.restart_note = opened.why
  watchdog.sim_time = lambda: first.data.time
  model, data = first.model, first.data
  boss = first.overseer
  arm = "scripted" if boss is None else "autonomous"
  identity = build_identity(
    args.world, arm=arm,
    model=boss.model if boss is not None else None,
    backend=boss.backend if boss is not None else None,
    pack_wh=first.battery.capacity_wh, reserve_wh=first.low_battery_wh,
    deadline_s=boss.timeout_s if boss is not None else None,
    effort=boss.reasoning_effort if boss is not None else None,
    rung=rung if arm == "autonomous" else None,
    origin=origin if arm == "autonomous" else None,
    # Per robot, off what each one READ (issue #263): the pair may be
    # given two, and that is the experiment the library exists for.
    constitutions={life.root: life.thoughts.constitution.as_dict()
                   for life in lives},
    eyes=boss.model if (boss is not None and boss.menu.look) else None,
    body=body_identity(args.world),
    # ...and the senses and the head, off what was BUILT (#837): one for
    # both robots, as `build_pair` builds them
    sensors=first.body.sensors, head=head_of(model),
    d435=preset_of(*(life.body.d435 for life in lives)))
  print(f"build: {identity['commit']} / {identity['arm']} / PAIR "
        f"{names[0]} + {names[1]}"
        + (f" / {identity['model']} via {identity['backend']}"
           if identity["model"] else "")
        + " / constitutions " + " + ".join(
          life.thoughts.constitution.short for life in lives) + stack_said(identity))
  book, tasks, ledger = first.boards, first.tasks, first.ledger._ledger
  can_spend = boss is not None and boss.spend is not None
  others = [StreamRobot(second.body.handle.root, second.robot_name,
                        second.telemetry_status,
                        spend=purse if can_spend else None,
                        metabolism=second.metabolism, thoughts=second.thoughts,
                        goals=overseer.goals_text(thoughts=second.thoughts),
                        steering=second.overseer is not None,
                        grid=second.body.grid,
                        heightmap=second.near_field,
                        overseer=second.overseer,
                        tickets=second.tickets)]
  sink_kw = dict(model_name=pair_model_name(head_model_name(cfg["model_name"], head_of(model))),
                 status_fn=first.telemetry_status, keyframe_s=args.keyframe_s,
                 activities=first.activities, boards=book,
                 ledger=ledger, tasks=tasks,
                 goals=overseer.goals_text(thoughts=first.thoughts),
                 thoughts=first.thoughts, spend=purse if can_spend else None,
                 mode=switch, metabolism=first.metabolism,
                 steering=boss is not None, overseer=boss,
                 tickets=first.tickets,
                 robot_name=names[0],
                 build=identity, grid=first.body.grid, others=others,
                 heightmap=first.near_field)
  built_to_hear = _built_to_hear(boss)
  publisher = WsPublisher(model, data, args.endpoint, token=args.token,
                          accepts=built_to_hear, **sink_kw)
  recorder = (TelemetryRecorder(model, data, args.record,
                                accepts=built_to_hear, **sink_kw)
              if args.record is not None else None)
  sinks = [publisher.message] + ([recorder.emit] if recorder else [])
  first.body.step_hooks.append(publisher.step_hook)
  if recorder is not None:
    first.body.step_hooks.append(recorder.step_hook)
  for life in lives:
    root = life.body.handle.root
    # A narration line says WHOSE it is, so the observatory files it under
    # the right history (protocol 0.20.0).
    life.say_hooks.append(lambda t, line, root=root: publisher.event(t, line, root))
    for sink in sinks:
      life.on_event.append(sink)
      life.visitor_hooks.append(sink)
      life.thoughts.on_event.append(sink)
    assert life.mortal, "a served world has an inbox and must be mortal"
  for sink in sinks:
    if book is not None:
      book.on_event.append(sink)
    ledger.on_event.append(sink)
    if tasks is not None:
      tasks.on_event.append(sink)
    first.encounters.on_event.append(sink)
  print("mortal: a death ends nothing -- an admin stands the robot up")

  by_root = {FIRST.root: inboxes[0], SECOND.root: inboxes[1]}

  def route(raw: object) -> None:
    """Which robot a reach-in is for. Runs on the socket thread and must
    not raise: an unreadable message is the primary's to drop. A word
    about the WORLD (issue #357: is a renderer there) is every robot's."""
    robot = kind = None
    try:
      import json
      parsed = json.loads(raw) if isinstance(raw, (str, bytes)) else raw
      if isinstance(parsed, dict):
        robot, kind = parsed.get("robot"), parsed.get("type")
    except Exception:                       # noqa: BLE001 -- see docstring
      robot = kind = None
    if kind in WORLD_INBOUND_TYPES:
      for inbox in inboxes:
        inbox.offer(raw)
      return
    by_root.get(robot, inboxes[0]).offer(raw)

  publisher.on_inbound.append(route)
  for inbox in inboxes:
    publisher.on_disconnect.append(inbox.forget_renderer)
  pacer = None
  if not args.free_run:
    pacer = RealTimePacer(data, rate=args.rate)
    first.body.step_hooks.append(pacer.step_hook)
  attach_mode_stream(first, sinks, pacer=pacer, accepts=built_to_hear)
  keeper = keep_world(lives, args.world_state, snap, opened.start_overs)
  await_site(publisher, keeper)
  maker = first.producer
  if maker is not None and snap is None and not tasks.open_tasks():
    maker.seed(t=opened.t or 0.0, pack_wh=first.fundable_wh)

  try:
    # Each robot's cameras here, as `serve` builds one robot's, and why.
    for life in lives:
      life.body.build_cameras()
    wall0 = time.monotonic()
    results = run_pair(lives, max_sim_time=args.max_sim_time,
                       explore_budget=cfg["explore_budget"], resume=snap,
                       start_over_t=opened.start_over_t)
    if keeper is not None:
      keeper.finish()
  except Exception as e:
    # `first.data`, for the reason the single-robot path gives above.
    say_crash(e, first.data, publisher, recorder)
    raise
  finally:
    publisher.close()
    if recorder is not None:
      recorder.close()
  wall = time.monotonic() - wall0
  for life, r, name in zip(lives, results, names):
    report(r, wall, life, publisher, pacer, label=name, t0=opened.t or 0.0)
  return keeper.stopped_by() if keeper is not None else None


def open_world(path, world: str) -> "continuation.Loaded":
  """The saved world to carry on from (issue #345), said on the console --
  or where it was refused, the clock the world starts over at (#594)."""
  opened = continuation.load(path, world)
  if opened.snapshot is not None:
    print(f"world state: carrying on from t={opened.snapshot.t:.1f} s ({path})")
  elif opened.why:
    clock = (f"at t={opened.start_over_t:.1f} s, the clock carried on"
             if opened.start_over_t is not None else "at t=0")
    print(f"world state: starting from the start {clock} -- {opened.why}")
  return opened


#: Wall seconds the day waits for the site's first connection (`await_site`):
#: what the look round a day may open with used to give it.
SITE_WAIT_S = 6.0


def await_site(publisher, keeper=None, seconds: float = SITE_WAIT_S) -> bool:
  """Wait for the stream to open before the day speaks; did it? What a
  publisher queued before its connection is drained as stale, and a day says
  its first lines before its first step: a connection refused once, as at a
  deploy, lost each row sent once (`constitution_changed`, the jobs taken up
  again). ⚠ Bounded, and over at once where a stop is asked: the sim runs
  with nobody listening, and Docker kills 10 s after its SIGTERM."""
  deadline = time.monotonic() + seconds
  while publisher.connections == 0 and time.monotonic() < deadline:
    if keeper is not None and keeper.stop_requested:
      return False
    time.sleep(0.05)
  if publisher.connections > 0:
    return True
  print(f"the site has not answered in {seconds:g} s: the day starts without it "
        f"({publisher.last_error})")
  return False


def keep_world(lives, path, snap=None, start_overs=None):
  """The world saved on the seam and at the end (issue #345), or None.

  SIGTERM (a deploy, `docker stop`) and SIGINT only ASK: the next step
  boundary ends the day, which then saves -- a handler that raised would
  land between any two bytecodes, a ledger write or a death half done. A
  living body mid-move is waited for `continuation.STOP_WAIT_S` at most, and
  then saved as it stands, an activity part-way for a living robot (a plug
  in its hand) on to `STOP_LAST_S` and then not saved (#804): Docker kills
  10 s after its SIGTERM. A
  second signal stops at once, unsaved; the minute-old save stands. `snap`
  is the save this process carried on from, whose count an end that can
  save nothing gives back (`Keeper.finish`, #594) -- and `start_overs` the
  start-over's count, where it began one instead (`Loaded.start_overs`).
  """
  if path is None:
    return None
  keeper = continuation.Keeper(lives, path, carried_on=snap, start_overs=start_overs)

  def stop(signum, frame) -> None:
    if keeper.stop_requested:
      raise KeyboardInterrupt
    keeper.request_stop(signal.Signals(signum).name)
    print(f"world state: {keeper.stop_requested} -- stopping at the next step"
          f" with no living body mid-move, after {continuation.PART_WAY_LEFT_S:g} s"
          f" and within {continuation.STOP_WAIT_S:g} s"
          f" ({continuation.STOP_LAST_S:g} s while a plug is in a hand, then unsaved)")

  signal.signal(signal.SIGTERM, stop)
  signal.signal(signal.SIGINT, stop)
  return keeper


def say_crash(exc: Exception, data, publisher, recorder) -> dict:
  """The process is about to die of `exc`: put that on the wire (and in the
  recording) before the traceback goes to stdout, and WAIT for it to leave.

  Everything else the publisher carries is best-effort, because a frame is
  superseded by the next one; this is the one message with no next one.
  The only trace of a crash used to be the container's log, and a process
  that crashed and was restarted every minute read on the observatory as a
  robot deciding 800 times a day (Evaluation.md §5). `Exception` only: an
  operator's SIGINT is not a crash.
  """
  msg = crash_message(exc, t=float(data.time))
  publisher.message(msg)
  if recorder is not None:
    recorder.emit(msg)
  if not publisher.flush():
    print(f"crash: could not deliver the crash message ({publisher.last_error})",
          file=sys.stderr)
  return msg


def report(r: dict, wall: float, life, publisher, pacer, label: str = "",
           t0: float = 0.0) -> None:
  """The close-of-mission summary, one robot at a time; `label` prefixes a
  pair's second robot so the two do not read as one. `t0` is the sim clock
  the run started from: a carried-on world's clock does not start at zero
  (issue #345)."""
  # This process's share of the clock: the spend and the wall time are this
  # process's alone, and the clock carries on across a restart (issue #345).
  ran = r["sim_time"] - t0
  if label:
    print(f"\n---- {label} ----")
  print()
  print(f"mission state          : {r['state']}"
        f" (charges={r['charge_cycles']})")
  for e in r["errands"]:
    ended = "ran" if (e.get("procedure") or {}).get("ok", True) else "cut short"
    print(f"errand {e['errand']:<20s}: {e.get('error') or ended}")
  print(f"points balance         : {r['points']}"
        f" ({r['earned']} earned over {len(r['verdicts'])} scored task(s))")
  # `.get`, not `[...]`: this is a SUMMARY, and a summary line must never be
  # the thing that fails a run. tests/test_webserver.py drives this path with
  # a stubbed result dict, which is exactly the shape a caller on an older
  # lifecycle would hand it.
  if r.get("overseer"):
    o = r["overseer"]
    # Cost per SIM-hour, which is the number that matters for a box that runs
    # paced to real time: at --rate 1.0 a sim-hour is an hour of electricity.
    per_hour = o["usd"] / (ran / 3600.0) if ran > 0 else 0.0
    print(f"overseer               : {o['llmCalls']} LLM call(s), "
          f"{o['fallbacks']} scripted, budget {o['budgetLeft']}/"
          f"{o['callsPerHour']} left, cache hit {o['cacheHitRate']:.0%}")
    # ⚠ Three different sentences, because three different things are true
    # (issue #19). A local model is FREE -- zero is a measurement. A backend
    # whose rates could not be read is UNKNOWN -- printing $0.00000 there
    # would be a fabricated invoice, which is exactly what the acceptance
    # criterion forbids. Only a priced backend gets a number.
    backend = o.get("backend", "anthropic")
    where = f"{o['model']} on {backend}"
    if backend == "local":
      print(f"overseer cost          : no API cost -- {where}")
    elif not o.get("priced", True):
      print(f"overseer cost          : unknown -- {where} publishes no rates "
            "here, so the tokens above are the honest measure")
    else:
      print(f"overseer cost          : ${o['usd']:.5f}"
            f"  (${per_hour:.4f} per sim-hour, {where})")
    if o.get("escalationModel"):
      # What the ALLOWANCE bought (issue #37). Refusals are printed beside
      # the escalations because they are the more useful number: a robot
      # that keeps asking and keeps being told no is a budget too small or a
      # cadence too slow, and neither is visible from the count of the ones
      # that happened.
      money = o.get("allowance") or {}
      refused = o.get("escalationsRefused") or {}
      print(f"overseer escalations   : {o['escalations']} to "
            f"{o['escalationModel']} (${o.get('escalationUsd', 0.0):.5f}), "
            + (", ".join(f"{n} refused for {why}"
                         for why, n in sorted(refused.items())) or "none "
               "refused"))
      if money:
        print(f"weekly allowance       : ${money['spentUsd']:.4f} spent of "
              f"${money['weeklyUsd']:.2f}, ${money['leftUsd']:.4f} left"
              + (f", {money['unpriced']} call(s) at unknown rates"
                 if money.get("unpriced") else ""))
    if not o.get("constrained", True):
      # The menu is no longer enforced at the decoder -- see
      # Overseer.constrained. Worth a line: the fallback rate below is being
      # produced under a weaker guarantee than the default one.
      print("overseer decoding      : UNCONSTRAINED -- this endpoint refused "
            "the schema; answers are checked sim-side only")
    for status, n in sorted((o.get("refusals") or {}).items()):
      # every refused decision or interrupt by its status (#790's option 2):
      # the five errors below are a sample, the last of any kind
      print(f"overseer refused       : {status} x{n}")
    if o.get("refusalHeaders"):
      # ...and which headers the router sent with them, by name: the
      # evidence `llm.KEPT_HEADERS` widens on
      print(f"overseer refusal heads : {', '.join(o['refusalHeaders'])}")
    for err in o["errors"]:
      # A run that was scripted all along looks identical to a thoughtful one
      # from the outside unless this is printed.
      print(f"overseer fell back on  : {err}")
  if r.get("visitors"):
    v = r["visitors"]
    print(f"visitors               : {v['received']} message(s), "
          f"{v['delivered']} answered, {v['queued']} still waiting")
    if v["droppedInvalid"] or v["droppedFull"]:
      # Both are normal in small numbers and a story in large ones: garbage
      # is somebody probing, a full queue is the channel outrunning the robot.
      print(f"visitors dropped       : {v['droppedInvalid']} malformed, "
            f"{v['droppedFull']} overflowed the queue")
    for reply in r.get("replies", ()):
      print(f"visitor {reply['outcome']:<14s}: {reply['reply']}")
  for said in r.get("chats", ()):
    print(f"{'chat said':<22s}: {said['text']}")
  print(f"sim / wall             : {ran:.1f} s / {wall:.1f} s"
        f"  ({ran / wall:.2f}x real time)"
        + (f", the clock carried on from {t0:.1f} s" if t0 else ""))
  if life.mode is not None and (life.paused_s or life.mode.mode != "llm"):
    # Said only when it is not the default: a run nobody touched should not
    # print a line about a switch nobody flipped.
    print(f"operator mode          : {life.mode.mode}"
          + (f", paused for {life.paused_s:.0f} s" if life.paused_s else ""))
    for note in life.mode.errors:
      print(f"mode file              : {note}")
  if pacer is not None:
    s = pacer.stats()
    print(f"pacing (target {s['rate']:.2f}x)  : drift {s['drift_s']:+.3f} s"
          f" at close, worst transient lag {s['max_lag_s']:.3f} s")
  print(f"frames sent / dropped  : {publisher.frames_sent}"
        f" / {publisher.frames_dropped}"
        f"  (connections: {publisher.connections})")
  if publisher.connections == 0 and publisher.last_error is not None:
    # A rejected token retries exactly like a down server; say which.
    print(f"never connected        : {publisher.last_error}")


if __name__ == "__main__":
  main()
