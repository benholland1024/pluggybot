# PluggyBot

**Summary**: A simulation of two humanoid robots, living in a small
neighborhood, directed by LLMs. They explore, charge their batteries,
do jobs with their hands and chat with visitors. The project studies how
robots can learn new skills by themselves. The robots are built from real
parts that you could buy.

This repository holds the simulation behind
[PluggyWorld](https://rooftop-robotics.org/experiments/pluggyworld): the
world, the robots' bodies and their minds. PluggyWorld is a small simulated
neighborhood where two humanoid robots, Luca and Rowan, run their own
lives. Each robot is built in the MuJoCo physics simulator from real parts
that you could order, and each part keeps the limits and the noise that its
datasheet gives. A language model makes each robot's decisions. The robots
charge themselves, take jobs for points, write small programs to do those
jobs, and talk with visitors. They can also die.

The question underneath is how far an agent like this gets on its own, and
where it stops. The project measures six qualities of such an agent:
whether it can learn new skills by its own effort, understand other minds,
help others, judge and make things with taste, set its own goals and follow
them through, and keep itself alive while it still takes on work.

![A humanoid robot walks to a restaurant table and lays a plate, a fork and a cup at a place card.](docs/figures/solve_table_tour.png)

*One robot sets a table. It walks from its charging station to a restaurant
table, then lays a plate, a fork and a cup at a place card. The world grades
the job, and this one passed. Here the robot runs a procedure that we wrote
by hand, in the same way that it runs one of its own. In the live world,
the robots write their own procedures. The filmstrip was drawn with
`MUJOCO_GL=osmesa uv run python scripts/solve.py --feature table --from
station --draw 0 --strip`.*

- **Watch the robots live** at
  [rooftop-robotics.org/experiments/pluggyworld](https://rooftop-robotics.org/experiments/pluggyworld).
  They are awake only at set times, so you may find them asleep.
- **Read the design** in [docs/PluggyPlan.md](docs/PluggyPlan.md). It says
  what the project is for and how it is built.
- **See how the work is measured** in [docs/Evaluation.md](docs/Evaluation.md).

## Run one scene in five minutes

The commands are for Linux. You need Git and
[uv](https://docs.astral.sh/uv/), which installs Python and every package
the simulation uses, MuJoCo among them. To watch the scene in a window, you
also need a display. The clone is about 300 MB with its history, and the
packages take about 600 MB.

```bash
git clone https://github.com/benholland1024/pluggybot.git
cd pluggybot
uv sync
uv run python scripts/humanoid_spike.py --view walk
```

The repo asks for Python 3.12, the version the live world runs, and uv
installs it if your machine doesn't have it. Every package installs
ready-built on it.

A window opens on the house. The humanoid walks from the living room to the
kitchen and back, and it finds its way with its own sensors. Close the
window to stop.

Without a display, you can draw the same walk as a picture:

```bash
MUJOCO_GL=egl uv run python scripts/humanoid_spike.py --strip walk
```

This writes `humanoid_spike.png`, a filmstrip of the walk. `MUJOCO_GL=egl`
renders with a GPU, or with Mesa's EGL. If your machine has neither, use
`MUJOCO_GL=osmesa` to render on the CPU (on Debian or Ubuntu, install the
package `libosmesa6` first). On a six-core desktop, the walk took under a
minute either way.

This scene shows the body alone. The robots' decisions come from a
language model: you can watch them decide in the live world, and running a
mind yourself needs an API key ([Letting the robot choose its own
errands](#letting-the-robot-choose-its-own-errands), further down).

Every script takes `--help`. The [scripts](#scripts) further down show more
scenes, such as the stairs, a fall and a get-up, and the two robots living
a day together.

## Where to go next

Read these in this order, and read only the parts that you need.

| Document | What it tells you |
|---|---|
| [docs/PluggyPlan.md](docs/PluggyPlan.md) | It says why the project exists, names the six qualities, and shows how the system fits together. |
| [docs/Evaluation.md](docs/Evaluation.md) | It says how the work is measured, and how to read the records of the live world. |
| [docs/Overseer.md](docs/Overseer.md) | It describes the mind: what the language model is shown, what it may do, and what happens when a call fails. |
| [docs/Parts.md](docs/Parts.md) | It lists every part of the robot, the datasheet numbers the simulator takes from it, and what the parts would cost. |
| [docs/Hands.md](docs/Hands.md) | It explains how the hands move, and the words that a procedure uses to move them. |
| [docs/Challenges.md](docs/Challenges.md) | It explains how a job is graded: by a test that was written before the robot saw the job. |
| [docs/SimNotes.md](docs/SimNotes.md) | It records what the simulation taught us, one lesson at a time. It is very long, so search it. |
| [CONTRIBUTING.md](CONTRIBUTING.md) | It shows how the repository is laid out, how a change is made, and where people can help. |
| [CLAUDE.md](CLAUDE.md) | It holds the rules that every coding agent follows. The rules for one area of the code are in a CLAUDE.md beside that code, and the root file's table lists them. They are written for the agents, not for a first read. |

## For developers

The rest of this page is for people who work on the code.

The body is the humanoid (#507), served as a pair in the house (#559). The
quadruped before it was deleted in #559's stage 5; the tag `quadruped-final`
is the last commit that runs it. The work now is self-taught generality:
the robot acquiring new skills by its own effort through five processes
(reuse what it has, try and react, follow instructions, copy, and imagine
first). It chooses among them, and that choice is measured (#487, #465).
How the mind sits in the loop is [`docs/Overseer.md`](docs/Overseer.md).

## The robot's day, as states

`HubLifecycle.run()` is one priority loop (Overseer.md §1): each pass asks the
questions below in order, and the first that answers moves the robot. The
state names are the code's (`lifecycle.State`); `tests/test_readme.py` reads
this diagram and fails when they, the death causes, the event types or the
memory verbs drift from it.

```mermaid
---
config:
  state:
    nodeSpacing: 90
    rankSpacing: 90
---
stateDiagram-v2
    direction TB
    [*] --> DECIDE : wake

    DECIDE --> GO_CHARGE : battery below the<br/>reserve (the floor) ·<br/>the next errand will<br/>not fit (the gate) ·<br/>chose charge ·<br/>a map row said charge
    GO_CHARGE --> CHARGE : plugged in
    CHARGE --> DECIDE : charged
    CHARGE --> [*] : the run's hour is up,<br/>the plug left in
    GO_CHARGE --> DEAD : stranded

    DECIDE --> RECALL : chose recall
    RECALL --> DECIDE

    DECIDE --> LOOK : chose look
    LOOK --> DECIDE : a picture came ·<br/>or none inside 10 s

    DECIDE --> PROCEDURE : an errand is queued
    PROCEDURE --> DECIDE : finished · or interrupted<br/>(battery_below ·<br/>points_below)

    DECIDE --> EXPLORE : map unfinished ·<br/>chose explore
    EXPLORE --> DECIDE

    DECIDE --> DONE : nothing to do,<br/>nothing coming
    DONE --> [*]

    DECIDE --> DECIDE : idle · standing by ·<br/>no rule fired

    DECIDE --> DEAD : flat · stuck ·<br/>unpaid · unminded
    PROCEDURE --> DEAD : flat · stuck
    EXPLORE --> DEAD : flat · stuck
    DEAD --> DECIDE : reset by a person ·<br/>stood up by the timer<br/>(served)
```

`DECIDE` is where the mind is consulted — or, where it keeps an event map,
where the agent's own map says whether to consult it (`EVENT_TYPES`:
`nothing_to_do`, `task_complete`, `task_failed`, `decision_failed`,
`battery_below`, `battery_above`, `points_below`, `message_received`,
`every`, `ticket_replied`, `stood_up`). The floor and the gate are the
rails of the loop with no mind, and are off wherever there is one; the
interrupt out of `PROCEDURE` is a row of the agent's map, and abort means
stop: the errand ends at its next safe point and is scored as it stands.
An errand is a procedure the robot wrote, run by a decision, a standing
order or a map row, or a program a run started with (`--program`), and it
runs in `PROCEDURE` whatever it does. `RECALL` reads a key or finds
by text, standing still; what it found rides the next turn, at most three
recalls in a row. `LOOK` (issue #275) asks the website for a picture from
the head camera's pose and stands still until it comes; the picture rides
the next turn as an image, at most two looks in a row. A death
(`DEATH_CAUSES`) can land in any moving state, and the stand-up that follows
ends whatever it lands in (issue #348): the loop starts again from the top.
A mind also writes code: a procedure it defined (issue #166) is an action,
`procedure:<name>`, and runs as an errand.

### What each state reads and writes (the memory, issue #221)

Memory is four tiers over one record store (Overseer.md §7). The prefix is
cached and byte-identical for a run; everything a writer can touch rides the
user turn.

```mermaid
---
config:
  layout: dagre
  flowchart:
    wrappingWidth: 200
    minNodeWidth: 0
    diagramPadding: 16
    nodeSpacing: 30
    rankSpacing: 50
---
flowchart TB
    subgraph prefix [cached prefix — human]
        MAIN["Main.md<br/>the constitution"]
    end
    subgraph core [core — robot, always shown]
        GOALS["Goals.md<br/>intend / drop_goal"]
        TOP["Top_of_mind.md<br/>pin / unpin"]
    end
    DECIDE([DECIDE])
    RECALL([RECALL])
    subgraph notes [notes — robot, index shown]
        NOTES["topics/title<br/>note / unnote"]
        FIND["findings/&lt;task&gt;<br/>record / retract"]
    end
    subgraph procedural [procedural — robot, sources shown]
        PROCS["procedures/<br/>define / undefine"]
    end
    subgraph desk [tickets — a person closes]
        TICKETS["tickets/<br/>ticket"]
    end
    DEAD([DEAD])
    USE["PROCEDURE"]
    VISITOR(a visitor · the other robot ·<br/>an operator)
    HIST["history — tail shown:<br/>decisions · thinks ·<br/>verdicts · deaths ·<br/>interventions · messages"]

    MAIN --> DECIDE
    GOALS <-->|think first, then the action,<br/>then the paperwork verbs| DECIDE
    TOP <--> DECIDE
    DECIDE <-.->|chose recall ·<br/>recalled, next turn| RECALL
    RECALL -->|read / find| NOTES
    RECALL --> FIND
    DECIDE <-->|index| NOTES
    DECIDE <--> FIND
    DECIDE -->|writes code| PROCS
    DECIDE <-->|opens · replies on ·<br/>open ones, their threads| TICKETS
    RECALL -->|read / find| HIST
    DECIDE <-->|chose · think · say ·<br/>tail · lastThoughts| HIST
    DEAD -->|died · archived| HIST
    PROCS -->|a procedure runs<br/>as an errand| USE
    USE -->|verdict| HIST
    TICKETS <-->|an operator reads ·<br/>replies, closes, deletes| VISITOR
    VISITOR -->|message ·<br/>a ticket's reply or close| HIST
```

Retiring is the only forgetting: `unpin`, `unnote`, `retract` and `drop_goal`
mark a record retired and `recall` can still find it. A true death archives
everything the robot and the system wrote; the constitution survives, and so
does the ticket desk (issue #284): a ticket is a report about the world, and
the next robot inherits the world. The robot cannot close a ticket; a person
closes it (paid, once) or deletes it (not).

## Scripts

Every script takes `--help`, and the table in
[scripts/CLAUDE.md](scripts/CLAUDE.md) says what each is for. Headless (no
window) runs want `MUJOCO_GL=egl` in front; `--view` runs want it left off.

The humanoid (#507), the body, built in simulation first; each stage adds
its scene to the same script, each scene looping until the window closes:
```bash
uv run python scripts/humanoid_spike.py --view body   # held up on a gantry in
                                      # the house, each joint through its
                                      # range in turn, then the grippers
uv run python scripts/humanoid_spike.py --view stand  # on its own feet:
                                      # shoved, crouching and bowing
uv run python scripts/humanoid_spike.py --view reach  # a hand to a counter,
                                      # a high shelf, a low one and the floor,
                                      # through Body, its get-up loaded
uv run python scripts/humanoid_spike.py --view grasp  # a drawer's handle
                                      # gripped and pulled
uv run python scripts/humanoid_spike.py --view pull   # a hand held out,
                                      # pulled at 20 N each way (#544)
uv run python scripts/humanoid_spike.py --view bar    # the force move on
                                      # a locked handle (#547)
uv run python scripts/humanoid_spike.py --view feel   # 20 N at a held-out
                                      # hand: what its arm reads, and the
                                      # whole body (#547)
uv run python scripts/humanoid_spike.py --view demo   # a chest's knob on a
                                      # counter found by its tag, reached
                                      # and gripped, through Body
uv run python scripts/humanoid_spike.py --view walk   # living room to the
                                      # kitchen and back on its own map
uv run python scripts/humanoid_spike.py --view rough  # the rough task's
                                      # walker across doorsteps, paving,
                                      # a slope and blocks
uv run python scripts/humanoid_spike.py --view stairs # up the house's
                                      # flight seeing the steps, round on
                                      # the landing and down
uv run python scripts/humanoid_spike.py --view fall   # shoved over three
                                      # ways, its get-up policy taking each
                                      # fall and standing it again
uv run python scripts/humanoid_spike.py --view getup  # up from lying on
                                      # its back, its front and its side
uv run python scripts/humanoid_spike.py --view jaws   # the fork at the
                                      # table shut on again and again from
                                      # one moment, at 40, 80 and 120 N, its
                                      # jaws as before #628 and as built
uv run python scripts/humanoid_spike.py --view way_home  # bowed at a
                                      # counter, the arm sent home from
                                      # where Luca's began: home in the bow,
                                      # then the stand (--stand-at-once: as
                                      # before #693, a jaw on the top and
                                      # over backward)
MUJOCO_GL=egl uv run python scripts/humanoid_spike.py --record walk ~/pluggybot-media/walk.mp4 --gif
                                      # any scene, once through, headless: an
                                      # MP4 at 1280x720 and 30 fps on the sim
                                      # clock, the camera following the
                                      # robot, and a GIF beside it (#517)
uv run python scripts/station_spike.py --view     # it plugs itself in at its
                                      # station and unplugs (--view fall:
                                      # shoved over plugged in)
uv run python scripts/step_spike.py --view walk   # short steps and turns on a
                                      # bare floor, the verb's word beside
                                      # what its feet truly did (--view turn)
uv run python scripts/lidar_spike.py --view       # its LIDAR's returns as it
                                      # walks across the street: red, its
                                      # points laid flat, the fences among
                                      # them; blue, its level ring (#581)
uv run python scripts/lidar_spike.py --view head  # the head built round its
                                      # LIDAR, close, turning (#581, stage 3);
                                      # `--view rings`: where its steepest
                                      # rings meet the floor, and where the
                                      # rays its own body hides would have
uv run python scripts/two_robots.py --world home_humanoid --view --pack hosting
                                      # the humanoid pair living a day in the
                                      # house, as served (#559); `--fast
                                      # --strip PNG` draws it headless
uv run python scripts/solve.py --feature drawer --from store --view
                                      # a hand job (#559): the drawer on the
                                      # storeroom's counter found, walked
                                      # to, squared up to and opened, as
                                      # the robot's own procedure (door,
                                      # cube, chest; --from station walks
                                      # across the street first; --strip)
uv run python scripts/hands_check.py --view table_rim30_t60 0
                                      # a place laid at #560's table: the
                                      # plate gripped 30 deg round its wall,
                                      # from where the robot stands, and the
                                      # fork at 60 deg (#560 (c2); laid
                                      # whole on osmesa, as the pod flew it)
```
`humanoid_spike.py --help` lists its tables (`--mass`, `--torque`,
`--thermal`, `--energy`, `--sensors`, `--shove`, `--envelope`, `--hold`,
`--pulls`, `--bar`, `--feel`, `--demo-table`, `--track`, `--rough`,
`--odometry`, `--climb`, `--fall`, `--speed`);
SimNotes, "The humanoid body", "The humanoid stands, reaches and grasps",
"The humanoid behind Body", "The humanoid walks", "The humanoid climbs,
falls and gets up" and "The humanoid pair served" have what they measured,
and Parts.md the parts and the bill.

Demo 1's harness (#493): an attempt at #466's chest from its set-out, graded
by the world, the humanoid's reference at its counter as the skill
(`evaluation.opener`); the verdict is printed:
```bash
uv run python scripts/attempts.py --view 0     # the reference opens chest
                                      # 0's lid and sets it down; 5 s on,
                                      # the grader reads the hinge and the
                                      # robot
```
`attempts.py --help` lists the rest (`--chests`, `--held-out`, `--into`,
`--read`, `--drops`); Evaluation.md §4 is the protocol and Challenges.md §9
the grader.

User control (#530): a person's procedure flown by the humanoid as one such
attempt, in a world of its own, watched live on the site. The session host
runs beside the served sim on the server, one run at a time
(docs/Webserver.md, "A world of one's own"):
```bash
PLUGGYWORLD_TOKEN=... uv run python -m pluggybot.session.host \
  --endpoint ws://localhost:3000/api/pluggyworld/sessions/host --record runs/sessions
```

View a body alone:
```bash
uv run python -m mujoco.viewer --mjcf=models/humanoid.xml
```
(`models/home_world.xml` is the house with no robot in it; the humanoids,
their charging station and the storeroom's counter are put in at load,
`humanoid/world.py`.)

Run the tests in `tests/`:
```bash
uv run pytest -v
# or, to output print statements:
uv run pytest -vs
```

## Running PluggyWorld on rooftop-robotics.org

In this project, start it like so:
```bash
PLUGGYWORLD_TOKEN=dev-token-change-me MUJOCO_GL=osmesa \
  uv run python scripts/serve.py \
    --endpoint ws://localhost:3000/api/pluggyworld/ingest
```

Then, in `rooftop-robotics`, start it with `npm run dev`. The website's
code is in that separate repository, which is private.

It serves the generated house + garden (issue #6) with the humanoid in it
(`home_humanoid`, issue #559), the one world; `--pair` serves both robots,
as the deployed world does. Everything the world implies (model, scene name,
the station's pose, grid extent, battery size, start pose, explore budget)
comes from one table, `lifecycle.world_config()`, because every one of those
getting out of step fails silently rather than loudly: the wrong explore
budget just stops filling the map.

The site must be showing the matching scene — the header's `model` field is
what it selects on (`home_humanoid` or `home_humanoid_pair`), and both
scenes, and a recorded day of the pair, are committed under `protocol/`.

### Letting the robot choose its own errands

Add `--overseer` and an API key, and an LLM picks what the robot does next
once the `--errand` queue is empty. With `ANTHROPIC_API_KEY` it is Claude
Haiku 4.5, unless `$PLUGGY_MODEL` names another model; the live robots'
model is set where they are deployed (`docs/Overseer.md` §6):

```bash
PLUGGYWORLD_TOKEN=dev-token-change-me ANTHROPIC_API_KEY=... MUJOCO_GL=osmesa \
  uv run python scripts/serve.py --overseer \
    --endpoint ws://localhost:3000/api/pluggyworld/ingest
```

That is the one mind (`--arm autonomous` on its defaults): the rails are
off, so when to charge, what it can afford and which job to take are the
robot's, and the prompt says so. Every failure (no key, timeout, rate limit,
a malformed answer, a spent call budget) falls back to the agent's own
standing order — `idle` until it leaves one — and says so on the wire. The
deployed world flies `--pair --arm autonomous --origin unseeded`: the agent
also decides when it is asked (Evaluation.md §2). Its memory is a record
store and the documents rendered from it, under `/var/lib/pluggybot/thoughts`
(the diagram above; `docs/Overseer.md` §7): `Main.md` is yours to choose —
a file from the library in `src/pluggybot/mind/constitutions/`, named by
`$PLUGGY_CONSTITUTION` (#263) — the rest is the robot's and the sim's.

Full design, the action vocabulary, the cost numbers and the measured battery
limit: `docs/Overseer.md`. To see what a decision actually costs before
wiring it into a long run:

```bash
# both need a key; --tokens-only makes no decisions and bills no tokens
ANTHROPIC_API_KEY=... uv run python scripts/overseer_probe.py --tokens-only
ANTHROPIC_API_KEY=... uv run python scripts/overseer_probe.py --calls 4
```

## License

PluggyBot is licensed under the [Apache License 2.0](LICENSE). The
third-party pieces in this repository keep their own licenses, and
[NOTICE](NOTICE) lists them. To cite the project, use
[CITATION.cff](CITATION.cff), or the "Cite this repository" button on
GitHub.
