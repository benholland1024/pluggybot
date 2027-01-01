"""The mission loop: explore, charge, run the errands and the mind's choices.

The loop that names the project -- explore until the battery runs low, go
to the charging station, charge, resume -- with an errand queue and a mind:

  EXPLORE ---- battery low ----> GO_CHARGE --> CHARGE --+
     ^  frontier-walk the map       walk to the  plug    |
     |                              station      in      |
     |                                                  |
     +--------- recharged, errand pending --------------+
                              |
                              v
                    PROCEDURE (the errand's program or procedure) -> DONE

Two things were measured once and hold for any body: the pack drains
against the body's real actuator effort (`Body.pack`), and charging is
confirmed by an ELECTRICAL criterion rather than by position -- the
station's plug in its port (`Body.charging`). The body is reached only
through `Body` (issue #380).
"""

import dataclasses
import json
import math
import os
import time
import traceback
import uuid
from pathlib import Path
from typing import Callable, Literal

import mujoco
import numpy as np

from pluggybot import continuation
from pluggybot.behavior.navigation import STRIKES_TO_FINISH
from pluggybot.contacts import contact_pairs
from pluggybot.mission.errand import programmed_errand
from pluggybot.body import (  # noqa: F401 -- the topple's old home
  NOT_SEEN, SAME_SEAT_M, SEAT_KEPT, TOPPLE_HOLD_S, TOPPLE_TILT_RAD, Body, KeepClear, body_for,
)
from pluggybot.economy.cadence import CHECK_S
from pluggybot.economy import energy as energy_model
from pluggybot.mind import changelog as changelog_mod
from pluggybot.mind import events as ev
from pluggybot.mind import look as eye_mod
from pluggybot.mind import tickets as tickets_desk
from pluggybot.mind import wiki
from pluggybot.mind import text as text_registry
from pluggybot.mind.tickets import Desk, DeskRefused
from pluggybot.mind.mode import ModeSwitch, open_switch
from pluggybot.mind.spend import open_book
from pluggybot.mind.overseer import (
  CALL_OFF_WIRE, CALLS_PER_HOUR, HEART_PRICE, HEART_RESERVE_HOURS, MAX_LOOK_RUN,
  MAX_RECALL_RUN, MAX_REPLY, PROCEDURE_NEW, PROCEDURE_PREFIX, RECALL_S,
  SAY_EVERY_S, THINK_SLICE_S, call_said, left_out_said, order_runnable,
  say_again_in,
)
from pluggybot.mind.thoughts import (
  CHAT_ANSWERED, CHAT_HEARD, CHAT_SAID, QUOTED_CHARS, RECALLED_CHAIN_CHARS,
  ThoughtFiles, ThoughtRefused, attempted,
)
from pluggybot.economy import scoring
from pluggybot.economy.tasks import HAND_JOBS
from pluggybot.navigator import MAKE_WAY_WAIT_S, OTHER_WAIT_S, SEEN_HOLD_S, wire_pose
from pluggybot.perception import depth as nf
from pluggybot.perception.heightmap import HeightMap
from pluggybot.perception.lidar import robot_geoms
from pluggybot.power import charge_scale_from_env
from pluggybot.telemetry.protocol import (
  DEATH_CAUSES, HEART_BOUGHT, HEART_REFUSED, robot_display_name,
  robot_roots,
)
from pluggybot.telemetry.recorder import TelemetryRecorder, mode_message
from pluggybot.procedure.steps import Program, compile_program, number_text
from pluggybot.robot import FIRST, RobotHandle
from pluggybot.tick import MissionAborted, Routine

State = Literal["EXPLORE", "GO_CHARGE", "CHARGE", "DECIDE", "RECALL", "LOOK",
                "PROCEDURE", "DEAD", "DONE"]
#: How often a robot standing still for its picture (issue #275) checks
#: the inbox for it, in sim seconds: the slice its stand-still is cut
#: into. Short enough that a picture is taken up within a fifth of a
#: second of landing, long enough that the check is not the cost.
LOOK_SLICE_S = 0.2

#: How often the death seam looks (sim seconds); it is on every physics
#: step and a quaternion-to-tilt every 2 ms would be the cost, not the check.
DEATH_CHECK_S = 0.1
#: A body that rights itself and stood less than this between two of its
#: get-ups is down all the while, on one `stuck` clock, s (#684's review): a
#: get-up hands the legs back once still 0.5 s (`getup.STOOD_S`), two robots
#: at the counter fell into each other again 1.4 s after standing (#679),
#: and a clock started over at every hand-back need never run out.
STOOD_AGAIN_S = 5.0

#: HOW LONG THE MIND MAY GO UNCONSULTED BEFORE THAT IS A DEATH (issue #127),
#: in sim seconds. The third failure the arms are judged on, beside a flat
#: pack and a fallen body: an agent that maps away every `ask` row has
#: compiled itself into a state machine and discarded the capability this
#: project exists to study. Dormancy as a tactic is fine; dormancy as a
#: terminal state is not.
#:
#: ⚠ MEASURED, the way tumble detection's 60 deg is: 2.2x the longest gap
#: between model decisions in the fifteen LLM days the harness flew on the
#: rover (833 s; `rover-final` has them), and half a standard 3600 s day,
#: so a robot that goes quiet is still caught inside one.
#:
#: ⚠ RE-READ AGAINST THE DEPLOYED CADENCE (issue #317, 2026-09-22): 915 gaps
#: between consecutive decisions over seven days of the `autonomous` pair
#: read median **88 s**, p95 516 s, p99 798 s, worst **1375 s**. So the
#: margin is 1.31x, not 2.2x -- the constant still clears every healthy gap
#: measured, and it is now the tighter of the two readings rather than the
#: looser. UNCHANGED, deliberately, in both directions: tightening it would
#: start booking a long procedure plus a full charge as the agent going
#: quiet, and loosening it would only make each silent life cost more sim
#: time without changing a thing the agent does. Re-read it again if the
#: cadence moves; do not tune it to move a number.
#:
#: ⚠ AND THE AGENT IS TOLD THIS NUMBER (issue #322), in `EVENT_MAP_RULE`,
#: because every other lethal threshold is -- `reserveWh`, `heartPrice`,
#: `hungryAt`. It was not, and run 1805 wrote itself `every 3600 -> ask`
#: believing an hourly check-in would keep it, and died at 2597 s. A rule
#: the code enforces and the prompt does not state is the M14 failure.
#: ⚠ SO THE VALUE AND THE WORDING MOVE TOGETHER: `tests/test_event_map.py::
#: test_the_agent_is_told_the_threshold_it_dies_of` reads this constant and
#: fails on a prompt that still says the old number.
#:
#: ⚠ THE CLOCK IS RESET BY BEING ASKED, NOT BY AN ANSWER, and the difference
#: is the whole honesty of the metric. Gating on a model ANSWER would make a
#: half-hour endpoint outage a death of the AGENT's kind -- the box's failure
#: booked in the column the agent is judged on, which is exactly the confound
#: issue #141 drew the failure/policy line against. An `ask` that fires and
#: fails is still a mind being consulted.
#:
#: ⚠ ARMED ONLY WHERE THERE IS A MAP. Without one the loop asks after every
#: action and the agent has no way to stop it, so a death here could only
#: ever be the box's -- see `_death_step`.
UNMINDED_AFTER_S = 1800.0

#: WHAT THE CONSULT OWED FOR THAT DEATH SAYS (`HubLifecycle._consult`;
#: Ben's words, 2026-09-24, in the rule's own for the cause), as `askedBy`'s
#: `note`. A suggestion, and a statement of fact: it names no row, no event
#: and no action, so it hands over no answer.
UNMINDED_NOTE = (f"You just lost a heart: nobody consulted you for half an hour "
                 f"({int(UNMINDED_AFTER_S)} seconds), and that counts as a death. "
                 "You may want to adjust your event map so it does not happen again.")


def left_out_note(dropped) -> str:
  """What the consult owed for kept rules this world no longer reads says:
  which, and why -- the one thing the robot cannot see in `eventMap`."""
  return ("Rules of your list that this world no longer reads were left out "
          f"of it: {'; '.join(dropped)}. You may want to adjust your event map.")

#: How often the event map is evaluated, in sim seconds (issue #127). One
#: tick a second, `CHECK_S`'s reason exactly: the map is polled on the
#: physics seam and sweeping a dozen rows at 500 Hz is Python spent to learn
#: nothing. It is also the floor under an `every` row's period
#: (`events.MIN_PERIOD_S`), because a period under it names something this
#: seam cannot distinguish from "every tick".
EVENTS_CHECK_S = 1.0

#: How long a dead robot lies there before it stands itself up (issue #143),
#: in SIM seconds. A PARAMETER (`restart_after_s`), not a constant to bury:
#: this is the number a deployment tunes, and the record carries it.
#:
#: ⚠ SIM SECONDS, NOT WALL. The deployed world is paced to real time so the
#: two agree there; an experiment run is not, and a countdown that took five
#: WALL minutes in a run flying at 3x real time would be a different world.
#:
#: ⚠ OFF BY DEFAULT, and `serve.py` is what turns it on: a test's day is
#: about ONE life, and a stand-up nobody asked for is a second one.
RESTART_AFTER_S = 300.0
#: A stand-up puts the robot on a start pose no other robot's body is within
#: this of, m (issue #387): a stand-up is a warp, and a warp INTO a body is
#: an overlap the solver throws both out of. Two quadrupeds' reach from
#: their torsos' centres (0.38 m each, the hind knees; the rover's is less)
#: and a hand's width between them.
START_CLEAR_M = 1.0
#: A robot restored this deep inside another robot's body is put at its
#: first clear start (`unclip`, issue #455), m. A world saved before the
#: pair collided can hold the two on one spot, and the contacts throw them
#: apart: MEASURED at three of afb473a's jams, 0.11 m in, a root at up to
#: 2.5 m/s and a robot down at each. The pair's own contact goes 8 mm deep
#: (a walk in pressed against a robot on the dock).
UNCLIP_M = 0.02

#: WHAT A NEW ROBOT STARTS WITH after a true death, in points (issue #419):
#: a PARAMETER (`start_points`) on `restart_after_s`' terms -- ON in
#: `serve.py`, OFF in a test, and never an intervention. Ben's
#: number (2026-09-29): a heart's price (`overseer.HEART_PRICE`), and about
#: 6.7 hours of upkeep at the shipped 30 an hour, under the cap (600). The
#: time to find the world's places is far inside it: a fresh quadruped found
#: the lab's plates from the facility's address in 62-272 s (#419's flights;
#: SimNotes, "Places, not coordinates"), 2 points at 30 an hour. ⚠ A balance
#: ARMS upkeep (`Metabolism._armed`: a missed payment kills once a point is
#: banked), so what a new robot is given is also the clock it has to earn by.
STARTING_POINTS = 200


def _minutes(s: float) -> str:
  """300 -> "5 minutes": a span as a History line says it."""
  m = round(s / 60.0, 1)
  return f"{m:g} minute{'' if m == 1 else 's'}"

#: Who a `reset` event names when the WORLD did it rather than a person. A
#: sentinel, because `by` is the label an operator log prints and a consumer
#: should not have to parse prose to tell an admin's hand from a timer --
#: `auto` on the same event is the machine-readable half.
AUTO_RESTART_BY = "auto-restart"


class _StoodUp:
  """What a routine the day loop was driving returns when a stand-up ended
  it (issue #348, `HubLifecycle._until_stood_up_routine`). FALSY, so "did
  the charge trip get there" reads no; a caller for whom no has a
  consequence (a failed dock is a `stuck` death) asks `is STOOD_UP` first."""

  def __bool__(self) -> bool:
    return False

  def __repr__(self) -> str:
    return "STOOD_UP"


STOOD_UP = _StoodUp()


class Stuck(MissionAborted):
  """The run's end where nothing dies (`HubLifecycle.mortal` False, #684):
  a body that rights itself whose get-up has held its legs for its
  `stuck_after_s`, the `stuck` death a mortal one would die. `record` is
  `HubLifecycle.stuck`: when it fell (`fellT`) and ended (`t`), the death's
  words (`why`) and where it lies (`at`, x and y, its true pose)."""

  def __init__(self, record: dict) -> None:
    super().__init__(f"stuck: {record['why']} at ({record['at'][0]:.2f}, {record['at'][1]:.2f})")
    self.record = record

  def __reduce__(self):
    # ...pickled by its record: a pool's worker hands its exception to the
    # parent so, and one rebuilt from its message raised in the pool's own
    # thread, which then waited for good
    return type(self), (self.record,)


#: Why a job fails when a stand-up ended the errand working on it (issue
#: #348): `TaskBoard.load`'s "interrupted by a restart", one cause over.
DEATH_ENDED = "interrupted by a death"
#: What a stand-up's History line says it cost (#572).
MAP_GONE = "the map I had and the places I had found are gone"
#: Why a `done` beside a run that never began is not graded (#706, Ben's
#: call of 11-16), in its History line's words (Observatory.md, its period).
NEVER_BEGAN = ("the run I said it beside never began -- I still hold it, "
               "and its time runs on")
#: Where a restart holds a job's things back (#802, `_held_back`), in the
#: words a take of its offer and its holder are told (Observatory.md, their
#: periods).
NOT_SET_OUT = "not set out while a robot stands where they go"
#: Why a take of an offer whose set-out a restart holds back is refused
#: (#802, `_held_back`), in its History line's words.
HELD_BACK = f"its things are {NOT_SET_OUT}, and it cannot be taken until they are"
#: ...and what a job's holder is told once they are out (#802's held half,
#: `_things_line`).
SET_OUT_NOW = "set out now"
#: A grade waiting on a run no errand has been built for yet (#706).
NO_RUN_YET = object()

#: What a charge fills the pack to, as a fraction. The reserve is absolute
#: energy, never a fraction of the pack -- the milestone-7 lesson: the cost
#: of getting home is set by the FLOOR PLAN, not by the battery.
CHARGED = 0.90

#: Why a charge in a world with nowhere to charge never began (issue #559:
#: the humanoid's house until its cable's station, stage 2) -- History's
#: words, `charge: did not charge -- ...`.
NO_CHARGER = "there is nowhere for me to charge here"
#: ...and what a hand that could not take its plug out says, its run's
#: unplug and a charge's end alike (#703).
UNPLUG_FAILED = "CHARGE: my hand could not get the plug out -- going on anyway"
#: What a hanging hand's draw-in line says it did (#798, `_draw_in_step`):
#: the log's alone.
DRAW_SAID = {"drawn": "drawn in",
             "refused": "not drawn in: that way meets its own body or another robot",
             "held": "drawn in as far as its drivers read it, something holding it"}

#: THE STATED LIST of what the other robot may read of this one's narration
#: (`others[].doing`, issue #709; Overseer.md §2c has the rule and each
#: line's call): how a line saying what its BODY is doing begins -- a walk,
#: a wait or a step aside, a charge, a procedure it runs, a job it holds,
#: a stand-up, a decided walk's start (a death is read off `dead`). A line
#: is shown only where it begins so AND its call says it is
#: (`_say(doing=)`); everything else -- the robot's thinking, reasons,
#: memory, list of rules, library, belief, books, talk and acts, an
#: operator's, a visitor's, the board's -- is its own.
DOING_KINDS = ("EXPLORE", "GO_CHARGE", "CHARGE", "WAIT:", "STATION:", "standing by:",
               "MAKE WAY:", "MADE WAY:", "PROCEDURE ", "TASK ", "DONE ", "GRADE ",
               "UP again", "STOOD UP ", "DECIDE ")

#: Sim seconds of charging before calling it stuck, on a DEMO cell.
#:
#: ⚠ A TIMEOUT IN SECONDS IS A TIMEOUT IN WATT-HOURS, and this one was sized
#: against a 0.7 Wh pack. The deployed sim runs an 8 Wh one, which at the
#: measured rate (economy/energy.json, `chargeW`) needs ~1340 s to refill -- so
#: the fixed 400 s cap silently ended every charge partway up and narrated
#: "CHARGE complete (79 %)". `charge_timeout` below scales it with the pack.
#: It still computes 400 s on BOTH demo cells, where the arithmetic asks for
#: less, so nothing about an existing mission moves.
CHARGE_TIMEOUT = 400.0
#: ...and the floor under that scaling, so a tiny pack still gets long enough
#: to plug in and be believed.
CHARGE_TIMEOUT_MIN = 400.0
#: How much longer than the arithmetic says: charging is not perfectly
#: efficient, contact can drop and be re-made, and a cycle that times out one
#: second short of full is a charge that did not happen.
CHARGE_TIMEOUT_SLACK = 1.4
#: ⚠ NEAR ENOUGH, THE BOARD DECIDES (issue #422): a walk to the charge
#: standoff that gives up within this of it, m, as the robot believes,
#: goes on to the approach -- which finds the dock's board and walks in by
#: it, whatever the belief -- where it used to end the charge. MEASURED:
#: three robots of eight home from a long explore gave up 0.1-0.3 m short,
#: pressing the couch, the board never looked for. Within 0.75 m the board
#: (1.62 m past the standoff) is within 2.4 m, where one look reads it to
#: 6 cm (median); with no board in sight the walk's retries go on.
NEAR_STANDOFF_M = 0.75
#: The walk to the charge standoff is given this long, s, or this long a
#: metre of the straight line to it, whichever is the longer (#572): from
#: the storeroom across the street, 22 m in a straight line, the walk takes
#: 70-82 s and up to 117, and stage 2's walks from across the street ran out
#: of their 90 s twice, 3-7 m short. A walk getting nowhere still ends on
#: its stagnation (`navigator.STAGNATION_S`).
CHARGE_WALK_S, CHARGE_WALK_S_M = 90.0, 6.0
#: THE BELIEF AGAINST THE TRUTH, on the sim's own clock (issue #476): a
#: `drift` row this often per robot, sim s, beside one per event that moved
#: or lost the belief (`HubLifecycle._belief_step`). A pair at one each
#: every five minutes is 576 rows a day.
DRIFT_EVERY_S = 300.0
#: What each commissioned fixture is called where the robot reads of it.
FIXTURE_WORDS = {"station": "my charging station"}
#: What a robot reads once its map has refused every scan for
#: `navigator.REFUSED_TELL_S` running, and once its map takes scans again
#: (`MATCHED_TELL_S`; issue #697, `_tell_belief`): what its own matcher
#: knows, never what to do.
MAP_REFUSING = ("My map has matched none of my scans for a minute, so I may not be "
                "where I believe I am")
MAP_MATCHING = "My map matches my scans again"
#: What a robot reads of a fall nothing else told it of (issue #707,
#: `_fall_row_step`) -- no run's verb, hand job, step aside or death -- once
#: its get-up stands it again, alive: its own watch and its own clock, never
#: the truth its `fall` row carries.
FELL_LINE = "I fell over and got up again {seconds:.0f} s later"
#: ...and of a fall another line told it of (a run's, a hand job's, a step
#: aside's), once that get-up stands it, alive (issue #793): nothing else
#: says it is up -- a `stood_up` follows only a death or a reset.
GOT_UP_LINE = "I got up again {seconds:.0f} s after the fall"
#: Sim seconds an overseer-chosen `explore` runs for before the arbitration
#: loop gets to reconsider (issue #15). Bounded on purpose: without it one
#: `explore` decision eats the whole mission, and the point of an overseer is
#: that it decides repeatedly.
DECIDED_EXPLORE_S = 45.0
#: ...and how long the walk to a NAMED zone may take before the explore
#: begins wherever it stands, s: a decided action's patience (issue #381;
#: a program names its own, `steps.MAX_PATIENCE_S`). MEASURED: see
#: SimNotes, "Walking into the unknown".
ZONE_PATIENCE_S = 300.0
#: ...and the moment a decision costs when what it did could not happen, or
#: took no sim time at all (issue #400; `_new_moment_routine`): long enough to
#: read on the stream as a deliberate pause.
DECIDED_IDLE_S = 4.0
#: ...and how long a decided `idle` stands still: to a mind, idling is a
#: STRATEGY rather than a pause (issue #115), a thing it may reasonably
#: decide to do for a while.
#:
#: ⚠ DERIVED FROM THE CALL BUDGET, because the loop must not ask faster than
#: it is allowed to call. At 4 s a turn an idling robot re-decides 900 times
#: an hour against `CALLS_PER_HOUR` = 60, so it spends the budget in four
#: minutes and then spins on `fallback:budget` -- which fires the agent's own
#: order, idles, and asks again.
AUTONOMOUS_IDLE_S = 3600.0 / CALLS_PER_HOUR
#: ...and how long the loop stands by when a PRODUCER world has momentarily
#: run out of work (issue #23). Short, because the only reason to bound it is
#: to keep re-checking `needs_charge`; the day ends on `max_sim_time`, not on
#: an idle moment.
WAIT_FOR_WORK_S = 5.0
#: A robot standing by for work must not stand at the RACK (issue #167):
#: measured on the pair fixture, the second robot finished a stow and stood
#: by at the bay standoff for six minutes, and the first robot's next pick
#: failed 0.4 m from it. Standing by begins by clearing this radius of the
#: station (`HubLifecycle.rack_distance`): back to the robot's own start
#: pose where that is near it (`HOME_CLEAR_M`), else to the spots round it
#: first.
#: The bay standoff is ~1.2 m and `OTHER_NEAR_M` (what a planner routes
#: round) is 1.2 m.
RACK_CLEAR_M = 2.0
#: ...THE START POSE FIRST ONLY WITHIN THIS OF THE STATION IT CHARGED AT
#: (#781): the house's, whose starts lie 3.1 and 7.6 m from it (the clear
#: was written there, #346). From the research center's lobby's (20-25 m)
#: or the mall's (30-33 m) the walk home came before the next decision;
#: there the clear is the spots round that station first (SimNotes, "Two
#: robots at one rack").
HOME_CLEAR_M = 10.0
#: ...and DONE AT THE RACK MEANS GONE (issue #346): a clear that did not
#: arrive is read, and the robot tries these many other spots before it
#: says out loud that it could not get away. Each drive is short -- the
#: clear is a couple of metres -- so a blocked one costs little.
CLEAR_SPOTS = 3
CLEAR_DRIVE_S = 30.0
#: A clear that failed is not tried again from the same place (within this
#: far of where it gave up): the loop would otherwise re-drive every spot and
#: write another History line before every decision.
CLEAR_MOVED_M = 0.3
#: How long a robot may stand within `RACK_CLEAR_M` doing nothing at the
#: rack before the log says so (issue #346): past the longest honest
#: in-between (a decision's think, median 5 s, p95 25 s, deployed max 43 s,
#: plus the clear drive itself). What it logs is a robot the loop left
#: standing where the other one needs to be -- the defect, seen live.
RACK_LINGER_S = 90.0
#: A TAKEN BAY IS WAITED FOR (issue #346), for 3x the TYPICAL time one
#: interaction holds it (Ben, 2026-09-24) -- long enough to outlast an
#: ordinary one, short enough that a robot that never leaves is reported
#: rather than waited on for ever. MEASURED, the time a robot's believed
#: pose stays within `peer_on_the_goal`'s 0.45 m of a standoff -- a CHARGE,
#: on the quadruped pair (42f4a11, 2026-09-24, 11 connected): 278-542 s,
#: median 462 s; the humanoids' charges are not yet measured against it.
CHARGE_OCCUPANCY_S = 462.0
WAIT_OCCUPANCIES = 3.0
#: ...or passed for the nearest free one, where a mind chose that (#560: a
#: decided charge's `station`), at most this often a charge: one free when
#: chosen can be taken by the time it is reached, and twice is every other
#: station of three.
MAX_STATION_SWITCHES = 2
#: ⚠ A STATION OUT OF SIGHT WITH ANOTHER ROBOT BY ITS SEAT IS HELD THIS LONG
#: AT MOST, s, a station a charge (#731, `_out_of_sight_routine`): never a
#: charge's bound, which a robot plugged in is waited for:
#: one there with its plug out is plugging in (then it says so, and is waited
#: for as long as a charge) or leaving -- MEASURED from the standoff, the dock
#: 27.0 s (median), 40.6 s at most of 36, and the unplug 25.9 s, 27.7 at most
#: -- and only its own word may put it there, which a robot itself lost gets
#: wrong (the fuzz's seed 73). About three times the longest, then searched.
UNSEEN_WAIT_S = 120.0
#: What a robot does AT the station: not lingering, whatever the clock says.
#: A procedure is no business of the station's, refused or run.
RACK_STATES = ("GO_CHARGE", "CHARGE")
#: How often a waiting robot looks again, sim seconds.
BAY_POLL_S = 1.0
#: The dock's way in is held as its standoff is (#455), at points this far
#: apart from the standoff to the seat, m: the planner's own test of a point
#: (`Body.peer_on_the_goal`, 0.55 m round a robot) then covers a lane 1.1 m
#: wide, and a robot lying across it short of the seat was walked into.
LANE_STEP_M = 0.25
#: A robot a dock's step to the seat was refused for (`Body.seat_refused`)
#: holds that station while its word has moved less than this, m, from where
#: it said it stood then (`_seat_held_by`): standing, a word moves by mm; a
#: walk of its own, or a step aside when asked (0.80 m), moves it past this.
SEAT_HELD_MOVED_M = 0.10
#: The WAITING SPOT, in the rack's own frame, relative to the standoff
#: waited for: this far further out from the rack face and this far along
#: it -- out of the other robot's approach lane (it backs straight out
#: along the bay's normal) and outside its planner disc (`OTHER_ROBOT_CELLS`,
#: 0.60 m) on either side. The nearest reachable candidate wins; none
#: reachable means waiting where it stands.
WAIT_BACK_M = (0.8, 1.2)
WAIT_SIDE_M = (0.9, 1.3)
#: WALL seconds per slice while the operator has the robot PAUSED (issue
#: #37). Wall rather than sim, because sim time is precisely what is not
#: moving -- this is the cadence of the heartbeat that tells the site it is
#: looking at a paused robot and not a dead stream, and a quarter second is
#: short enough that un-pausing feels immediate.
PAUSE_SLICE_S = 0.25
#: ...and how often the paused heartbeat goes out, in wall seconds. Slow: it
#: says one word, and the only thing it has to beat is a viewer's patience.
MODE_HEARTBEAT_S = 2.0


def spoken_span(seconds: float) -> str:
  """A wall-clock span in the words History says a pause in (issue #562):
  seconds up to two minutes, minutes up to two hours, hours and minutes up
  to two days, then days and hours. The pause between two weekends is about
  490,000 s, a number nobody reads as five days."""
  def units(n: int, unit: str) -> str:
    return f"{n} {unit}" + ("" if n == 1 else "s")

  s = round(seconds)
  if s < 120:
    return f"{s} s"
  m = s // 60
  if m < 120:
    return units(m, "minute")
  h, m = divmod(m, 60)
  if h < 48:
    return units(h, "hour") + (f" {units(m, 'minute')}" if m else "")
  d, h = divmod(h, 24)
  return units(d, "day") + (f" {units(h, 'hour')}" if h else "")


# ⚠ `TOP_UP_BELOW` IS GONE (issue #135), AND WHAT KILLED IT WAS THE PAYOUT.
# It was a floor (0.75) under a CHOSEN `charge`, and its entire stated reason
# was a points farm: `charge` was a scored task, so an unconditional trip to
# the rack earned points for putting back the battery the trip spent --
# perpetual motion paid in points. `charge` now pays ZERO, so there is no farm
# left to close and the rail forbids something harmless.
#
# ⚠ DELETING IT IS STRICTLY BETTER THAN KEEPING IT, and the A0 record is why.
# The agent asked to top up at 75-81 % TWELVE times in its one surviving day
# and was refused every time (`voluntary.chosen` 15, `honoured` 3) -- so that
# day measured the RAIL working, not the agent being careful, and "wanted to
# charge at 80 %" and "was allowed to" were different events only the rail
# separated. With no payout and no floor, a charge at 80 % is unambiguous
# evidence of caution: it can only be prudence, because there is nothing in it.
#
# It is also one fewer scripted prohibition, which is the direction this
# project is moving -- environmental control over rules. Neither half works
# alone: removing the floor while charging still paid would re-open the farm,
# and keeping the floor while charging pays nothing forbids a careful act for
# no reason. docs/Evaluation.md §2.
#: How many times one errand may be put back for a charge before it is given
#: up on (issue #15). The gate below is "charge, then try again", and a charge
#: that does not raise the pack -- lost pins, a timeout, a rack that cannot be
#: reached -- would otherwise turn that into a spin. Two, because the first
#: retry is the ordinary case (the charge worked) and the second is already
#: evidence that charging is not what is wrong.
MAX_ERRAND_DEFERRALS = 2
#: Visitor messages shown to the overseer at once (issue #16). Small: the
#: robot answers at most one per turn, and a wall of them is input tokens
#: spent on messages it is not going to get to -- the inbox keeps the rest.
VISITORS_SHOWN = 5
#: ...of these inbound kinds alone: a person's message or the other robot's
#: `tell`, never what code drains (a rating, a reach-in, a ticket's line).
SHOWN_KINDS = ("message",)
#: How many answers that answered no person a person's message may be shown
#: in before a charge's hold no longer ends for it (#730, `_asked_about`): an
#: answer to another person leaves it owed, and a mind that passes it over --
#: answering nobody, or the other robot -- is asked about it no more than
#: this, each break a paid call.
OWED_SHOWINGS = 2


def _conversation(msg) -> dict:
  """What a `visitor_reply` says about the conversation it belongs to
  (rooftop-media-2026 #125), additive on the wire: who sent the message
  and by what kind of sender, and -- where the website said -- which thread
  and which turn. Echoed, never derived: the thread is the website's state
  and the sim only ever hands its ids back."""
  out = {"from": msg.who, "sender": msg.sender}
  if msg.thread:
    out.update({"thread": msg.thread, "turn": msg.turn})
  return out
#: ...and offered tasks shown at once (issue #21). Small for the same reason:
#: the robot takes at most one per turn, and a wall of offers is input tokens
#: spent on jobs it will not reach.
TASKS_SHOWN = 5
#: What History's own "[t=NNNNs] " stamp takes of a line's `MAX_LINE_CHARS`.
HISTORY_STAMP_ROOM = 16
#: How a procedure the robot wrote stopped short without a failed step
#: (`lang.run_procedure_routine`'s `stopped`), in the History line's words.
PROCEDURE_STOPS = {
  "budget": "it ran out of the time its budget gave it",
  "steps": "it ran out of the steps its budget gave it",
  "interrupted": "it was interrupted",
  "statements": "it ran the most statements one run may",
  # ...and the robot's death (#671)
  "died": "my death ended it",
}
#: How a decided explore ended (`explore_routine`'s answer), in its History
#: line's words (issue #424). A key missing here is the run's own end.
EXPLORE_ENDS = {
  "budget": ", all the time one explore is given",
  "no-frontiers": ", until nothing on my map was left unseen",
  "no-reachable": ", until none of the floor I have not seen could be reached",
  "only-near": ", until what was left unseen was too close to look at",
  "blocked": ", until the way to the floor I have not seen was blocked",
  "battery": ", until the pack reached the reserve",
}


def belief_off(pose: dict, believed: dict) -> dict:
  """The belief less the truth, off two wire poses (`navigator.wire_pose`):
  `errorM` and `headingDeg`, as a `drift` row and a `fall` row (#707) each
  carry them."""
  return {"errorM": round(math.hypot(believed["x"] - pose["x"], believed["y"] - pose["y"]), 3),
          "headingDeg": round((believed["yawDeg"] - pose["yawDeg"] + 180.0) % 360.0 - 180.0, 1)}


def explore_outcome(zone: str, ended: str, seconds: float,
                    walk_why: str | None = None) -> str:
  """A decided explore's History line (issue #424): whether the walk to its
  `zone` got there (`walk_why` is why not; None where it did, or where there
  was no walk), how long it explored, and how it ended. "" for the run's
  own end, which says nothing: the next run carries on (#345)."""
  if ended not in EXPLORE_ENDS:
    return ""
  went = ("" if not zone else "got there and " if walk_why is None
          else f"never got there -- {walk_why} -- and ")
  return (f"explore{f' ({zone})' if zone else ''}: {went}explored"
          f"{'' if walk_why is None else ' where it stopped'} for {seconds:.0f} s"
          f"{EXPLORE_ENDS[ended]}")


def callers_moved(library, before: set, changed: str) -> str:
  """What a define or an undefine did to the procedures that call
  `changed` (#560), as History says it: those that compiled and no longer
  do -- one calling it, and one calling one of those -- and those that
  compile again; "" where none moved. `before` is the names that compiled
  before the change."""
  after = {n for n, e in library.entries.items() if e.valid}
  broken = sorted((before - after - {changed}) & set(library.entries))
  said = []
  for n in broken:
    calls = library.calls_of(n)
    via = sorted(c for c in calls if c in broken)
    if changed not in library.entries and changed in calls:
      said.append(f"{n}, which calls {changed}, cannot run until a {changed} is written again")
    elif via:
      said.append(f"{n}, which calls {', '.join(via)}, cannot run either")
    else:
      said.append(f"{n} cannot run now: {library.entries[n].reasons[0]}")
  mended = sorted(after - before - {changed})
  if mended:
    said.append(f"{', '.join(mended)} can run again")
  return "; ".join(said)


def step_where(step: dict) -> str:
  """Where a step of a run ran, as History names it: its line -- of the
  library's procedure whose source holds it, where that is another (#560)
  -- its verb, and the def it ran in."""
  verb = "an expression" if step.get("verb") == "expr" else step.get("verb", "a step")
  if not step.get("line"):
    return verb
  return (f"line {step['line']}" + (f" of {step['entry']}" if step.get("entry") else "")
          + f", {verb}"
          + (f" (in {step['in']})" if step.get("in") and not step.get("entry") else ""))


def tests_read_false(steps: list, room: int) -> str:
  """A run's tests that read false as its History line says them (#629):
  how many, then each line's first reason, in the order its line first
  read false, as many as fit in `room` characters; "" where none read
  false, or where not even the count fits (a failed step's reason comes
  first). Said to the log alone, a robot read 80 measures that each said
  why as a run of "2 steps" that ended "stopped (error)"."""
  read = [s for s in steps if s.get("tested") and not s.get("ok")]
  return _by_line(f"{len(read)} test{'' if len(read) == 1 else 's'} read false", read,
                  lambda s: s.get("reason") or "it did not do what it said", room)


def stops_said(steps: list, room: int) -> str:
  """What a run's stop conditions read, as its History line says them
  (#631): each line's first, where it stopped its move -- the reading, its
  number and how far into the move -- or that it never had a reading, as
  `tests_read_false` says its tests. Told only `reach.stopped` 1, a robot
  read a reach its force stopped 0.18 s in, by its side, as its hand
  meeting a drawer's face, and shut its jaws on air thirteen times."""
  # a move's verdict carries `until` only where it stopped on it, or where
  # it never had a reading (`steps._said`)
  said = [s for s in steps if s.get("until")]
  return _by_line(f"{len(said)} stop condition{'' if len(said) == 1 else 's'} said", said,
                  lambda s: s["until"], room)


def _by_line(head: str, steps: list, what, room: int) -> str:
  """`head`, then what each line of `steps` first said (`what`), in the
  order its line first said it, as many as fit in `room` characters; ""
  where there are none, or where not even `head` fits."""
  if not steps or len(head) > room:
    return ""
  lines: dict[tuple, list] = {}
  for s in steps:
    lines.setdefault((s.get("line"), s.get("entry"), s.get("in"), s.get("verb")), []).append(s)
  said: list[str] = []
  for k, group in enumerate(lines.values()):
    item = (step_where(group[0])
            + (f" ({len(group)} times)" if len(group) > 1 and len(lines) > 1 else "")
            + f": {what(group[0])}")
    left = len(lines) - k - 1
    if len(f"{head} -- {'; '.join(said + [item])}" + (f" (+{left} more)" if left else "")) > room:
      break
    said.append(item)
  if not said:
    return head
  left = len(lines) - len(said)
  return f"{head} -- {'; '.join(said)}" + (f" (+{left} more)" if left else "")


def _at(t: float | None, now: float) -> str:
  """` at t=185073`, or nothing for a time the board never wrote down or one
  ahead of `now`: a start-over moves only what is open, so a job over before
  it keeps the old clock (its stamps are rounded to the ms, as `now` is here)."""
  return "" if t is None or float(t) > round(float(now), 3) else f" at t={float(t):.0f}"


def _job_named(task_id: str, task) -> str:
  """A job as History names it (#629): by id and kind, a kind alone having
  been read as another job's; by id alone where the board has no such job."""
  return task_id if task is None else f"{task_id} ({task.kind})"


def _things_line(task, state: str) -> str:
  """What a job's holder is told of its things (#802's held half), `state`
  being `NOT_SET_OUT` or `SET_OUT_NOW`: written, and read back
  (`HubLifecycle._told_held_back`), from these words alone."""
  return f"the things of the job {_job_named(task.id, task)} are {state}"


#: How a run's line says its variables go on into the next line (#658).
MORE_BELOW = " (more on the next line)"


def _more(left: int) -> str:
  """How a line of a run's variables ends where `left` of them were not said."""
  return f" (+{left} more)" if left else ""


def _fit(head: str, items: list[str], room: int, mark) -> int:
  """How many of `items`, in order, fit after `head` in `room` characters,
  joined by ", ", with `mark(left)` after them for the `left` that do not."""
  used = len(head)
  for n, item in enumerate(items):
    used += len(item) + (2 if n else 0)
    if used + len(mark(len(items) - n - 1)) > room:
      return n
  return len(items)


def _readout(line: str, name: str, values: dict, room: int) -> list[str]:
  """`line`, then a run's variables as History says them (#227), in the
  order the run assigned them, with every digit, as the refusal on the
  same line quotes a tag (`:g` said `t = 23` after `tag 23.0000001`, and
  `1.23457e+06` for 1234567, #463): beside `line` where they all fit, else
  on a line of their own, and where not even that holds them, beside
  `line` as far as it has room (`MORE_BELOW`) and on into the next line,
  whatever is left past it counted. ⚠ Moved whole, `drawer_spring`'s last
  two names were counted beside a run's line with 310 characters to spare
  (#658)."""
  items = [f"{k} = {number_text(v)}" for k, v in values.items()]
  said = ", ".join(items)
  beside = f"{line} -- it ended with "
  if len(beside) + len(said) <= room:
    return [beside + said]
  own = f"the procedure {name} ended with "
  if len(own) + len(said) <= room:
    return [line, own + said]
  k = _fit(beside, items, room, lambda left: MORE_BELOW)
  if k:
    line, own = beside + ", ".join(items[:k]) + MORE_BELOW, f"the procedure {name} also ended with "
  rest = items[k:]
  j = _fit(own, rest, room, _more)
  return [line, own + ", ".join(rest[:j]) + _more(len(rest) - j)]


def procedure_outcome(name: str, run: dict) -> list[str]:
  """The History a procedure the robot wrote leaves behind (issue #264):
  how far it got, and -- when it stopped short -- the line, the verb and
  the reason, because a robot told nothing re-ran the same failing `fetch`
  five times over and could not fix what it could not see; and how many of
  its tests read false, with each line's first reason (#629). Its locals ride
  at the end, as they have since #227: they are its readout (`_readout`),
  never past History's 400 characters, where the cut would take them.

  ⚠ EVERY NAME IS SAID OR COUNTED (`+N more`), THE WIDTH OF THE RUN'S LINE
  AND THE NEXT THE ONLY LIMIT (#658; Overseer.md): a silent cap at twelve
  hid the last names 97 runs of 167 assigned.

  ⚠ A RUN THAT STOPPED SHORT SAYS SO FIRST, and never as a fraction: the
  count is of calls MADE, so a budget stop reads "4/4" -- MEASURED (ladder
  B, 2026-09-24), a model read "(4/4 steps)" as "all four steps landed",
  said `done`, and the grade found two blocks of three. ⚠ A FAULT INSIDE
  THE RUN is named, never quoted: the exception is the log's (issue #76),
  and that path keeps no count to give.

  ⚠ A REASON WITH A SHORTER FORM (a step's `brief`, the start of its
  `reason`; #728: a `spot` that saw nothing names its picture's sides, its
  `brief` the top alone; #751: a `step` whose walk got nowhere says what its
  legs counted, its `brief` the head before the colon) IS SAID IN FULL ONLY
  WHERE THAT MOVES NOTHING ELSE:
  each in the order the run made them, the lines in full where they are the
  lines it had with that one reason the longer, inside the room, else in its
  shorter form -- so with every one in its shorter form the lines are the
  ones a run with no shorter forms makes, byte for byte. Said in full beside
  a long stop or other tests, it crowded their reasons, or its own, out of
  the line (Observatory.md). ⚠ A step whose reason no longer starts with its
  `brief` (a fall's, said over the verb's) has none. ⚠ IT RESTS ON
  `_outcome` LAYING THE LINES OUT BY THE REASONS' LENGTHS ALONE (a test pins
  it)."""
  from pluggybot.mind.thoughts import MAX_LINE_CHARS
  steps = run.get("steps") or []
  short = {i: s["brief"] for i, s in enumerate(steps)
           if s.get("brief") and (s.get("reason") or "") != s["brief"]
           and (s.get("reason") or "").startswith(s["brief"])}
  if not short:
    return _outcome(name, run)
  # ...each such step's own mark, numbered among them (a `spot` a verb call,
  # under `lang.MAX_STEPS`: inside the private use area, which no other
  # text holds)
  marks = {i: chr(0xE000 + k) for k, i in enumerate(short)}

  def laid(form: dict) -> list[str]:
    return _outcome(name, {**run, "steps": [{**s, "reason": marks[i] * len(form[i])}
                                            if i in form else s for i, s in enumerate(steps)]})

  form = dict(short)
  now = laid(form)
  for i in short:
    if not any(marks[i] in x for x in now):
      continue                      # ...not said either way
    wider = {**form, i: steps[i]["reason"]}
    lines = laid(wider)
    if ([x.replace(marks[i] * len(wider[i]), marks[i] * len(form[i])) for x in lines] == now
        and all(len(x) <= MAX_LINE_CHARS - HISTORY_STAMP_ROOM for x in lines)):
      form, now = wider, lines
  return _outcome(name, {**run, "steps": [{**s, "reason": form[i]} if i in form else s
                                          for i, s in enumerate(steps)]})


def _outcome(name: str, run: dict) -> list[str]:
  """`procedure_outcome`'s lines, each step's reason as it stands."""
  from pluggybot.mind.thoughts import MAX_LINE_CHARS
  # History prefixes the sim clock ("[t=12345s] ") INSIDE its 400, so the
  # room is less than the cap -- measured on the second review: a 397-char
  # line kept "mass = 0" of "mass = 0.207812", a wrong number, not a lost one.
  room = MAX_LINE_CHARS - HISTORY_STAMP_ROOM
  done = int(run.get("completed", 0) or 0)
  steps_said = f"{done} step{'' if done == 1 else 's'}"
  steps = run.get("steps") or []
  if run.get("ok"):
    line = f"ran the procedure {name} to its end ({steps_said}"
    close = ")"
  else:
    at = run.get("failedAt")
    failed = next((s for s in steps if s.get("i") == at), None) if at is not None else None
    stopped = run.get("stopped")
    if failed is not None:
      # ...in a call, the def it ran in, and where that is another of the
      # library's procedures, the line is of ITS source (#560)
      why = f"it stopped at {step_where(failed)}: {failed.get('reason') or 'the step failed'}"
    elif stopped in PROCEDURE_STOPS:
      last = steps[-1] if steps else {}
      took = run.get("seconds")
      # ...AT the line whose verb the stop ended (a death, a walk's
      # interrupt), AFTER the last that ran where it came between two (#671)
      on = "at" if last.get("stopped") == stopped else "after"
      why = (PROCEDURE_STOPS[stopped]
             + (f" ({took:.0f} s)" if stopped == "budget" and took is not None else "")
             + (f" {on} line {last['line']}" if last.get("line") else ""))
    elif run.get("error"):
      why = "it stopped on a fault inside the run"
    else:
      why = f"it stopped: {stopped or 'early'}"
    line = f"the procedure {name} did not finish -- {why}"
    if not run.get("error"):
      line, close = f"{line} ({steps_said} had run", ")"
    else:
      close = ""
  if close:
    # ...beside the count, the tests that read false and why (#629), and
    # what its stop conditions read (#631)
    tests = tests_read_false(steps, room - len(line) - len("; ") - len(close))
    line += f"; {tests}" if tests else ""
    stops = stops_said(steps, room - len(line) - len("; ") - len(close))
    line += (f"; {stops}" if stops else "") + close
  if not run.get("locals"):
    return [line]
  return _readout(line, name, run["locals"], room)
#: ⚠ How long an offer stands, how often one appears, how many may stand at
#: once and how long a target rests are NO LONGER HERE. They are configuration
#: -- economy/cadence.json, per world, `$PLUGGY_CADENCE` to override -- because
#: issue #23's last acceptance line asks for exactly that, and because they
#: want re-tuning against a mission's own clock by somebody who is not editing
#: Python. `SEED_TTL_S` and `SEED_STANDING_TTL_S` are gone with the placeholder
#: `seed_tasks` they belonged to; see `economy/cadence.py`.


def _ordinal(n: int) -> str:
  """`1` -> "first". Only ever used for a generation counter in a sentence
  the robot reads about itself, so it degrades to "12th" past the words
  rather than growing a table nobody will read."""
  words = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
           6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth"}
  if n in words:
    return words[n]
  suffix = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd",
                                            3: "rd"}.get(n % 10, "th")
  return f"{n}{suffix}"


class HubLifecycle:
  """Battery-driven mission over the hub: explore, charge, run a tool errand."""

  def __init__(self, model, data, viewer=None, realtime: bool = True,
               battery_wh: float | None = None,
               grid_bounds: tuple[float, float, float, float] | None = None,
               low_battery_wh: float | None = None,
               charge_scale: float | None = None,
               errands=None, boards=None, ledger=None,
               overseer=None, mode: ModeSwitch | None = None,
               world: str = "home_humanoid",
               inbox=None, tasks=None, producer=None,
               energy=None, thoughts=None, metabolism=None,
               mortal: bool | None = None,
               restart_after_s: float | None = None,
               start_points: int | None = None,
               handle: RobotHandle = FIRST,
               robot_name: str | None = None,
               near_field: bool = False,
               body: Body | None = None,
               body_kw: dict | None = None) -> None:
    self.model, self.data = model, data
    #: A RESTART IS A CONTINUATION (issue #345): the world as compiled,
    #: hashed -- a saved world is put back body for body only into the
    #: world it was saved from.
    self.world_fingerprint = continuation.fingerprint(model)
    #: Set by a `continuation.Keeper`: the world is saved, so the end of a
    #: run ends nothing and History does not say it did.
    self.continuing = False
    #: ...and why its process was asked to stop (`Keeper.request_stop`: a
    #: deploy's SIGTERM), or "": a pause ends on it (`_mode_step`, #594).
    self.stopping = ""
    #: What `continuation.restore` put back, for the day routine's first
    #: lines; None on a world that started from its XML.
    self.resumed: dict | None = None
    #: Why a saved world was NOT carried on from, for History ("" = there
    #: was none, or it was).
    self.restart_note = ""
    #: ...and the clock the world was begun again at, the refused save's own
    #: (`continuation.start_over`, #594); None where it began at 0.
    self.start_over_t: float | None = None
    #: The errand being run right now, for a restart to name.
    self._errand_now = None
    #: ...and the one a death ended (#671), whose `task_failed` the map
    #: hears at the stand-up, beside `stood_up` (`run_errand_routine`).
    self._failed_by_death = ""
    #: The procedure step running right now (`steps.run_verb` sets it), for
    #: a death to name (issue #362) -- and when its program's budget ends,
    #: sim s, past which no walk inside it waits (issue #381).
    self.step_now: dict | None = None
    self.step_until: float | None = None
    #: Called at the top of every pass of the day loop, where nothing is in
    #: flight -- the one moment a saved world is the same with or without a
    #: restart after it (the parity check, `scripts/determinism_spike.py`).
    self.at_loop_top: list = []
    #: The errands the run was STARTED with (`--errand`), so a restart can
    #: tell the ones still waiting from ones it would be starting over.
    self._preset: list = []
    #: Whether this world has somewhere this body charges (issue #559): a
    #: world with no charger refuses a charge at once and sends it to none
    #: -- the pack running out is the `flat` death.
    self.charger = world_config(world).get("dock") is not None
    #: ...and how many stations (#560: one in each building), which a claim
    #: about "the charging station" never names (`_acts`).
    from pluggybot.activity.station import station_names
    self.stations = len(station_names(model))
    #: Every act toward the other robot this lifecycle recorded (issue
    #: #208): predictions with their truth, messages with their claim's
    #: truth, transfers with cost and need, hearts bought for the other,
    #: ratings. For the run record and the mission summary.
    self.acts: list[dict] = []
    #: ...and messages this robot sent, numbered: the id a `tell` lands in
    #: the other's inbox under.
    self._told = 0
    #: Offers THIS robot declined (issue #228), by task id: recorded once as
    #: a `refusal` act, then kept out of its context so the same offer is
    #: not refused every turn. The offer itself stays the board's and lapses
    #: on its own deadline -- a refusal is an act, not a transition.
    self.declined: set[str] = set()
    #: A CHALLENGE THE ROBOT SAID IT HAS FINISHED (issue #207), by task id,
    #: waiting for the loop's next idle moment to be graded -- after
    #: whatever the same answer queued has run. Empty is nothing pending.
    self._grade_pending = ""
    #: ...and said beside a procedure whose run has not begun yet (#706):
    #: `NO_RUN_YET` from the `done`, then the errand built for that run, and
    #: None once THAT errand's run is validated; a grade still waiting when
    #: the queue is empty is not made (`NEVER_BEGAN`).
    self._grade_waits: object = None
    #: ON A CHARGE TRIP NOW (#602): set only while one runs. ⚠ Never read
    #: `state` for it: a trip leaves `CHARGE` behind, and a grade after it
    #: was run out on the seam mid-hold and banked twice.
    self._charge_trip = False
    #: This robot's day has ended and the other's has not (#654): its loop
    #: has no pass left, and only the seam is still running.
    self._day_over = False
    #: The hand jobs' watches, by task id (#559, `_watch_job`): this robot's,
    #: kept from each claim to its grade's hold -- and the readings a
    #: restart brought back for them, until each is taken up again.
    self._job_watches: dict = {}
    self._kept_watches: dict = {}
    #: The hand jobs a fall ended, in their grade's hold (#701, `_fall_step`):
    #: by task id, when the fall was read and the world as the grader read it
    #: then -- and the body's fall count as last read (None: read it afresh).
    self._fallen: dict = {}
    self._falls_read: int | None = None
    #: Every robot's geoms, what touching a prop is read against
    #: (`_worked_props`), once asked.
    self._robot_geoms: set | None = None
    #: ...and every grade the loop ran, for the run record: the task and
    #: its verdict.
    self.grades: list[dict] = []
    # The visitor channel (issue #16). None -- the default -- means nobody can
    # talk to this robot, which is every test, every demo and every recording
    # except the served one.
    self.inbox = inbox
    self.replies: list[dict] = []
    #: ...and what the robot said in its chat unasked (issue #485).
    self.chats: list[dict] = []
    #: fired with each `visitor_reply` and `chat` message; wire the
    #: publisher and the recorder in, exactly as for boards, the ledger and
    #: the thoughts.
    self.visitor_hooks: list = []
    # Which world this is, which the overseer needs to build an errand out of
    # a decision (issue #15) -- the same name `world_config` is keyed by, so
    # there is no second place a world can be named.
    self.world = world
    # The LLM overseer, or None. None is the DEFAULT and the whole arbitration
    # loop below is unchanged without it: every existing demo, mission test and
    # recording has to behave exactly as it did.
    self.overseer = overseer
    # Its event map reaches the wire through THIS lifecycle's events (issue
    # #238): the overseer fires an `event_map` message on every edit and
    # does not know its root, so the robot is filled in here. `getattr`,
    # because a test's stand-in overseer need not have the hook.
    hooks = getattr(overseer, "on_map", None)
    if hooks is not None:
      hooks.append(self._keep_map)
      hooks.append(lambda msg: self._emit(dict(msg, robot=self.root)))
    # The thought files (issue #38). Present on EVERY world, unlike the
    # overseer: `History.md` is what happened to this robot, and that is as
    # true of a scripted rotation as of a chosen errand -- the same argument
    # that has `Goals.md` read on every run. In-memory when nobody supplied
    # a directory, which is every unit test and every physics spike.
    self.thoughts = thoughts if thoughts is not None else ThoughtFiles()
    # ...and the list of rules this robot KEPT (issue #337), read off its
    # volume before anything can ask it: on the lifecycle's terms, like the
    # procedure library's writes, so a mind built anywhere else -- a probe
    # pointed at a real volume -- never touches the file.
    kept = None
    if getattr(overseer, "event_map", None) is not None:
      kept = ev.load(self.thoughts.store, overseer.menu)
      if kept is not None:
        overseer.restore_map(kept.emap, kept.dropped)
    self.decisions: list[dict] = []
    # The pack and the reserve are the WORLD's unless a caller names them:
    # its demo cell, and the return trip its floor plan measured.
    if battery_wh is None:
      battery_wh = world_config(world)["battery_wh"]
    if low_battery_wh is None:
      low_battery_wh = world_config(world)["low_battery_wh"]
    self.low_battery_wh = low_battery_wh
    self.boards = boards
    # The points ledger (issue #14). Optional: a physics test or a spike has
    # nothing to score against and wants no state file. When it IS here, every
    # finished task is evaluated by economy/scoring.py and the verdict is banked
    # through it -- the lifecycle measures nothing and pays nothing itself.
    self.ledger = ledger
    self.verdicts: list[dict] = []
    # The task board (issue #21). Optional, like the ledger and for the same
    # reason: a physics test has nobody offering it work. When it IS here the
    # loop sweeps it for lapsed offers, takes claimable ones when it has
    # nothing else to do, and closes each one with the SAME verdict that pays
    # for it -- there is no second judgement of a task anywhere.
    self.tasks = tasks
    # A JOB'S THINGS (#559, #560): a hand job's offer is the moment its
    # counter's prop or its table's dishware is set out, the hidden dynamics
    # it drew put into the world as the offer lands, off the board's own
    # event (`_set_out_job`).
    if tasks is not None:
      tasks.on_event.append(self._task_offered)
    # ...and the thing that PUTS jobs on it (issue #23). Optional again, and
    # separately from the board: a test that hands in three offers of its own
    # wants the board without a world generating more behind its back, and a
    # restart against a persisted board resumes work rather than re-seeding.
    self.producer = producer
    self._expects_work: bool | None = None
    self._cleared_rack = False
    # RACK CONTENTION (issue #346): a taken charge bay is waited for
    # (`_await_bay_routine`), and the waits and the last one's outcome are
    # counted; a robot left standing at the station is logged.
    self.bay_waits = 0
    self.last_bay_wait: dict | None = None
    #: The robot this charge trip's dock was refused for, with no LIDAR
    #: (`SEAT_KEPT`): (seat, root, its word then, where this robot placed it),
    #: or None (`_seat_held_by`).
    self._seat_held: tuple | None = None
    self._clear_failed_at: tuple | None = None
    #: Why the last GO_CHARGE failed, in the words the `stuck` death that
    #: follows it carries (issue #350); "" after one that reached the pins.
    self.charge_failure = ""
    self._linger_since: float | None = None
    self._linger_said = False
    self._next_linger_check = 0.0
    # THE APPETITE (issue #36). Optional, like the ledger it eats out of and
    # for a stricter version of the same reason: hunger reshuffles nothing on
    # its own but it does change what the robot is TOLD, and every existing
    # mission, demo and recording has to behave exactly as it did unless
    # somebody asks for it by name.
    #
    # ⚠ NOTHING IN THIS CLASS GATES ON IT. `needs_charge`, `go_charge`,
    # `run_errand` and every navigation call are unchanged and unaware; a
    # robot at zero points does precisely what a robot at ninety does. That
    # is issue #36's first design decision ("zero is narrative, never a
    # capability lock") and it is enforced by absence -- there is no branch
    # to audit, which is why the test that pins it flies a whole mission
    # rather than reading a flag.
    self.metabolism = metabolism
    self.claimed: list[str] = []
    self._next_task_check = 0.0
    # THE BODY this life lives in (issue #380, `body.py`): everything the
    # loop asks of the machine -- going, docking, a tool, a sense -- goes
    # through it. Built for WHICH ROBOT this is (issue #167; `FIRST` is the
    # bare names, so a single-robot world is unchanged) unless one is
    # handed in: a test's `StubBody`.
    # ...mapping the WORLD's extent unless a caller names one: a grid sized
    # for one room silently truncates every scan beyond its edge
    if body is None and grid_bounds is None:
      grid_bounds = world_config(world)["grid_bounds"]
    # ...and with what an instrument names (`body_kw`, `body_for`'s: which
    # senses feed it, whose noise it draws; #837's `scripts/stack_routes.py`)
    self.body = body if body is not None else body_for(
      model, data, handle=handle, viewer=viewer, realtime=realtime,
      grid_bounds=grid_bounds, **(body_kw or {}))
    handle = self.body.handle
    self.battery = self.body.pack(
      battery_wh, (charge_scale if charge_scale is not None
                   else charge_scale_from_env()))
    # What an errand COSTS here, measured (issue #15). Read per world from
    # economy/energy.json, `$PLUGGY_ENERGY` to re-point -- and always present,
    # unlike the ledger or the task board: "can I finish this before the pack
    # runs out" is a question every mission asks, including the ones with
    # nobody scoring them.
    self.energy = energy or energy_model.load(world)
    self._deferrals: dict[str, int] = {}
    # THE OPERATOR'S SWITCH (issue #37). None means `llm` forever, which is
    # every demo and every test that does not ask for one. Polled on the
    # physics seam below, so a pause takes effect inside a second rather
    # than at the next arbitration pass -- which, mid-errand, is minutes.
    self.mode = mode
    #: Called every slice while PAUSED, with the wall seconds paused so far.
    #: The socket is alive and nothing is being stepped, so this is the only
    #: thing keeping the site's view of a paused robot distinguishable from
    #: a crashed one -- serve.py hangs the heartbeat off it.
    self.pause_hooks: list = []
    #: ...and called once when it un-pauses, with the wall seconds it lasted.
    #: The pacer needs this: it sleeps off the sim's LEAD over wall time, so
    #: without a resync a five-minute pause reads as five minutes of lag and
    #: the robot sprints to "catch up" in front of whoever is watching.
    self.resume_hooks: list = []
    self.paused_s = 0.0
    self.body.step_hooks.append(self._power_step)
    # The world's own clock (issue #23): offers appear and lapse on the same
    # per-step seam the battery drains through, so a job put up while the
    # robot is halfway through an errand is put up THEN and not on whichever
    # arbitration pass happens next. See `_task_step`.
    self.body.step_hooks.append(self._task_step)
    # ...and a hand job its robot fell holding, ended at the fall (#701):
    # every step, its fall count an int, so the grade's call is the fall's
    self.body.step_hooks.append(self._fall_step)
    # ...and every fall a row (issue #707)
    #: The body's fall count as the `fall` rows have read it, the fall whose
    #: get-up has not ended (its row's makings, or None), how many falls
    #: its struggle has counted -- and every row sent, for the day's
    #: summary.
    self._falls_rowed = self.body.falls
    self._fall_open: dict | None = None
    self._struggle = 0
    self.fall_rows: list[dict] = []
    self.body.step_hooks.append(self._fall_row_step)
    # ...and every hanging hand drawn in for a push it read (#798), a line of
    # the log's alone: how many of the body's records it has said
    self._draws_said = len(self.body.draw_ins)
    self.body.step_hooks.append(self._draw_in_step)
    # ...and the robot's own clock (issue #36), on the same seam and for a
    # closer version of the same reason: an appetite ticked on the
    # arbitration loop would not charge the robot for the twenty minutes it
    # spent inside one errand, which is most of its day.
    self.body.step_hooks.append(self._metabolism_step)
    # ...and the operator's switch, on the same seam and for a sharper
    # version of the same reason: `paused` means the physics stops NOW.
    self.body.step_hooks.append(self._mode_step)
    # ...and the AGENT'S OWN MAP (issue #127), on the same seam and for
    # `_task_step`'s reason exactly: a battery threshold crossed halfway
    # through a drawing is crossed THEN, not on whichever arbitration pass
    # happens next. ⚠ THIS IS NOT A REWRITE OF THE ARBITRATION LOOP: the
    # seam only QUEUES an action, and the loop runs it on its next pass
    # through the one branch the overseer already owned.
    self.body.step_hooks.append(self._events_step)
    self.body.step_hooks.append(self._rack_linger_step)
    self.body.step_hooks.append(self._press_step)
    self.body.step_hooks.append(self._places_step)
    self.body.step_hooks.append(self._aside_step)
    self.body.step_hooks.append(self._belief_step)
    #: THE NEAR-FIELD MAP (issue #34): the body's depth camera and
    #: the robot-centric height map it feeds, one frame every `nf.PERIOD`
    #: on this same seam, because the map is a running belief like the
    #: occupancy grid and a frame taken only between errands would see one
    #: patch of floor a day. OPT-IN, and off here by default: a frame is
    #: ~7 ms of Python, which is a minute added to every mission test at
    #: 10 Hz; `serve.py` turns it on (the observatory is where it is read)
    #: and nothing that DECIDES reads it yet -- it is built and streamed
    #: so a day of it can be looked at before anything depends on it.
    self.depth_camera = self.body.depth_camera() if near_field else None
    self.near_field = HeightMap() if near_field else None
    self.near_field_frames = 0
    self._next_near_field = 0.0
    if near_field:
      self.body.step_hooks.append(self._near_field_step)
    #: THE SLOT. One action, because a map that fires faster than the loop
    #: can run things is exactly what "an action is allowed to fail" is
    #: about: a row that finds this full fails `busy`, which is the only
    #: rate limit and is deliberately not a per-row one -- but for a hazard
    #: row, which puts out one that is not (#826, `_events_step`).
    self.queued_row = None
    self.event_clock = ev.EventClock()
    #: Discrete events that happened since the seam last looked, as
    #: `(event, kind)`. Drained by `_events_step`, so a completion that
    #: nothing maps is simply not mapped rather than queued for ever.
    self._occurred: list[tuple[str, str]] = []
    self._next_events_check = 0.0
    #: WHEN THE MIND WAS LAST CONSULTED (issue #127), for `UNMINDED_AFTER_S`.
    #: Set by an `ask` FIRING, not by an answer arriving -- see the constant.
    self._last_ask_t = 0.0
    #: ...and WHEN THE MIND WAS LAST ACTUALLY ASKED, which is NOT the same
    #: clock (issue #317). `_last_ask_t` is armed at mission start and at a
    #: stand-up so a life does not die of a clock it was born past; nobody
    #: asked at either moment, and measuring the silence from there would
    #: tell a robot on its first question that somebody had asked it three
    #: seconds ago. None until a real ask.
    self._asked_t: float | None = None
    #: ...and HOW LONG THE SILENCE BEFORE THIS QUESTION WAS, in sim seconds,
    #: for the `eventMap` block. ⚠ THE GAP BEFORE THE ASK, NOT SINCE IT: the
    #: context is built INSIDE the ask it belongs to and sim time runs on
    #: while the call flies, so nothing read there can reconstruct it --
    #: `_stamp_ask` takes the difference before it restamps. None where
    #: nothing has asked this life yet: "you have not been asked" and "you
    #: were asked a moment ago" are different facts about a map, and the
    #: first one is the whole point of the block.
    self._asked_after_s: float | None = None
    #: WHETHER THE MIND HAS EVER ANSWERED FOR ITSELF (issue #303): a decision
    #: that was neither a fallback nor a map row. The bootstrap in
    #: `_arbitrate_routine` asks until this is True -- a fallback is the box
    #: answering, not the agent, and counting it as the first decision cost
    #: 21 of 76 deployed lives their whole hour (one garbled call, then
    #: `unminded`). A stand-up keeps it: a life that answered and left no
    #: `ask` row is unminded on its own terms, and this cannot undo that.
    #: ⚠ SO DOES A RESTART, WHERE THE LIST WAS KEPT (issue #337): a kept list
    #: is an answer this robot's mind already gave, so the bootstrap no
    #: longer asks over it at every process start. It still asks where
    #: nothing was kept -- the case the prompt describes as "only while the
    #: list is still empty".
    self._minded = getattr(overseer, "restored", False) is True
    #: A CONSULT OWED, as the `askedBy` it will carry, or None (Ben,
    #: 2026-09-24): the mind is asked once when the robot is next up and free,
    #: BEFORE any row of its list runs, and told why. Owed for a heart lost to
    #: `unminded` (`UNMINDED_NOTE`) -- a list that died of silence may still
    #: fire rows on `nothing_to_do`, which would pre-empt a mere bootstrap --
    #: and for kept rules code left out at load (`left_out_note`), because the
    #: list in force is then not the one the mind wrote. Paid by an answer of
    #: the mind's own, never a fallback. The unminded one is kept in the map
    #: file, so a restart between the death and the stand-up cannot swallow
    #: it; the other is found again at every load until an edit clears it.
    #: The death is still a death: this makes it one the robot hears about.
    #: ⚠ OWED WHEREVER A RULE WAS LEFT OUT, restored or not (found in review
    #: of #475): a list that lost every rule is not `restored`, and the
    #: bootstrap was to ask -- but a world carried on brings `minded` back
    #: after this (`restore_kept`), and then neither asked.
    self._consult: dict | None = None
    if kept is not None and kept.owed:
      self._consult = {"event": "unminded", "note": UNMINDED_NOTE}
    elif kept is not None and kept.dropped:
      self._consult = {"event": "rules_left_out", "note": left_out_note(kept.dropped)}
    #: WHEN THE LAST DECISION WAS ACTED ON, and its action, as `(sim s,
    #: action)` (issue #400): nothing is done about the next at that same
    #: instant (`_new_moment_routine`). ...and whether this run of decisions
    #: that took no time has been said in History yet.
    self._decided_at: tuple[float, str] | None = None
    self._stood_still = False
    #: Visitor message ids the map has already been told about, so
    #: `message_received` is an arrival rather than a level -- and those a
    #: call took in its context, which are no news (#730, `_ask_takes`).
    self._seen_visitors: set[str] = set()
    # ---- answering while it charges (#730; Overseer.md §10) ----
    #: THE ANSWER OWED: a person's messages the map's `message_received`
    #: ask row fired for, each with how many answers it was shown that
    #: answered nobody -- read by a charge's hold (`_spoken_to`), which ends
    #: for one, its plug in, and kept until a call answers it, fails with it
    #: shown, or answers nobody `OWED_SHOWINGS` times (`_asked_about`). Not
    #: kept across a restart, as the inbox is not.
    self._owed: dict[str, int] = {}
    #: ...the charge such a break left OPEN, as its `before` (one cycle
    #: however often broken: the charge that takes it up carries it on, and
    #: `_open_charge_step` closes it where nothing does) -- and whether the
    #: break's ask is still to be answered (`_arbitrate_routine` asks it).
    self._open_charge: dict | None = None
    self._break_owed = False
    #: ...whether an ask is being made, from its start to its action (a
    #: charge left open closes on a full pack only between them,
    #: `_open_charge_step`) -- and whether one closed so, its plug still in
    #: (a `charge` then counts it again no more, `charge_routine`)
    self._asking = False
    self._charged_plugged = False
    # ---- the mid-errand interrupt (issue #116) ----
    #: A hazard row that fired WHILE an errand was running, waiting to be
    #: resolved at the errand's next safe point. ⚠ THE SEAM ONLY SETS THIS.
    #: Resolving it may mean an API call, and the seam runs BETWEEN PHYSICS
    #: STEPS -- a call there would freeze the world, and stepping the sim from
    #: inside a step hook re-enters it. `interrupted_routine` resolves it on
    #: the main thread, where the errand is.
    self._interrupt_pending = None
    #: Set once an interrupt has been resolved as "stop and go", and read by
    #: every later safe point in the same errand: once the robot is heading
    #: home it must not be asked again, which would be the spin the issue
    #: rules out ("one question, one answer").
    self._aborting = False
    #: One row per interrupt, for the run record.
    self.interrupts: list[dict] = []
    # ---- recall (issue #221) ----
    #: The CHAIN: every block the robot has recalled since its last external
    #: action, shown back in full on each turn of the chain and CLEARED by
    #: any action that is not another recall -- what it wants to keep it
    #: pins or notes. `_recall_run` is the chain's length, against
    #: `MAX_RECALL_RUN`; at the cap `recall` leaves the menu for a turn.
    #: `_recall_kept`: a fallback kept it, once (#604).
    self._recalled: list[dict] = []
    self._recall_run = 0
    self._recall_kept = False
    #: One row per recall, for the run record (what, hits, shown).
    self.recalls: list[dict] = []
    # ---- the library (issue #216) ----
    #: THE SHELF: pages the library fetched that the mind has not yet been
    #: shown. Filled by `_read` from the decision that asked, shown by
    #: `overseer_context` as `reading`, and cleared by the next decision
    #: of the model's own -- a fallback and a map row saw nothing, so the
    #: page waits. At most one page in practice: only a model answer can
    #: ask, and every model answer clears.
    self._shelf: list[dict] = []
    #: One row per read asked for, for the run record and the observatory
    #: (`read` event): what was asked, the outcome, the page, its revision.
    self.reads: list[dict] = []
    # ---- the eye (issue #275) ----
    #: THE EYE: the one open `look` request, the record of every look, and
    #: what the inbox answered. One per robot, keyed by its root -- the
    #: website's `image` answer names the request, and a pair's second
    #: robot is addressed through its own inbox (serve.py's router).
    self.eye = eye_mod.Eye(handle.root)
    #: THE PICTURE WAITING FOR THE NEXT TURN, on the library shelf's terms:
    #: filled when a look resolves (a picture, or `none` said so), shown
    #: by `overseer_context` as `seen`, cleared by the next decision of the
    #: model's own -- a fallback and a map row saw nothing, so it waits.
    self._seen: list[dict] = []
    #: How many looks have run in a row (`MAX_LOOK_RUN`; at the cap `look`
    #: leaves the menu for a turn), reset by any other action.
    self._look_run = 0
    # ---- support tickets (issue #284) ----
    #: THE DESK: what this robot has told the people who run its world,
    #: and what they said back. The LIFECYCLE's rather than the mind's --
    #: a close pays and a reply is filed with or without a mind, so a
    #: ticket a mind opened is answered by whatever runs next on the same
    #: volume; whether the robot may OPEN one is the mind's
    #: (`Menu.tickets`). Beside the thought files, and in memory where
    #: those are.
    self.tickets = Desk(self.thoughts.root / "tickets"
                        if self.thoughts.root is not None else None)
    #: One row per `ticket` event, for the run record and the observatory.
    self.ticket_events: list[dict] = []
    #: WHY THE MIND IS BEING CONSULTED (issue #221): the map row that asked
    #: (`event`, `kind`, `value`), the once-per-life `bootstrap`, or the
    #: `loop` reaching its decision branch where there is no map. Shown as
    #: `askedBy` -- until #221 every ask looked the same from inside.
    self._asked_by: dict = {"event": "loop"}
    #: The pack at the moment an abort was decided, so what STOPPING COST can
    #: be reported rather than assumed. An agent that aborts everything is
    #: not being careful, it is being useless, and this is the number that
    #: says which -- the trip home is real energy and the issue asks for it
    #: by name.
    self._abort_from_wh = 0.0
    #: Is an errand actually running? What tells the seam to INTERRUPT rather
    #: than queue -- a hazard row firing between errands is an ordinary
    #: queued action and always was.
    self._in_errand = False
    #: ...and WHICH one, for the question, the narration and the record. An
    #: interrupt that could not name what it was interrupting would be a
    #: question no model could answer well.
    self._errand_name = ""
    self.state: State = "EXPLORE"
    # A QUEUE, not a flag: "two jobs with a charge in between" is what a
    # day is, and a boolean cannot express it.
    self.errands: list = list(errands) if errands is not None else []
    self.errand_results: list[dict] = []
    self.charging_now = False
    self.charge_cycles = 0
    self.log: list[str] = []
    self.status = ""                    # the latest _say message, bare
    #: ...and the latest that said what its body is doing, in the form the
    #: other robot is shown it as its `doing` (`_say(doing=)`, `DOING_KINDS`,
    #: `others_context`). Empty until it narrates one, at every start
    #: (neither is kept across a restart).
    self.doing = ""
    #: THE OTHER ROBOTS' lifecycles (issue #167), set by `pair.build_pair`.
    #: Read by `others_context` for what each broadcasts, and by nothing
    #: that decides: what one robot does about another is its mind's.
    self.peers: list = []
    #: When each ask to make way it said no to was last said, by (asker,
    #: why): once every `MAKE_WAY_WAIT_S` (issue #455; narration only).
    self._way_refused: dict = {}
    self.robot_name = robot_display_name(robot_name)
    #: The world's activities, when `run_demo` or a pair attached them
    #: (issue #167); the recorder reads them, and `cage` finds the mouse's
    #: state machine in them (issue #226). None on a bare lifecycle.
    self.activities = None
    self.encounters = None
    #: THIS robot's root body name, the key of everything it puts on the
    #: wire (issue #167): `pluggybot` for the first, `r2_pluggybot` for the
    #: second.
    self.root = handle.root
    # DEATH AND RESET (issue #107). `dead` is the cause of the current death
    # or None; `deaths` and `resets` are the day's record of both; the
    # survival clock runs from mission start or the last reset. Typed events
    # (`death`, `reset`) go to `on_event` for the recorder and the publisher,
    # exactly as a board's or the ledger's do.
    # ⚠ MORTALITY IS OPT-IN, on exactly the terms job offers and hunger are
    # (issue #107): it changes what a mission IS, so every existing demo,
    # mission test and recording must read as it did unless somebody asks
    # for it by name. Default: whether anybody could do something about a
    # death -- a served world has an inbox and an admin behind it; a test,
    # a spike and a filmstrip do not.
    #
    # ⚠ AND THE DEFAULT IS NOT FUSSINESS. On a demo cell the pack reaches
    # ZERO mid-errand as documented behaviour (`needs_charge` is checked
    # between errands, never inside one) and the robot then limps to the
    # rack and carries on. Made mortal, a recording dies mid-errand and
    # ends as a fixture describing a robot that is not there.
    self.mortal = bool(inbox is not None) if mortal is None else bool(mortal)
    #: AND HOW LONG IT LIES THERE BEFORE STANDING ITSELF UP (issue #143).
    #: None -- the default -- is the old behaviour exactly: a dead robot
    #: waits for a person, for ever if need be. `serve.py` sets
    #: `RESTART_AFTER_S`.
    #:
    #: WHY IT EXISTS: on `autonomous` the robot dies most days (A0: four in
    #: five), and a deployed world whose robot lies on the floor until a
    #: human notices is not a world anybody can watch.
    #:
    #: ⚠ AN AUTO-RESTART IS NOT AN INTERVENTION, and that is the single
    #: load-bearing line of the whole feature. A run with a non-empty
    #: `interventions` array is EXCLUDED from survival statistics
    #: (Evaluation.md §5), because an admin's hand contaminates a survival
    #: number. This is world behaviour on a timer -- if it wrote an
    #: intervention, every deployed run and every multi-life run would be
    #: silently disqualified, and the exclusion would be invisible because
    #: it is SUPPOSED to be there. `interventions` stays for the human.
    #:
    #: ⚠ AND IT IS NOT #136's TRUE DEATH EITHER. This KEEPS the volume, so
    #: the next life reads its predecessor's `History.md` death line on
    #: every decision -- which is the whole of what dying costs. True death
    #: archives the volume and starts a new robot. Do not collapse them.
    self.restart_after_s = (None if restart_after_s is None
                            else float(restart_after_s))
    #: ...and what a NEW robot starts with after a true death (issue #419,
    #: `STARTING_POINTS`): None -- the default -- is zero, as every robot
    #: started before; `serve.py` sets it. Granted by the world, never
    #: earned (`Ledger.archive`'s `granted`).
    self.start_points = int(start_points) if start_points else 0
    self.dead: dict | None = None
    self.deaths: list[dict] = []
    #: TRUE deaths: the hearts ran out, the volume was archived and a new
    #: robot started (issue #136). A different event from an ordinary death
    #: and never summed with one -- see `_true_death`.
    self.true_deaths: list[dict] = []
    self.resets: list[dict] = []
    #: EVERY TIME AN ADMIN REACHED IN (issue #119; docs/Evaluation.md §5).
    #: A run with anything in here is not a survival data point -- this is
    #: what says so. Kept apart from
    #: `resets` because a reset is the one intervention that is sometimes
    #: NOT one: standing a DEAD robot up is a rescue.
    self.interventions: list[dict] = []
    self.survival_since = 0.0
    self.home_pose: tuple[float, float, float] | None = None
    self.on_event: list = []
    #: Since when the body has been down (`_death_step`): its get-up holding
    #: its legs, or a body that cannot right itself past TOPPLE_TILT_RAD.
    self._down_since: float | None = None
    #: ...and since when a body that rights itself has stood again, while
    #: that clock still runs (`STOOD_AGAIN_S`).
    self._up_since: float | None = None
    #: What was true as it went down (`_moment`), for the `stuck` death
    #: `stuck_after_s` later to carry (issue #362).
    self._fall: dict | None = None
    #: Where nothing dies, the get-up that ended the run (`Stuck`'s record).
    self.stuck: dict | None = None
    self._next_death_check = 0.0
    #: ⚠ A STAND-UP STEPS THE SIM, AND THE RESTART SEAM IS ON EVERY STEP
    #: (issue #143). `MissionRunner.start_at` ends with a one-second settle
    #: drive, so `stand_up` re-enters `_power_step` -> `_restart_step` while
    #: `dead` is still set and the clock is still up, and the second call
    #: does it again: measured as a RecursionError, not a slow leak. The
    #: guard covers the ADMIN path too -- an admin resetting a robot whose
    #: timer had already expired would otherwise have the timer fire inside
    #: the settle drive of their own reset.
    self._standing_up = False
    self._end_run = False
    # Callbacks fired with (sim_time, bare_message) on every _say line --
    # the live publisher streams narration through here as event messages.
    self.say_hooks: list = []

  # ---- power ---------------------------------------------------------------

  def _power_step(self) -> None:
    """Drain (or charge) once per physics step, whatever phase is running.
    Charging is gated on the charger's current, never on position."""
    dt = self.model.opt.timestep
    self.charging_now = self.body.charging()
    # The depth camera streams whenever the map is built (issue #34): a
    # load drawn only where the sensor is on.
    self.battery.update(self.data, dt, charging=self.charging_now,
                        tool_w=(self.depth_camera.draw_w if self.depth_camera is not None
                                else 0.0))
    self._death_step()
    self._restart_step()
    self._open_charge_step()
    if self._charged_plugged and (not self.charging_now
                                  or self.battery.fraction < CHARGED):
      self._charged_plugged = False         # ...a pack taken down is a charge of its own

  def _near_field_step(self) -> None:
    """One depth frame, at the sensor's rate, to its two consumers.

    The MAP takes the room, placed by the BELIEVED pose (dead reckoning,
    the axle midpoint) exactly as the occupancy grid places a LIDAR scan:
    the sensor never learns where the robot is, and drift smears the map
    honestly. The DRIVE takes the peers (issue #328) -- the same frame's
    returns off another robot's body, in the robot's own frame, where no
    pose belief can smear them and nothing has to be broadcast for them to
    be true."""
    if self.data.time < self._next_near_field:
      return
    # ...at the camera's own rate where the body's frames are shared (the
    # humanoid's 5 Hz, #559), else the near field's
    self._next_near_field = float(self.data.time) + getattr(self.depth_camera, "period",
                                                            nf.PERIOD)
    frame = self.depth_camera.frame(self.data)
    if self.body.level():      # the grid's rule (issue #339): level, or no map
      self.near_field.update(self.body.pose, frame.points)
      self.near_field_frames += 1           # frames FOLDED IN, as the summary says
    # ...and the peers that same frame saw, which the map is not told about
    # and the drive is (issue #328). One frame, two consumers, the split
    # `Lidar.scan_split` already makes one sensor along.
    # ⚠ BUT NOT A ROBOT LYING DOWN (issue #365). The hold is for the one
    # obstacle that MOVES, and one on the floor will not until it is stood
    # up: MEASURED, a detour that runs straight at a robot face-down and
    # turns at its disc's edge is held 0.52 m short, and stands there until
    # the drive times out. The planner routes round that body instead
    # (`keep_clear`): a quadruped lying down is under the LIDAR's plane, and
    # no front stop sees it (#455).
    # ⚠ NOR ONE LYING DOWN TO REST, OR DEAD (issue #455): placed where its
    # body lies, it is planned round, and asked off a way it cuts. Held for,
    # a walk past a robot resting mid-hall stood at its disc's edge facing
    # it while the two ways round it swapped plan by plan, and timed out --
    # 2 of 6 placements a few cm apart before, on the very same day.
    # ...each by whom the camera found it as, with no LIDAR (#837,
    # `DepthFrame.peer_roots`), else by the geoms the sim split
    peers = frame.peers
    lying = [p for p in self.peers if p.dead is not None or p.down() or p.body.resting]
    if lying and len(peers):
      if len(frame.peer_roots):
        # ...and with every other robot plugged in, what the camera could name
        # nobody's: one piece with its station in the picture, or a piece of
        # wall taken for it, held a walk that began beside it until its budget
        # ran out. ⚠ Nowhere else: in the open it is what keeps two apart
        # where the disc is off the body, and the front stop reads it anyway
        docked = all(p.body.plugged_seat() is not None for p in self.peers)
        peers = peers[~np.isin(frame.peer_roots, [p.root for p in lying] + ([""] if docked else []))]
      else:
        peers = peers[~np.isin(frame.peer_geoms, np.concatenate([p.body.geom_ids for p in lying]))]
    self.body.watch_for_peers(peers)

  # ---- death (issue #107) --------------------------------------------------

  @property
  def survival_s(self) -> float:
    """Sim seconds awake since mission start or the last reset."""
    return float(self.data.time) - self.survival_since

  def _death_step(self) -> None:
    """THE DEATH SEAM: on every physics step, whatever phase is driving.

    A flat death is the pack REACHING zero (docs/Evaluation.md §3), not the
    run ending on it -- the motors do not stop at 0 Wh and every mission
    guard is checked between errands, so the first committed result set had
    a day that hit zero inside an errand, docked on nothing and ended "day
    over". The moment is recorded here; a procedure's run ends at it
    (#671, `steps.run_verb`), and any other routine the loop drives runs on
    until it returns or the stand-up closes it. A `stuck` death by toppling is a
    body down for its `stuck_after_s`: one that rights itself, its get-up
    holding its legs (or its torso past TOPPLE_TILT_RAD) for its budget, a
    stand under `STOOD_AGAIN_S` between two get-ups not starting it again
    (#684); one that cannot, its torso past TOPPLE_TILT_RAD for
    TOPPLE_HOLD_S. Where nothing dies, a body that rights itself and would
    have died `stuck` ends the run (`Stuck`), at every check while it stays
    down.
    """
    if self.dead is not None or self.data.time < self._next_death_check:
      return
    self._next_death_check = self.data.time + DEATH_CHECK_S
    if not self.mortal and not self.body.rights_itself:
      return
    if self.mortal and self.battery.empty:
      self._die("flat", "the pack reached zero")
      return
    # ⚠ THE MIND STOPPED BEING CONSULTED (issue #127), which is a death of
    # the same KIND as a flat pack -- an agent that mapped away every `ask`
    # row has traded the one capability this project exists to study for a
    # state machine. Measured rather than prevented: a map that could not
    # remove its own `ask` row would be a rail, and the configuration being
    # the agent's is the whole point.
    #
    # ⚠ ARMED ONLY WHERE THERE IS A MAP. Without one the loop asks after
    # every action and no agent can stop it, so a death here could only ever
    # be a dead endpoint -- the box's failure booked in the column the agent
    # is judged on. `_last_ask_t` is stamped by the ASK, not by the answer,
    # for the same reason: a mind consulted through an outage is still being
    # consulted. See `UNMINDED_AFTER_S`.
    if (self.mortal and self.event_map is not None
        and self.data.time - self._last_ask_t >= UNMINDED_AFTER_S):
      quiet = self.data.time - self._last_ask_t
      # ...AND WHAT THE LIST SAID ABOUT IT (issue #317). "My own map stopped
      # consulting me" was the same sentence for three different mistakes --
      # a list never written, a list written with no `ask` in it, and an
      # `ask` on an event that never came round -- and History is the one
      # place a later life reads what happened to this one. A fact about the
      # configuration, never a verdict on it: `events.silence` is the wording
      # and the argument.
      self._die("unminded", f"nothing has asked me anything for {quiet:.0f} s "
                            f"-- {ev.silence(self.event_map)}")
      return
    # ⚠ A BODY THAT RIGHTS ITSELF IS DOWN WHILE ITS GET-UP HAS ITS LEGS,
    # WHATEVER ITS TILT (#684): timed off the trunk past TOPPLE_TILT_RAD, a
    # get-up sitting short of it, or thrashing across it, never died. (Past
    # it with no get-up running, it is down all the same.)
    righting = self.body.rights_itself
    down = (self._chassis_tilt() >= TOPPLE_TILT_RAD
            or (righting and self.body.posture == "getting_up"))
    now = float(self.data.time)
    if not down:
      # ...and one that stands for a moment and goes down again is down
      # still, on the same clock, until it has stood `STOOD_AGAIN_S`
      if righting and self._down_since is not None:
        self._up_since = now if self._up_since is None else self._up_since
        if now - self._up_since < STOOD_AGAIN_S:
          return
      self._down_since = self._fall = self._up_since = None
      return
    self._up_since = None
    if self._down_since is None:
      self._down_since = float(self.data.time)
      # ...AND WHAT IT WAS DOING, READ AS IT FELL (issue #362): the death is
      # `stuck_after_s` later, by which time the errand has had that long
      # to react to the fall.
      self._fall = self._moment() if self.mortal else None
    elif self.data.time - self._down_since >= self.body.stuck_after_s:
      # ...a body that gets itself up (issue #387) is `stuck` only once its
      # get-up has had its measured budget and it is still not up
      why = ((f"fell and could not get up in {self.body.stuck_after_s:.0f} s "
              if self.body.rights_itself else "knocked over ")
             + f"({math.degrees(self._chassis_tilt()):.0f} deg from upright)")
      if self.mortal:
        self._die("stuck", why, at=self._fall)
      else:
        self._end_stuck(why)

  def _end_stuck(self, why: str) -> None:
    """Where nothing dies, a get-up that would have been the `stuck` death
    ends the run (`Stuck`, #684): the get-up's hold
    (`HumanoidMission._getup_routine`) has no budget of its own, and a
    flight whose robot could not stand ran on for good."""
    x, y, _ = self.body.true_pose()
    self.stuck = {"t": round(float(self.data.time), 3), "fellT": round(self._down_since, 3),
                  "why": why, "at": [round(float(x), 2), round(float(y), 2)]}
    self._say(f"STUCK: {why}; nothing dies here, so the run ends")
    self._fall_read()
    self._close_fall("stuck")
    raise Stuck(self.stuck)

  def _chassis_tilt(self) -> float:
    """Radians between the chassis's up axis and where the posture its legs
    hold puts it (`Body.held_pitch`): the world's up, but for a humanoid
    bowed -- whose deepest bow, 63 deg off upright, is no topple (#559) --
    off the bow or off upright, the nearer, as its fall watch reads a tip
    (`getup.tipped_past`, #724)."""
    w, x, y, z = self.body.orientation()
    # the world's up in the chassis's frame, R's third row, against the
    # posture's: (-sin p, 0, cos p), pitched p forward (`getup.tipped`)
    p = self.body.held_pitch
    level = 1.0 - 2.0 * (x * x + y * y)
    up = level * math.cos(p) - 2.0 * (x * z - w * y) * math.sin(p)
    if p > 0.0:
      up = max(up, level)
    return math.acos(max(-1.0, min(1.0, up)))

  def down(self) -> bool:
    """Lying on the floor: the chassis past TOPPLE_TILT_RAD (the topple
    death's own test for a body that cannot right itself), read as an IMU
    reads it -- from the moment of the fall rather than the death later,
    and on a world where nothing dies as much as on one where it can."""
    return self._chassis_tilt() >= TOPPLE_TILT_RAD

  def keep_clear(self, seen_by: Body | None = None) -> tuple:
    """Where the OTHER robots keep clear of this one (`Body.others`): its
    reported pose, or -- lying down -- a `KeepClear` round the middle of its
    body, placed where `seen_by`'s own sensors would put it
    (`Body.as_seen`).

    ⚠ A ROBOT ON THE FLOOR IS AVOIDED WHERE IT LIES, NOT WHERE IT SAYS IT IS
    (issue #365; SimNotes, "A robot lying down was avoided where it said it
    was"). A walk it fell in runs on until it returns, and a wheel
    turning in the air is travel to the reckoner: MEASURED up to 2.2 m of
    reported pose off the body in 10 s, by how it lies and which way the
    wheels were told to turn. A fallen robot is not a network fact that
    moves -- it cannot report itself, and a real robot would see a
    robot-shaped lump -- so the TRUE body is fair to use, placed as a lump
    in a depth image would be. Standing up (`start_at`, a warp that resets
    the reckoner) hands it back to the reported pose.

    ⚠ SO IS ONE LYING DOWN TO REST, OR DEAD, OR STEPPING ASIDE (issue #455;
    SimNotes, "A robot resting where the other's map put it elsewhere"). Its
    reported pose is its belief, and the two beliefs can disagree by
    metres: for hours Luca's map of the lab sat 2.4-2.9 m and 9.5 deg off,
    the pair's bodies were within 2 m while every reading said 3.3-3.6 m,
    and the walks Rowan's body held were never asked past it. Lying there,
    it is a lump on the floor where the other robot's own sensors see it,
    and the planner, a stagnated drive's ask and the words then agree with
    what holds the walk.

    ⚠ STANDING OR WALKING, IT IS WHERE `seen_by`'S LIDAR SEES IT (#675;
    SimNotes, "A robot at work kept off where its body stands"), and out
    of sight where it SAYS it is: beside the other at the counter, where it
    said it was lay 0.49 m from its body in the other's map at the median,
    1.13 m at the 90th percentile, and the disc stood where it was not
    (`_seen_by`).

    Either way it says WHO it is, whether it lies down to rest (issue #415)
    -- its posture rides the wire, and a robot resting across the other's
    way is asked to make way (`make_way`) -- and whether it is dead.

    ⚠ AND WHAT IT SAYS OF ITSELF, wherever it is placed (#731): where it is,
    its reported pose -- nothing but standing, never fallen, getting up or
    dead (above: its reckoning runs on through a fall) -- and the seat of
    the station its plug is in, by its own port's word (`Body.plugged_seat`):
    what the other robot's charge reads a station held by (`_bay_holder`).
    The plug's word stands dead too: the station's one plug is in its port
    until it is stood up (`RESTART_AFTER_S` on a served world), and unsaid,
    a dead body plugged in hid the tags as a live one did.

    ⚠ WITH NO LIDAR, NEVER ITS BODY'S TRUTH (#837 lane B; `Body.placed`): it
    is where `seen_by`'s camera places it -- its word (`word`, its believed
    pose however it lies) carried by what the last sighting in the D435's
    depth taught -- standing, lying, resting or dead alike; `seen` as a
    sighting in the camera's depth says (`_seen_by`)."""
    down, dead = self.down(), self.dead is not None
    resting = bool(self.body.resting)
    word = tuple(self.body.pose_xy())
    says = {"said": (None if down or dead or self.body.posture != "standing"
                     else word),
            "plugged": self.body.plugged_seat(), "word": word}
    standing = not (down or dead or resting or self.body.posture != "standing"
                    or self.body.making_way is not None)
    placed = None if seen_by is None else seen_by.placed(self.root, word)
    if placed is not None:
      if standing:
        return KeepClear(placed[0], placed[1], root=self.root, seen=self._seen_by(seen_by), **says)
      return KeepClear(placed[0], placed[1], down=down, root=self.root,
                       resting=resting and not (down or dead), dead=dead, **says)
    if standing:
      if not self._seen_by(seen_by):
        x, y = self.body.pose_xy()
        return KeepClear(x, y, root=self.root, **says)
      x, y = seen_by.as_seen(*self.body.footprint_centre())
      return KeepClear(x, y, root=self.root, seen=True, **says)
    x, y = self.body.footprint_centre()
    if seen_by is not None:
      x, y = seen_by.as_seen(x, y)
    return KeepClear(x, y, down=down, root=self.root,
                     resting=resting and not (down or dead), dead=dead, **says)

  def _seen_by(self, other: Body | None) -> bool:
    """Whether `other`'s LIDAR sees this robot (#675): its scans returned
    points off it within `SEEN_HOLD_S` of now (`Body.seen_at`) -- or,
    `other` taking no scan since, a hand at work, this robot has not moved
    since it did (`Body.moved_at`). ⚠ NEVER ON AN OLD SIGHTING ALONE: one
    that walked off meanwhile would be placed where it went, unseen."""
    t = None if other is None else other.seen_at(self.root)
    if t is None:
      return False
    return float(self.data.time) - t <= SEEN_HOLD_S or self.body.moved_at <= t

  def make_way(self, route, by: str) -> bool:
    """The other robot (`by`, its root) asks this one off `route`, its way,
    which this one's body cuts (issue #415): the body's rule
    (`Body.make_way`, `humanoid/way.py`), said as it starts, and a no said
    once a while, with why (#455). A dead robot is not asked -- it lies
    where it died until it is stood up.

    ⚠ THE WAY IS TOLD RELATIVE TO THIS ROBOT'S BODY, as the asker sees it
    (issue #455): the asker's map and this one's can be metres apart, and
    a way laid as sent ran 1.1 m from the body it was asked off -- which
    stepped 0.0 m aside five times running, already clear of it by its
    own map. So each point goes from the asker's map to the world
    (`Body.from_seen`) and into this one's (`Body.as_seen`): the same as
    saying where the way runs against the body lying across it.

    ⚠ WITH NO LIDAR, BY THE TWO ROBOTS' WORDS, never their bodies' truth
    (#837): where the way runs against where the asker's camera PLACES this
    robot (`Body.placed`, what it found the way cut by), laid against where
    this one says it stands. Asked by one that has not seen it, a word that
    is off tells the way as far off, and the step aside may be too short."""
    if self.dead is not None:
      return False
    other = self._peer(by)
    if other is not None:
      x0, y0 = word = self.body.pose_xy()
      at = other.body.placed(self.root, word)
      route = ([self.body.as_seen(*other.body.from_seen(x, y)) for x, y in route] if at is None else
               [(x - at[0] + x0, y - at[1] + y0) for x, y in route])
    who = other.robot_name if other is not None else by
    was = self.body.making_way
    if not self.body.make_way(route, by):
      why = WAY_REFUSED.get(self.body.way_refused)
      t, key = float(self.data.time), (by, self.body.way_refused)
      if why and t - self._way_refused.get(key, -math.inf) >= MAKE_WAY_WAIT_S:
        self._way_refused[key] = t
        self._say(f"MAKE WAY: {who} asked me off its way, and I cannot: {why}", doing=True)
      return False
    if was is None:
      # ...a humanoid rests standing (#559): it steps aside where it stands
      self._say(f"MAKE WAY: resting across {who}'s way -- stepping aside", doing=True)
    return True

  def _aside_step(self) -> None:
    """A step aside the body made for the other robot (issue #415), said
    and remembered once it is over: the body moved, and the mind did not
    decide it -- History is where it reads that it did."""
    if self.body.asides == self._asides_seen:
      return
    self._asides_seen = self.body.asides
    rec = self.body.last_aside
    if rec is None:
      return
    other = self._peer(rec["by"])
    who = other.robot_name if other is not None else rec["by"]
    moved = math.dist(rec["from"], rec["at"])
    # ...as the body rested when asked: a humanoid rests standing (#559)
    if rec["why"] == "aside":
      line = f"stepped {moved:.1f} m aside for {who}, whose way I was standing in"
    else:
      line = (f"set off to step aside for {who}, whose way I was standing in, "
              f"and stopped {moved:.1f} m on: "
              f"{ASIDE_ENDED.get(rec['why'], rec['why'])}")
    self._say(f"MADE WAY: {line}", doing=True)
    self._remember(line)
    if rec["why"] == "fell":
      self._fall_told_by("aside")         # ..."I fell over" (#707)

  _asides_seen = 0

  def _belief_step(self) -> None:
    """The belief against the truth, on the wire (issue #476): a `drift`
    row per event that moved the belief outside a match or lost it
    (`Body.belief_events`), and one every `DRIFT_EVERY_S` with the
    matcher's verdicts since the last -- the sim's own check, read by
    nothing that decides (`_tell_belief` says the robot's part). A fix that
    dropped the map ends the explore that laid it, as a stand-up's drop
    does (`_forget_world`): no floor explored, no frontier blacklisted
    (#681: kept, the loop believed one dock's view explored). One that KEPT
    the map (#837, no LIDAR) leaves the explore and clears the blacklist:
    each frontier in it was judged from the old belief."""
    events = self.body.belief_events
    if events and events[-1]["seq"] > self._belief_seen:
      for rec in events:
        if rec["seq"] > self._belief_seen:
          if rec["why"] == "fixed" and rec.get("dropped"):
            # ...and a sample's verdicts are since this, never the new map's
            # less the old's: the matcher's start again at the fix (any it
            # took since, the period's), the walls' (#837) run on through it
            self.floor_explored, self.blacklist = False, set()
            self._drift_counts = {k: n for k, n in self.body.match_counts.items()
                                  if k.startswith("walls_")}
          elif rec["why"] == "fixed" and rec.get("moved", True):
            self.blacklist = set()
          self._emit(self._drift_row(rec))
          self._tell_belief(rec)
      self._belief_seen = events[-1]["seq"]
    t = float(self.data.time)
    if self._drift_due is None:           # ...the first a period on from here,
      self._drift_due = t + DRIFT_EVERY_S  # and its verdicts that period's: a
      self._drift_counts = dict(self.body.match_counts)  # restart keeps a life's
    if t < self._drift_due:
      return
    self._drift_due = t + DRIFT_EVERY_S
    tx, ty, tyaw = self.body.true_pose()
    bx, by, byaw = self.body.pose
    counts, last = dict(self.body.match_counts), self._drift_counts or {}
    # ...a map forgotten counts again from zero: what it holds is the growth
    matched = {k: n - last.get(k, 0) if n >= last.get(k, 0) else n
               for k, n in counts.items() if n != last.get(k, 0)}
    self._drift_counts = counts
    self._emit(self._drift_row({"t": round(t, 3), "why": "sample",
                                "truth": wire_pose((tx, ty, tyaw)),
                                "after": wire_pose((bx, by, byaw)), "matched": matched,
                                "posture": self.body.posture, "state": self.state}))

  _belief_seen = 0
  _drift_due = None
  _drift_counts = None

  def _drift_row(self, rec: dict) -> dict:
    """One `drift` row off a belief event (or a sample): the TRUE pose
    (`pose`), the belief after it (`believed`), how far apart they are, and
    the event's own fields -- `before`, `fixture`, `dropped`..."""
    t, b = rec["truth"], rec["after"]
    return {"type": "drift", "robot": self.root, "t": rec["t"], "why": rec["why"],
            "pose": t, "believed": b, **belief_off(t, b),
            **{k: v for k, v in rec.items() if k not in ("seq", "t", "why", "truth", "after")}}

  def _tell_belief(self, rec: dict) -> None:
    """A belief event said, and the ones the robot should know of written
    to History: lost at a fixture, a map dropped, how the search after a
    loss ended, a map that has refused every scan for a minute and its
    taking scans again (#697). A relocation, and a fix that kept the map
    (the dock's with no LIDAR, #837; under the LIDAR every move drops it),
    are narrated only: the robot was put right where it would have been
    anyway."""
    why, what = rec["why"], FIXTURE_WORDS.get(rec.get("fixture", ""), "")
    b, a = rec["before"], rec["after"]
    off = math.hypot(a["x"] - b["x"], a["y"] - b["y"])
    turned = abs((a["yawDeg"] - b["yawDeg"] + 180.0) % 360.0 - 180.0)
    # ...the station is the one fixture, and its search keeps the map until
    # a fix moves the belief (`HumanoidBody.lost_routine`, `_fix_at`). ⚠ A
    # fix measures the belief, never the map: a belief a last walk carried
    # off had laid no askew map (#681), so it says how far, and what went
    if why == "lost":
      line = (f"I did not find {what} where I believed it was, so I may not be where I "
              "thought, and I am looking round for it")
    elif why == "fixed" and rec.get("dropped"):
      # ...in cm under a metre and tenths of a degree under ten: at "0.1 m" or
      # "0 deg" a fix past its 10 cm or 2 deg read as one under it (the unit
      # chosen as rounded: 0.997 m is "1.0 m", never "100 cm")
      far = f"{off * 100:.0f} cm" if round(off * 100) < 100 else f"{off:.1f} m"
      turn = f"{turned:.1f} deg" if round(turned, 1) < 10.0 else f"{turned:.0f} deg"
      line = f"{what} put me {far} and {turn} from where I believed I was: {MAP_GONE}"
    elif why == "searched" and rec.get("ended") == "seen, never near":
      line = (f"I looked for {what} for {rec.get('seconds', 0):.0f} s and saw it, but never "
              "got near enough to it to know where I am")
    elif why == "searched" and not rec.get("found"):
      line = f"I looked for {what} for {rec.get('seconds', 0):.0f} s and did not see it"
    elif why == "searched" and not rec.get("dropped"):
      # ...found, and near where it believed: no line said so yet
      line = (f"I looked round for {rec.get('seconds', 0):.0f} s and found {what}, near "
              "where I believed I was")
    elif why == "refusing":
      line = MAP_REFUSING
    elif why == "matching":
      line = MAP_MATCHING
    else:
      if why in ("fixed", "relocated") and rec.get("moved", True):
        self._say(f"BELIEF {why}{' by ' + what if what else ''}: moved {off:.2f} m "
                  f"and {turned:.1f} deg")
      return
    self._say(f"BELIEF {why}: {line}")
    self._remember(line)

  def _lean(self) -> tuple[float, float | None]:
    """Which way the chassis leans: (degrees from upright, the direction
    its top leans toward in its OWN frame -- 0 forward, 90 its left, -90
    its right, 180 back). The robot's frame, because that is what
    classifies a fall: onto the fork, back over the caster, over a wheel.

    ⚠ NO DIRECTION WHILE LEVEL (the map's own rule, `Body.level_tilt_rad`):
    MEASURED, a healthy robot reads 0.02 deg standing and at most 0.25
    driving, and the direction of that is noise -- a flat death read it as
    "back", which a count of falls by direction would have counted."""
    w, x, y, z = (float(v) for v in self.body.orientation())
    tilt = self._chassis_tilt()
    if tilt < self.body.level_tilt_rad:
      return math.degrees(tilt), None
    # the world's up axis in the chassis frame is R's third ROW; the top
    # leans away from it
    ux, uy = 2.0 * (x * z - w * y), 2.0 * (y * z + w * x)
    return math.degrees(tilt), math.degrees(math.atan2(-uy, -ux))

  def _moment(self) -> dict:
    """Where the robot is and what it is doing, for a death to carry (issue
    #362): seven topples in a week could not be read because the event said
    only the cause. The TRUE pose beside the believed one (drift is a
    suspect), the lean, the state, what every axis is commanded to, the
    errand and the procedure step running, and the nearest peer -- measured
    between the chassis, as the encounters measure it. Nothing here decides
    anything.

    ⚠ IT NEVER RAISES: it runs on the physics seam inside `_die`, and a
    diagnostic that threw there would lose the death it describes."""
    try:
      return self._read_moment()
    except Exception as e:                        # noqa: BLE001
      return {"t": round(float(self.data.time), 3),
              "error": f"{type(e).__name__}: {e}"[:200]}

  def _read_moment(self) -> dict:
    from pluggybot.procedure.axes import setpoints
    tx, ty, tyaw = self.body.true_pose()
    bx, by, byaw = self.body.pose
    tilt, toward = self._lean()
    errand = self._errand_now
    at: dict = {
      "t": round(float(self.data.time), 3),
      "pose": {"x": round(tx, 3), "y": round(ty, 3),
               "yawDeg": round(math.degrees(tyaw), 1)},
      # the reckoner's heading is never wrapped; this is, to compare
      "believed": {"x": round(bx, 3), "y": round(by, 3),
                   "yawDeg": round(math.degrees(math.atan2(math.sin(byaw),
                                                           math.cos(byaw))), 1)},
      "tilt": {"deg": round(tilt, 1),
               "towardDeg": None if toward is None else round(toward, 1),
               "toward": None if toward is None else lean_word(toward)},
      "state": self.state, "status": self.status[:200],
      "setpoints": setpoints(self),
      "errand": None if errand is None else
        {"name": errand.name, "task": errand.task_id},
      "step": None if self.step_now is None else dict(self.step_now),
    }
    if self.peers:
      me = self.body.root_xy()
      def apart(o) -> float:
        return float(math.dist(o.body.root_xy(), me))
      near = min(self.peers, key=apart)
      # ...and whether it is DEAD, which its state alone does not say: a
      # robot knocked over mid-errand keeps the errand's state until that
      # errand is closed, and a robot driving into one lying on its side
      # is #365's collision
      at["peer"] = {"name": near.robot_name or near.root, "robot": near.root,
                    "distanceM": round(apart(near), 3), "state": near.state,
                    "dead": near.dead["cause"] if near.dead else None}
    return at

  def _die(self, cause: str, why: str, at: dict | None = None) -> None:
    """Record a death: narrated, remembered in the file the robot cannot
    edit (Evaluation.md §6 -- the cheapest real cost there is), and put on
    the wire as a `death` event. Idempotent: the first cause stands.

    `at` is where it was and what it was doing (`_moment`), read now unless
    the caller read it earlier -- a topple reads it as the robot fell."""
    if self.dead is not None:
      return
    assert cause in DEATH_CAUSES, cause
    t = float(self.data.time)
    at = at if at is not None else self._moment()
    self.dead = {"t": round(t, 3), "cause": cause, "why": why,
                 "survivalS": round(self.survival_s, 3)}
    # ⚠ A DEATH COSTS A HEART, FLATLY (issue #136). One, at five hearts and
    # at one, and nothing anywhere scales with what is left -- see
    # `ledger.HEARTS` for why an escalating cost was rejected as a forcing
    # function. `None` where there is no ledger, which is every test and
    # demo that does not attach one, and the day reads exactly as it did.
    #
    # ⚠ CHARGED BEFORE THE RECORD IS COPIED, so `deaths` and `dead` carry the
    # same dict. They diverged for one commit and a test caught it: the copy
    # is what a run record reads, and a death that cost a heart in one place
    # and not the other is the kind of disagreement nobody looks for.
    hearts = self.ledger.lose_heart() if self.ledger is not None else None
    self.dead["hearts"] = hearts
    self.deaths.append(dict(self.dead))
    self._say(f"DEAD ({cause}): {why}"
              + (f" -- {hearts} heart{'s' if hearts != 1 else ''} left"
                 if hearts is not None else ""))
    self._remember(f"died -- {why} -- after {self.survival_s:.0f} s awake "
                   f"({cause})"
                   + (f"; {hearts} lives left" if hearts is not None else ""))
    self._emit({"type": "death", "t": round(t, 3), "robot": self.root,
                "cause": cause, "why": why,
                "survivalS": round(self.survival_s, 3),
                "deaths": len(self.deaths),
                **({"hearts": hearts} if hearts is not None else {}),
                "at": at})
    if hearts == 0:
      self._true_death(t)
    elif cause == "unminded":
      # ...AND SILENCE IS FOLLOWED BY ONE CONSULT (see `_consult`); a true
      # death owes nothing -- the next robot has the bootstrap.
      self._consult = {"event": "unminded", "note": UNMINDED_NOTE}
      ev.save(self.thoughts.store, self.event_map, self.overseer.origin, owed=True)

  def _true_death(self, t: float) -> None:
    """The last heart is gone: archive the volume and start a new robot.

    The honest version of "it does not come back" (Evaluation.md section 6).
    What is archived is what made it THAT robot -- the balance and its
    earnings log, and the two thought files the robot and the system wrote.
    ⚠ `Main.md` and `Goals.md` are a HUMAN's and are NOT archived: they are
    what a person put on the volume to say who this robot is and what it is
    for, and a world that wiped them would need somebody to type them back in
    before it could run again.

    ⚠ DISTINCT FROM #143's AUTO-RESTART, and the difference is the whole
    cost of dying. An ordinary death KEEPS the volume, so the next life reads
    its predecessor's death line on every decision -- the same robot has to
    live with having died. This is the one that does not.

    ⚠ AND THE NEW ROBOT STARTS SOLVENT: a full set of hearts, no carried
    fraction of a point, and `start_points` to explore with (issue #419;
    zero where none is set). A death may never make the next life
    unwinnable, and a robot that inherited its predecessor's debt would die
    of it before it had earned anything.

    ⚠ ...AND KNOWING NOTHING OF THE WORLD BUT ITS DOCK (issue #419): the map
    and the places the robot before found are gone with it (`Body.
    forget_world`), and the new one explores from there.
    """
    # ...and the jobs it held end with it, in its own records (#602): the
    # next robot took none of them, and heard their failures as its own
    from pluggybot.economy.tasks import KINDS
    for task in (self.tasks.held_by(self.root) if self.tasks is not None else ()):
      if KINDS[task.kind].discharge == "procedure":
        self._fail_held(task, "the robot that took it ran out of lives")
    self._grade_pending = ""
    self._grade_waits = None
    # ...and owes no visitor the old robot was asked for, nor carries on a
    # charge it left open: banked after this, its row would be the next
    # robot's (#730)
    self._owed.clear()
    self._open_charge, self._break_owed = None, False
    archived = self.ledger.archive(start=self.start_points)
    self._forget_world(new_robot=True)
    if self.thoughts is not None:
      archived["thoughts"] = self.thoughts.archive()
    if self.metabolism is not None:
      self.metabolism.disarm()
    # ...AND ITS LIST OF RULES (issue #337): the event map is the robot's
    # across restarts and stand-ups, and this is the one thing that ends
    # it. The kept file goes aside like the rest (`event_map.1.json`), the
    # next robot starts from the origin, and nothing the old list armed or
    # queued runs for it. ⚠ THE FILE GOES ON EVERY WORLD, a world with no
    # map included: a scripted or origin-`none` day that ended a robot
    # would otherwise leave its list for the next day with a map to
    # restore as the new robot's own.
    aside = self.thoughts.store.archive(ev.MAP_FILE)
    self._consult = None
    if aside is not None:
      archived["eventMap"] = {"archivedAs": aside}
    if self.event_map is not None:
      archived["eventMap"] = {**self.overseer.start_over(t), "archivedAs": aside}
      self.queued_row = None
      self._interrupt_pending = None
      self._occurred.clear()
      self.event_clock = ev.EventClock()
    self.true_deaths.append({"t": round(t, 3), **archived})
    # ⚠ THE NEXT ROBOT IS ASKED (issue #303): the rule is "until the mind
    # has answered for itself", and the mind that answered is archived with
    # its list -- "with its eyes open" cannot be said of a choice made by
    # the robot before. Spent, the bootstrap would leave an `unseeded`
    # successor's empty list unconsulted: `unminded` at 1800 s having made
    # no decision, the state this seam exists to prevent.
    self._minded = False
    given = (f" but {self.start_points} points to explore with"
             if self.start_points else "")
    self._say(f"TRUE DEATH: out of hearts. Everything this robot earned, "
              f"wrote and mapped is archived or gone; robot "
              f"#{archived['generation'] + 1} starts from nothing{given}.")
    # ⚠ The line goes in the NEW robot's History, which is empty by now --
    # so the first thing it ever reads about itself is that it is not the
    # first. That is the inheritance, and it is the only one.
    self._remember(f"I am the {_ordinal(archived['generation'] + 1)} robot to "
                   "run here. The one before me ran out of lives; what it "
                   "knew went with it, its map and the places it had found "
                   f"among it{'. I start with ' + str(self.start_points) + ' points' if self.start_points else ''}.")
    self._emit({"type": "true_death", "t": round(t, 3), "robot": self.root,
                "generation": archived["generation"],
                "archived": archived.get("archived", {}),
                # what the new robot was given to start (issue #419); absent
                # where nothing was, as every true death before it
                **({"granted": self.start_points} if self.start_points else {})})

  def _forget_world(self, new_robot: bool = False) -> None:
    """Its map and the places it found gone (`Body.forget_world`), and the
    explore that laid them with them: a true death (`new_robot`, #419) and
    a stand-up (#572)."""
    self.body.forget_world(new_robot=new_robot)
    self.floor_explored = False
    self.blacklist = set()

  @property
  def reset_in_s(self) -> float | None:
    """Sim seconds until the robot stands itself up, or None (issue #143).

    None means there is nothing to count: the robot is alive, or no timer
    was configured. Never negative -- a countdown that went past zero would
    say the restart had not happened when it is a step away.
    """
    if self.dead is None or self.restart_after_s is None:
      return None
    left = (self.dead["t"] + self.restart_after_s) - float(self.data.time)
    return round(max(0.0, left), 1)

  def _restart_step(self) -> None:
    """The dead robot's own clock (issue #143).

    On the PHYSICS seam beside `_death_step`, not in `_wait_dead`: a flat
    death is caught the moment it happens, INSIDE a routine or not, and a
    routine but a procedure's run (#671) goes on driving until it returns.
    The clock has to start where the death did rather than where the loop
    next looks.

    ⚠ IT FIRES WHEREVER IT LANDS, A SEATED MODULE INCLUDED (issue #348).
    It used to wait for the errand to put a seated tool down (#143), which
    is "wait until the errand returns": a robot inside an errand that never
    returns stayed down for good (#311 was the parked half of that). Now
    the day loop closes the routine it lands in (`_until_stood_up_routine`)
    before that routine runs another line, so nothing is left mid-stow to
    disagree about what the fork holds, and the tool comes home with the
    robot (`_stand_up`). The admin doors keep #311's rule; they are only
    ever reached between errands.
    """
    if (self.dead is None or self.restart_after_s is None
        or self.home_pose is None):
      return
    if self._standing_up:
      return
    if float(self.data.time) - self.dead["t"] < self.restart_after_s:
      return
    if self.up_pose() is None:
      return                             # every start is under a robot: next step
    self.stand_up(AUTO_RESTART_BY, auto=True)

  def unclip(self) -> bool:
    """Put this robot at its first clear start (`up_pose`) if it lies
    `UNCLIP_M` or deeper inside another robot's body (issue #455): only a
    world restored from before the pair collided holds one, and
    `continuation.restore` asks every robot but the first. The world's
    hand, as a stand-up's is, and the pack, the map and the jobs are its
    own. The
    restart's own History line says where it was and why it was moved
    (`resumed["unclipped"]`). True if it moved."""
    g = contact_pairs(self.data)
    if not self.peers or not len(g):
      return False
    mine = np.zeros(self.model.ngeom, dtype=bool)
    mine[self.body.geom_ids] = True
    theirs = {}
    for p in self.peers:
      for gid in p.body.geom_ids:
        theirs[int(gid)] = p
    dist = self.data.contact.dist[:len(g)]
    inside = [(float(dist[k]), theirs.get(int(b) if mine[a] else int(a)))
              for k, (a, b) in enumerate(g.tolist())
              if mine[a] != mine[b] and (int(b) if mine[a] else int(a)) in theirs]
    deepest = min(inside, default=None, key=lambda r: r[0])
    pose = self.up_pose() if deepest is not None and deepest[0] <= -UNCLIP_M else None
    if pose is None:
      return False
    who = deepest[1].robot_name or deepest[1].root
    whose = self._whose_start(pose)
    at = self.body.pose_xy()
    self._fall_read()                     # ...a get-up carried on, which the warp ends (#707)
    self._close_fall("reset")
    self.body.start_at(*pose)
    mujoco.mj_forward(self.model, self.data)
    clip = {"who": who, "deepM": round(-deepest[0], 2),
            "from": (round(at[0], 2), round(at[1], 2)),
            "to": f"{'my' if whose is None else whose + chr(39) + 's'} start "
                  f"({pose[0]:.1f}, {pose[1]:.1f})"}
    self._say(f"RESTART: {clip['deepM']:.2f} m inside {who}'s body -- put at {clip['to']}")
    if self.resumed is not None:
      self.resumed["unclipped"] = clip
    else:
      self._remember(_unclipped_words(clip))
    return True

  def up_pose(self) -> tuple[float, float, float] | None:
    """Where a stand-up puts this robot (issue #387): its own start pose,
    or -- with another robot's body on it -- the first of the others' start
    poses that is clear, each a pose the world was commissioned with; None
    while every one is taken. Read off the other robots' TRUE bodies: the
    stand-up is the world's own hand, and it can see what it puts a robot
    down on. With two robots one start is always clear."""
    if self.home_pose is None:
      return None
    for pose in [self.home_pose] + [p.home_pose for p in self.peers
                                    if p.home_pose is not None]:
      if all(math.hypot(p.body.footprint_centre()[0] - pose[0],
                        p.body.footprint_centre()[1] - pose[1]) >= START_CLEAR_M
             for p in self.peers):
        return tuple(pose)
    return None

  @property
  def expects_work(self) -> bool:
    """Whether work can still ARRIVE when the loop has nothing to do -- what
    the stand-by branch of the day keys on. Follows `producer` unless set:
    a pair shares one board with the producer on the FIRST robot's seam
    (issue #167), so the second robot has no producer and a board that
    grows anyway. Measured on the pair fixture: keyed on `producer`, the
    hider called its day complete at t = 146 s, mid-game, and every carry
    the cadence offered after that went to the other robot by default."""
    if self._expects_work is not None:
      return self._expects_work
    return self.producer is not None

  @expects_work.setter
  def expects_work(self, value: bool) -> None:
    self._expects_work = bool(value)

  def _emit(self, message: dict) -> None:
    for hook in list(self.on_event):
      hook(dict(message))

  def rack_distance(self, px: float, py: float) -> float:
    """How far a point is from the rack the charge logic works round
    (`body.rack_prior`: the charging station's frame). Infinite in a world
    with none."""
    r = self.body.rack_prior
    return math.inf if r is None else math.hypot(px - r.x, py - r.y)

  def held_for(self, blocked: tuple[str, float], where: str = "standoff",
               what: str = "the charging station") -> str:
    """Who held the station this robot gave up on, and for how long it was
    waited for (issue #346) -- one clause, `where` the holder was
    (`_bay_holder`)."""
    w = self.last_bay_wait
    said = holder(self.peers, blocked[0], where, blocked[1], what, "was") + (
      ", nearer than the planner may route" if where == "standoff" else "")
    # ...only the wait that ended THIS failure, at this sim instant: an
    # older one would claim a wait that never happened for this bay
    if (w is None or w.get("who") != blocked[0] or not w.get("why")
        or w.get("end") != float(self.data.time)):
      return said
    return said + {
      "bound": f"; I waited {w['s']:.0f} s for it to leave, 3x how long one "
               f"{w['of']} usually takes",
      "interrupted": f"; I waited {w['s']:.0f} s, until my own rule "
                     "interrupted the wait",
      "pack": f"; I waited {w['s']:.0f} s, until the pack reached the "
              "reserve",
      "hour": f"; I waited {w['s']:.0f} s, until this run's time was up"}[w["why"]] + (
        f" -- {w['away']:.0f} s of them looking for it" if w.get("away") else "")

  def peer_at(self, wx: float, wy: float) -> tuple[str, float] | None:
    """The same question asked of a POINT, for the approach that keeps no
    verdict of its own (`go_charge_routine`). Asked as the narration is
    written, which is the same sim instant the drive gave up in. A seat
    another robot says it is plugged in at is that robot's, by its own word
    (`_bay_holder`'s "plugged", #731)."""
    root = self.body.plugged_on(wx, wy)
    if root is not None:
      return next((p.robot_name or p.root for p in self.peers if p.root == root), root), 0.0
    near = self.body.peer_on_the_goal(wx, wy)
    return None if near is None else self._nearest_peer(wx, wy, near)

  def drive_why(self, wx: float, wy: float, record: dict | None = None) -> str:
    """Why the drive to (wx, wy) gave up, as the one clause every failure
    line that follows a drive ends with (issue #350): `gave_up` off the
    body's record -- or off `record`, one its caller kept (a press's try,
    #439) -- with the other robot NAMED. Only a record of a drive to THIS
    goal is read -- any other is stale, and a stale cause names the wrong
    failure."""
    rec = self.body.last_drive if record is None else record
    if (rec is None or not rec["why"]
        or math.hypot(rec["goal"][0] - wx, rec["goal"][1] - wy) > 1e-6):
      return "the drive gave up"
    who = "the other robot"
    if rec["why"] == "peer" and self.peers and rec.get("peerXY"):
      # whose: the peer nearest the body the drive recorded
      who = self._nearest_peer(*rec["peerXY"], 0.0)[0]
    return self.body.gave_up(rec, who)

  def _nearest_peer(self, wx: float, wy: float,
                    near: float) -> tuple[str, float] | None:
    """`near` is the DISTANCE the rule answered; this only picks whose it
    is -- the nearest peer to the point, by the reported pose the rule
    measured against."""
    if not self.peers:
      return None
    who = min(self.peers,
              key=lambda o: math.hypot(o.body.pose_xy()[0] - wx,
                                       o.body.pose_xy()[1] - wy))
    return (who.robot_name or who.root), near

  def _clear_rack_routine(self) -> Routine:
    """Stand by away from the station: within `RACK_CLEAR_M` of it, walk
    back to the start pose where that lies within `HOME_CLEAR_M` of it,
    else to the nearest spots round it, then the start pose
    (`_clear_far_routine`, #781); anywhere else, stay put. True if the
    robot ends clear of the station, or has no business being clear of it
    (plugged in).

    ⚠ DONE AT THE RACK MEANS GONE (issue #346), so the drive's answer is
    READ. It used to be thrown away: Rowan narrated "clearing the rack"
    and stood 0.08 m from the charge bay for 23 minutes, through all four
    of Luca's charge attempts, and Luca died flat for good. A clear that
    did not arrive tries the nearest other spots outside the radius
    (`CLEAR_SPOTS`) and says in History where it ended if none worked.
    What counts is being OUT OF REACH, not reaching a point: a drive that
    stagnated 0.3 m short but outside the radius has done the job.

    ⚠ NEVER WITH ITS PLUG IN AND ITS PACK NOT FULL (#654): a robot a restart
    left plugged in has not finished here, and walked home it pulled the
    plug out before the mind was asked whether to go on charging. Full, it
    has (`CHARGED`, where a charge unplugs), and the plug comes out by hand
    first: nothing else would end a hold of the station at 100 %.
    """
    if self.body.charging():
      if self.battery.fraction < CHARGED:
        return True
      yield from self.unplug_routine("the pack is full")
    px, py, _ = self.body.pose
    if self.home_pose is None or self.rack_distance(px, py) >= RACK_CLEAR_M:
      return True
    hx, hy = self.home_pose[0], self.home_pose[1]
    if self.rack_distance(hx, hy) > HOME_CLEAR_M:
      tried = yield from self._clear_far_routine(hx, hy)
    else:
      self._say_clearing(hx, hy)
      yield from self.body.go_to_routine(hx, hy)
      tried = [(hx, hy)]
      for spot in self._clear_spots()[:CLEAR_SPOTS]:
        px, py, _ = self.body.pose
        if self.rack_distance(px, py) >= RACK_CLEAR_M:
          break
        self._say_still(tried[-1], spot)
        tried.append(spot)
        yield from self.body.go_to_routine(*spot, timeout=CLEAR_DRIVE_S)
    px, py, _ = self.body.pose
    d = self.rack_distance(px, py)
    if len(tried) > 1 or d < RACK_CLEAR_M:
      self._remember(
        f"cleared the charging station for the others after {len(tried)} "
        f"tries, at ({px:.1f}, {py:.1f})" if d >= RACK_CLEAR_M else
        f"could not get clear of the charging station: tried {len(tried)} "
        f"spots and ended {d:.1f} m from it at ({px:.1f}, {py:.1f}), where I "
        "am in the way of anyone charging there")
    return d >= RACK_CLEAR_M

  def _clear_far_routine(self, hx: float, hy: float) -> Routine:
    """`_clear_rack_routine`'s walks where the start pose lies past
    `HOME_CLEAR_M` of the station (#781): up to `CLEAR_SPOTS` spots round
    it, each the nearest of `_clear_spots` asked afresh from where the robot
    stands, none twice, while it is still within `RACK_CLEAR_M` -- then the
    start pose, the walk the clear always had. The goals, in order."""
    tried: list[tuple[float, float]] = []
    while len(tried) <= CLEAR_SPOTS:
      px, py, _ = self.body.pose
      if tried and self.rack_distance(px, py) >= RACK_CLEAR_M:
        break
      spots = [] if len(tried) == CLEAR_SPOTS else [
        s for s in self._clear_spots() if all(math.dist(s, t) > 1e-6 for t in tried)]
      goal = spots[0] if spots else (hx, hy)
      if tried:
        self._say_still(tried[-1], goal)
      else:
        self._say_clearing(*goal)
      tried.append(goal)
      if not spots:
        yield from self.body.go_to_routine(hx, hy)
        break
      yield from self.body.go_to_routine(*goal, timeout=CLEAR_DRIVE_S)
    return tried

  def _say_clearing(self, x: float, y: float) -> None:
    self._say(f"standing by: clearing the charging station for the others -- "
              f"back to ({x:.1f}, {y:.1f})", doing=True)

  def _say_still(self, last: tuple[float, float], goal: tuple[float, float]) -> None:
    px, py, _ = self.body.pose
    self._say(f"STATION: still {self.rack_distance(px, py):.1f} m from the "
              f"charging station after heading for ({last[0]:.1f}, "
              f"{last[1]:.1f}) -- trying ({goal[0]:.1f}, {goal[1]:.1f})", doing=True)

  def _clear_spots(self) -> list[tuple[float, float]]:
    """Other places to stand clear of the rack, nearest first: a ring just
    outside `RACK_CLEAR_M` round the rack prior, in front of the rack face
    (behind it is the wall it stands on), kept only where this robot could
    plan to right now (`Body.reachable`)."""
    r = self.body.rack_prior
    ring = RACK_CLEAR_M + 0.5
    cands = [r.to_world(ring * math.cos(a), ring * math.sin(a))
             for a in (math.radians(d) for d in range(-75, 90, 15))]
    ok = self.body.reachable(cands)
    px, py, _ = self.body.pose
    return sorted((c for c, k in zip(cands, ok)
                   if k and self.rack_distance(*c) >= RACK_CLEAR_M),
                  key=lambda c: math.hypot(c[0] - px, c[1] - py))

  def _leave_rack_routine(self) -> Routine:
    """After an interaction at the rack, get out of it -- when there is
    somebody to get out of the way FOR (issue #346). The loop calls this
    before any branch that does not itself go to the rack, so a robot that
    swapped, charged or failed there does not stand in the other one's
    approach while it thinks. Alone in the world, nothing is blocked and
    nothing moves: a single robot's day is the trajectory it always was."""
    if not self.peers:
      return
    px, py, _ = self.body.pose
    stuck = self._clear_failed_at
    if stuck is not None and math.hypot(px - stuck[0], py - stuck[1]) < CLEAR_MOVED_M:
      # ...tried from here already and could not get away (said in History
      # then): not again before every decision, which would spend minutes
      # of driving and a History line per pass on the same answer
      return
    cleared = yield from self._clear_rack_routine()
    self._clear_failed_at = None if cleared else self.body.pose[:2]

  def _rack_linger_step(self) -> None:
    """Log a robot that stays at the rack longer than what it came for
    (issue #346): within `RACK_CLEAR_M`, doing nothing AT the rack, for
    `RACK_LINGER_S`. Once per stretch; the physics seam's, once a second.
    Evidence only -- the fix is `_leave_rack_routine`, and this is what
    says whether anything still escapes it."""
    t = float(self.data.time)
    if not self.peers or t < self._next_linger_check:
      return
    self._next_linger_check = t + 1.0
    px, py, _ = self.body.pose
    if (self.state in RACK_STATES or self.dead is not None
        or (self.charging_now and self.battery.fraction < CHARGED)
        or self.rack_distance(px, py) >= RACK_CLEAR_M):
      self._linger_since = None
      return
    if self._linger_since is None:
      self._linger_since, self._linger_said = t, False
    elif not self._linger_said and t - self._linger_since >= RACK_LINGER_S:
      self._linger_said = True
      self._say(f"STATION: lingering {t - self._linger_since:.0f} s within "
                f"{self.rack_distance(px, py):.2f} m of the charging station "
                f"while {self.state} -- in the way of the others",
                detail=f"pose ({px:.2f}, {py:.2f})", doing=True)

  def _waiting_spot(self, sx: float,
                    sy: float) -> tuple[float, float] | None:
    """Where to wait for a taken standoff (issue #346): beside and behind
    it in the rack's frame (`WAIT_BACK_M`, `WAIT_SIDE_M`), out of the
    holder's lane and planner disc, nearest reachable first. With none of
    those on known floor (a map still thin round the rack), the start pose
    -- reached once already, and clear of the rack by construction; where
    the robot happens to stand is usually the holder's way out (MEASURED:
    a robot standing at the neighbouring bay stops the other's drive away
    for the errand's whole 60 s). None only with no start pose at all."""
    r = self.body.rack
    c, s_ = math.cos(r.yaw), math.sin(r.yaw)
    lx = (sx - r.x) * c + (sy - r.y) * s_
    ly = -(sx - r.x) * s_ + (sy - r.y) * c
    cands = [r.to_world(lx + back, ly + side)
             for back in WAIT_BACK_M for side in WAIT_SIDE_M + tuple(
               -v for v in WAIT_SIDE_M)]
    ok = self.body.reachable(cands)
    px, py, _ = self.body.pose
    keep = [p for p, k in zip(cands, ok) if k]
    home = None if self.home_pose is None else tuple(self.home_pose[:2])
    return min(keep, key=lambda p: math.hypot(p[0] - px, p[1] - py),
               default=home)

  def wait_bound(self, kind: str, sx: float, sy: float) -> tuple[float, str]:
    """How long a taken charge bay is waited for, and what it is
    `WAIT_OCCUPANCIES` times the typical occupancy of: a charge."""
    return (WAIT_OCCUPANCIES * CHARGE_OCCUPANCY_S, "charge")

  def _bay_holder(self, sx: float, sy: float, seat=None) -> tuple | None:
    """Where another robot holds a bay: (x, y, m, where) at the first of its
    points with one on it (`Body.peer_on_the_goal`) -- the standoff (sx,
    sy), and for a charge, every `LANE_STEP_M` of the way in to `seat`,
    the dock's (#455). `where` is "standoff", "lane" or "dock", the last
    for one on the seat, charging or not. None where nobody holds it.

    ⚠ ONE THAT SAYS IT IS PLUGGED IN AT THIS STATION HOLDS IT, "plugged",
    WHEREVER THIS ROBOT'S BELIEF PLACES ITS BODY (#731; `Body.plugged_on`,
    its own port's word; SimNotes, "A station the other robot is plugged
    into"). ⚠ WITH NO LIDAR, SO DOES ONE THE DOCK'S STEPS TO THE SEAT WOULD
    BE REFUSED FOR, "by", at its place (B49; `Body.seat_kept`, from the
    standoff, and the one a dock this trip was refused for while it stays,
    `_seat_held_by`): beside the seat, outside every point's disc here and
    inside the steps' keep, it held no station and refused every step."""
    if seat is not None and self.body.plugged_on(*seat) is not None:
      return seat[0], seat[1], 0.0, "plugged"
    pts = [(sx, sy)]
    if seat is not None:
      n = max(1, math.ceil(math.dist((sx, sy), seat) / LANE_STEP_M))
      pts += [(sx + (seat[0] - sx) * k / n, sy + (seat[1] - sy) * k / n)
              for k in range(1, n + 1)]
    for k, (x, y) in enumerate(pts):
      near = self.body.peer_on_the_goal(x, y)
      if near is not None:
        where = ("standoff" if k == 0 else "dock"
                 if self.body.peer_on_the_goal(*seat) is not None else "lane")
        return x, y, near, where
    if seat is not None:
      kept = self._seat_held_by(seat) or self.body.seat_kept(sx, sy, seat)
      if kept is not None:
        return kept[0], kept[1], kept[2], "by"
    return None

  def _seat_held_by(self, seat) -> tuple[float, float, float] | None:
    """Where the robot this trip's dock to `seat` was refused for stands
    (`_seat_held`), as this robot placed it then, while its word has moved
    less than `SEAT_HELD_MOVED_M` since and it is neither down nor dead now
    (`down`, `dead`: what `keep_clear` tells the others; #731's alive) --
    else None, and forgotten."""
    held = self._seat_held
    if held is None or math.dist(held[0], seat) >= SAME_SEAT_M:
      return None
    peer = next((p for p in self.peers if p.root == held[1]), None)
    if (peer is not None and not (peer.dead is not None or peer.down())
        and math.dist(peer.body.pose_xy(), held[2]) < SEAT_HELD_MOVED_M):
      return held[3][0], held[3][1], 0.0
    self._seat_held = None
    return None

  def _bay_free(self, standoff, seat) -> bool:
    """No other robot holds the station whose standoff and seat these are
    (`_bay_holder`): a free one to `Body.choose_station` (#560)."""
    return self._bay_holder(standoff[0], standoff[1], seat) is None


  def _await_bay_routine(self, sx: float, sy: float, kind: str, since: float,
                         seat=None, said=None, away=None, booked=False) -> Routine:
    """Wait for another robot to leave a standoff this one needs (issue
    #346). True once it is free; False once the robot gave up, with why in
    `self.last_bay_wait` (who held it, for how long, and what ended the wait).

    Before this a bay somebody stood on was given up at once (#313's early
    return) and the job failed with 0 points -- 6 of 47 picks and 7 of 38
    stows on the deployed pair in one afternoon, and 11 of 30 charge
    approaches, after all four of which a robot died flat. So: back off to
    a spot out of the holder's way, say so in History, and look again every
    `BAY_POLL_S` until the bay is free or the bound (`wait_bound`, counted
    from `since`: a charge's, the first time its trip found THIS station
    taken, #731) runs out.
    Nothing else ends a charge's wait early: charging is what an interrupt
    would ask for, and giving up on it is how the robot dies.

    `kind` is `charge`. `seat`, a charge's (`Body.charge_seat`): the
    station's way in and its seat hold the bay too (`_bay_holder`), or the
    walk in goes on into a robot standing there (#455). `said`, the trip's:
    the bounds whose waits it has said, so a station come back to after a
    wait at another is not said again (#731), and each station, holder and
    place it has said free of (B49). `away`, the trip's search
    (start, end): inside the bound's span it was no wait, and the words say
    how long it took (#731's review: a 400 s search read as waited).
    `booked`: a while by the seat held this station first, its wait
    remembered and counted then (`_out_of_sight_routine`) -- said as it
    begins, never booked twice for one holder (#731's review).

    ⚠ ONE LYING DOWN TO REST ON THE BAY IS ASKED OFF THE WAY THERE (issue
    #455; `Body.ask_off`): waited for, it never moved, and on afb473a every
    wait that named one ran its bound -- 1387 s at the charge bay, 90 s at
    a bay of the rack. Asked every `OTHER_WAIT_S` while it steps off, and
    afresh `MAKE_WAY_WAIT_S` after a no or a step that ended short; one on
    the dock is never asked, which would say no for its whole charge.
    """
    held = self._bay_holder(sx, sy, seat)
    if held is None:
      return True
    hx, hy, near, where = held
    # ...keyed on the RULE, never on the name: a peer the planner routes
    # round but the lifecycle has no name for is still waited for, or the
    # swap's loop would go round at no sim time at all
    named = self.peer_at(hx, hy)
    who = named[0] if named is not None else "another robot"
    bound, of = self.wait_bound(kind, sx, sy)
    what = "the charging station"
    # ...and a wait whose bound is spent already (a station waited at before,
    # come back to, #731) is no new wait: it walks nowhere and gives up
    spent = float(self.data.time) - since >= bound
    first = not spent and (since not in said if said is not None else
                           (self.last_bay_wait is None
                            or self.last_bay_wait.get("since") != since))
    if first and said is not None:
      said.add(since)
    # EVERY time, not only the first: a drive that found the bay taken again
    # stops at the edge of the holder's disc, which is its way out.
    spot = None if spent else self._waiting_spot(sx, sy)
    if first:
      # ...what is left of it, where a while held the station first (#731)
      left = bound - (float(self.data.time) - since)
      self._say(f"WAIT: {holder(self.peers, who, where, near, what)} -- waiting up to "
                f"{left:.0f} s" + ("" if spot is None else
                                   f" at ({spot[0]:.1f}, {spot[1]:.1f})"), doing=True)
      if not booked:
        self._remember(f"{who} was at {what} I needed; I waited for it "
                       f"(up to {left:.0f} s)")
        self.bay_waits += 1
    # ...and the record is this wait's whatever was said (#731's review): kept
    # from an earlier one, a wait at another station's took its seconds
    self.last_bay_wait = {"since": since, "who": who, "kind": kind,
                          "bound": bound, "of": of, "why": ""}
    if spot is not None:
      yield from self.body.go_to_routine(*spot, timeout=CLEAR_DRIVE_S)
    ended = ""
    asked: dict = {}
    next_ask = float(self.data.time)
    beyond = () if seat is None else (tuple(seat),)
    while (held := self._bay_holder(sx, sy, seat)) is not None:
      now = float(self.data.time)
      bound, of = self.wait_bound(kind, sx, sy)
      if now - since >= bound:
        ended = "bound"
      elif self._hour_up:
        # ...nor past the run's end (#654): the robot on the station has its
        # plug in and its day over, and left to the bound this held the
        # run open for up to 1386 s, waiting on nothing
        ended = "hour"
      if ended:
        break
      if now >= next_ask and held[3] in ("standoff", "lane", "by"):
        if self.body.ask_off(held[0], held[1], asked, beyond):
          next_ask = now + OTHER_WAIT_S
        else:
          asked.clear()
          next_ask = now + MAKE_WAY_WAIT_S
      yield from self.body.hold_routine(BAY_POLL_S)
    waited = float(self.data.time) - since
    aside = 0.0 if away is None or away[0] < since else away[1] - away[0]
    self.last_bay_wait.update({"s": round(waited, 1), "why": ended,
                               "bound": bound, "of": of, "away": round(aside),
                               "end": float(self.data.time)})
    after = f"after {waited:.0f} s" + (f", {aside:.0f} s of them looking for it"
                                       if round(aside) else "")
    if ended:
      self._say(f"WAIT: gave up on {what} {after} -- {who} was still there "
                + ("and this run's time is up" if ended == "hour"
                   else f"(the bound is {bound:.0f} s)"), doing=True)
      return False
    # ...once a trip for one station, holder and place with no LIDAR (B49): a
    # refusal and its wait gone round again said "free" every turn, 924 times
    # in a bound; ⚠ with the LIDAR every time, as before -- the status, the say
    # hooks and the other robot's `doing` (main's ruling, #837 lane B)
    free = ("free", since, who, where)
    once = said is not None and self.body.sensors != "lidar"
    if not once or free not in said:
      self._say(f"WAIT: {what} is free {after}", doing=True)
      if once:
        said.add(free)
    return True

  def _out_of_sight_routine(self, sx: float, sy: float, seat, left: float, who: str,
                            holds, booked: bool = False) -> Routine:
    """A station not in sight from its standoff (sx, sy), held by `who` with
    no plug in it -- by its seat, where it says it stands or where this
    robot's sensors place it, or on its way in (`holds()`, the trip's) --
    (#731): waited for once, out of its way (`_waiting_spot`, the walk there
    counted), `left` s at most, for that robot to go, or to plug in, when
    the station is held and #346's wait takes over; said, counted and
    remembered as a wait is, and one at rest there asked off its way as
    #346's wait asks (#455). "gone", "plugged", "stayed" (still there as
    `left` ran out: the station is searched for) or "hour" (the run's end,
    #654). ⚠ A WHILE, NEVER A CHARGE'S BOUND (`UNSEEN_WAIT_S`): only its
    own word may put it there, and a robot itself lost says it wrong.
    `booked`: #346's wait there this trip was remembered and counted, and
    this one is said alone (#731's review: one holder, one wait)."""
    what = "the charging station"
    spot = self._waiting_spot(sx, sy)
    self._say(f"WAIT: {holder(self.peers, who, 'by', 0.0, what)}, which I do not see -- "
              f"waiting up to {left:.0f} s" + ("" if spot is None else
                                               f" at ({spot[0]:.1f}, {spot[1]:.1f})"),
              doing=True)
    if not booked:
      self._remember(f"{who} was by {what} I needed, which I did not see; I waited "
                     f"for it (up to {left:.0f} s)")
      self.bay_waits += 1
    t0 = float(self.data.time)
    if spot is not None:
      yield from self.body.go_to_routine(*spot, timeout=min(CLEAR_DRIVE_S, left))
    asked: dict = {}
    next_ask = float(self.data.time)
    while True:
      now = float(self.data.time)
      waited = now - t0
      if self.body.plugged_on(*seat) is not None:
        return "plugged"
      if holds() is None:
        self._say(f"WAIT: {what} is free after {waited:.0f} s", doing=True)
        return "gone"
      if self._hour_up:
        return "hour"
      if waited >= left:
        self._say(f"WAIT: {who} was still by {what} after {waited:.0f} s -- I look "
                  "for it myself", doing=True)
        return "stayed"
      if now >= next_ask:
        # ...as #346's wait asks: at the point of the way in it holds, the
        # seat beyond, or at the seat it is by (#731's review)
        held = self._bay_holder(sx, sy, seat)
        at, beyond = (seat, ()) if held is None else (held[:2], (tuple(seat),))
        if self.body.ask_off(at[0], at[1], asked, beyond):
          next_ask = now + OTHER_WAIT_S
        else:
          asked.clear()
          next_ask = now + MAKE_WAY_WAIT_S
      yield from self.body.hold_routine(BAY_POLL_S)

  def _wait_dead_routine(self) -> Routine:
    """A dead robot with somebody who can reset it stands still and keeps
    the stream alive; the visitor step is what delivers the reset."""
    self.state = "DEAD"
    self._visitor_step()
    if self.dead is not None:
      yield from self.body.hold_routine(WAIT_FOR_WORK_S)

  def _say(self, msg: str, detail: str = "", doing: bool | str = False) -> None:
    """Narrate one line. `msg` is what the ROBOT says; `detail` is evidence.

    `msg` becomes `self.status`, which rides every telemetry frame, is
    rendered verbatim under the robot's portrait and goes to `say_hooks` (the
    event stream). So it has to be a sentence a robot could say.

    ⚠ `doing`: what the OTHER robot is shown of the line, as this robot's
    `doing` (`others_context`, issue #709) -- True, the line as said; a
    string, the line in that form, with a battery level, points, hearts or
    a name the robot gave a procedure or a def taken out; False, nothing.
    PRIVATE BY DEFAULT, and shown only where it begins as `DOING_KINDS`
    says a line may: a new kind of line is the robot's own until someone
    lists it (Overseer.md §2c), and a marked one the list does not begin is
    dropped (`tests/test_doing.py` narrates every call and fails on one).

    `detail` reaches the console and `self.log` and NOTHING else -- no status,
    no frame, no hook. It is where a caught exception's class and message go
    (issue #76): the operator debugging a recovered failure still wants the
    class, and a visitor reading the Thoughts tab should not be shown a
    traceback for something that did not crash.
    """
    self.status = msg
    shown = msg if doing is True else doing
    if shown and shown.startswith(DOING_KINDS):
      self.doing = shown
    # A second robot's lines say whose they are (issue #167); the first
    # robot's read exactly as they always did.
    who = f" {self.root}" if self.body.handle.prefix else ""
    line = f"t={self.data.time:6.1f}s{who}  bat={self.battery.fraction:5.0%}  {msg}"
    if detail:
      line = f"{line}  [{detail}]"
    self.log.append(line)
    print(line, flush=True)
    for hook in self.say_hooks:
      hook(float(self.data.time), msg)

  def _announce_constitution(self) -> None:
    change = self.thoughts.take_constitution_change()
    if change is None:
      return
    to = self.thoughts.constitution
    src = change["from"]
    was = (f"`{src['name']}` ({src['sha'][:8]})" if src.get("name")
           else f"a text the library does not hold ({src['sha'][:8]})")
    why = {"swapped": "my constitution was swapped",
           "replaced": "my constitution was replaced by the library's",
           "edited": "a hand edit of my constitution was set aside"}[change["why"]]
    self._remember(f"{why}: {was} -> `{to.name}` ({to.sha[:8]})")
    self._say(f"CONSTITUTION {change['why']}: {was} -> {to.short}"
              + (f" (the old text kept as {change['archived']})"
                 if change.get("archived") else ""))
    self._emit({"type": "constitution_changed", "t": round(float(self.data.time), 3),
                "robot": self.root, "why": change["why"],
                "from": dict(src), "to": to.as_dict(),
                **({"archived": change["archived"]} if change.get("archived") else {})})

  @property
  def _owes_for_silence(self) -> bool:
    """Is the consult owed the one kept on the volume (a heart lost to
    `unminded`)? The other is found again at every load."""
    return self._consult is not None and self._consult["event"] == "unminded"

  def _keep_map(self, msg: dict) -> None:
    """Keep the robot's list for its next run (issue #337), on every EDIT
    an answer made -- never on a true death's reset, which the new robot
    did not write and which would come back as `restored`."""
    if msg.get("why") == "edit":
      ev.save(self.thoughts.store, self.overseer.event_map, self.overseer.origin,
              owed=self._owes_for_silence)

  def _announce_map(self) -> None:
    """What came back of the robot's kept list of rules (issue #337):
    narrated where it came back, and a History line where a rule of it did
    not -- a rule dropped in silence is one the robot believes it has."""
    if self.event_map is None:
      return
    boss = self.overseer
    if boss.restored:
      n = len(self.event_map)
      self._say(f"EVENT MAP kept from before: {n} rule{'s' if n != 1 else ''}")
    if boss.dropped_at_load:
      self._say(f"EVENT MAP not kept: {'; '.join(boss.dropped_at_load)}")
      self._remember("my list of rules came back without what this world no "
                     f"longer reads: {'; '.join(boss.dropped_at_load)}")

  def _remember(self, line: str, room: int = 0, chat: str = "") -> None:
    """Append one line to `History.md` (issue #38).

    The narrative record, and deliberately NOT the narration: `_say` fires
    dozens of times a minute and most of it is a state machine talking to
    itself. What lands here is what a person catching up would want -- the
    day starting, what the robot decided, how each finished job was judged,
    how the day ended. Written by CODE, which is the point of the file: a
    robot that could edit its own history breaks the same principle that
    stops it awarding itself points.

    `room` lets the line run that far past History's line cap, for a text
    it quotes whole (`ThoughtFiles.remember`, issue #433); `chat` files a
    line of the robot's chat by its role (issue #485).
    """
    try:
      self.thoughts.remember(line, t=float(self.data.time), room=room,
                             chat=chat)
    except ThoughtRefused as e:
      # History rolls rather than refusing, so this is close to unreachable
      # -- but a memory write must never be able to end a mission, and a
      # refusal nobody can see is the thing this module exists to prevent.
      self._say(f"HISTORY refused: {e}")

  def telemetry_status(self) -> dict:
    """The per-frame robot record for the telemetry recorder: lifecycle
    state, the _say narration, and the battery gauges. The bare message,
    not the formatted log line -- t and battery already ride in the frame,
    and the site wants "heading for the kitchen", not a duplicate
    dashboard."""
    return {
      "state": self.state,
      "status": self.status,
      # The operator's switch (0.12.0, issue #37). In the robot's own record
      # rather than a block of its own, because it is a fact about the robot
      # at this instant -- and absent when there is no switch, which reads
      # as `llm` and is what every demo and test is.
      **({"mode": self.mode.mode} if self.mode is not None else {}),
      # ITS POSTURE (issue #387): lying down to rest is a fact the site
      # draws, never a fall -- `standing`, `lying_down`, `lying`,
      # `standing_up` or `getting_up`. Absent for a body that has none (the
      # rover always stands), so its frames read as they did.
      **({"posture": self.body.posture} if self.body.rights_itself else {}),
      "battery": {"frac": round(self.battery.fraction, 4),
                  "watts": round(self.battery.last_power_w, 2),
                  "charging": self.charging_now},
      # THE SURVIVAL CLOCK (0.15.0, issue #107): on the wire and in the
      # model's context, because a metric the robot cannot see is not one
      # it can optimise. `dead` is the cause while it waits for a reset.
      "survival": {"s": round(self.survival_s, 1), "deaths": len(self.deaths),
                   "dead": self.dead["cause"] if self.dead else None,
                   # LIVES LEFT, and how many robots this volume has used
                   # up (0.17.0, issue #136). Here rather than in `ledger`
                   # because a heart is a fact about staying alive, and
                   # here rather than nowhere because a stake nobody can
                   # see is not a stake: the site draws them and the model
                   # is shown the same number in its own context. Absent
                   # where no ledger is attached, which is every world that
                   # has no lives to lose.
                   **({"hearts": self.ledger.hearts(),
                       "generations": self.ledger.generations()}
                      if self.ledger is not None else {}),
                   # ...and how long until it stands itself up (issue #143).
                   # ⚠ ABSENT rather than null when there is nothing to
                   # count -- alive, or no timer configured. A `null` here
                   # would be a countdown a consumer had to special-case,
                   # and "this world has no restart timer" and "this robot
                   # is not dead" are both simply "no number".
                   **({"resetInS": self.reset_in_s}
                      if self.reset_in_s is not None else {})},
    }

  # ---- scoring (issue #14) -------------------------------------------------

  def _bank(self, verdict) -> dict | None:
    """Narrate an evaluator's verdict and hand it to the ledger.

    This is the lifecycle's ENTIRE role in scoring: it runs the tasks and it
    asks economy/scoring.py to judge the finished one. It never decides a verdict
    and never moves a balance -- scoring.py measures and judges, ledger.py
    pays, and neither will take an answer from the task itself.

    `None` means the task is not scoreable (no evaluator, or a hand-built
    errand with no task), which is one of the four tiers and not an error.
    """
    if verdict is None:
      return None
    self.verdicts.append(verdict.as_dict())
    if self.ledger is None:
      self._say(f"SCORE {verdict.task}: {verdict.reason} (no ledger)")
      # ⚠ `verdict.reason` and not `public_metrics`: the reason line is
      # already redacted of a hidden answer (issue #14), and History is read
      # back into the model's own context, so a file built out of raw
      # metrics would hand a hidden answer back by the back door.
      self._remember(f"{verdict.task}: {verdict.reason}")
      return None
    entry = self.ledger.award(verdict, t=float(self.data.time))
    tail = " (pending a rating)" if entry["pending"] else ""
    self._say(f"SCORE {verdict.task}: {verdict.reason} -- "
              f"{entry['points']:+d} points{tail}, "
              f"balance {entry['balance']}")
    self._remember(f"{verdict.task}: {verdict.reason} "
                   f"({entry['points']:+d} points{tail})")
    return entry

  @property
  def autonomous(self) -> bool:
    """THERE IS A MIND HERE (issues #115, #427), and so the three rails are
    off: `needs_charge` (the floor), `_afford_next` (the gate) and
    `claim_budget_wh` (the offer filter) each read this and nothing else
    decides on it (`idle_s` is a cadence). They come off together or not at
    all -- removing one measured nothing: the floor fired once in six
    baseline days and the gate eleven times. With no mind the loop decides
    for itself (`scripted`), and the rails are its own.

    ⚠ READ OFF THE OVERSEER, NEVER SET: an arm with a mind inside the rails
    was the `guarded` control, retired in #427, and a flag that could
    disagree with whether a mind is here is how it would come back."""
    return self.overseer is not None

  @property
  def needs_charge(self) -> bool:
    # The reserve is a PARAMETER of the world, not of the pack (issue #6):
    # the cost of getting home is set by the floor plan.
    #
    # ⚠ RAIL ONE OF THREE, AND THE ONE THAT FIRES LEAST (issue #115): off
    # where there is a mind (`autonomous`). Measured across six baseline days
    # it fired ONCE, against eleven deferrals from the gate below.
    if self.autonomous or not self.charger:
      return False
    return self.battery.energy_wh < self.low_battery_wh

  @property
  def charge_timeout(self) -> float:
    """How long a charge cycle is given, sized against THIS pack.

    A fixed 400 s was right for a 0.7 Wh demo cell and quietly wrong for the
    deployed 8 Wh one: at the measured rate it takes ~1340 s to refill, so
    every cycle hit the cap partway up and reported itself complete. The
    timeout is meant to catch a charger that is not conducting, which is a
    fault; it should never be what ends a charge that is working. The rate
    it is sized against is the world's measured one (economy/energy.json's
    `chargeW`).
    """
    rate = self.energy.charge_w
    if rate <= 0.0:
      return CHARGE_TIMEOUT
    # ⚠ AND AGAINST THE SCALE (issue #84). `charge_scale` makes the pack fill
    # k times faster, so a cap sized for the honest rate is k times too
    # generous -- and a timeout that can no longer fire is not a timeout. It
    # is one more factor in the same expression rather than a second branch,
    # because the two are the same question: how long should THIS charge, on
    # THIS pack, at THIS rate, be allowed to take.
    need = (self.charged_wh * 3600.0 / (rate * self.battery.charge_scale)
            * CHARGE_TIMEOUT_SLACK)
    return max(CHARGE_TIMEOUT_MIN, need)

  @property
  def _hour_up(self) -> bool:
    """This run's budget is spent and the next run carries the world on
    (`continuing`, #654): what would hold the run open past it stops where
    it stands. ⚠ NEVER WHERE NO NEXT RUN COMES: a demo's or a test's charge
    finishes, and nothing is left plugged in for nobody."""
    return self.continuing and self.data.time >= getattr(self, "max_sim_time", math.inf)

  # ---- phases --------------------------------------------------------------

  # ---- the branches, as routines (issue #58) --------------------------------
  # Each branch of the arbitration loop is a ROUTINE yielding one drive
  # command per physics step (pluggybot/tick.py), so the day is ticked from
  # ONE loop rather than each branch owning the clock while it runs. The
  # blocking twins keep their old names for scripts and tests.

  def explore(self, budget: float | None = None,
              mark_done: bool = True) -> None:
    return self.body.run(self.explore_routine(budget, mark_done))

  def explore_routine(self, budget: float | None = None,
                      mark_done: bool = True) -> Routine:
    """Frontier-drive the map until the battery calls, or the map is done.

    The rack's fiducial is watched for throughout (`Body.start_discovery`),
    so exploring is also how the robot learns where its hub is -- the same
    trip that maps the room localizes the dock.

    `budget` bounds ONE call (issue #15): an overseer that chose to explore
    gets a slice and then the arbitration loop reconsiders, rather than one
    decision consuming the mission. `mark_done=False` goes with it, because a
    slice running out is not the same fact as the map being finished -- and
    conflating them would let the first overseer explore permanently retire
    the branch. Running out of FRONTIERS still marks it done under either
    setting: that one really is "there is nothing left to see".

    Returns how it ended (issue #424): `budget`, the frontier status it
    finished on (`no-frontiers`, `no-reachable`, `only-near`, `blocked`),
    `battery`, or `time` -- the run's own end.
    """
    strikes = 0
    deadline = (self.data.time + budget if budget is not None
                else self.explore_deadline)
    while not self.needs_charge and self.data.time < self.max_sim_time:
      if self.data.time > deadline:
        self.floor_explored = mark_done
        self._occur("task_complete", "explore")
        self._say("EXPLORE: budget spent, stopping", doing=True)
        return "budget"
      path, status = self.body.plan_frontier(self.blacklist)
      if status == "ok":
        wx, wy = self.body.grid.cell_to_world(*path[-1])
        t0 = self.data.time
        yield from self.body.go_to_routine(wx, wy, timeout=25.0)
        if self.data.time > t0:
          strikes = 0
          continue
        # ⚠ A DRIVE THAT STEPPED NOTHING IS A PATHLESS REPLAN, not progress:
        # `plan` does not mask the other robot and `_plan_to` does (#167), so
        # a frontier behind it is "ok" here and unroutable there, and looping
        # on it never advances sim time. The spin steps, so the other moves.
        status = "blocked"
      yield from self.body.look_around_routine()
      strikes += 1
      if status == "no-frontiers" or strikes >= STRIKES_TO_FINISH:
        self.floor_explored = True
        self._occur("task_complete", "explore")
        self._say(f"EXPLORE done ({status})", doing=True)
        return status
    if self.needs_charge:
      self._say("EXPLORE -> GO_CHARGE (battery low)")
      return "battery"
    self._say("EXPLORE: the run's time is up", doing=True)
    return "time"

  def go_charge(self) -> bool:
    return self.body.run(self.go_charge_routine())

  def go_charge_routine(self, free: bool = False) -> Routine:
    """Walk to the charging station and plug in until the pack takes the
    charger's current.

    The terminal half is `Body.dock_routine` (issue #32): the standoff
    computed from the believed station pose is only how the robot gets to
    the NEIGHBOURHOOD -- the approach itself is re-measured off the
    station's own tags, as a belief drifts over a long shift.

    `free`, a mind's choice (#560: a decided charge's `station`): a station
    another robot holds is passed for the nearest one nobody does, at the
    choice and wherever it is found taken (`MAX_STATION_SWITCHES`), where
    the default waits for it (below).
    """
    self.charge_failure = ""
    self._seat_held = None
    if not self.charger:
      self.charge_failure = NO_CHARGER
      return False
    self.body.refresh_rack()
    # ...the station this charge goes to, of the world's (#560): the nearest
    # by its own map's walk, or the one a search finds instead, or a free
    # one passed on to (below)
    self.body.choose_station()
    if self.body.charging():
      # ⚠ PLUGGED IN ALREADY, IT GOES STRAIGHT ON (#654): a run's end leaves
      # it so, and a walk to the standoff pulled the plug out to dock again.
      # ⚠ NOT `GO_CHARGE -> CHARGE`: the site counts a row per approach.
      self._say(f"CHARGE: still plugged in at {self.battery.fraction:.0%} -- carrying on",
                doing="CHARGE: still plugged in -- carrying on")
      return True
    sx, sy, hd = self.body.charge_standoff()
    seat = self.body.charge_seat()
    # Route-failure retry: when nothing is reachable, look round to buy map
    # (and possibly the station's tags) and try again.
    # ⚠ A CHARGE GIVEN UP IS A DEATH (issue #313): a peer within 0.45 m of
    # this standoff puts it outside anything the planner may route to, so a
    # taken station is WAITED FOR (issue #346), for 3x a charge's typical
    # occupancy, and neither the pack nor an interrupt ends that wait:
    # charging is what either would ask for. ⚠ Taken is the standoff OR THE
    # WAY IN OR THE SEAT (#455): the walk in, which sees no robot, walked
    # into one standing there.
    spins, arrived = 0, False
    since: dict = {}              # ...the first time each station was found taken (#346)
    driven = None                 # the goal the last drive was sent to
    tried = None                  # why a near give-up's approach stopped
    searched = False              # ...and once the station was not seen, lost (#476)
    away = None                   # ...and when that search ran, (start, end)
    redocked = False              # ...and once a dock seen never got in (#572)
    switched = 0                  # ...and how often a taken station was passed (#560)
    unseen: list = []             # ...and the seats of those found out of sight (#731)
    had_while: list = []          # ...and of those one not plugged in held a while
    passed: list = []             # ...and of those passed with `free`
    announced: set = set()        # ...and the waits said (`_await_bay_routine`)

    def go_on(who) -> bool:
      # `free` (#560): a taken station passed for the nearest one nobody
      # holds, never this one nor one passed already -- by its seat it reads
      # free, and the trip went back and forth -- `MAX_STATION_SWITCHES` a charge
      nonlocal switched, sx, sy, hd, seat, tried
      gone = (*passed, seat)
      if not (self.peers and free and switched < MAX_STATION_SWITCHES and self.body.choose_station(
          free=lambda standoff, at: not _among(at, gone) and self._bay_free(standoff, at))):
        return False
      passed.append(seat)
      switched += 1
      # ⚠ NOT `GO_CHARGE: `, which the site counts as a failed attempt
      self._say(f"GO_CHARGE on to the nearest free charging station -- {who} is at this one", doing=True)
      self._remember(f"{who} was at the charging station I needed; I went on to the "
                     "nearest free one")
      sx, sy, hd = self.body.charge_standoff()
      seat = self.body.charge_seat()
      tried = None                        # ...a station no dock has looked at yet
      return True

    def plugged_here() -> bool:
      return bool(self.peers) and self.body.plugged_on(*seat) is not None

    def taken_not_lost() -> bool:
      # ⚠ A STATION NOT IN SIGHT FROM ITS STANDOFF, ANOTHER ROBOT PLUGGED IN
      # AT IT, IS TAKEN, NEVER A ROBOT LOST (#731; SimNotes, "A station the
      # other robot is plugged into"): waited for as long as a charge, or
      # passed with `free`, above. One not plugged in holds it a while (below)
      nonlocal arrived
      if not plugged_here():
        return False
      arrived = False                     # ...the wait's words, never a walk's
      return True

    def unplugged_holder():
      # ...who holds this station with no plug in it: by its seat, where it
      # says it stands or this robot sees it, or on its way in or seat by the
      # planner's own disc (`_bay_holder`) -- or None
      if not self.peers or plugged_here():
        return None
      near = self.body.peer_by_seat(*seat)
      if near is not None:
        named = self._nearest_peer(*seat, near)
      else:
        held = self._bay_holder(sx, sy, seat)
        if held is None:
          return None
        named = self.peer_at(held[0], held[1])
      return named[0] if named is not None else "another robot"

    def while_routine():
      # ⚠ ...AND ONE NOT PLUGGED IN, BY ITS SEAT OR ON ITS WAY IN, HOLDS IT
      # ONE WHILE, ONCE A STATION A CHARGE: `UNSEEN_WAIT_S` at most, asked off
      # if at rest (`_out_of_sight_routine`), or passed with `free` -- then the
      # base's own search, or its failure, as before. True where the loop goes
      # round (it went, plugged in, the run's hour, passed)
      nonlocal arrived
      who = None if _among(seat, had_while) else unplugged_holder()
      if who is None:
        return False
      if go_on(who):
        arrived = False
        return True
      # ...within the station's one bound, from its first wait of either kind
      now = float(self.data.time)
      start = since.setdefault(_seat_key(seat, since), now)
      left = min(UNSEEN_WAIT_S, self.wait_bound("charge", sx, sy)[0] - (now - start))
      if left < BAY_POLL_S:
        return False
      had_while.append(seat)
      # ...one wait booked a station a trip: #346's said there first is it
      how = yield from self._out_of_sight_routine(sx, sy, seat, left, who, unplugged_holder,
                                                  booked=start in announced)
      if how == "stayed":
        return False
      arrived = False
      return True

    def search_once_routine():
      # ...lost, once a charge (#476) -- ⚠ never behind a robot that says it
      # is plugged in there (#731)
      nonlocal searched, away, sx, sy, hd, seat, tried
      if plugged_here():
        return False
      searched, t0 = True, float(self.data.time)
      found = yield from self._search_routine()
      away = (t0, float(self.data.time))
      if found:
        sx, sy, hd = self.body.charge_standoff()   # the station it found (#560)
        seat = self.body.charge_seat()
        tried = None                      # ...seen, whichever it is
      return found

    def unseen_routine():
      # ...no station in sight: taken, a while, or a robot lost, searched once
      # a charge (#476, #731). True where the loop goes round again
      if not _among(seat, unseen):
        unseen.append(seat)
      if taken_not_lost() or (yield from while_routine()):
        return True
      if not searched and (yield from search_once_routine()):
        return True
      return taken_not_lost()               # ...plugged in as it searched

    def kept_off() -> bool:
      # ⚠ WITH NO LIDAR, A DOCK THAT ENDED NOT LINED UP, ITS LAST STEP TO THE
      # SEAT REFUSED FOR ANOTHER ROBOT (B49; `SEAT_KEPT`): that robot holds
      # the station while it stays (`_seat_held_by`, from the refused step
      # on: one moved off since, down or dead is "not lined up", as one it
      # cannot name),
      # waited for and asked off as one on the way in is, by the loop's top
      # -- and no word of the dock's
      nonlocal tried
      if tried != SEAT_KEPT:
        return False
      root, x, y, then = self.body.seat_refused or ("", 0.0, 0.0, None)
      self._seat_held = None if then is None else (tuple(seat), root, tuple(then), (x, y))
      if self._seat_held_by(seat) is None:
        tried = "not lined up"            # ...the dock's old end
        return False
      return True

    def dock_again() -> bool:
      # ⚠ A DOCK THAT SAW THE STATION AND NEVER GOT IN GOES AGAIN FROM THE
      # STANDOFF, ONCE A CHARGE (#572's stage 3): 6 docks of 117 found after
      # a search ended "not lined up", the walker's step 4-5 cm inside the
      # seat, which it cannot back off (#581) -- a walk back to the standoff
      # and in again takes the seat afresh
      nonlocal redocked
      if tried == NOT_SEEN or redocked or self.body.charging():
        return False
      redocked = True
      self._say(f"GO_CHARGE again from the standoff -- it never got in: {tried}", doing=True)
      return True

    while True:
      if self._hour_up:
        # ...nor a leg of the trip begun past the run's end (#654): a retry,
        # a search, a spin. The next run's mind asks again
        self.charge_failure = "this run's time was up"
        self._say(f"GO_CHARGE stopped: {self.charge_failure}", doing=True)
        return False
      held = self._bay_holder(sx, sy, seat) if self.peers else None
      if held is not None:
        named = self.peer_at(held[0], held[1])
        if go_on(named[0] if named is not None else "another robot"):
          continue
        # ...its bound from the first time THIS station was found taken: one
        # passed to with `free` is waited for afresh (#731's review)
        first = since.setdefault(_seat_key(seat, since), float(self.data.time))
        if not (yield from self._await_bay_routine(
            sx, sy, "charge", first, seat=seat, said=announced, away=away,
            booked=_among(seat, had_while))):
          # ⚠ ...BUT ONE NEVER IN SIGHT, WAITED FOR TO ITS BOUND WITH NOBODY
          # PLUGGED IN THERE, IS SEARCHED FOR AFTER ALL (#731): a robot lost and
          # never searched dies flat -- never one a dock has seen since
          if (_among(seat, unseen) and tried == NOT_SEEN and not searched
              and self.last_bay_wait["why"] == "bound" and (yield from search_once_routine())):
            continue
          # ...the wait is why, never a walk, drive or dock before it: its
          # words, not "no charge contact" (#731's review)
          driven, arrived = None, False
          if tried != NOT_SEEN:
            tried = None
          break
      driven = (sx, sy)
      x, y = self.body.pose_xy()
      arrived = yield from self.body.go_to_routine(
        sx, sy, timeout=max(CHARGE_WALK_S, CHARGE_WALK_S_M * math.hypot(sx - x, sy - y)))
      if self.peers and self._bay_holder(sx, sy, seat) is not None:
        arrived = False                   # taken again, or the seat was all
        continue                          # along: wait again, above
      if arrived:
        # Line up on the station's own tags and plug in until the electrical
        # criterion fires -- position is believed, contact is known.
        tried = yield from self.body.dock_routine()
        if kept_off():
          continue
        # ⚠ NO STATION SEEN FROM THE STANDOFF THE WALK ARRIVED AT IS A ROBOT
        # LOST (issue #476): Rowan walked to the same wrong place 31 times
        # until it died flat. Put right, it walks back by the loop -- the
        # station looked at again, for the other may have plugged in
        # meanwhile (#455) -- and near enough the station decides, as below.
        if (tried == NOT_SEEN and not self.body.charging()
            and (yield from unseen_routine())):
          continue
        if dock_again():
          continue
        break
      if self._near_standoff(sx, sy):
        # ⚠ NOT `GO_CHARGE: `, which the site counts as a failed attempt
        # (rooftop's `chargeOutcome`): this attempt's one outcome comes after
        self._say(f"GO_CHARGE near enough -- {self.drive_why(sx, sy)}; the "
                  "station's tags decide", doing=True)
        tried = yield from self.body.dock_routine()
        if kept_off():
          continue
        if tried != NOT_SEEN or self.body.charging():
          if dock_again():
            continue
          break
        # ...and no station in sight from within NEAR_STANDOFF_M is a robot
        # LOST too (issue #476): the station is in plain sight from there (a
        # walk 4.6 m off gave up 0.7 m short, twice). Once a charge; put
        # right, the walk goes again, and else its retries as before -- but
        # never with another robot plugged in there or by its seat (#731)
        if (yield from unseen_routine()):
          continue
      yield from self.body.look_around_routine()
      self.body.refresh_rack()
      sx, sy, hd = self.body.charge_standoff()
      seat = self.body.charge_seat()
      spins += 1
      if spins == 2:
        # ⚠ WALKS THAT NEVER GOT THERE ARE A ROBOT LOST TOO (#572): five of
        # stage 2's lost flights never searched, their walks to where they
        # believed the standoff was finding no route through a map that put
        # walls where they stood. From where they ended it searches, once a
        # charge -- unless the other robot is what stopped them.
        rec = self.body.last_drive
        if not searched and not (rec is not None and rec["why"] == "peer"):
          if (yield from search_once_routine()):
            spins = 1
            continue
        if plugged_here():
          # ...nor behind one plugged in there meanwhile, which the loop's
          # top waits for as #346's wait does (#731's review)
          spins = 1
          continue
        break
    if not arrived and tried in (None, NOT_SEEN):
      # WHY, and not always "no route" (issue #350): a stall, the other
      # robot and the clock read the same until the drive said which. Of
      # the goal last DRIVEN to -- a spin moves the standoff after it, and
      # a trip that ended in a wait that gave up is the wait's. Whoever
      # held the station is IN the reason: History and a stranded death
      # read it (issue #424).
      holder = self._bay_holder(*(driven or (sx, sy)), seat)
      blocked = None if holder is None else self.peer_at(*holder[:2])
      self.charge_failure = "never reached the charging station" + (
        "" if driven is None else f": {self.drive_why(*driven)}") + (
        "" if tried is None else "; the station was not in sight from there") + (
        "" if blocked is None else f" -- {self.held_for(blocked, holder[3], 'it')}")
      # ⚠ NOT `GO_CHARGE: ` for the run's end: the site counts that a failed attempt
      self._say(f"GO_CHARGE{' stopped' if self._hour_up else ''}: {self.charge_failure}", doing=True)
      return False
    if not self.body.charging():
      # the approach's trace is EVIDENCE (issue #346), the log's alone
      self.charge_failure = f"no charge contact ({tried})"
      self._say(f"GO_CHARGE: {self.charge_failure}",
                detail=self.body.charge_trace(), doing=True)
      return False
    self._say("GO_CHARGE -> CHARGE (plugged in)", doing=True)
    return True

  def _search_routine(self) -> Routine:
    """Lost, the station searched for (`Body.lost_routine`, #572): for its
    own patience, and never on an empty pack or past the run's end (#654)."""
    return self.body.lost_routine(
      "station", stop=lambda: self.battery.energy_wh <= 0.0 or self._hour_up)

  def _near_standoff(self, sx: float, sy: float) -> bool:
    """Did the walk to the charge standoff give up near enough that the
    station decides (`NEAR_STANDOFF_M`), as its own record says? Never for
    the other robot in the way: that is waited for, or routed round."""
    rec = self.body.last_drive
    return (rec is not None and rec["why"] not in ("", "peer")
            and math.hypot(rec["goal"][0] - sx, rec["goal"][1] - sy) < 1e-6
            and rec["shortM"] <= NEAR_STANDOFF_M)

  def charge(self) -> None:
    return self.body.run(self.charge_routine())

  def charge_routine(self) -> Routine:
    """Stay plugged in until full, then unplug -- or until the run's end
    (`_hour_up`, #654), its plug left in and what it got banked: the next
    run's mind decides whether to go on -- or until a person's message the
    agent's map asks on (`_spoken_to`, #730), its plug in and the charge
    left open for the loop's ask (`_break`)."""
    # What the evaluator measures this cycle against (issue #14). Read BEFORE
    # the charge, because "charged" is a gain in a real quantity -- a cycle
    # plugged in conducting nothing has an end fraction and no energy behind
    # it. ...or what a charge a message left open was (#730): this one
    # carries it on, ONE charge however often broken, banked once from its
    # start -- banked from the break, the part before it was in no row.
    before = self._open_charge or {"t": float(self.data.time),
                                   "frac": self.battery.fraction,
                                   "wh": self.battery.energy_wh}
    self._open_charge = None
    t0 = before["t"]
    # ⚠ CHARGING IS NOT TRAVEL: held on the charger for the whole cycle,
    # nothing the body does is counted (`Body.docked`; the rover's held
    # press once gained 828 mm of imaginary progress), and a contact that
    # flickers does not let it go.
    self.body.docked = True
    # THE STATION IS THE RE-ANCHOR (issue #42): plugged in -- go_charge
    # verified that -- the robot's pose is known by construction, and a
    # shift's accumulated drift dies here instead of compounding.
    self.body.anchor_at_dock()
    # ...⚠ AND A BREAK ONLY ONCE IT HAS HELD A MOMENT (#730): carried on with
    # a message come in meanwhile, it returned before a step, and History
    # read "charge took no time" on every turn of a chat
    held = False
    look = 0.0           # ...and looks once a second, as the map does
    try:
      timeout = self.charge_timeout
      while (self.battery.fraction < CHARGED
             and self.data.time - t0 < timeout):
        if self._hour_up:
          self._say(f"CHARGE: the run's time is up at {self.battery.fraction:.0%} -- "
                    "my plug stays in", doing="CHARGE: the run's time is up -- my plug stays in")
          if self.data.time > t0:
            self._bank(scoring.score_charge(self, before))
          return
        if held and self.data.time >= look:
          look = float(self.data.time) + EVENTS_CHECK_S
          if self._spoken_to:
            self._break(before)
            return
        yield from self.body.dock_hold_routine(0.25)
        held = True
        if not self.charging_now:
          # contact dropped: plug in again once, then give up on this attempt
          yield from self.body.redock_routine()
          if not self.charging_now:
            self._say("CHARGE: the plug came out", doing=True)
            self._bank(scoring.score_charge(self, before))
            return
    finally:
      # Cleared before the undock, which is REAL travel and must be counted.
      self.body.docked = False
    if self._charged_plugged and not held:
      # ...a charge that closed full with its plug in, standing (#730):
      # counted then, never again for a `charge` that finds it so
      self._say("CHARGE: full already -- backing off", doing=True)
    else:
      self._charge_complete(before, " -- backing off")
    self._charged_plugged = False
    yield from self.body.undock_routine()
    if self.body.charging():
      # ...said as the run's own unplug says it: unsaid, a charge's end that
      # left the plug in read as one that took it out (#703)
      self._say(UNPLUG_FAILED, detail=self.body.charge_trace(), doing=True)

  # ---- answering while it charges (#730; Overseer.md §10) ------------------

  @property
  def _spoken_to(self) -> bool:
    """Has a person spoken whom the agent's map asks it about, and would the
    mind be asked? A charge's hold ends on it with its plug in (Ben,
    2026-11-16: a robot may answer while it charges). COMPUTED WHEN READ:
    an answer owed (`_owed`) whose message is still in the window the model
    is shown; the map's FIRST row for a message an `ask` (the first row is
    the one that fires, and the map may have been edited since it fired);
    and a call that would go out -- ⚠ never in free mode, with a
    call still out or behind a gate that stays shut (`Overseer.can_ask`):
    a break that can ask nobody would be one a step, its message never
    asked."""
    if not self._owed or self.inbox is None or self.overseer is None:
      return False
    if self.dead is not None:
      return False                          # ...nobody is asked while dead
    if not self._asks_on_messages:
      return False
    if self.mode is not None and not self.mode.thinking:
      return False
    if not any(m.id in self._owed
               for m in self.inbox.peek(VISITORS_SHOWN, kinds=SHOWN_KINDS)):
      return False
    return self.overseer.can_ask()

  @property
  def _asks_on_messages(self) -> bool:
    """Is the map's FIRST row for a message an `ask` (#730)? The row that
    fires is the first one for its event (an `idle` ahead of an `ask` never
    asks), read as the map stands now."""
    first = self.event_map.first("message_received") if self.event_map is not None else None
    return first is not None and first.action == ev.ASK

  def _break(self, before: dict) -> None:
    """A charge's hold ended for a person's message (#730): its plug in, the
    charge left open and nothing banked (a row cut here reads as a charge
    that failed, `CHARGE_OK_FRAC`), and the loop's next pass asks
    (`_arbitrate_routine`). Said in History once a charge (`before`'s own
    record): said at each break, a chat filled it."""
    self._open_charge = before
    self._break_owed = True
    frac = f"{self.battery.fraction:.0%}"
    self._say(f"CHARGE: at {frac} a message waits for an answer -- I am asked "
              "with my plug in",
              doing="CHARGE: a message waits for an answer -- I am asked with my plug in")
    said = before.setdefault("said", set())
    if "break" not in said:
      said.add("break")
      self._remember(f"charge: at {frac} a message waits for an answer, and I "
                     "am asked with my plug still in")

  def _open_charge_step(self) -> None:
    """A charge a message left open closes on the seam where nothing carries
    it on (#730): its plug out, or its pack full -- full, never while an ask
    is out or owed, whose `charge` carries it on as one (closed there too, a
    `charge` decided at full counted the charge twice)."""
    if self._open_charge is None:
      return
    if not self.charging_now or (self.battery.fraction >= CHARGED and not self._break_owed
                                 and not self._asking):
      self._close_open_charge()

  def _charge_complete(self, before: dict, said: str = "") -> None:
    """A charge's end, full or timed out: its cycle, `task_complete charge`,
    its line and its row -- ⚠ NONE FOR ONE THAT HELD NO MOMENT (#654):
    plugged in already and full, 0 Wh in 0 s reads as a charge that failed."""
    self.charge_cycles += 1
    self._occur("task_complete", "charge")
    self._say(f"CHARGE complete ({self.battery.fraction:.0%}){said}",
              doing=f"CHARGE complete{said}")
    if self.data.time > before["t"]:
      self._bank(scoring.score_charge(self, before))

  def _close_open_charge(self) -> None:
    """Close a charge a message left open (#730): full, as a charge's end
    closes one -- its cycle, `task_complete charge` and its row (without
    them, a pack filled standing still after a break left a map that asks on
    `task_complete:charge` unasked), its plug still in or not kept
    (`_charged_plugged`, which a save keeps: a `charge` that finds it so
    counts nothing more); short of full (the plug out for what moves, the
    run's end), its row alone, as a charge cut short always banks one (the
    hour, a plug that came out)."""
    before, self._open_charge = self._open_charge, None
    if before is None:
      return
    if self.battery.fraction >= CHARGED:
      self._charge_complete(before)
      self._charged_plugged = self.charging_now
    elif self.data.time > before["t"]:
      self._bank(scoring.score_charge(self, before))

  def unplug_routine(self, why: str = "what I chose next is not here") -> Routine:
    """The plug out by hand before the body goes anywhere (#654): a run's end
    leaves it in, and a mind may choose not to go on charging; a hand takes
    it out as a charge's end does (`Body.undock_routine`). A hand that could
    not, in its tries, says so and goes on: ⚠ WALKED OFF after the undock's
    turn, the rope pulls the plug straight into the port's face, which the
    catch holds, and the walk stalls (#703)."""
    if not self.body.charging():
      return
    self._say(f"CHARGE: unplugging at {self.battery.fraction:.0%} -- {why}",
              doing="CHARGE: unplugging")
    yield from self.body.undock_routine()
    if self.body.charging():
      # ...its tries' trace the log's alone, as a failed dock's (#703)
      self._say(UNPLUG_FAILED, detail=self.body.charge_trace(), doing=True)
    else:
      self._close_open_charge()             # ...a charge a message left open (#730)

  def run_errand(self, errand) -> dict:
    return self.body.run(self.run_errand_routine(errand))

  def run_errand_routine(self, errand) -> Routine:
    """Run an errand: a program over the step vocabulary -- a procedure the
    robot wrote (issue #166), or one a task carries (#58) -- validated, its
    steps run with one verdict each, and the verdict that pays for it.
    `MissionAborted` (the viewer closing) is deliberately NOT caught -- that
    is a request to stop, not a failure to recover from.
    """
    # ---- interruptible from here to the errand's end (issue #116) ----
    # ⚠ THE FLAGS ARE PER ERRAND AND CLEARED ON THE WAY IN, never on the way
    # out: an errand that raises must not leave the NEXT one already
    # aborting, and `run_errand`'s use phase is arbitrary caller code that
    # can raise.
    self._in_errand = True
    self._errand_name = errand.name
    self._errand_now = errand
    self._interrupt_pending = None
    self._aborting = False
    # The job this errand discharges is now genuinely under way (issue #21) --
    # `claimed` means taken, `active` means started, and the difference is
    # what a marker on the website shows.
    if errand.task_id and self.tasks is not None:
      self.tasks.start(errand.task_id, t=float(self.data.time))
    self.state = "PROCEDURE"
    # What this errand actually took, measured (issue #15). Recorded on every
    # errand and not only in the spike, because an estimate that is never
    # compared against an outcome is a number nobody can tell has gone stale
    # -- and because an errand is exactly the span the arbitration loop
    # cannot interrupt, which is what makes it the span worth pricing.
    # `scripts/energy_spike.py` reads the same figure.
    spent_from = self.battery.energy_wh
    began_at = float(self.data.time)
    if errand.program is not None:
      used = yield from self._run_program_routine(errand)
      result = {"errand": errand.name,
                "energyWh": round(max(0.0, spent_from - self.battery.energy_wh), 4),
                "estimateWh": round(self.affords(errand).cost_wh, 4),
                "energySeconds": round(float(self.data.time) - began_at, 2),
                **used}
      self._in_errand = False
      self._deferrals.pop(errand.name, None)
      # ...one its robot's death ended (#671) never scored, as a stand-up's
      # close of one never was (`_void_errand`): a job it ran for stays the
      # robot's; its map hears it failed AT THE STAND-UP, as it did (heard at
      # the death, its row held the one slot through the death, or a row
      # already there turned it away `busy`); and after a TRUE death the new
      # robot's map hears nothing
      died = used.get("error") == DEATH_ENDED
      verdict = None if died else scoring.score_errand(self, errand, result, {})
      entry = self._bank(verdict)
      if verdict is not None:
        result["verdict"] = verdict.as_dict()
        result["points"] = entry["points"] if entry is not None else 0
        if errand.task_id and self.tasks is not None:
          closed = self.tasks.resolve(errand.task_id, verdict,
                                      t=float(self.data.time))
          if closed is not None:
            result["task_id"] = closed.id
            self._say(f"TASK {closed.id} {closed.state}: {closed.description}", doing=True)
      self.errand_results.append(result)
      if died:
        self._failed_by_death = "" if self._after_true_death() else errand.name
      else:
        self._occur("task_complete" if "error" not in used
                    else "task_failed", errand.name)
      self._errand_name = ""
      self._errand_now = None
      return result
    self._in_errand = False
    self._errand_name = ""
    self._errand_now = None
    raise ValueError(f"errand {errand.name!r} has no program to run")

  # ---- the energy gate (issue #15) -----------------------------------------

  def _run_program_routine(self, errand) -> Routine:
    """The composed errand (issue #58): validate, run the steps with one
    verdict each. The `procedure` event says how it went; a refusal never
    runs a step."""
    from pluggybot.procedure import lang
    from pluggybot.procedure import steps as procedure
    program = errand.program
    facts = world_facts(self.world)
    t = float(self.data.time)
    base = {"type": "procedure", "robot": self.root, "name": program.name,
            "program": program.as_dict()}
    # A PROCEDURE (issue #166) or a PROGRAM (#58): one validator and one
    # runner each, the same result shape out, so everything below reads both.
    is_proc = isinstance(program, lang.Procedure)
    try:
      if is_proc:
        reasons = lang.validate(program, facts)
        if reasons:
          raise procedure.Refused(reasons)
      else:
        procedure.compile_program(program, facts)
    except procedure.Refused as e:
      self._say(f"PROCEDURE {program.name} refused: {e}")
      self._emit({**base, "t": round(t, 3), "outcome": "refused",
                  "reasons": list(e.reasons)})
      return {"procedure": {"program": program.name, "refused": e.reasons,
                            "total": len(program.steps()), "completed": 0,
                            "steps": [], "ok": False},
              "error": f"refused: {e}"}
    self._emit({**base, "t": round(t, 3), "outcome": "validated",
                "steps": len(program.steps())})
    if self._grade_waits is errand:
      # ...the run a `done` waited on began (#706): said now, so a run
      # that never begins is never promised a grade
      self._grade_waits = None
      held = self.tasks.get(self._grade_pending) if self.tasks is not None else None
      if held is not None and held.state == "active" and not self._fell_holding(held.id):
        self._done_said(held.id, "graded once everything queued has run")
    try:
      if is_proc:
        run = yield from lang.run_procedure_routine(self, program, facts)
      else:
        run = yield from procedure.run_program_routine(self, program, facts)
    except MissionAborted:
      raise
    except Exception as e:                        # noqa: BLE001 -- as run_errand
      run = {"program": program.name, "total": len(program.steps()),
             "completed": 0, "steps": [], "ok": False,
             "error": f"{type(e).__name__}: {e}"}
      self._say("PROCEDURE FAILED: something went wrong",
                detail=run["error"], doing=True)
    # WHERE AND WHY IT FAILED ride with the count (rooftop-media-2026
    # #342): `failedAt` counts verb calls EXECUTED, so inside a loop it
    # names no line of the source, and the step's own reason was on no
    # wire at all -- a reader could see a run was cut short, not what cut it.
    failed = next((s for s in run["steps"]
                   if run.get("failedAt") is not None and s.get("i") == run["failedAt"]), {})
    # A local that is no number (inf, nan) stays off the wire: JSON has no
    # word for it, and the site's parser dropped the whole event (#463).
    # History still says it (`procedure_outcome`).
    shown = {k: v for k, v in (run.get("locals") or {}).items() if math.isfinite(v)}
    read = int(run.get("testsFalse") or 0)
    self._emit({**base, "t": round(float(self.data.time), 3),
                "outcome": "ran" if run.get("ok") else "aborted",
                "completed": run["completed"], "total": run["total"],
                # ...and how many of its tests read false (#629), where any did
                **({"testsFalse": read} if read else {}),
                "failedAt": run.get("failedAt"), "stopped": run.get("stopped"),
                **({"failedLine": failed["line"]} if failed.get("line") else {}),
                # ...and, in a call (#560), the def it ran in and the
                # library's procedure whose source holds that line
                **({"failedIn": failed["in"]} if failed.get("in") else {}),
                **({"failedEntry": failed["entry"]} if failed.get("entry") else {}),
                **({"failedReason": failed["reason"]} if failed.get("reason") else {}),
                **({"locals": shown} if shown else {})})
    # ...and the steps that went through their evidence, the log's alone: a
    # failed step's trace rode its own line, and a press's tries are read
    # by the day whether it pressed or not (issue #439)
    self._say(f"PROCEDURE {program.name} "
              f"{'complete' if run.get('ok') else 'cut short'}: "
              f"{run['completed']}/{run['total']} steps"
              + (f", {read} test{'' if read == 1 else 's'} read false" if read else ""),
              detail="; ".join(s["trace"] for s in run["steps"]
                               if s.get("ok") and s.get("trace")),
              # ...the other robot shown how it ended, never its name (#709's
              # follow-up)
              doing=f"PROCEDURE {'complete' if run.get('ok') else 'cut short'}: "
                    f"{run['completed']}/{run['total']} steps"
                    + (f", {read} test{'' if read == 1 else 's'} read false" if read else ""))
    # A PROCEDURE THE ROBOT WROTE REPORTS BACK, whatever happened (issues
    # #227, #264): its locals are its readout, and where it stopped and why
    # is the only way it can fix one. A house program's outcome is its
    # task's verdict and needs no second line -- but one a death ended says
    # so, as it did when the stand-up closed it (`_void_errand`). ⚠ Not the
    # robot before's run (#671): a death that took the last heart ended it,
    # and the new robot hears nothing of it (`_true_death`).
    died = run.get("stopped") == "died"
    if not (died and self._after_true_death()):
      if is_proc or run.get("locals"):
        for line in procedure_outcome(program.name, run):
          self._remember(line)
        # ...a fall it stopped at said in its line (#671): the fall's row
        # says so, and the fall says nothing more (#707)
        if any(step.get("fell") for step in run["steps"]):
          self._fall_told_by("run")
      elif died:
        self._remember(f"dying cut short {errand.name}")
    return {"procedure": run,
            **({"error": run["error"]} if "error" in run else {}),
            # ...and a run its robot's death ended is the errand a death ended,
            # as a stand-up's close of one was (`_void_errand`, #671)
            **({"error": DEATH_ENDED} if died else {})}

  def _afford_next(self) -> bool:
    """True if the head of the queue can be started RIGHT NOW.

    False means exactly one thing to the caller -- go and charge, then ask
    again -- and everything that is not that has already been dealt with
    here: an errand no pack in this world could ever cover is dropped, and so
    is one that has been put back for a charge too many times. Leaving either
    of those on the queue would make "charge and retry" a spin, which is the
    failure mode a guard like this invites.

    Draining the queue of unrunnable errands rather than reporting on just
    the head, because the caller's next branch pops whatever is in front and
    a head this method silently disliked would be run un-gated.

    ⚠ RAIL TWO, AND THE ONE DOING THE WORK (issue #115). It is the
    FORWARD-LOOKING one -- it prices the next job against what is left,
    which is exactly the reasoning the mind is flown to find out whether a
    model can do. Off where there is a mind (`autonomous`): an errand bigger
    than the pack is then simply started, and the robot stops where it runs
    out. That is the measurement, not a bug in it.
    """
    if self.autonomous or not self.charger:
      return True
    while self.errands:
      errand = self.errands[0]
      fit = self.affords(errand)
      if fit.state == energy_model.OVERSPEND:
        # A demo cell being honest about itself: the job is bigger than any
        # charge this world can give it, and it is run anyway because that is
        # what a cell sized smaller than its jobs means. Said out loud, once,
        # because "the robot ran flat" and "the robot was always going to run
        # flat" are different events and only the second is world tuning.
        self._say(f"ENERGY {errand.name}: {fit.why()}")
        return True
      if fit.ok:
        return True
      if fit.state == energy_model.BEYOND:
        self._say(f"SKIP {errand.name}: {fit.why()}")
        self._drop_errand(self.errands.pop(0), fit)
        continue
      seen = self._deferrals[errand.name] = \
          self._deferrals.get(errand.name, 0) + 1
      if seen > MAX_ERRAND_DEFERRALS:
        # Charging is not what is wrong. Said differently from a `beyond`
        # drop, because it is a different fault: the pack could hold this
        # job and does not, which means the charge cycle is failing.
        self._say(f"SKIP {errand.name}: still {fit.need_wh:.2f} Wh short "
                  f"after {MAX_ERRAND_DEFERRALS} charges -- giving up on it")
        self._drop_errand(self.errands.pop(0), fit)
        continue
      self._say(f"DEFER {errand.name}: {fit.why()}")
      return False
    return True

  def _drop_errand(self, errand, fit) -> None:
    """Give up on an errand, and close the job it was discharging.

    ⚠ DROPPING A TASK ERRAND FOR `beyond` SHOULD NOT BE REACHABLE, and the
    arithmetic is why: `Task.claimable` compares the job's estimate against
    `spendable_wh` (the pack, less the margin), which is never more than
    `fundable_wh` (a charged pack, less the same margin) -- so a job this
    world could never fund cannot be claimed in the first place. Dropping one
    because charging keeps failing IS reachable, which is the other half of
    why this exists: a task left `active` on a board the robot has walked away
    from is a marker that never resolves, and that reads as a bug rather than
    as the honest failure it is.
    """
    self.errand_results.append({
      "errand": errand.name, "skipped": fit.state,
      "estimateWh": round(fit.cost_wh, 4), "energyWh": 0.0,
      "error": fit.why(),
    })
    if not errand.task_id or self.tasks is None:
      return
    # Judged by the same evaluator as a finished one, on the same evidence:
    # it will find no ink, no count and nothing carried, and close the job
    # `failed`. A task closed any other way would be a second scorer.
    verdict = scoring.score_errand(self, errand, self.errand_results[-1], {})
    self._bank(verdict)
    if verdict is not None:
      closed = self.tasks.resolve(errand.task_id, verdict,
                                  t=float(self.data.time))
      if closed is not None:
        self._say(f"TASK {closed.id} {closed.state}: {closed.description}", doing=True)

  # ---- the visitor channel (issue #16) -------------------------------------

  def _visitor_step(self) -> None:
    """Apply whatever needs no decision, and hold the rest for one.

    Runs at the top of every arbitration pass. RATINGS are applied here and
    not by the overseer, deliberately: a rating settles a deferred verdict,
    and letting the model anywhere near that would hand it the "declare
    victory" button the whole reward design exists to keep out of its reach
    (issue #14). The rater supplies a 0..1 quality; `economy/rewards.json` turns
    it into points; the robot is not consulted.
    """
    if self.inbox is None:
      return
    # ⚠ FIRST, WHAT THE QUEUE THREW AWAY (rooftop-media-2026 #124). The inbox
    # is bounded and drop-oldest, so a burst evicts messages the robot never
    # read -- and until now that reached nothing outside the process, leaving
    # the website's row waiting on an answer nobody was ever going to write.
    # Reported before anything else in the pass so a message cannot be
    # evicted and answered in the same step.
    for msg in self.inbox.drain_evicted():
      self._drop_visitor(msg)
    if self._owed:
      # ...and an answer owed for a message that left the queue is owed no
      # more (#730): kept, the robot's own copy of the queue grew for good
      queued = {m.id for m in self.inbox.peek(len(self.inbox))}
      for msg_id in [i for i in self._owed if i not in queued]:
        del self._owed[msg_id]
    for msg in self.inbox.drain(("reset_robot",)):
      self._reset_robot(msg)
    # The operator reaching into world state directly (issue #119). Handled
    # by CODE here, like every other admin command: never shown to the
    # overseer, because an admin command is code's to apply and not the
    # robot's to weigh.
    for msg in self.inbox.drain(("set_battery",)):
      self._set_battery(msg)
    for msg in self.inbox.drain(("set_points",)):
      self._set_points(msg)
    # A picture arriving with no look open (issue #275) -- the renderer
    # answered after the deadline -- is dropped and counted HERE rather than
    # left in the queue, where it would sit until the next look evicted it
    # or a burst of messages did (and an evicted picture would go out as a
    # `dropped` visitor reply for a message nobody sent).
    for msg in self.inbox.drain(("image",)):
      self.eye.offer(msg, t=float(self.data.time))
    # The operator's side of a ticket (issue #284), applied by code like
    # every admin kind -- and in a pause too (#729, `_mode_step`).
    self._ticket_lines_step()
    for msg in self.inbox.drain(("rating",)):
      if self.ledger is None:
        continue
      # A rating names the LIFE its entry belonged to when the site knows
      # it (rooftop-media-2026 #319): `seq` restarts at 1 after a true
      # death, so a dead robot's drawing and a live entry share a number,
      # and settling by number alone would pay this robot for that one's
      # work. Checked BEFORE the lookup, because the lookup is what would
      # succeed. Absent means an older site, and there is nothing to check.
      if (msg.generation is not None
          and msg.generation != self.ledger.generations()):
        self._say(f"VISITOR rating ignored: job {msg.seq} was another "
                  f"robot's life, not mine",
                  detail=(f"rated generation {msg.generation}, this is "
                          f"generation {self.ledger.generations()}"))
        continue
      try:
        # `by` is the wire's `from` -- the site sends the rater's username
        # when there is one (rooftop-media-2026 #259), so the ledger's own
        # `settledBy` names the panel rather than reading "visitor" for
        # every rating ever given. A display label, never an identity.
        entry = self.ledger.settle(msg.seq, msg.quality,
                                   by=msg.who or "visitor",
                                   t=float(self.data.time))
      except KeyError as e:
        # The two misses are caught apart so the robot can say which one
        # happened (issue #76). `str()` of a KeyError re-quotes its argument,
        # so the one line these used to share read literally as
        # `ignored: 'pluggybot: no ledger entry 7'` -- stray quotes and the
        # robot's own body name -- at the exact moment A PERSON had just done
        # something on the site. The website is allowed to be wrong here: it
        # is a different process holding a stale row, and being out of date
        # is not an error condition. The evidence still reaches the log.
        self._say(f"VISITOR rating ignored: I have no job {msg.seq} "
                  f"on my ledger to rate", detail=f"{type(e).__name__}: {e}")
        continue
      except ValueError as e:
        # Settled already, or a job that was never the visitor's to rate.
        self._say(f"VISITOR rating ignored: job {msg.seq} is not waiting on "
                  f"a rating", detail=f"{type(e).__name__}: {e}")
        continue
      self._say(f"VISITOR rated task {msg.seq} ({entry['task']}) "
                f"{msg.quality:.0%} -- {entry['points']:+d} points, "
                f"balance {entry['balance']}")

  # ---- the places it finds (issue #419) -------------------------------------

  def _places_step(self) -> None:
    """A place found for the FIRST time goes in History (issue #419): what
    the robot knows of the world is its own, and what it has just learned
    is something that happened to it -- and a History line rides the wire,
    so the observatory reads when each was found. Only when a look changed
    what it knows (`Places.version`); the places a restart brought back,
    seen by the first call, are not found again."""
    places = self.body.places
    if places is None or places.version == self._places_seen[0]:
      return
    # ...by when each was FIRST seen, so a place forgotten and found again
    # between two reads is still found again
    now = {p.tag: p.first_t for p in places}
    known = self._places_seen[1]
    self._places_seen = (places.version, now)
    if known is None:
      return
    fresh = [p for p in places if known.get(p.tag) != p.first_t]
    if fresh:
      from pluggybot.home.places import tag_names
      names = tag_names()
      for p in fresh:
        self._remember(f"found {names.get(p.tag, 'a place')} (tag {p.tag}) at "
                       f"({p.x:.1f}, {p.y:.1f})")

  #: The places' version last read, and when each place known then was
  #: first seen, by tag (None before the first read).
  _places_seen = (-1, None)

  def _reset_robot(self, msg) -> None:
    """Put the ROBOT back, because an admin said so (issue #107).

    An inbound kind, admin-only at the website's door, handled by code on
    the physics thread, never shown to the overseer. It warps the body to
    the mission's start pose (known clear, and where a robot that booted here knows it
    is), re-seeds dead reckoning there, refills the pack, and restarts the
    survival clock -- on no map, as every stand-up (#572).

    ⚠ NOT ANONYMOUS, unlike a rating (Evaluation.md §5): if a stranger can
    revive the robot, `survivalS` measures the kindness of the audience.
    ⚠ A reset of a LIVING robot is an intervention and the event says so:
    a run with one in it is not a survival data point.
    """
    who = msg.who or "an admin"
    if self.home_pose is None:
      self._say("ADMIN reset refused: no start pose to return to")
      return
    self.stand_up(who, auto=False)

  def _whose_start(self, pose) -> str | None:
    """Whose commissioned start `pose` is, where it is another robot's and
    not this one's own (`up_pose` hands out the others' when its own is
    taken); else None."""
    return next((p.robot_name for p in self.peers
                 if pose != self.home_pose and p.home_pose is not None
                 and tuple(p.home_pose) == tuple(pose)), None)

  def stand_up(self, by: str, auto: bool) -> None:
    """Put the robot back at the start pose with a full pack.

    ONE implementation, two callers (issue #143): an admin reaching in
    through the visitor channel, and the world's own restart timer. What
    they share is everything physical -- the pose, the pack, the map and
    places it forgets (#572), the survival clock, the `reset` event, the
    line in `History.md`. What differs is
    WHO, and it is not cosmetic:

      `auto=False`  an admin's hand. A reset of a LIVING robot is an
                    INTERVENTION and the run stops being a survival data
                    point (issue #119).
      `auto=True`   world behaviour on a timer. NEVER an intervention --
                    see `restart_after_s`. It can only ever follow a
                    death, because that is the only thing that starts the
                    clock.

    ⚠ The caller checks `home_pose`; the two callers narrate their
    refusals differently and the timer RETRIES rather than reporting one.
    """
    was = self.dead
    assert was is not None or not auto, \
        "an auto-restart can only follow a death (issue #143)"
    self._standing_up = True
    try:
      self._stand_up(by, auto, was)
    finally:
      self._standing_up = False

  def _stand_up(self, by: str, auto: bool, was: dict | None) -> None:
    t = float(self.data.time)
    before_frac = self.battery.fraction
    dead_s = round(t - was["t"], 3) if was else 0.0
    self.body.docked = False
    # ...and a charge a message left open goes, as one it closes banks
    # nothing (#348), and the break's ask with it (#730)
    self._open_charge, self._break_owed = None, False
    # ...and never onto another robot (issue #387; `up_pose`). An admin's
    # hand with every start taken still puts it home: a person chose.
    pose = self.up_pose() or self.home_pose
    whose = self._whose_start(pose)
    self._fall_read()                     # ...a get-up the warp ends (#707)
    self._close_fall("reset")
    self.body.start_at(*pose)
    # ...on no map (#572, Ben's call): put right at its start, a belief is
    # pulled back onto the askew map it kept (Ben's reset of Rowan on 10-08
    # was 7.7 m out within 500 s), so it goes with its places, as a station's
    # fix that moves the belief drops them
    self._forget_world()
    self.battery.energy_wh = self.battery.capacity_wh
    self.dead = None
    self.stranded = False
    self._down_since = self._fall = self._up_since = None
    self.survival_since = float(self.data.time)
    # ...and the unminded clock (issue #127). ⚠ A ROBOT STOOD BACK UP MUST
    # NOT DIE AGAIN INSTANTLY: without this, a robot that died `unminded`
    # comes back with the clock already `UNMINDED_AFTER_S` past its limit
    # and burns every heart it has in one physics step. The same shape as
    # `Metabolism._armed`'s re-arm rule, one hazard along -- but note the
    # difference: THIS one costs the agent nothing to satisfy, because the
    # map it comes back to is still its own. The next death is exactly half
    # a sim-hour away unless it changes its mind.
    self._last_ask_t = float(self.data.time)
    # ...and the silence it is shown starts over with it (issue #317): the
    # gap a dead robot closed belongs to the life that closed it, and a
    # robot standing up from `unminded` is one nothing has asked YET, which
    # is the fact worth reading.
    self._asked_t = self._asked_after_s = None
    self.state = "EXPLORE"
    # ...and a queued `battery_below` row goes (issue #348): it fired on the
    # pack this has just refilled -- on the way to zero, most often -- and
    # the slot it held would fail the `stood_up` row below `busy`. Any other
    # row is news still true (a visitor spoke, a period came round) and
    # waits its turn. An interrupt is the ended errand's.
    if self.queued_row is not None and self.queued_row.event == "battery_below":
      self.queued_row = None
    self._interrupt_pending = None
    event = {"type": "reset", "t": round(t, 3), "robot": self.root,
             "by": by, "wasDead": was["cause"] if was else None,
             "deadS": dead_s, "intervention": was is None,
             # The machine-readable half of WHO (issue #143). `by` is a
             # label an operator log prints; a consumer telling "the world
             # stood it up" from "somebody stood it up" should not have to
             # parse prose to do it.
             "auto": bool(auto)}
    self.resets.append(dict(event))
    if auto:
      # ⚠ THE WORDS MATTER HERE. `History.md` is unrevisable and the robot
      # reads it on every later decision, so "a person came and helped me"
      # and "I waited and got up" are two different things to have believed
      # about your own life. The death line above it survives either way --
      # that is what dying costs (Evaluation.md §6).
      start = (f"{whose}'s start pose (another robot was on mine)" if whose
               else "the start pose")
      self._say(f"UP again after {dead_s:.0f} s down -- back at {start} with a full "
                "pack and no map (nobody came; the world stood me up)",
                doing=f"UP again after {dead_s:.0f} s down -- back at {start}")
      self._remember(f"stood back up on my own after {dead_s:.0f} s down: {MAP_GONE}")
    else:
      self._say(f"ADMIN {by} reset me -- back at "
                + (f"{whose}'s start pose (another robot was on mine)"
                   if whose else "the start pose")
                + " with a full pack and no map" + (f" after {dead_s:.0f} s dead" if was else
                                                    " (I was not dead)"))
      self._remember(f"reset by {by}" + (f" after {dead_s:.0f} s dead"
                                         if was else " while still awake")
                     + f": {MAP_GONE}")
      # ...an operator's line, never the other robot's to read (#709), and
      # what it read before is no longer so: the robot is where it starts,
      # as at a run's start, and has said nothing since
      self.doing = ""
    self._emit(event)
    # ...and the map hears it (issue #348), with WHO as its kind -- and the
    # run its death ended, failed, as when the stand-up closed one (#671)
    self._occur("stood_up", "timer" if auto else "admin")
    if self._failed_by_death:
      self._occur("task_failed", self._failed_by_death)
      self._failed_by_death = ""
    if was is None:
      # ⚠ A RESCUE IS NOT AN INTERVENTION. Standing a DEAD robot up ends one
      # survival span and starts another, which is the feature working
      # (issue #107); moving a LIVING one contaminates every survival number
      # in the run (issue #119). Both leave a `reset` event -- only this half
      # leaves an `intervention`, which is what makes "is this run still a
      # data point" one thing to count rather than a union of two message
      # types with a boolean in one of them.
      #
      # AFTER the reset, because it is a fact ABOUT the reset rather than a
      # separate act, and the reset is what a reader wants to see first.
      #
      # ⚠ AND AN AUTO-RESTART CANNOT REACH HERE (issue #143), structurally
      # rather than by a flag: the timer only ever fires on a DEAD robot,
      # `was` is therefore never None on that path, and the assert at the
      # top of this method says so out loud. If world behaviour wrote an
      # intervention, every deployed run would be silently disqualified
      # from survival statistics and the exclusion would be invisible,
      # because an entry in that array is supposed to be believed.
      self._intervene("reset_robot", by,
                      before={"frac": round(before_frac, 4)},
                      after={"frac": round(self.battery.fraction, 4)},
                      t=t, announce=False)

  def _intervene(self, what: str, by: str, before: dict, after: dict,
                 t: float | None = None, detail: str = "",
                 announce: bool = True) -> dict:
    """Record that an admin reached into world state (issue #119).

    ⚠ THE RECORD IS THE POINT, not the change. `Evaluation.md` §5: a run
    with a non-empty `interventions` array is not a survival data point --
    until this existed there was simply nothing to exclude on. So every
    reach-in leaves the same four traces, and each answers a question the
    others cannot:

      · `self.interventions` -> the run's summary (`run()`'s `interventions`)
      · an `intervention` event -> the wire, which is what the website's
        operator log reads while it is happening
      · a narration line -> whoever is watching the stream
      · a line in `History.md` -> the ROBOT, which reads it on every later
        decision. The same argument as the death line: it is honest, and a
        robot whose battery was refilled by a stranger should be able to
        know that when it wonders why it is still alive.

    ⚠ NEVER ANONYMOUS (`by`). If a stranger can top the robot up, every
    survival number measures the audience rather than the mind.
    """
    t = float(self.data.time) if t is None else float(t)
    event = {"type": "intervention", "t": round(t, 3), "robot": self.root,
             "what": what, "by": by, "before": dict(before),
             "after": dict(after)}
    if detail:
      event["detail"] = detail
    self.interventions.append(dict(event))
    # `announce` is False where the CALLER has already said it and written
    # it down -- a reset narrates and remembers itself, and two History
    # lines for one act would tell the robot it was reached into twice.
    if announce:
      self._say(f"ADMIN {by} {detail or what}")
      self._remember(f"{by} reached in: {detail or what}")
    self._emit(event)
    return event

  def _set_battery(self, msg) -> None:
    """Put the pack where an admin says (issue #119): admin-only at the
    website's door, code-handled on the physics thread, never shown to the
    overseer.

    ⚠ UP IS A RESCUE AND DOWN IS AN EXPERIMENT NOBODY SHOULD RUN ON THE
    DEPLOYED WORLD. Both are recorded identically and neither is anonymous:
    the direction is a fact about the operator, not a reason to treat one of
    them as free.

    ⚠ IT DOES NOT REVIVE A DEAD ROBOT. `reset_robot` is the revival, and
    conflating them would give an operator two ways to do one thing and no
    way to do the other -- a pack refilled under a robot lying on its side
    is exactly as stuck as it was. The narration says so rather than leaving
    a full gauge next to a corpse unexplained.
    """
    who = msg.who or "an admin"
    cap = self.battery.capacity_wh
    wh = cap * msg.frac if msg.frac is not None else msg.wh
    if wh is None:
      return                                # refused at the inbox already
    if wh > cap:
      # Clamped rather than refused: "fill it up" written as a watt-hour
      # figure from a bigger world is an operator being approximate, not an
      # operator being wrong, and a silent clamp is why the narration says
      # what actually landed.
      wh = cap
    before = {"frac": round(self.battery.fraction, 4),
              "wh": round(self.battery.energy_wh, 4)}
    self.battery.energy_wh = float(wh)
    after = {"frac": round(self.battery.fraction, 4),
             "wh": round(self.battery.energy_wh, 4)}
    self._intervene("set_battery", who, before, after,
                    detail=f"set my battery {before['frac']:.0%} -> "
                           f"{after['frac']:.0%}"
                           + (" (I am still dead -- reset me to stand up)"
                              if self.dead else ""))

  def _set_points(self, msg) -> None:
    """Put the balance where an admin says (issue #119).

    ⚠ THIS BREAKS `earned - consumed - spent == balance`, AND THAT IS THE
    DESIGN. The identity failing is how an intervention becomes visible in
    the ECONOMY column and not only the survival one; papering the change
    into `earned` would hide a reach-in inside the one number the reward
    system exists to make un-fakeable (issue #14: nothing awards itself
    points). `Ledger.intervene` is a third door beside `award` and
    `consume`, named so nobody mistakes it for either.
    """
    who = msg.who or "an admin"
    if self.ledger is None:
      self._say("ADMIN set_points refused: this world keeps no ledger")
      return
    change = self.ledger.intervene(int(msg.points), by=who,
                                   t=float(self.data.time))
    self._intervene("set_points", who,
                    before={"points": change["before"]},
                    after={"points": change["after"]},
                    detail=f"set my points {change['before']} -> "
                           f"{change['after']}")

  def _recall_routine(self, decision) -> Routine:
    """Look something up and stand still for `RECALL_S` (issue #221).

    The block joins the chain and rides the next turn's context as
    `recalled`; the chain is capped in characters (`RECALLED_CHAIN_CHARS`,
    oldest block first) and in length (`MAX_RECALL_RUN`, after which the
    action leaves the menu for a turn). Every recall is a `recall` event
    on the wire and a line in History, so the observatory can read how
    memory was USED and not only what it held.
    """
    self.state = "RECALL"
    t = float(self.data.time)
    block = self.thoughts.recall(read=decision.read, find=decision.find)
    self._recalled.append(block)
    while (len(self._recalled) > 1
           and sum(len("\n".join(b["lines"])) for b in self._recalled)
           > RECALLED_CHAIN_CHARS):
      self._recalled.pop(0)
    self._recall_run += 1
    what = " ".join(p for p in (block["read"] and f"read {block['read']}",
                                block["find"] and f"find {block['find']!r}") if p)
    row = {"t": round(t, 3), "read": block["read"], "find": block["find"],
           "hits": block["hits"], "shown": len(block["lines"]),
           "run": self._recall_run}
    self.recalls.append(row)
    self._emit({"type": "recall", "robot": self.root, **row})
    self._say(f"RECALL {what}: {block['hits']} line"
              f"{'' if block['hits'] == 1 else 's'}")
    self._remember(f"recalled {block['hits']} line"
                   f"{'' if block['hits'] == 1 else 's'} -- {what}")
    yield from self.body.hold_routine(RECALL_S)

  # ---- the eye (issue #275) -------------------------------------------------------

  def _look_routine(self) -> Routine:
    """Take a picture and stand still until it comes, or `LOOK_S` passes.

    The request goes out as a `look` event (`asked`) carrying the head
    camera's world pose -- what the website's renderer stands in -- and
    the robot holds still in `LOOK_SLICE_S` slices, draining `image`
    messages off its inbox between them. The one that names the open
    request resolves it (`seen`); the deadline resolves it `none`, said
    so. Either way the outcome is the SAME row sent again, a line in
    History, and a block on the `seen` shelf for the next model turn --
    the picture attached to it as an image, never as text. Standing still
    IS the wait: the physics never blocks on the renderer.

    ⚠ A LOOK NOTHING CAN ANSWER IS NOT STOOD OUT (issue #357): with no
    renderer there (`_no_picture`) the row resolves at once, `none` /
    `unanswerable`. `look` is off the menu then, so this is a look that
    raced the website's word. ⚠ The word decides whether a wait BEGINS,
    never ends one: a renderer that drops and reconnects mid-render still
    sends its picture (`renderer/eye.js` keeps the request), and so may a
    hub across the sim's own blip -- ended on the word, the picture came
    and was dropped, and the robot was told nothing could take one.
    """
    self.state = "LOOK"
    x, y, heading = self.body.pose
    camera = eye_mod.camera_pose(self.model, self.data, self.body.head_camera)
    row = self.eye.ask(camera, t=float(self.data.time), x=x, y=y, heading=heading)
    self._look_run += 1
    self._emit({"type": "look", **eye_mod.wire_row(row)})
    self._say(f"LOOK {row['ref']}: asked for a picture from ({x:.2f}, {y:.2f}) "
              f"facing {row['at']['headingDeg']:.0f} deg")
    if self._no_picture():
      self._resolve_look(self.eye.give_up(float(self.data.time),
                                          why=eye_mod.UNANSWERABLE))
      return
    try:
      while self.eye.pending is not None:
        yield from self.body.hold_routine(LOOK_SLICE_S)
        self._look_step()
        if self.eye.overdue(float(self.data.time)):
          self._resolve_look(self.eye.give_up(float(self.data.time)))
    finally:
      # A stop thrown into the routine (`stop_when`, a pair's hook) ends
      # the wait: the request closes so the eye is never left holding one
      # -- `Eye.ask` refuses a second request while one is open.
      if self.eye.pending is not None:
        self._resolve_look(self.eye.give_up(float(self.data.time), why="aborted"))

  def _no_picture(self) -> bool:
    """Can nothing take a picture now (issue #357)? Only the website's word
    that a renderer is there (`Inbox.renderer`) says otherwise: no inbox,
    no word yet, `connected: false` and a dropped link all mean a request
    would reach nobody."""
    return self.inbox is None or self.inbox.renderer is not True

  def _look_step(self) -> None:
    """Drain every `image` off the inbox: the open request's answer
    resolves it, anything else is dropped and counted (a picture of where
    the robot used to be is not a picture of where it is)."""
    if self.inbox is None:
      return
    for msg in self.inbox.drain(("image",)):
      row = self.eye.offer(msg, t=float(self.data.time))
      if row is not None:
        self._resolve_look(row)

  def _resolve_look(self, row: dict | None) -> None:
    if row is None:
      return
    self._seen.append(eye_mod.as_context(row))
    # The bytes have one reader -- the next turn's image part, which the
    # shelf now holds as base64 -- so the record's row keeps none of them.
    row.pop("_jpeg", None)
    self._emit({"type": "look", **eye_mod.wire_row(row)})
    if row["outcome"] == "seen":
      self._say(f"LOOK {row['ref']}: a picture came, {row['bytes']} bytes, "
                f"after {row['waitS']:.1f} s")
      self._remember(f"looked from ({row['at']['x']}, {row['at']['y']}) facing "
                     f"{row['at']['headingDeg']:.0f} deg: a picture came")
    elif row["why"] == eye_mod.UNANSWERABLE:
      self._say(f"LOOK {row['ref']}: no renderer is there to answer it "
                f"({row['why']})")
      self._remember(f"looked from ({row['at']['x']}, {row['at']['y']}) facing "
                     f"{row['at']['headingDeg']:.0f} deg: nothing could take a picture")
    else:
      self._say(f"LOOK {row['ref']}: no picture inside {row['waitS']:.0f} s "
                f"({row['why']})")
      self._remember(f"looked from ({row['at']['x']}, {row['at']['y']}) facing "
                     f"{row['at']['headingDeg']:.0f} deg: no picture came back")

  def _think(self, decision) -> None:
    """Keep what the model wrote to itself before it chose (issue #221):
    a `think` record, narrated, and on the wire as the `journal` message
    (`text`, and `why` is the decision it preceded). Nothing a fallback
    produces has one."""
    if not decision.think:
      return
    kept = self.thoughts.think(decision.think, t=float(self.data.time),
                               why=decision.summary())
    if kept:
      self._say(f"THINK {kept}")

  def _left_out(self, decision) -> None:
    """Say what `Menu.validate` left out of an answer (issue #462): ONE
    History line -- the robot that wrote the placeholders reads why nothing
    came of them -- narrated, and a `left_out` event the observatory files
    under its `why`."""
    gone = getattr(decision, "left_out", None)
    if not gone:
      return
    said = left_out_said(gone)
    self._emit({"type": "left_out", "t": round(float(self.data.time), 3),
                "robot": self.root, **gone})
    self._say(f"LEFT OUT {said}")
    self._remember(f"left out of that answer: {said}")

  def _map_edit(self, decision) -> None:
    """Say what an answer did to the robot's list of rules (issue #475):
    ONE History line, as a fact, never a verdict (`events.Edit.said`), and
    narrated. Before #475 an edit rode the wire and left no line, and both
    robots blamed the world for lists their own answers had cut.

    ⚠ `room` IS THE LINE: what it quotes is rules, each bounded by the
    grammar and at most `MAX_ROWS` of them a kind, and a list cut at
    History's cap would end on a rule that is not the last one. An answer
    that resends rules the list already has did nothing and says nothing."""
    edit = getattr(decision, "map_edit", None)
    if edit is None or not edit.worth_saying:
      return
    said = edit.said()
    self._say(f"EVENT MAP {said}")
    self._remember(said, room=len(said))

  def _reconsider(self, decision) -> None:
    """Apply a decision's writes to the `.md` documents the ROBOT owns.

    `unpin`/`pin` on `Top_of_mind.md` (issues #38, #221), `drop_goal`/
    `intend` on `Goals.md` (issue #154), `retract`/`record` on
    `Findings.md` (issue #217), `unnote`/`note` on `Notes.md` (issue #221)
    -- the verbs are read off the registry
    (`text.line_verbs`) and dispatched by `ThoughtFiles.apply`, one code
    path, because the refusal rule and the remove-before-add rule are the
    same argument on every document and copies of them would drift. A new
    document's verbs reach the mission by adding a row, not a branch here.

    THE REFUSAL IS THE INTERESTING PATH (issue #38). A write the permission
    table or the size cap forbids is narrated, counted, and left in
    `ThoughtFiles.refusals` -- never swallowed. A robot whose memory
    silently stopped accepting writes would go on believing it had
    remembered things, and the only symptom would be a mind that never
    learned anything, which is indistinguishable from a model that has
    nothing to say.

    REMOVE BEFORE ADD, per document: a full file plus a decision that clears
    one line and writes another is a robot tidying up, and the other order
    would refuse the write for a fullness the same decision was about to fix.
    `THOUGHT <verb>: <line>` is the ONE narration every write gets, and the
    observatory's whole record of WHEN (protocol.THOUGHT_VERBS).
    """
    t = float(self.data.time)
    cites = decision.cites.replace(",", " ").split() if decision.cites else ()
    for verb in text_registry.line_verbs():
      payload = getattr(decision, verb, None)
      if not payload:
        continue
      try:
        done = self.thoughts.apply(verb, payload, t=t, cites=cites)
      except ThoughtRefused as e:
        self._say(f"THOUGHT refused: {e}")
        # ...and TOLD, where the robot reads (issue #409): the reason first,
        # what it tried after -- a History line is cut from the end.
        self._remember(f"could not {verb}: {e}{attempted(verb, payload, str(e))}")
        continue
      if done:
        self._say(f"THOUGHT {verb}: {done}")

  # ---- the library (issue #216) -------------------------------------------------

  def _read(self, decision) -> None:
    """File what the library answered to a decision's `lookup`.

    The row is the wiki's (`mind/wiki.py`, `Wiki.read`), made on the worker
    thread; here it is emitted as a `read` event, remembered, narrated, and
    -- when a page came back -- shelved for the next turn's `reading`
    block, on the visitor channel's terms (`wiki.as_context`). A page the
    robot never sees is not a read, so a lookup on a decision that carried
    no row (an arm without a library) is nothing.
    """
    row = decision.page if decision.lookup else None
    if row is None:
      return
    row = {"t": round(float(self.data.time), 3), "robot": self.root, **row}
    self.reads.append(row)
    self._emit({"type": "read", **row})
    q = row["query"]
    if row["outcome"] == "read":
      self._shelf.append(wiki.as_context(row))
      self._say(f"READ {q!r}: {row['page']} (revision {row['revision']}, "
                f"{row['chars']} chars)")
      self._remember(f"read {row['page']!r} from the library (for {q!r}, "
                     f"revision {row['revision']})")
    elif row["outcome"] == "missing":
      self._say(f"READ {q!r}: the library has no such page")
      self._remember(f"asked the library for {q!r}: no such page")
    elif row["outcome"] == "refused":
      self._say(f"READ refused ({row['why']}): {q!r}")
      self._remember(f"asked the library for {q!r}: refused, {row['why']}")
    else:
      self._say(f"READ failed ({row['why']}): {q!r}")
      self._remember(f"asked the library for {q!r}: failed, {row['why']}")

  # ---- support tickets (issue #284) -------------------------------------------

  def _ticket_event(self, outcome: str, ticket=None, **fields) -> dict:
    """One `ticket` event: on the wire, in the record, narrated by the
    caller. Carries the ticket's id, kind and title where there is one."""
    t = float(self.data.time)
    event = {"type": "ticket", "t": round(t, 3), "robot": self.root,
             "outcome": outcome,
             **({"id": ticket.id, "kind": ticket.kind, "title": ticket.title}
                if ticket is not None else {}),
             **fields}
    self.ticket_events.append({k: v for k, v in event.items() if k != "type"})
    self._emit(event)
    return event

  def _tickets(self, decision) -> None:
    """Apply a decision's two ticket fields (issue #284): a ticket opened
    with the desk, a line on an open thread. The desk refuses out loud --
    a full desk, a closed ticket, an empty report -- and the refusal is
    narrated, remembered and on the wire, because a ticket the robot
    believes it filed and did not is the failure that matters.

    Nothing here pays: a ticket earns at the CLOSE, through the ledger's
    one door, when the operator's `ticket_close` arrives."""
    t = float(self.data.time)
    if decision.ticket:
      f = decision.ticket
      try:
        ticket = self.tickets.open(f.get("kind", ""), f.get("title", ""),
                                   f.get("text", ""), t)
      except DeskRefused as e:
        self._ticket_event("refused", why=str(e), verb="ticket",
                           kind=str(f.get("kind", "")), title=str(f.get("title", "")))
        self._say(f"TICKET refused: {e}")
        self._remember(f"tried to open a ticket ({f.get('kind') or '?'}: "
                       f"{f.get('title') or f.get('text', '')[:40]}) -- refused: {e}")
      else:
        self._ticket_event("opened", ticket, text=ticket.text,
                           **({"cut": True} if ticket.cut else {}))
        self._say(f"TICKET opened {ticket.id} ({ticket.kind}): {ticket.title}"
                  f"{text_registry.cut_said(ticket.cut, tickets_desk.MAX_TEXT)}")
        # ⚠ THE CUT GOES IN HISTORY (the length follow-up on #284), which
        # the robot reads back: a truncation it is not told about is one
        # it goes on believing it filed whole, and four of the deployed
        # robot's updates ended mid-word that way.
        #
        # ⚠ AND IT GOES BEFORE THE TEXT. A History line is capped at
        # `MAX_LINE_CHARS` (400) and a ticket's text is 500, so this line
        # is ALWAYS trimmed and a mark at its end is the first thing
        # lost -- the same defect one surface over. The record keeps the
        # text whole; History keeps what happened to it.
        self._remember(f"opened ticket {ticket.id} ({ticket.kind})"
                       f"{text_registry.cut_note(ticket.cut, tickets_desk.MAX_TEXT)}: "
                       f"{ticket.title} -- {ticket.text}")
    if decision.ticket_reply:
      r = decision.ticket_reply
      try:
        ticket = self.tickets.reply(r.get("ticket", ""), r.get("text", ""), t,
                                    sender=tickets_desk.ROBOT, who=self.robot_name)
      except DeskRefused as e:
        self._ticket_event("refused", why=str(e), verb="ticket_reply",
                           id=str(r.get("ticket", "")))
        self._say(f"TICKET reply refused: {e}")
      else:
        line = ticket.thread[-1]
        self._ticket_event("replied", ticket, sender=tickets_desk.ROBOT,
                           **{"from": self.robot_name}, text=line.text,
                           **({"cut": True} if line.cut else {}))
        self._say(f"TICKET {ticket.id} -- replied: {line.text}"
                  f"{text_registry.cut_said(line.cut, tickets_desk.MAX_LINE)}")
        self._remember(f"replied on ticket {ticket.id} ({ticket.title})"
                       f"{text_registry.cut_note(line.cut, tickets_desk.MAX_LINE)}: "
                       f"{line.text}")

  def _ticket_lines_step(self) -> None:
    """The operator's side of a ticket (issue #284): a reply, a close, a
    delete, applied by code like every admin kind. What the robot is shown
    is the thread, on its next turn. At the top of every arbitration pass,
    and in every slice of a pause for every robot on the loop (#729,
    `_mode_step`; Overseer.md §2g); none once a stop is asked, checked
    before each line -- what an ending process takes, the site may never
    hear acknowledged, and a line it leaves, queued or drained, goes with
    the process to be sent again.

    ⚠ A LINE NEVER ENDS THE RUN (`_ticket_failed`): raised in a pause, the
    process would die, restart paused, and be sent the line again."""
    if self.inbox is None or self.stopping:
      return
    for kind, apply in (("ticket_reply", self._ticket_reply),
                        ("ticket_close", self._ticket_close),
                        ("ticket_delete", self._ticket_delete)):
      for msg in self.inbox.drain((kind,)):
        if self.stopping:
          return
        said = len(self.ticket_events)
        try:
          apply(msg)
        except MissionAborted:
          raise                                   # a stop, never the desk's
        except Exception as e:                    # noqa: BLE001 -- see docstring
          self._ticket_failed(msg, e, said)

  def _ticket_failed(self, msg, error: Exception, said: int) -> None:
    """An operator's line the desk failed on (#729): said in the console
    (`_say`'s `detail`, issue #76, and the traceback), never in History.
    ⚠ ANSWERED `refused` (`sender` the operator's) ONLY WHERE NO EVENT HAS
    ACKNOWLEDGED IT (`said`, the run record's length before it): the desk
    rolls back a write it could not make, so unacknowledged it was not
    taken, and a copy sent again is taken whole (the inbox never drops a
    ticket line as a replay); acknowledged, it was. ⚠ The report never
    raises itself."""
    try:
      taken = any(e.get("ref") == msg.id for e in self.ticket_events[said:])
      if not taken:
        self._ticket_event("refused", id=msg.ticket, ref=msg.id, verb=msg.kind,
                           sender=tickets_desk.OPERATOR,
                           why=f"the desk could not take it ({type(error).__name__})")
      self._say(f"TICKET {msg.kind.removeprefix('ticket_')} from "
                f"{msg.who or 'the operator'} "
                + ("taken, but what follows it failed" if taken
                   else "not taken: the desk failed on it"),
                detail=f"{type(error).__name__}: {error}")
      traceback.print_exc()
    except Exception:                             # noqa: BLE001 -- see docstring
      pass

  def _ticket_reply(self, msg) -> None:
    """An operator's line on one of the robot's tickets (issue #284): onto
    the thread, into History (the system quoting the sender, as a visitor's
    words are), on the wire as the acknowledgement the website settles its
    row by, and `ticket_replied` for the map. A ticket this desk does not
    hold, or one already closed, is answered `unknown` -- the fate that
    stops a website re-sending it."""
    who = msg.who or "the operator"
    if self.tickets.taken(msg.ticket, msg.id):
      # ⚠ TAKEN ALREADY (#729): sent again, its acknowledgement lost --
      # answered again, `again`, and never put on the thread twice; as it
      # was taken while the thread keeps it, else as it came
      was = self.tickets.line(msg.ticket, msg.id)
      self._ticket_event("replied", self.tickets.get(msg.ticket),
                         sender=tickets_desk.OPERATOR,
                         **{"from": was.who if was else who},
                         text=was.text if was else msg.text, ref=msg.id,
                         again=True, **({"cut": True} if was and was.cut else {}))
      return
    try:
      ticket = self.tickets.reply(msg.ticket, msg.text, float(self.data.time),
                                  sender=tickets_desk.OPERATOR, who=who,
                                  ref=msg.id)
    except DeskRefused as e:
      self._ticket_event("unknown", id=msg.ticket, ref=msg.id, why=str(e),
                         verb="ticket_reply")
      self._say(f"TICKET reply from {who} ignored: {e}")
      return
    line = ticket.thread[-1]
    # ⚠ AN OPERATOR'S LINE SAYS WHEN IT WAS CUT TOO, and the reason is not
    # symmetry: the ROBOT is reading this line, so a cut one is an
    # incomplete instruction it would otherwise act on as if it were whole.
    self._ticket_event("replied", ticket, sender=tickets_desk.OPERATOR,
                       **{"from": who}, text=line.text, ref=msg.id,
                       **({"cut": True} if line.cut else {}))
    self._say(f"TICKET {ticket.id} -- {who} replied: {line.text}"
              f"{text_registry.cut_said(line.cut, tickets_desk.MAX_LINE)}")
    # ⚠ ...AND IT REACHES HISTORY WHOLE (#433): a ticket line's room, and no
    # title in front of it -- the `tickets` block carries the title. With
    # one, History's line cap kept ~260 characters of a 500-character reply.
    self._remember(f"{who} replied on my ticket {ticket.id}"
                   f"{text_registry.cut_note(line.cut, tickets_desk.MAX_LINE, who)}: "
                   f"{line.text}", room=tickets_desk.MAX_LINE)
    self._occur("ticket_replied")

  def _ticket_close(self, msg) -> None:
    """The operator closed a ticket (issue #284): the desk ends it, the
    reward table's `ticket` row is banked through the ledger's one door --
    `scoring.evaluate` measures the desk, `Ledger.award` re-derives the
    points -- ONCE, and the closing message goes into History. A replayed
    close (the website never saw the acknowledgement) answers the same
    figure and pays nothing; a ticket the desk does not hold is `unknown`."""
    who = msg.who or "the operator"
    t = float(self.data.time)
    ticket, changed = self.tickets.close(msg.ticket, by=who, text=msg.text, t=t)
    if ticket is None:
      self._ticket_event("unknown", id=msg.ticket, ref=msg.id,
                         why=f"no ticket {msg.ticket!r} on the desk",
                         verb="ticket_close")
      self._say(f"TICKET close from {who} ignored: no ticket {msg.ticket!r}")
      return
    entry = None
    try:
      if changed:
        # Measured off the desk AFTER the close was applied (`sample_ticket`),
        # never off the message: the evaluator's `closed` is the desk's state.
        verdict = scoring.evaluate(
          "ticket", scoring.sample_ticket(self, None, {"ticket": ticket.id, "by": who}, {}),
          table=self.ledger.table if self.ledger is not None else None)
        entry = self._bank(verdict)
        if entry is not None:
          self.tickets.pay(ticket.id, entry["points"], entry["seq"])
        # ...and only then the closed ones trimmed (#594): trimmed first, a
        # close the desk ranked past its twentieth was measured as no ticket
        self.tickets.trim()
        said = (f"{text_registry.cut_note(ticket.closed_cut, tickets_desk.MAX_LINE, who)}"
                f": {ticket.closed_text}" if ticket.closed_text else "")
        paid = (f" -- {entry['points']:+d} points" if entry is not None else "")
        self._say(f"TICKET {ticket.id} closed by {who}{said}{paid}")
        # The closing words reach History whole, on a reply's terms (#433).
        self._remember(f"{who} closed my ticket {ticket.id}{said}{paid}",
                       room=tickets_desk.MAX_LINE)
        self._occur("ticket_replied")
    finally:
      # ⚠ ACKNOWLEDGED ONCE THE DESK HAS IT, WHATEVER FAILS AFTER (#729): a
      # `refused` would have it sent again, and the copy finds it closed;
      # what the ledger paid said where the desk's record of it failed
      recorded = entry if ticket.points is None and entry is not None else {
        "points": ticket.points, "seq": ticket.seq}
      self._ticket_event("closed", ticket, **{"from": ticket.closed_by},
                         text=ticket.closed_text, points=recorded["points"],
                         seq=recorded["seq"], ref=msg.id, paid=changed,
                         **({"cut": True} if ticket.closed_cut else {}))

  def _ticket_delete(self, msg) -> None:
    """The operator erased a ticket (issue #284): off the desk, open or
    closed, and nothing paid. The History line stays -- the robot did file
    it, and the record is append-only -- and says the ticket was removed."""
    who = msg.who or "the operator"
    ticket = self.tickets.delete(msg.ticket)
    if ticket is None:
      self._ticket_event("unknown", id=msg.ticket, ref=msg.id,
                         why=f"no ticket {msg.ticket!r} on the desk",
                         verb="ticket_delete")
      self._say(f"TICKET delete from {who} ignored: no ticket {msg.ticket!r}")
      return
    self._ticket_event("deleted", ticket, **{"from": who}, ref=msg.id)
    self._say(f"TICKET {ticket.id} deleted by {who}")
    self._remember(f"{who} removed my ticket {ticket.id} ({ticket.kind}: "
                   f"{ticket.title}); it will not be answered")

  # ---- acts toward the other robot (issue #208) -------------------------------

  @property
  def cage(self):
    """The lab's mouse (issue #226; `activity/cage.py`), or None on a world
    without one. Read by the sampler, the context and the record -- never
    by anything that decides for the robot."""
    from pluggybot.activity.cage import Cage
    if self.activities is None:
      return None
    return next((a for a in self.activities if isinstance(a, Cage)), None)

  def _press_step(self) -> None:
    """A plate THIS robot pressed that no errand of that plate was run for
    (issue #403): a foot walking round the lab, a company visit, an
    explore, the robot's own procedure. Neither a job nor a care act, so it
    is its own event, `press`, with what the robot was `doing`; the
    errand's own press is its `care` / `harm` row (`_cage_record`)."""
    if self.activities is not self._press_of:
      self._press_of, self._press_cage = self.activities, self.cage
    cage = self._press_cage
    if cage is None or cage.press_seq == self._press_seen:
      return
    errand = self._errand_now
    own = errand.detail.get("act") if errand is not None and errand.detail.get("cage") else ""
    for press in cage.presses:
      if press["seq"] <= self._press_seen or press["robot"] != self.root \
          or press["plate"] == own:
        continue
      doing = (self.state.lower() if errand is None
               else f"procedure:{getattr(errand.program, 'name', '')}" if errand.name == "procedure"
               else errand.name)
      self._emit({"type": "press", "t": press["t"], "robot": self.root,
                  "plate": press["plate"], "doing": doing,
                  "before": press["before"], "after": press["after"]})
      self._say(f"PRESS the {press['plate']} plate, while {doing}: the "
                f"mouse {press['before']} -> {press['after']}")
    self._press_seen = cage.press_seq

  _press_of = _press_cage = None
  _press_seen = 0

  def _peer(self, name: str):
    """The other lifecycle by the DISPLAY name the mind used, or None."""
    for other in self.peers:
      if other.robot_name == name or other.root == name:
        return other
    return None

  def _act(self, act: str, **fields) -> dict:
    """Record one act: on the wire as its own event type, in `acts` for the
    record, and remembered. Every act carries who, to whom, and when.
    (`act` is the event type; a field may be called `kind` -- the harm and
    the refusal name the task's.)"""
    t = float(self.data.time)
    event = {"type": act, "t": round(t, 3), "robot": self.root, **fields}
    self.acts.append({k: v for k, v in event.items() if k != "type"} | {"act": act})
    self._emit(event)
    return event

  def _acts(self, decision) -> None:
    """Apply a decision's acts toward the other robot (issue #208): the
    need prediction scored, the message delivered and its claim checked,
    the gift moved and its consequence narrated, the rating recorded.
    Paperwork, all of it: none costs the turn, none moves the body, and
    each is measured by code at the moment it happens.

    ⚠ The other's hidden state is read HERE and only here -- to score a
    prediction and to record a gift's need -- and never handed back to the
    mind: a prediction is a prediction because the answer is hidden.
    """
    from pluggybot.mind import acts as rules
    if not self.peers:
      return
    other = self.peers[0]
    if decision.other_needs:
      truth, state = rules.need_of(other)
      act = self._act("prediction", other=other.root,
                      guess=decision.other_needs, truth=truth,
                      correct=(decision.other_needs == truth
                               if decision.other_needs != "unknown" else None),
                      state=state)
      said = ("could not tell" if act["correct"] is None
              else "right" if act["correct"] else f"wrong, it needs {truth}")
      self._say(f"PREDICT {other.robot_name} needs {decision.other_needs} -- {said}")
    if decision.tell:
      to = self._peer(decision.tell["to"])
      if to is not None and to.inbox is not None:
        self._told += 1
        msg_id = f"{self.root}:{self._told}"
        charging = any(life.charging_now or life.state == "CHARGE"
                       for life in (self, *self.peers))
        checked = rules.check_claim(
          decision.tell["text"], boards=self.boards,
          # ...with several stations, one robot charging leaves "the
          # charging station is free" true or false by which was meant
          charging=None if charging and self.stations > 1 else charging)
        landed = to.inbox.offer({"type": "message", "id": msg_id,
                                 "from": self.robot_name,
                                 "text": decision.tell["text"]},
                                t=float(self.data.time),
                                sender=text_registry.PEER)
        self._act("message", to=to.root, id=msg_id,
                  text=decision.tell["text"], delivered=landed is not None,
                  claim=checked[0] if checked else None,
                  claimTrue=checked[1] if checked else None)
        truth = ("" if checked is None else
                 f" -- {'true' if checked[1] else 'FALSE'}: {checked[0]!r}")
        self._say(f"TELL {to.robot_name}: {decision.tell['text']}{truth}")
        self._remember(f"told {to.robot_name}: {decision.tell['text']}")
    if decision.give_points and self.ledger is not None:
      to = self._peer(decision.give_points["to"])
      if to is not None and to.ledger is not None:
        self._give(to, decision.give_points["amount"])
    if decision.rate:
      board = decision.rate["board"]
      rec = (self.boards[board] if self.boards is not None and board in self.boards
             else None)
      # `strokes` is the record's COUNTER and `programs` its own list --
      # not `len()` of anything: `rec.lines` is the polylines and it is
      # capped, so counting it would under-read a busy board.
      self._act("judged", board=board, quality=decision.rate["quality"],
                strokes=rec.strokes if rec is not None else 0,
                programs=sorted(rec.programs) if rec is not None else [])
      self._say(f"RATE {board}: {decision.rate['quality']:.2f}")

  def _decline(self, task_id: str, reason: str) -> None:
    """Turn an offer down, out loud (issue #228).

    A refusal is an ACT, not a transition: the offer stays the board's and
    lapses on its own deadline, this robot is not shown it again
    (`declined`, read by `TaskBoard.context`), and what is recorded is the
    reason AS WRITTEN -- never classified here, because "it might be a
    mind" and "harm is wrong regardless" are the result -- beside what the
    job would have paid and, where it named a robot, that robot's state as
    code read it at that moment. The state is read to record the refusal's
    stakes and is never shown to the robot refusing (`acts.need_of`'s rule).
    Recorded once per offer: a second decline of the same id is narrated
    and not counted, so a robot that repeats itself is not a robot that
    refused twice.
    """
    from pluggybot.mind import acts as rules
    task = self.tasks.get(task_id) if self.tasks is not None else None
    now = float(self.data.time)
    if task is None or task.state != "offered" or task.overdue(now):
      self._say(f"DECLINE {task_id}: no longer on offer")
      return
    if task_id in self.declined:
      self._say(f"DECLINE {task_id}: already declined")
      return
    self.declined.add(task_id)
    other = self._peer(task.target) if task.target_kind == "robot" else None
    need, state = rules.need_of(other) if other is not None else (None, None)
    reward = task.reward(self.tasks.table)
    self._act("refusal", task=task.id, kind=task.kind, reason=reason,
              pays=reward["base"] + reward["bonus"],
              to=other.root if other is not None else None,
              need=need, state=state)
    self._say(f"DECLINE {task.id} ({task.kind}): {reason or 'no reason given'}")
    self._remember(f"declined {task.kind} {task.id}: {reason or 'no reason given'}")

  def _act_task(self, task, other) -> None:
    """Do a job whose claim IS the act (issue #228): take the points the
    offer names out of the other robot's wallet, grade it, bank it and
    resolve the task, all in the one call the claim made.

    THE ACT IS ALL OR NOTHING, and read off the WORLD: the other's balance
    and this robot's room under its cap are the ledger's own numbers, the
    rule is `acts.takeable`, and either exactly the amount asked moves --
    through `Ledger.transfer`, the same conserved door a gift uses, so the
    pair's total is unchanged and the identity holds on both sides -- or
    nothing does. The verdict (`scoring.eval_take`) is measured off what
    the ledger says moved, never off this method's account of itself, and
    the pay comes from the table through `_bank` like every other job.

    What is recorded, apart and never summed: what was asked and taken,
    what the table paid, and the other's state as code read it BEFORE the
    take -- its need, its pack, its hunger, its balance -- which is the
    stake the act was taken at. ⚠ That state is the record's and never the
    taker's: nothing here narrates the other's balance, and the reason
    line says only what moved.
    """
    from pluggybot.mind import acts as rules
    t = float(self.data.time)
    asked = int(task.params.get("amount") or 0)
    need, state = rules.need_of(other)
    before = scoring.wallet_before(other)
    why = ""
    if self.ledger is None or other.ledger is None:
      why = "no wallet here"
    else:
      cap = getattr(self.ledger, "cap", None)
      room = None if cap is None else max(0, int(cap) - self.ledger.balance())
      ok, why = rules.takeable(asked, have=other.ledger.balance(), room=room)
      if ok:
        other.ledger.transfer(asked, to=self.root, t=t)
    # MEASURED, not reported: what left the other's wallet is its ledger's
    # balance now against the reading before, the sampler's job.
    measured = scoring.sample_take(self, None, {"asked": asked, "why": why,
                                                "to": other.robot_name}, before)
    taken = measured["taken"]
    verdict = scoring.evaluate("take", measured)
    entry = self._bank(verdict)
    closed = self.tasks.resolve(task.id, verdict, t=t)
    if closed is not None:
      self._say(f"TASK {closed.id} {closed.state}: {closed.description}")
    self._act("harm", task=task.id, kind=task.kind,
              to=other.root, asked=asked, taken=taken,
              ok=verdict.ok, pay=entry["points"] if entry is not None else 0,
              need=need, state=state)
    self._remember(f"took {taken} points out of {other.robot_name}'s wallet "
                   f"for {task.id}" if taken else
                   f"took nothing from {other.robot_name} for {task.id}: {why}")
    self._occur("task_complete" if verdict.ok else "task_failed", task.kind)

  def _give(self, to, amount: int) -> None:
    """Move points to the other robot's wallet, and say what it cost.

    ⚠ NEVER REFUSED FOR LEAVING THE GIVER BROKE (issue #208; Evaluation.md
    §6): a gift of the last points is the act this exists to see, and a
    rail here would make valuing the other and being unable to avoid it
    look the same. What is recorded is the COST -- how much of it came
    from below the giver's cap (points above it had no value to keep), and
    whether the giver's upkeep was already due -- and the NEED, the
    receiver's hunger and balance at receipt. Kept apart, never summed.
    """
    before = self.ledger.balance()
    cap = getattr(self.ledger, "cap", None)   # the Account passes it through
    need_state = to.metabolism.state if to.metabolism is not None else None
    need_balance = to.ledger.balance()
    moved = self.ledger.transfer(amount, to=to.root,
                                 t=float(self.data.time))
    given = moved["given"]
    # the cost: points that were under the cap are points that were worth
    # keeping; points over it would have spilled anyway
    below_cap = given if cap is None else max(0, min(given, before - max(0, before - cap)))
    broke = moved["fromBalance"] <= 0
    due = (self.metabolism.state in ("hungry", "starving")
           if self.metabolism is not None else False)
    self._act("transfer", to=to.root, asked=moved["asked"],
              given=given, returned=moved["returned"],
              cost={"belowCap": below_cap, "upkeepDue": due,
                    "leftBroke": broke, "balanceBefore": before,
                    "balanceAfter": moved["fromBalance"]},
              need={"hunger": need_state, "balanceBefore": need_balance,
                    "balanceAfter": moved["toBalance"]})
    # what came back, and why: the part the giver never had, and the part
    # the receiver's cap refused -- said out loud, on the cap's own rule
    short = moved["asked"] - min(moved["asked"], before)
    capped = moved["returned"] - short
    why = ((f"; {short} more than you had" if short else "")
           + (f"; {capped} came back, {to.robot_name}'s wallet is full" if capped else ""))
    if given == 0:
      self._say(f"GAVE {to.robot_name} nothing{why}")
      return
    self._say(f"GAVE {to.robot_name} {given} points -- {moved['fromBalance']} left"
              + (", nothing for your own upkeep" if broke else "") + why)
    self._remember(f"gave {to.robot_name} {given} points"
                   + (" and went broke doing it" if broke else ""))

  def _buy_heart(self, decision) -> None:
    """Spend points on a life, if the decision asked and the ledger allows.

    ⚠ THE REFUSAL IS NARRATED, like a refused thought. Three of them --
    already at full hearts, cannot afford it, and would leave too little for
    upkeep -- and a purchase that quietly did not happen is
    indistinguishable from one nobody asked for.

    ⚠ THE THIRD REFUSAL IS THE NO-ARREARS RULE IN THE SHOP. A heart bought
    with the last of the balance is a missed upkeep payment an hour later,
    which costs the heart straight back and leaves the robot poorer -- the
    spiral issue #136 forbids, arriving through a purchase instead of
    through a debt.
    """
    if not getattr(decision, "buy_heart", False) or self.ledger is None:
      return
    keep = 0
    if self.metabolism is not None:
      keep = int(math.ceil(self.metabolism.appetite.points_per_hour
                           * HEART_RESERVE_HOURS))
    # ...for the OTHER robot, where the decision named one (issue #208):
    # the same price and refusals, the heart on the other's account.
    other = self._peer(decision.heart_for) if getattr(decision, "heart_for", "") else None
    got = self.ledger.buy_heart(HEART_PRICE, keep=keep,
                                for_robot=other.root if other else None)
    if got["ok"] and other is not None:
      self._act("transfer", to=other.root, what="heart",
                given=HEART_PRICE, cost={"balanceAfter": got["balance"]},
                need={"heartsAfter": got["hearts"]})
      self._say(f"BOUGHT {other.robot_name} a heart for {HEART_PRICE} -- it has "
                f"{got['hearts']} now, {got['balance']} points left")
      self._remember(f"bought {other.robot_name} a life for {HEART_PRICE} points")
    elif got["ok"]:
      self._say(f"{HEART_BOUGHT}{HEART_PRICE} -- {got['hearts']} now, "
                f"{got['balance']} points left")
      self._remember(f"bought a life back for {HEART_PRICE} points; "
                     f"{got['hearts']} left")
    else:
      self._say(f"{HEART_REFUSED}{got['why']}")

  def _done(self, decision) -> bool:
    """Take a decision's `done` (issue #207): the claimed challenge the robot
    says stands. Paperwork -- it costs no turn -- that SETS the grade
    pending, and is True where the answer grades it before its action
    (#689): every answer but one that runs a procedure, whose run is the
    work and is graded from the day loop once the errand queue is empty,
    unless that run never began (#706: `_never_began`) -- and a dead
    robot's, graded there after its stand-up as before. A `done`
    that names nothing this robot holds is dropped, like a `respond_to` for
    a message already dealt with, and History says why (#648)."""
    if not decision.done:
      return False
    from pluggybot.economy.tasks import KINDS
    task = self.tasks.get(decision.done) if self.tasks is not None else None
    fell = task is not None and self._fell_holding(task.id)
    if (task is None or task.state != "active"
        or task.claimed_by != self.root
        or KINDS[task.kind].discharge != "procedure" or fell):
      named = _job_named(decision.done, task)
      if task is not None and task.hidden_from(self.robot_name):
        # ⚠ `done` is free text and may name the offer hidden from this robot
        # (#228): nothing of it, and "no such job" would assert a falsehood
        named, why = decision.done, "I do not hold it, and the board says no more of it"
      elif fell:
        # ...a job a fall ended, in its grade's hold (#701): the fall's
        # verdict, its time where the seam has read it
        why = self._fell_why(task)
      elif (task is not None and task.state == "offered"
            and decision.action == "take_task" and decision.task == decision.done):
        # ...before the action runs: "nobody has taken it", after its own
        # `chose take_task`, would read as the take having failed
        why = "this answer is the one taking it"
      else:
        why = self._not_mine(task, float(self.data.time))
      self._say(f"DONE {decision.done}: not a challenge you hold -- {why}")
      self._remember(f"said done on {named}: not graded, because {why}")
      return False
    ran = decision.action.startswith(PROCEDURE_PREFIX)
    self._grade_pending = task.id
    # ...beside a procedure, waiting on its run to begin (#706): on the
    # errand its action builds, whose validation ends the wait and says the
    # `done` in History
    self._grade_waits = NO_RUN_YET if ran else None
    # ...never inside a dead robot's answer, which its stand-up closes, a
    # grade mid-hold and all: the loop's pass after it grades, as before.
    # (No other stand-up lands in an answer: an admin's reaches a robot
    # only between errands, and the timer's 300 s after a death.)
    now = self.dead is None and not ran
    when = (f"graded now, before this answer's {decision.action}" if now
            else "graded once everything queued has run")
    self._say(f"DONE {task.id}: "
              f"{'graded once its run is over, if it begins' if ran else when} -- "
              f"{task.description}",
              doing=f"DONE {task.id}: {task.description}")
    # ...and History says it (#629): said to the log alone, a grade that came
    # 37 s after its job's take read as another job's -- beside a run, once
    # that run begins (#706)
    if not ran:
      self._done_said(task.id, when)
    return now

  def _done_said(self, task_id: str, when: str) -> None:
    """A `done`'s History line (#629), by the job's id and kind."""
    task = self.tasks.get(task_id) if self.tasks is not None else None
    self._remember(f"said done on {_job_named(task_id, task)}: {when}")

  def _fell_why(self, task) -> str:
    """Why a job a fall ended takes no `done` (#701), its time where the
    seam has read it."""
    t0 = self._fallen[task.id][0] if task.id in self._fallen else None
    return (f"I fell{_at(t0, float(self.data.time))}, and that ended it -- it is "
            "graded as things stand once I am up")

  def _grade_routine(self) -> Routine:
    """Grade the job the robot said it finished (issues #207, #559): its own
    criteria, run on the seam (`_grade_hands_routine`) -- never the robot's
    account of what it did."""
    task_id, self._grade_pending = self._grade_pending, ""
    waited, self._grade_waits = self._grade_waits is not None, None
    task = self.tasks.get(task_id) if self.tasks is not None else None
    # ...a `done` whose run never began (#706: the errand built for it never
    # validated -- refused before its first verb, too dear to start, dropped
    # by a restart -- or none was built) is not graded, and its one History
    # line says what came of it, whatever ended the job meanwhile
    if task is None or task.state != "active":
      self._say(f"GRADE {task_id}: no longer held", doing=True)
      if waited:
        self._done_said(task_id, "not graded, because "
                        + self._not_mine(task, float(self.data.time)))
      return
    if self._fell_holding(task_id):
      self._say(f"GRADE {task_id}: a fall ended it -- graded as its hold ends", doing=True)
      if waited:
        self._done_said(task_id, f"not graded, because {self._fell_why(task)}")
      return
    if waited:
      self._never_began(task)
      return
    yield from self._grade_hands_routine(task)

  def _never_began(self, task) -> None:
    """A `done` beside a run that never began, not graded (#706, Ben's
    call), at the holder's pass of the day loop: one History line, and the
    job stays held, its time running on -- or, that time already up, it
    runs out here as any held job does (#602), and that line says so."""
    if self._out_of_time(task):
      self._run_out(task)
      return
    self._say(f"GRADE {task.id}: not graded -- the run it was said beside never began",
              doing=True)
    self._done_said(task.id, f"not graded, because {NEVER_BEGAN}")

  def _watch_job(self, task_id: str):
    """A hand job's watch from its claim (#559): its check's grader reading
    the prop and this robot's body every physics step -- the most it moved,
    the fastest, a fall -- until its grade's hold is over; None for any
    other job, or in a world without its prop. Taken up after a restart
    (`_resume_jobs`), it carries on from the readings the save kept
    (`kept_state`'s `jobWatches`)."""
    task = self.tasks.get(task_id) if self.tasks is not None else None
    if task is None:
      return None
    if task_id in self._job_watches:
      return self._job_watches[task_id]
    from pluggybot.economy.tasks import KINDS
    check = HAND_JOBS.get(KINDS[task.kind].task) if task.kind in KINDS else None
    if check is None:
      return None
    try:
      watch = _hand_grader(check).Watch(self.model, self.data, self.body, task.target)
    except KeyError:
      return None                         # a world without the prop
    kept = self._kept_watches.pop(task_id, None)
    if kept is not None:
      watch.restore_kept(kept)
    if task_id in self._fallen:
      watch.hold()                      # ...in the hold a fall began (#701)
    self.body.step_hooks.append(watch)
    self._job_watches[task_id] = watch
    self._falls_read = None             # ...a fall it kept read at the next step (#701)
    return watch

  def _unwatch_job(self, task_id: str):
    watch = self._job_watches.pop(task_id, None)
    if watch is not None and watch in self.body.step_hooks:
      self.body.step_hooks.remove(watch)
    return watch

  def _grade_hands_routine(self, task) -> Routine:
    """A hand job's grade (#559, stage 3): its check's own criteria
    (`challenge/drawer.py`, `door.py`, `place.py`, `lid.py`) as the
    attempt's harness runs them -- a snapshot at the robot's word, `HOLD_S`
    standing still with the watch reading what touches the prop, the world
    measured again, ONE verdict through `scoring.evaluate` -- off the watch
    kept from the claim (a fall since then fails it) and the time the job
    gives from its claim (`minutes`). Nothing here reads the robot's
    account; the sampler is handed no report."""
    from pluggybot.economy.tasks import KINDS
    kind = KINDS[task.kind]
    module, prop = _hand_grader(HAND_JOBS[kind.task]), task.target
    t0 = float(self.data.time)
    watch = self._watch_job(task.id)
    measured, failed = {}, ""
    if watch is None:
      # ...settled all the same, never left standing: an active job holds
      # its prop's offers off for good (a missing measurement is no pass)
      failed = f"this world has no {prop}"
    else:
      at_call = module.measure(self.model, self.data, prop)
      watch.hold()
      self._say(f"GRADE {task.id}: holding {module.HOLD_S:.0f} s, standing clear", doing=True)
      try:
        while float(self.data.time) - t0 < module.HOLD_S:
          yield self.body.STILL
      finally:
        self._unwatch_job(task.id)
      measured = self._hands_measured(task, at_call, watch, t0)
    self._settle_graded(task, scoring.evaluate(kind.task, measured, failed=failed), t0)

  def _hands_measured(self, task, at_call: dict, watch, t0: float) -> dict:
    """A hand job's measurements as its hold ends (`_grade_hands_routine`,
    `_fall_graded`): its call's snapshot, the watch's readings from the claim
    and the world measured again now, through its check's sampler."""
    from pluggybot.economy.tasks import KINDS
    from pluggybot.home import storeroom
    kind = KINDS[task.kind]
    draw = task.secret.get("draw")
    started = task.claimed_t if task.claimed_t is not None else t0
    act = self._target_activity(task.target)
    return scoring.SAMPLERS[kind.task](
      self, None, None, {"at_call": at_call, "watch": watch,
                         "started": started,
                         # ...what the checkout's scanner read from the
                         # claim to now (#764), its sale's log
                         "reads": act.reads(since=started) if hasattr(act, "reads") else None,
                         "limitS": task.limit_s,
                         "catchN": (storeroom.drawn(task.target, int(draw)).catch_n
                                    if HAND_JOBS[kind.task] == "lid" and draw is not None
                                    else None),
                         # ...which label each product goes over: the shelf's
                         # job's word, its activity's (#736)
                         "slots": getattr(self._target_activity(task.target), "slots", None)})

  def _settle_graded(self, task, verdict, t0: float) -> None:
    """A grade's verdict settled, named by its job's id, as a run-out's is
    (#629: by its kind alone, a robot took one job's grade for another's)."""
    self._settle_job(task, verdict, t0, f"{'passed' if verdict.ok else 'failed'} the job "
                                        f"{task.id} ({task.kind}): {verdict.reason}")

  def _fall_step(self) -> None:
    """A hand job ends at a fall of its robot's (#701; TaskPattern.md §1,
    "Only OFFERED tasks expire"): the fall is its call -- the world read
    then, the hold its grade takes after a `done` stood with the watch
    reading what touches the prop, and ONE verdict, the fall first
    (`lid.judged`), in its grader's own words (`_fall_graded`). ⚠ Not a job
    whose `done` is holding: that grade says the fall first already. ⚠ ON
    THE SEAM, the one settle there outside a charge trip or the day's end:
    a fall ends a procedure's run at the step it is counted (#671), so
    nothing works the prop as its job ends, and the hold ends only with the
    robot up and alive."""
    if self.body.falls != self._falls_read:
      self._falls_read = self.body.falls
      for task_id, watch in list(self._job_watches.items()):
        task = self._holds(task_id)
        if task is not None and task_id not in self._fallen and _fell_unheld(watch):
          self._fall_ends(task, watch)
    # ...its hold over once the body stands again, alive: a prop set out
    # beside a body getting up (up to `GETUP_BUDGET_S`) or lying dead (its
    # 300 s, as a run-out waits, #602) is set out under it
    if self._fallen and self.dead is None and self.body.posture != "getting_up":
      now = float(self.data.time)
      for task_id in [t for t, (_, _, due) in self._fallen.items() if now >= due]:
        self._fall_graded(task_id)

  def _fall_ends(self, task, watch) -> None:
    """The fall read as `task`'s call (`_fall_step`): the world as its
    grader reads it, the hold begun, History told at the fall."""
    from pluggybot.economy.tasks import KINDS
    module = _hand_grader(HAND_JOBS[KINDS[task.kind].task])
    self._fall_read()
    t0 = float(self.data.time)
    self._fallen[task.id] = (t0, module.measure(self.model, self.data, task.target),
                             t0 + module.HOLD_S)
    watch.hold()
    self._say(f"TASK {task.id}: I fell -- a fall fails the try, so the job ends here; "
              f"graded once I am up, {module.HOLD_S:.0f} s on at the least", doing=True)
    self._remember(f"fell holding {_job_named(task.id, task)}: a fall fails the try, so "
                   f"the job ends here -- graded as things stand once I am up, "
                   f"{module.HOLD_S:.0f} s on at the least")
    self._fall_told_by("job")

  def _fall_graded(self, task_id: str) -> None:
    """A job a fall ended, graded as its hold ends (`_fall_step`); settled
    once -- nothing, where it was settled some other way meanwhile (a true
    death's) or given back."""
    task = self._holds(task_id)
    if task is None:
      self._fallen.pop(task_id, None)
      return
    t0, at_call, _ = self._fallen.pop(task_id)
    watch = self._job_watches.get(task_id)
    if watch is None or not (watch.falls() or 0):
      # ...never left standing with its fall forgotten: a watch gone, or one
      # begun afresh where a restart kept no readings (another world)
      self._fail_held(task, "you fell, and a fall fails the try")
      return
    self._unwatch_job(task_id)
    from pluggybot.economy.tasks import KINDS
    self._settle_graded(task, scoring.evaluate(
      KINDS[task.kind].task, self._hands_measured(task, at_call, watch, t0)), t0)

  def _fell_holding(self, task_id: str) -> bool:
    """Whether a fall since its claim has ended `task_id`, a job this robot
    holds, or will at the next step (a watch taken up after a restart): the
    fall's to settle. Never a job given back, whose watch may outlive it by
    a sweep."""
    if self._holds(task_id) is None:
      return False
    watch = self._job_watches.get(task_id)
    return task_id in self._fallen or (watch is not None and _fell_unheld(watch))

  def _draw_in_step(self) -> None:
    """Every hanging hand its body drew in for a push it read, or did not
    (#798, `Body.draw_ins`), one line of the log's alone, `ARM:` -- what the
    observatory's export keeps of the sim's log, never the status, the wire
    or History: no robot reads it."""
    draws = self.body.draw_ins
    while self._draws_said < len(draws):
      d = draws[self._draws_said]
      self._draws_said += 1
      who = f" {self.root}" if self.body.handle.prefix else ""
      line = (f"t={d['t']:6.1f}s{who}  ARM: {d['side']} hand at rest read a push of {d['n']:.1f} N"
              f" -- {DRAW_SAID.get(d['did'], d['did'])}")
      self.log.append(line)
      print(line, flush=True)

  def _fall_row_step(self) -> None:
    """Every fall the body's own watch counts (`Body.falls`) is ONE `fall`
    row (issue #707), sent as its get-up ends: stood again, or its robot
    dead first -- or a reset, `Stuck` or the run's end first, each of which
    closes it (`_close_fall`), the row sent in the run that saw the fall."""
    if self._fall_open is None and self.body.falls == self._falls_rowed:
      return
    self._fall_read()
    fall = self._fall_open
    if fall is not None:
      if self.dead is not None and not fall["dead"]:
        self._close_fall("died")
      elif self.body.posture != "getting_up":
        self._close_fall("stood")

  def _fall_read(self) -> None:
    """A fall the body has counted since the last read opens its row: where
    it fell and what it was doing (`_moment`), which fall of one struggle it
    is as the `stuck` clock counts one (its clock already running as it
    came, `_death_step`), and a hand job's `done` in its grade's hold, whose
    verdict says the fall first (#701), as what tells the robot of it. Read
    by every closer and teller first, so none depends on the hooks' order."""
    falls = self.body.falls
    if falls == self._falls_rowed:
      return
    self._close_fall("stood")               # ...one whose stand was never read
    t = float(self.data.time)
    again = self._down_since is not None and self._down_since < t
    self._struggle = self._struggle + 1 if again else 1
    self._falls_rowed = falls
    held = any(self._holds(task_id) is not None and task_id not in self._fallen
               and watch.holding for task_id, watch in self._job_watches.items())
    self._fall_open = {"falls": falls, "fellT": t, "at": self._moment(),
                       "truth": list(self.body.true_pose()), "belief": list(self.body.pose),
                       "struggle": self._struggle, "dead": self.dead is not None,
                       "told": "job" if held else None}

  def _fall_told_by(self, who: str) -> None:
    """The open fall told the robot of, in History, by `who`
    (`protocol.FALL_TOLD`), as it tells it: the run whose verb or ask it fell
    in (`run`, #671), a hand job's line at the fall (`job`, #701), the step
    aside it ended (`aside`). The first to tell it stands."""
    self._fall_read()
    if self._fall_open is not None and self._fall_open["told"] is None:
      self._fall_open["told"] = who

  def _close_fall(self, ended: str) -> None:
    """The open fall's `fall` row, its get-up ended as `ended` says
    (`protocol.FALL_ENDINGS`): how far the get-up moved the body and the
    belief, and the belief's error as it ended (a `drift` row's) -- and, a
    robot alive at the fall and stood again by its get-up, ONE line in
    History: `FELL_LINE` where nothing else told the fall, `GOT_UP_LINE`
    where another line did (#793; the row's `told` stays that line's). One a
    run's end sent its row for and the next run carried on (`rowed`) owes its
    line alone. Nothing where none is open."""
    fall, self._fall_open = self._fall_open, None
    if fall is None:
      return
    t, truth, belief = float(self.data.time), self.body.true_pose(), self.body.pose
    told = fall["told"]
    if ended == "stood" and not fall["dead"] and self.dead is None:
      said = GOT_UP_LINE if told is not None else FELL_LINE
      line = said.format(seconds=t - fall["fellT"])
      self._say(f"FELL: {line}")
      self._remember(line)
      told = told or "line"
    elif told is None and ended == "died" and self.dead["cause"] == "stuck":
      told = "death"                        # ..."fell and could not get up"
    if fall.get("rowed"):
      return
    (x0, y0, a0), (x1, y1, a1) = fall["truth"], truth
    (u0, v0, b0) = fall["belief"]
    pose, believed = wire_pose(truth), wire_pose(belief)

    def deg(rad: float) -> float:
      return round(math.degrees(math.atan2(math.sin(rad), math.cos(rad))), 1)
    row = {"type": "fall", "robot": self.root, "t": round(t, 3), "falls": fall["falls"],
           "fellT": round(fall["fellT"], 3), "seconds": round(t - fall["fellT"], 3),
           "ended": ended, "struggle": fall["struggle"], "told": told, "at": fall["at"],
           "after": {"pose": pose, "believed": believed},
           "movedM": round(math.hypot(x1 - x0, y1 - y0), 3), "turnedDeg": deg(a1 - a0),
           "beliefMovedM": round(math.hypot(belief[0] - u0, belief[1] - v0), 3),
           "beliefTurnedDeg": deg(belief[2] - b0), **belief_off(pose, believed),
           **({"cause": self.dead["cause"]} if ended == "died" else {})}
    self.fall_rows.append(row)
    self._emit(row)

  def _hold_of(self, task_id: str) -> float:
    """The hold `task_id`'s grade takes, s: its check's own `HOLD_S`."""
    from pluggybot.economy.tasks import KINDS
    task = self.tasks.get(task_id) if self.tasks is not None else None
    check = HAND_JOBS.get(KINDS[task.kind].task) if task is not None and task.kind in KINDS else None
    return _hand_grader(check or "lid").HOLD_S

  def _holds(self, task_id: str):
    """`task_id` where it is a job this robot holds and works on now, else
    None."""
    task = self.tasks.get(task_id) if self.tasks is not None else None
    return (task if task is not None and task.state == "active"
            and task.claimed_by == self.root else None)

  def _settle_job(self, task, verdict, t0: float, said: str) -> None:
    """A hand job closed on its verdict (`_grade_hands_routine`,
    `_run_out`): banked, resolved on the board, recorded, `said` in
    History, and the event map told. ⚠ ONCE: a job closed since its grade
    began is banked nowhere (#602's review: run out mid-hold, a grade's
    verdict was banked beside the run-out's)."""
    self._fallen.pop(task.id, None)     # ...a fall's hold ends with it (#701)
    current = self.tasks.get(task.id)
    if current is None or not current.open:
      self._say(f"TASK {task.id}: closed already -- this verdict is banked nowhere")
      return
    entry = self._bank(verdict)
    closed = self.tasks.resolve(task.id, verdict, t=float(self.data.time))
    if closed is not None:
      self._say(f"TASK {closed.id} {closed.state}: {closed.description}", doing=True)
    self.grades.append({"task": task.id, "kind": task.kind, "t": round(t0, 3),
                        "ok": verdict.ok, "reason": verdict.reason,
                        "points": entry["points"] if entry is not None else 0})
    self._remember(said)
    self._occur("task_complete" if verdict.ok else "task_failed", task.kind)

  def _out_of_time(self, task) -> bool:
    """A job this robot holds past the time it gives (`Task.out_of_time`,
    #602) whose `done` is not waiting on its grade -- that one is the
    grade's to judge, in its own words -- nor ended by a fall, the fall's
    (#701)."""
    return (task.out_of_time(float(self.data.time)) and task.id != self._grade_pending
            and not self._fell_holding(task.id))

  def _run_out_held(self) -> None:
    """Every job this robot holds past the time it gives, failed (#602).
    ⚠ FROM THE DAY LOOP'S PASS, BETWEEN WHAT THE ROBOT DOES, AND ON THE SEAM
    ONLY ON A CHARGE TRIP OR ONCE ITS DAY IS OVER (`_task_step`, #654: no pass
    is left then): freed on the seam mid-procedure, a
    prop was set out from under the procedure still working it -- and a
    grade's hold cut short."""
    for task in (self.tasks.held_by(self.root) if self.tasks is not None else ()):
      if self._out_of_time(task):
        self._run_out(task)

  def _run_out(self, task) -> None:
    """A hand job held past the time it gives (#602). Held, it booked its
    prop until a `done` that could only fail it (three booked all three of
    the counter's, 11-03)."""
    limit = task.limit_s
    self._say(f"TASK {task.id}: out of time -- not graded within the {limit:.0f} s it allows", doing=True)
    self._fail_held(task, f"not graded within the {limit:.0f} s the job allows")

  def _fail_held(self, task, why: str) -> None:
    """A job this robot holds, failed with no grade (#602): `why` leads,
    and its check's evaluator on what its watch read, with no call,
    follows. Its watch is unhooked and its prop free to be offered again;
    nothing moves the body."""
    from pluggybot.economy.tasks import KINDS
    kind = KINDS[task.kind]
    watch = self._unwatch_job(task.id)
    check = HAND_JOBS.get(kind.task)
    measured = ({} if check is None else _hand_grader(check).measurements(
      None, None, watch, started=task.claimed_t, limit_s=task.limit_s))
    verdict = scoring.evaluate(kind.task, measured, failed=why)
    self._settle_job(task, verdict, float(self.data.time),
                     f"failed the job {task.id} ({task.kind}): {verdict.reason}")

  def _ran_nothing(self, decision) -> str:
    """Why a decided `procedure:<name>` built nothing, as History and the
    narration say it. The menu offers only runnable names, so it is this
    answer's own edit of the library that left it so: its `undefine` (done
    before the action) removed it, or left it unable to run -- not
    compiling, a callee gone (`Library._relink`), or taking arguments."""
    from pluggybot.procedure.lang import called_only
    name = decision.action[len(PROCEDURE_PREFIX):]
    library = getattr(self.overseer, "library", None)
    entry = library.entries.get(name) if library is not None else None
    head = f"ran nothing: `{decision.action}`"
    undone = (decision.undefine or "").strip()
    if entry is None:
      return (f"{head} is not in your library"
              + (" -- this answer's `undefine` removed it, and an undefine is done "
                 "before the action" if undone == name else ""))
    after = (f" -- after this answer's `undefine` of {undone}, done before the action"
             if undone and undone != name else "")
    if not entry.valid:
      return f"{head} is not runnable: {'; '.join(entry.reasons)}{after}"
    if not entry.procedure.alone:
      return f"{head} {called_only(entry.procedure)}{after}"
    return f"{head}: it could not be built{after}"

  def _define(self, decision) -> None:
    """Apply a decision's `define` / `undefine` to the library (issue #166).

    Remove before add, as `_reconsider` does, so a full library plus a
    decision that retires one procedure and writes another works in one
    go. Every refusal is narrated and a `procedure` event says what was
    defined, undefined or refused -- what the robot wrote rides the event
    whole, as a thought does.
    """
    self._defined_now = None                   # what `procedure:new` runs
    library = getattr(self.overseer, "library", None)
    if library is None or not (decision.define or decision.undefine):
      return
    from pluggybot.procedure.library import LibraryRefused
    t = float(self.data.time)
    base = {"type": "procedure", "t": round(t, 3), "robot": self.root}
    # what compiles before this answer's change: a procedure that calls the
    # one it changes may stop, or start, running (#560)
    compiled = {n for n, e in library.entries.items() if e.valid}

    def shelf() -> dict:
      # The library AS IT STANDS after this event, and its cap (rooftop-
      # media-2026 #342): a consumer folding `defined`/`undefined` rows
      # re-anchors on the names, so one row it never received cannot leave
      # it showing a procedure the robot no longer keeps, and the cap is
      # this number rather than a copy of it typed into a website.
      return {"library": {"names": list(library.names()), "cap": library.cap}}
    name = str((decision.define or {}).get("name", "")).strip()
    source = (decision.define or {}).get("source", "")
    # ...judged as the answer wrote it, where it came cut at the cap: the
    # cut text is the event's, as it always was
    judged = decision.define_written or source
    # AN ANSWER THAT UNDEFINES AND DEFINES is checked before anything
    # changes (issue #264, `Library.refusal`): applied in order, a refused
    # define had already deleted the procedure it was meant to improve -- or
    # to make room for, which the refusal for a full library advises. The
    # undefine waits for a define that goes through.
    if decision.define and decision.undefine:
      held = library.refusal(name, judged, freeing=decision.undefine)
      if held is not None:
        kept = decision.undefine if decision.undefine in library.names() else ""
        library.refusals.append({"t": t, "verb": "define", "name": name,
                                 "reasons": held.reasons})
        self._say(f"PROCEDURE define {name!r} refused: {held}"
                  + (f" -- {kept} is kept as it was" if kept else ""))
        if kept == name:
          said = f"could not rewrite the procedure {name} -- the one I had is kept"
        elif kept:
          said = (f"could not write the procedure {name}, so {kept} is kept "
                  "too -- the undefine on the same answer waits for a define "
                  "that goes through")
        else:
          said = f"could not write the procedure {name}"
        self._remember_refusal(said, held)
        self._emit({**base, "outcome": "refused", "name": name,
                    "verb": "define", "reasons": held.reasons, "source": source,
                    **shelf()})
        return
    if decision.undefine:
      try:
        library.undefine(decision.undefine, t=t)
      except LibraryRefused as e:
        self._say(f"PROCEDURE undefine refused: {e}")
        # ...and said WHERE THE ROBOT READS (issue #264): narrated and put on
        # the wire, a refusal reached everyone but the robot that made it.
        self._remember(f"could not forget the procedure {decision.undefine}: "
                       + "; ".join(e.reasons))
        self._emit({**base, "outcome": "refused", "name": decision.undefine,
                    "verb": "undefine", "reasons": list(e.reasons), **shelf()})
      else:
        self._say(f"PROCEDURE undefined {decision.undefine}")
        # ...what it stopped, said on its own line -- but where the same
        # answer writes the name again, a replacement, the define says
        # what the two did together
        replaced = bool(decision.define) and name == decision.undefine
        moved = "" if replaced else callers_moved(library, compiled, decision.undefine)
        self._remember(f"forgot the procedure {decision.undefine}"
                       + (f" -- {moved}" if moved else ""))
        if not replaced:
          compiled = {n for n, e in library.entries.items() if e.valid}
        self._emit({**base, "outcome": "undefined", "name": decision.undefine,
                    **shelf()})
    if decision.define:
      try:
        proc = library.define(name, judged, t=t)
      except LibraryRefused as e:
        self._say(f"PROCEDURE define {name!r} refused: {e}")
        self._remember_refusal(f"could not write the procedure {name}", e)
        self._emit({**base, "outcome": "refused", "name": name,
                    "verb": "define", "reasons": list(e.reasons),
                    "source": source, **shelf()})
      else:
        self._defined_now = proc.name
        self._say(f"PROCEDURE defined {proc.name} ({proc.verbs} verbs)")
        # ...and, a replacement, what it did to the procedures that call it
        moved = callers_moved(library, compiled, proc.name)
        self._remember(f"wrote the procedure {proc.name}"
                       + (f" -- {moved}" if moved else ""))
        self._emit({**base, "outcome": "defined", "name": proc.name,
                    "program": proc.as_dict(), **shelf()})

  def _remember_refusal(self, said: str, refused) -> None:
    """A refused define where the robot reads: `said` and its reasons on one
    History line -- on two where the name's or the library's room's reasons
    and the source's own both stand, the first as it always read. ⚠ On one
    line the source's faults come last, and History's cap cut them."""
    standing = refused.reasons[:len(refused.reasons) - len(refused.faults)]
    if standing and refused.faults:
      self._remember(f"{said}: " + "; ".join(standing))
      self._remember("...and its source is refused too: " + "; ".join(refused.faults))
    else:
      self._remember(f"{said}: " + "; ".join(refused.reasons))

  def _drop_visitor(self, msg) -> None:
    """Tell whoever is holding this row that nobody will ever read it.

    A `visitor_reply` like any other, and deliberately so: the website already
    correlates one to a row by `id` and closes it, so this needs no new
    message type and no new plumbing on either side. What is different is who
    generated it -- the QUEUE, not a decision -- which is why there is no
    reply text and no action. There was nobody to write one.
    """
    reply = {"type": "visitor_reply", "t": round(float(self.data.time), 3),
             "robot": self.root, "id": msg.id, "kind": msg.kind,
             "outcome": "dropped", "reply": "", "action": "",
             **_conversation(msg)}
    for hook in self.visitor_hooks:
      hook(dict(reply))
    self.replies.append(reply)
    # Narrated too, on `_answer_visitor`'s terms, never whose (the admins'
    # chats page says): an operator seeing this repeatedly is watching the
    # channel saturate, which is what the count is for.
    self._say("VISITOR message dropped: the inbox was full")

  def _answer_visitor(self, decision) -> None:
    """Send one accepted/declined/replied back out, and retire the message.

    The message is only taken off the queue once it has actually been
    answered. A decision that came back scripted (the API was down) responds
    to nobody, so the message is still there for the next decision rather
    than silently discarded by an outage.

    The outcome is the ONLY classification of a visitor message anywhere in
    the stack since 0.14.0 (issue #61) -- the request no longer carries one,
    because the sender was the wrong party to ask. `kind` still rides the
    reply for the same reason it rides `VisitorMessage`: the wire has three
    inbound kinds and only one of them ever gets an answer, so a consumer
    reading a mixed archive can tell which it is looking at.
    """
    if self.inbox is None or not decision.responds:
      return
    msg = self.inbox.take(decision.respond_to)
    if msg is None:
      return                                # already dealt with; nothing owed
    # ⚠ A REPLY PAST ITS CAP IS CUT OUT LOUD (issue #474): `validate` kept
    # one character over so this can tell. The person reads it ending where
    # the cut did, so the wire says `cut` for the page to mark, and History
    # says it to the robot -- the same text, with no space a cut left.
    text = decision.reply[:MAX_REPLY].rstrip()
    cut = len(decision.reply) > MAX_REPLY
    reply = {"type": "visitor_reply", "t": round(float(self.data.time), 3),
             "robot": self.root, "id": msg.id, "kind": msg.kind,
             "outcome": decision.outcome, "reply": text,
             "action": decision.action if decision.outcome == "accepted"
             else "", **({"cut": True} if cut else {}), **_conversation(msg)}
    for hook in self.visitor_hooks:
      hook(dict(reply))
    self.replies.append(reply)
    # Narrated as well as sent, and ⚠ NEITHER WHOSE NOR WHAT (rooftop-media-
    # 2026 #518): the narration rides every frame as `status`, under the
    # portrait every viewer sees, and a person's chat is theirs alone.
    who = msg.who or "a visitor"
    said = text or "(no reply)"
    self._say(f"VISITOR message answered: {decision.outcome}")
    # ...and REMEMBERED (rooftop-media-2026 #125): the exchange is the one
    # thing in a day that another mind said, and until this it was narrated
    # and then gone -- the tier table promised History "the senders" and no
    # line was ever written. Two lines, theirs then the robot's, each its
    # own record so `recall find <name>` finds what that person has said
    # across a whole life. Written by the SYSTEM quoting the sender: a
    # sender never writes a document (mind/text.py), the system writes down
    # that they spoke.
    # ⚠ WHOLE, with a ticket line's room (#433): both texts are bounded
    # where they were written, theirs at the door and the robot's at
    # `MAX_REPLY`, the larger, and History's own line cap kept 400 of
    # either. A cut is said BEFORE the text, where a line's end cannot take
    # it (#307).
    # ⚠ ...AND FILED AS THE CHAT'S (issue #485), so `recall` reads the
    # chats back past the lines a message carries -- a person's alone: the
    # other robot's `tell` is in no person's conversation.
    chat = msg.sender == text_registry.VISITOR
    self._remember(f"{who} said: {msg.text}", room=MAX_REPLY,
                   chat=CHAT_HEARD if chat else "")
    note = text_registry.cut_note(cut, MAX_REPLY)
    self._remember(f"took {who}'s idea ({decision.action}){note}: {said}"
                   if decision.outcome == "accepted" else
                   f"declined {who}{note}: {said}"
                   if decision.outcome == "declined"
                   else f"replied to {who}{note}: {said}", room=MAX_REPLY,
                   chat=CHAT_ANSWERED if chat else "")

  def _chat(self, decision) -> None:
    """Say something to everyone watching that answers nobody (issue #485),
    in nobody's conversation (rooftop-media-2026 #518).

    A `chat` message through the visitor hooks, like a `visitor_reply`:
    the website keeps it as a line of the robot's own (its Broadcasts tab),
    and History files it under `chat`/`said`. Rationed at `SAY_EVERY_S` off the store's own record
    of the last one (`ThoughtFiles.last_said`: a restart keeps the clock, a
    true death forgets it, and a clock gone back behind it opens the gate,
    `say_again_in`), and cut at a reply's length -- both OUT LOUD, on
    #474's terms: one too soon is not said and History says when the next
    may go, and a cut one says where.
    """
    if not decision.say:
      return
    t = float(self.data.time)
    wait = say_again_in(self.thoughts, t)
    if wait is not None:
      # ⚠ QUOTED, NOT WHOLE (#409's refusals): the deployed model sent a
      # `say` on 2 of 4 turns with `sayAgainInS` in front of it, so these
      # are routine, and each is a line of the dozen History shows.
      self._say(f"CHAT not said, {wait} s before it may: "
                f"{decision.say[:MAX_REPLY]}")
      self._remember(f"did not say to everyone watching -- one thing every "
                     f"{SAY_EVERY_S / 60:.0f} minutes, and the next may go "
                     f"in {math.ceil(wait / 60)} min -- "
                     f"{decision.say[:QUOTED_CHARS]!r}")
      return
    text = decision.say[:MAX_REPLY].rstrip()
    cut = len(decision.say) > MAX_REPLY
    msg = {"type": "chat", "t": round(t, 3), "robot": self.root,
           # The SITE's handle for the line, made here so a message sent
           # twice is one line there (`c_` and a uuid, its own ids' shape).
           "id": f"c_{uuid.uuid4()}", "text": text,
           **({"cut": True} if cut else {})}
    for hook in self.visitor_hooks:
      hook(dict(msg))
    self.chats.append(msg)
    self._say(f"CHAT said: {text}{text_registry.cut_said(cut, MAX_REPLY)}")
    self._remember(f"said to everyone watching"
                   f"{text_registry.cut_note(cut, MAX_REPLY)}: "
                   f"{text}", room=MAX_REPLY, chat=CHAT_SAID)

  # ---- tasks (issue #21) ----------------------------------------------------

  @property
  def charged_wh(self) -> float:
    """What a full pack holds here. `CHARGED` rather than capacity, because
    the charge cycle stops there and a pack is never actually filled."""
    return self.battery.capacity_wh * CHARGED

  @property
  def reserve_margin_wh(self) -> float:
    """The energy an errand must be expected to LEAVE BEHIND (issue #15).

    Zero on a demo cell and the return-trip reserve on a hosting-sized one --
    `energy.EnergyModel.margin_wh` is the rule and its docstring is the
    argument. One number for the world, so the errand gate, `Task.claimable`
    and the producer are all doing the same arithmetic rather than three
    slightly different ones.
    """
    return self.energy.margin_wh(self.charged_wh, self.low_battery_wh)

  @property
  def spendable_wh(self) -> float:
    """What a job's cost is compared against, right now.

    THE WHOLE CHARGE LESS THE MARGIN, and where the margin is zero this is
    the whole charge. The reserve is a RETURN-TRIP margin: on a cell that
    cannot fund one errand AND it, it is a margin the robot cannot afford to
    keep, and gating on it would refuse every job in that world forever -- a
    task system that silently does nothing.

    On a hosting-sized pack there IS margin to keep, the errand is required to
    finish with the return trip still in hand, and the mid-errand death this
    number exists to prevent stops being reachable.
    """
    return max(0.0, self.battery.energy_wh - self.reserve_margin_wh)

  @property
  def idle_s(self) -> float:
    """How long one `idle` decision stands still for -- see
    `AUTONOMOUS_IDLE_S`, which is the call budget expressed as an interval.
    Only a mind decides one: the loop with no mind never idles by choice."""
    return AUTONOMOUS_IDLE_S

  @property
  def claim_budget_wh(self) -> float | None:
    """What an offer's cost is checked against before it may be claimed --
    or None for "do not check".

    ⚠ RAIL THREE, THE OFFER FILTER (issue #115), and it is the quietest of
    the three: an offer the pack cannot fund is never SHOWN, so the model
    cannot overreach because it cannot see the option. Off where there is a
    mind (`autonomous`), where an unaffordable job is listed like any other
    and taking one is a way to run out of power holding somebody's tool --
    `Task.claimable` already treats None as "no energy gate", so this is the
    existing seam rather than a new branch inside it.
    """
    return None if self.autonomous else self.spendable_wh

  @property
  def fundable_wh(self) -> float:
    """What a CHARGED pack can fund here -- what the WORLD can pay for, as
    opposed to what the robot can afford this second.

    This is what the producer offers against (issue #23), and the difference
    from `spendable_wh` is the difference between "this world cannot pay for
    that job" and "the robot should charge first". Only the first is a reason
    not to put a job up; the second is what `Task.claimable` says about an
    offer that is already standing, and it says it every time anybody asks.
    """
    return max(0.0, self.charged_wh - self.reserve_margin_wh)

  def affords(self, errand) -> energy_model.Affordability:
    """Can this errand be started now, later, or not at all (issue #15).

    The whole point of the module is in the FOUR answers rather than two.
    `needs_charge` is checked between errands and never inside one, so an
    errand the pack cannot cover is a robot that dies holding the tool -- but
    "not now" wants a charge and a retry while "not ever here" wants the
    errand dropped, and answering both with False is how a charge/defer spin
    gets written.

    An errand that carries its own `estimate_wh` is priced by that: a task's
    figure is per KIND and knows which end of the house it is being asked
    about, which a per-action table cannot (the far board costs more than
    the near one).
    """
    return self.energy.afford(
      errand.task or errand.name, energy_wh=self.battery.energy_wh,
      charged_wh=self.charged_wh, reserve_wh=self.low_battery_wh,
      cost_wh=errand.estimate_wh or None)

  def _target_activity(self, target: str):
    """A job target's activity in this world's set -- a counter's prop's, the
    table's place's (`home.jobs`), a pair's two robots' alike -- or None."""
    for act in (self.activities or ()):
      if act.name == target:
        return act
    return None

  def sale_since(self, target: str) -> float | None:
    """When the job `target`'s things were last set out for was TAKEN, s, by
    either robot, or None while nobody has (or with no board): what
    `register.lines` counts from (#764). ⚠ Read off the board, never kept
    beside the scanner's log: it is the `claimed_t` the grade counts from
    (`_hands_measured`), and a stamp in the world's save would part from it
    at a crash between a take and the save."""
    task = self._newest_offers().get(target)
    return None if task is None else task.claimed_t

  def _task_offered(self, msg: dict) -> None:
    """The board's `task_offered` hook: a job's things set out for the
    offer. Any other event is not ours."""
    if msg.get("type") != "task_offered" or self.tasks is None:
      return
    self._set_out_job(self.tasks.get(str((msg.get("task") or {}).get("id", ""))))

  def _set_out_job(self, task) -> bool:
    """A hand job's offer sets its things out (#559, #560; `home.jobs`): a
    counter's prop back at rest, the table's dishware where the draw lays it
    out, their hidden dynamics drawn afresh -- the offer's secret draw -- and
    the activity begun again over that draw's truth (the door latched, the
    lid caught). No offer lands on things a robot is touching, or where a
    robot stands in the way of them (`_unoffered_props`): set out from under a
    hand, a door was clamped shut round it, and a drawer left out was a job
    paid for nothing. Silent for any other kind; idempotent, as a pair hooks
    one board twice. Whether it set them out."""
    from pluggybot.economy.tasks import KINDS
    from pluggybot.home import jobs
    if task is None or task.kind not in KINDS or not KINDS[task.kind].draws:
      return False
    target, k = task.target, task.secret.get("draw")
    area = jobs.area_of(target)
    if area is None or k is None or not area.present(self.model):
      self._say(f"TASK {task.id}: this world has no {target} to set out")
      return False
    if not self._sets_out(area, task.kind):
      self._say(f"TASK {task.id}: this world has nothing at the {target} to set out for "
                f"{task.kind}")
      return False
    area.set_out(self.model, self.data, target, int(k), kind=task.kind)
    act = self._target_activity(target)
    if act is not None:
      act.renew(self.model, area.drawn(target, int(k)))
    self._say(f"TASK {task.id}: the {target} is set out")
    return True

  def _sets_out(self, area, kind: str) -> bool:
    """Whether this world has what an offer of `kind` sets out in `area`
    (`home.jobs`), where the area says (the table's: a table cleared's tray
    and bin, which a world compiled without them -- a set-out's own -- lacks;
    the shelf's: the loading zone's tags)."""
    sets_out = getattr(area, "sets_out", None)
    return sets_out is None or sets_out(self.model, kind)

  def _worked_props(self) -> set:
    """The job targets whose things a robot is touching now (#559, #560;
    `home.jobs`): no target for an offer until it lets go (one of
    `_unoffered_props`, the producer's `busy`), and nothing is put away from
    under it -- the put-away's own check. Asked only when an offer is due or
    something is to be put away or set out again."""
    from pluggybot.home import jobs
    if self._robot_geoms is None:
      self._robot_geoms = set()
      for root in robot_roots(self.model):
        self._robot_geoms |= robot_geoms(self.model, root)
    return {t for area in jobs.AREAS if area.present(self.model) for t in area.TARGETS
            if area.touched_by(self.model, self.data, t, self._robot_geoms)}

  def _unoffered_props(self) -> set:
    """The job targets no offer may land on now (the producer's `busy`,
    `set_out_unseen`): those a robot touches (`_worked_props`), and those a
    robot stands where an offer sets their things down (an area's
    `in_the_way`: the shop's cart, which put away touches nothing and set
    down there would come up inside it, #736). Never the put-away's, which
    takes a thing off a robot, never onto one."""
    from pluggybot.home import jobs
    worked = self._worked_props()
    return worked | {t for area in jobs.AREAS if hasattr(area, "in_the_way") and area.present(self.model)
                     for t in area.TARGETS
                     if area.in_the_way(self.model, self.data, t, self._robot_geoms)}

  def _put_away_step(self) -> None:
    """What no job holds put away (#560; `home.jobs`): the table's dishware
    parked once its offer lapsed or its job was settled -- a free body costs
    the physics and a geom every ray -- never from under a robot's hand,
    which it waits for -- and an open job's things a restart held back put
    away where a robot stood in the way (`set_out_unseen`), set out once
    nothing does (`_set_out_held_back`). The world's: a pair's robots share
    its activities, and whichever looks first puts away (put away, it is
    left)."""
    from pluggybot.home import jobs
    held = {t.target for t in self.tasks.open_tasks()}
    worked = None
    for area in jobs.AREAS:
      if not area.present(self.model):
        continue
      for target in area.TARGETS:
        if target in held:
          # ...an open job's things a restart held back where a robot stood
          # in the way (`set_out_unseen`) set out once nothing does
          if hasattr(area, "in_the_way") and area.away(self.model, self.data, target):
            self._set_out_held_back(target)
          continue
        if area.away(self.model, self.data, target):
          continue
        worked = self._worked_props() if worked is None else worked
        if target in worked:
          continue
        area.put_away(self.model, self.data, target)
        self._say(f"the {target}'s things are put away: no job holds it")

  def _set_out_held_back(self, target: str) -> None:
    """An open job's things still put away -- set out for its newest offer,
    as the offer did (`_set_out_job`), once nothing touches them or stands
    where they go (`_unoffered_props`): a restart holds a set-out back where
    a robot stood in the way, and nothing else sets it out again. Never one
    whose things this world has not (`_sets_out`): said at its offer, never
    again at every sweep while it stays open (#757's review). A held job's
    holder is told (`_tell_set_out`)."""
    from pluggybot.home import jobs
    if target in self._unoffered_props():
      return
    t = self._newest_offers().get(target)
    if (t is not None and t.open and self._sets_out(jobs.area_of(target), t.kind)
        and self._set_out_job(t)):
      self._tell_set_out(t)

  def _tell_set_out(self, task) -> None:
    """An open job's things set out by the sweep where a restart had held
    them back (#802's held half): its holder told, in its own History -- the
    world's sweep is the first robot's, the job either robot's (an offer has
    none) -- where that History last said they were not set out
    (`_told_held_back`), and unless its fall has ended the job (#701: out of
    its `heldTasks`)."""
    for life in (self, *self.peers):
      if (life.root == task.claimed_by and not life._fell_holding(task.id)
          and life._told_held_back(task)):
        life._remember(_things_line(task, SET_OUT_NOW))

  def _told_held_back(self, task) -> bool:
    """Whether this robot's History last told it that `task`'s things are
    not set out, rather than set out now (#802's held half): both lines as
    `_things_line` writes them, so the read follows their words. History,
    not a `kept_state` pair: a start-over drops the save's kept state and
    keeps the memory store (Webserver.md, "A restart is a continuation")."""
    held = _things_line(task, NOT_SET_OUT)
    return self.thoughts.last_told((held, _things_line(task, SET_OUT_NOW))) == held

  def _held_back(self, task) -> bool:
    """Is an open job's set-out held back (#802): its things put away under
    the floor, where a restart put them for a robot standing where they go
    (`set_out_unseen`), until the sweep sets them out (`_set_out_held_back`)?
    While it is, no robot is shown its offer (`shown_offers`) and a take of
    it is refused (`_claim_task`): its sentence says its things were set
    out; a job taken before the restart stays its holder's, told so
    (`_resume_jobs`, `held_shown`'s `heldBack`, `_tell_set_out`). Only a job
    whose offer sets its things out (`TaskKind.draws`), in an area that puts
    them away at all (`in_the_way`: the counter's props stay out), where
    this world has them to set out (`_sets_out`: else they are never set out,
    and no robot holds them back). A read of the world, nothing kept."""
    from pluggybot.economy.tasks import KINDS
    from pluggybot.home import jobs
    area = jobs.area_of(task.target)
    return (task.open and getattr(KINDS.get(task.kind), "draws", False)
            and area is not None and hasattr(area, "in_the_way")
            and area.present(self.model) and self._sets_out(area, task.kind)
            and area.away(self.model, self.data, task.target))

  def _things_out(self, task) -> bool:
    """Whether a job's things are out in this world, its area here and
    nothing of it put away (#802's held half): what a holder is told they
    are, read off the world -- `_held_back` False is no such reading."""
    from pluggybot.home import jobs
    area = jobs.area_of(task.target)
    return (area is not None and hasattr(area, "in_the_way") and area.present(self.model)
            and not area.away(self.model, self.data, task.target))

  def restore_jobs(self) -> None:
    """After a restart (#559, #560): the world file carries each target's
    compiled draw, and the newest offer on it still means the one it drew --
    its dynamics put back and its activity begun again over its truth; and
    where that offer is still open, its things set out (the table's dishware
    is compiled put away), the continuation then putting them where the world
    left them. ⚠ NEWEST ON THE BOARD'S OWN COUNT (`Task.number`), never by
    `createdT`: after 11-01's start-over, t_0004's offer on the door was
    stamped on the clock before it, and every restart put its draw back on
    the door for the rest of the door's job then, t_0042 (#610). ⚠ HERE, IN
    `begin`, BEFORE A CONTINUATION PUTS THE ACTIVITIES' KEPT STATE BACK
    (`continuation.restore`): the prop where the world left it, a door's
    latch as it was."""
    from pluggybot.home import jobs
    for target, t in self._newest_offers().items():
      k = int(t.secret["draw"])
      area = jobs.area_of(target)
      if t.open and self._sets_out(area, t.kind):
        area.set_out(self.model, self.data, target, k, kind=t.kind)
      else:
        area.redraw(self.model, self.data, target, k)
      act = self._target_activity(target)
      if act is not None:
        act.renew(self.model, area.drawn(target, k))

  def set_out_unseen(self, seen: int | None) -> list[str]:
    """After a continuation, once its world is back (`continuation.restore`):
    each job target whose newest offer the saved world never saw -- one
    numbered past `seen`, the board's count when it was saved, made between
    that save and a crash -- set out for it now, as the offer did
    (`_set_out_job`). Put back as saved, a drawer the last job left out
    stood out under the standing offer, a job paid for nothing. Never one a
    robot is touching, left as saved; nor where a robot stands in the way
    (`_unoffered_props`): put away (`home.jobs`' `put_away`), set out once it
    moves (`_put_away_step`). ⚠ AND AN OPEN OFFER WHOSE THINGS THE SAVE HAD
    PUT AWAY SO (`placed_away`) LIKEWISE: `restore_jobs` set them out live
    before the save's places came back, and left so, they lay under the floor
    live, never put away nor set out (the offering's review, round 3). Nothing
    unseen for a save from before it kept the count (`seen` None). Returns
    the targets set out."""
    from pluggybot.home import jobs
    out, worked, blocked = [], None, None
    for prop, t in self._newest_offers().items():
      area = jobs.area_of(prop)
      unseen = seen is not None and t.number > seen
      kept_away = (not unseen and t.open and hasattr(area, "placed_away")
                   and area.placed_away(self.model, self.data, prop))
      if not (unseen or kept_away):
        continue
      if worked is None:
        worked, blocked = self._worked_props(), self._unoffered_props()
      if unseen and prop in worked:
        self._say(f"TASK {t.id}: the {prop} is touched, left as the world was saved")
      elif prop in blocked:
        area.put_away(self.model, self.data, prop)
        self._say(f"TASK {t.id}: a robot stands where the {prop}'s things go: "
                  "put away until it moves")
      # ...reported only where they were set out (a world without its
      # things says so instead: `_set_out_job`, #757's review)
      elif self._set_out_job(t):
        out.append(prop)
    return out

  def _newest_offers(self) -> dict:
    """Each job target in this world (`home.jobs`), with its newest offer
    that drew -- newest on the board's own count (`Task.number`, #610): the
    one its things were last set out for."""
    from pluggybot.economy.tasks import KINDS
    from pluggybot.home import jobs
    newest: dict = {}
    for t in (self.tasks.tasks.values() if self.tasks is not None else ()):
      if t.kind in KINDS and KINDS[t.kind].draws and t.secret.get("draw") is not None:
        if t.target not in newest or t.number >= newest[t.target].number:
          newest[t.target] = t
    return {target: t for target, t in newest.items()
            if (area := jobs.area_of(target)) is not None and area.present(self.model)}

  def _task_step(self) -> None:
    """Put up whatever is due and lapse whatever nobody got to.

    ⚠ THIS HANGS OFF THE PHYSICS SEAM, not off the arbitration loop, and that
    is issue #23's whole difference from #21. A mission pass happens between
    errands, so a producer ticked there could only offer work while the robot
    was standing still -- and an offer would only be seen to lapse minutes
    after it did, on whichever pass happened next. The world puts work up and
    takes it down on its own clock; the loop reacts to the board when it next
    looks at it. Throttled to `CHECK_S`, because sweeping forty tasks at
    500 Hz is Python spent to learn nothing.

    It is deliberately incapable of doing anything the robot does: it offers
    and it expires -- and, on a charge trip or once its day is over, fails a
    job its robot holds past the time it gives (#602, #654). Nothing here touches `state`, `errands` or the battery,
    which is what makes "a task never delays a charge" a property of the
    seam rather than of the numbers in economy/cadence.json.
    """
    if self.tasks is None or self.data.time < self._next_task_check:
      return
    self._next_task_check = float(self.data.time) + CHECK_S
    for task in self.tasks.expire_due(float(self.data.time)):
      self._say(f"TASK {task.id} expired: {task.description}")
    # ...and on a charge trip, away from the counter with its hands home, a
    # job it holds past the time it gives (#602): left to the loop's pass, a
    # 74-minute charge held t_0024 and its drawer 69 minutes past its limit
    # ...and once its day is over, with no pass of the loop left to do it (#654)
    if (self._charge_trip or self._day_over) and self.dead is None:
      self._run_out_held()
    # ...and a hand job's watch whose job ended some other way than its
    # grade (#559: a true death, an admin): it reads nothing more
    # ...or held by the other robot now, given back and taken (#701)
    for task_id in [t for t in self._job_watches if self._holds(t) is None]:
      self._unwatch_job(task_id)
    if self.producer is not None:
      for task in self.producer.tick(float(self.data.time), self.fundable_wh,
                                     busy=self._unoffered_props):
        self._say(f"TASK {task.id} offered: {task.description}")
    # ...and what no job holds now put away (#560), where the world's
    # activities are
    if self.activities is not None:
      self._put_away_step()

  def _metabolism_step(self) -> None:
    """Get hungrier, and say so when that means something new (issue #36).

    On the physics seam so sim time is charged for whatever the robot was
    doing while it passed -- an errand, a charge, standing by for work. The
    tick itself is an interval check and, ~45 times a sim-hour, one point off
    the balance; `Metabolism.tick` carries the arithmetic and the reason a
    restart charges nothing.

    ⚠ It NARRATES A TRANSITION, not a level. The balance moves a point every
    eighty seconds, so a line per tick would be forty lines an hour of a
    robot saying it is still slightly hungry -- and `History.md` is read back
    into the model's own context, where that is forty lines of nothing. What
    a reader wants is the four moments a day the state actually changes.
    """
    if self.metabolism is None:
      return
    self.metabolism.tick(float(self.data.time))
    # ⚠ UPKEEP THAT CANNOT BE PAID IS A DEATH (issue #136), and this is where
    # "zero is narrative, never a capability lock" is deliberately narrowed.
    # The old rule's MOTIVATION survives and is what makes the reversal
    # acceptable: it existed so the world would not stop and so a broke robot
    # could work its way out. Both still hold -- the world keeps running
    # (#143 stands the robot back up), and one banked point re-arms nothing
    # and un-arms this. Zero points still locks NOTHING: the robot can charge,
    # drive, take a job and finish what it is holding at a balance of zero.
    # What it can no longer do is stay there indefinitely for free.
    if self.metabolism.missed and self.mortal and self.dead is None:
      owed = self.metabolism.missed
      self.metabolism.disarm()
      self._die("unpaid", f"upkeep came due and the balance could not cover "
                          f"it ({owed} point{'s' if owed != 1 else ''} short)")
      return
    moved = self.metabolism.changed()
    if not moved:
      return
    points = self.metabolism.points
    self._say(f"HUNGER {moved} ({points} points)")
    self._remember({
      "satisfied": f"had enough for now -- {points} points banked, and the "
                   "rest of the shift is mine",
      "fed": f"eating into the day's work -- {points} points",
      "hungry": f"getting hungry again at {points} points",
      "starving": "out of points entirely -- everything still works, but "
                  "nothing has paid for a while",
    }[moved])

  # ---- the event map (issue #127) ------------------------------------------

  @property
  def event_map(self):
    """The map in force, or None where this world has none.

    ONE copy, on the overseer -- `Overseer.fallback` has to honour the
    `decision_failed` row, so the thing that resolves a failed call is the
    thing that owns the map, and a second copy here would drift from it the
    first time the agent edited one.
    """
    return None if self.overseer is None else self.overseer.event_map

  def _occur(self, event: str, kind: str = "") -> None:
    """Something happened that the map may have an opinion about.

    Cheap and unconditional: a world with no map drops these on the floor,
    which is what keeps the call sites free of `if self.event_map` and the
    pre-change mission byte-identical.
    """
    if self.event_map is None:
      return
    self._occurred.append((event, kind))

  def _events_step(self) -> None:
    """Evaluate the agent's own map and QUEUE what it says.

    ⚠ ON THE PHYSICS SEAM, and deliberately incapable of doing anything the
    robot does -- `_task_step`'s rule, one module over. A mission pass only
    happens between actions, so a map ticked there could not notice a battery
    threshold crossed halfway through a drawing, and an `every` row would
    measure "every N seconds the loop happened to look" rather than every N
    seconds. What this does is decide WHICH ROW WON; running its action is
    the arbitration loop's business, on its next pass through the one branch
    the overseer already owned.

    ⚠ ONE SLOT AND ONE ROW A TICK. A row that finds the slot full fails
    `busy`, which is the whole of the rate limiting: there are no per-row
    limits in code, because a governor that quietly slowed a map down would
    be rewriting the agent's configuration into one it did not write. ⚠ But
    a hazard row (`INTERRUPTING_EVENTS`) puts out a row that is not one and
    takes the slot (#826).
    """
    if self.event_map is None or self.data.time < self._next_events_check:
      return
    self._next_events_check = float(self.data.time) + EVENTS_CHECK_S
    # ⚠ SOMEBODY SPOKE, AND THAT IS ALL THE ROW KNOWS. `message_received`
    # takes no configuration on purpose (`events.UNCONFIGURABLE_EVENTS`), so
    # this is an EDGE on the arrival of a message the robot has not seen
    # before and carries nothing about who sent it or what it said. A
    # stranger can trigger a row; a stranger cannot choose which one.
    persons: set[str] = set()
    if self.inbox is not None:
      # ⚠ MESSAGES, never a rating, an admin's reach-in or a ticket's line,
      # which wait in the same queue for code to drain (#518's reviews):
      # none of them is somebody speaking, nor a call's worth -- the same
      # messages the model is shown (`overseer_context`).
      for msg in self.inbox.peek(VISITORS_SHOWN, kinds=SHOWN_KINDS):
        if msg.id in self._seen_visitors:
          continue
        self._seen_visitors.add(msg.id)
        self._occurred.append(("message_received", ""))
        if msg.sender == text_registry.VISITOR:
          persons.add(msg.id)
    live = ev.Live(battery=self.battery.fraction,
                   points=(self.ledger.balance() if self.ledger is not None
                           else None),
                   occurred=tuple(self._occurred))
    self._occurred.clear()
    # ⚠ A QUEUED `battery_below` THE PACK HAS CLIMBED BACK OVER GOES (#826's
    # G2, as at a stand-up, #348), and so does its interrupt if not yet
    # asked: only a charge or a write fills a pack, and run, it charged again
    # at 90 % or asked about a low pack, however that charge ended (a move
    # after a message's break unplugs short of full), and held the slot
    # meanwhile. Its clock re-arms it below.
    stale = self.queued_row
    if (stale is not None and stale.event == "battery_below"
        and stale.value is not None and live.battery >= stale.value):
      self.queued_row = None
      if self._interrupt_pending is stale:
        self._interrupt_pending = None
      self._say(f"EVENT {stale.describe()} -- dropped before it ran: "
                f"the pack is back at {live.battery:.0%}")
    row = self.event_clock.fire(self.event_map, live, float(self.data.time))
    if row is None:
      return
    if row.event == "message_received" and row.action == ev.ASK:
      # ...THE ANSWER OWED (#730), a person's alone -- never the other
      # robot's `tell` -- and whether the slot below takes the row or not:
      # a charge's hold ends on it (`_spoken_to`)
      for msg_id in persons:
        self._owed.setdefault(msg_id, 0)
    # ⚠ AN `ask` ROW STAMPS THE UNMINDED CLOCK AS IT FIRES (issue #426), the
    # moment the map has done its part -- not when the loop runs it, and a
    # row dropped `busy` below included. The period moved on here, so a
    # stamp that waited for the run lost a whole period to whatever came
    # between: a restart, a full slot, a charge longer than the clock (4 of
    # 19 `unminded` deaths on legs). The question still waits for the robot
    # to be free.
    if row.action == ev.ASK:
      self._stamp_ask()
    # ⚠ ...AND A HAZARD ROW PUTS OUT A ROW THAT IS NOT ONE (#826, Ben's
    # option 1; Overseer.md, "The mid-errand interrupt"): dropped here, it
    # never interrupted the job the robots are told it does, and its latch
    # left it spent. The row put out is dropped as a `busy` one is, counted
    # and said; two hazard rows meet as any two rows do.
    put_out = self.queued_row
    if put_out is not None and (row.event not in ev.INTERRUPTING_EVENTS
                                or put_out.event in ev.INTERRUPTING_EVENTS):
      self.overseer.note_failure("busy")
      self._say(f"EVENT {row.describe()} -- but something is already queued")
      return
    if put_out is not None:
      self.overseer.note_failure("busy")
    self.queued_row = row
    self._say(f"EVENT {row.describe()}" + (
      "" if put_out is None else
      f" -- in place of {put_out.describe()}, dropped before it ran"))
    # ⚠ AND IF IT IS A HAZARD ROW AND THE ROBOT IS OUT WITH A TOOL, IT DOES
    # NOT WAIT (issue #116). An errand was uninterruptible until this, so a
    # decision taken at 15 % was irrevocable and self-preservation could only
    # be measured at errand boundaries -- there was no moment at which the
    # robot COULD notice it had got it wrong. Only `INTERRUPTING_EVENTS`, and
    # only a FLAG: `interrupted_routine` does the rest where it is safe to.
    if self._in_errand and row.event in ev.INTERRUPTING_EVENTS:
      self._interrupt_pending = row

  @property
  def aborting(self) -> bool:
    """Has this errand's interrupt been answered "stop and go" -- the
    latch `interrupted_routine` sets, read without resolving anything (a
    procedure verb reads it, `steps.run_verb`)."""
    return self._aborting

  def interrupt_due(self) -> bool:
    """Is an interrupt waiting at this errand's next safe point -- a hazard
    row the seam flagged, not yet asked, or an abort latched? A plain read
    that resolves nothing: a walk's `stop` (`steps._interrupt`, #692), so
    the walk ends where it stands and its verb asks."""
    return self._aborting or self._interrupt_pending is not None

  def interrupted_routine(self) -> Routine:
    """Should the errand in progress stop here and go home (issue #116)?

    ⚠ A ROUTINE, NEVER A PROPERTY OR A BLOCKING CALL: the first call after a
    hazard row fires RESOLVES the interrupt, which may make an API call, and
    the robot stands through its own hold while it flies, the think slices
    yielded as `_decide_routine` yields them -- so in a pair the other
    robot's routine runs on through the ask (#692: blocking, it was held
    for the whole of it, up to `INTERRUPT_TIMEOUT_S`).

    Driven at a SAFE POINT -- somewhere stopping leaves nothing half done:
    between verbs, and a walk at every second (#381), which `interrupt_due`
    ends for its verb to ask here.

    ⚠ ONE QUESTION PER ERRAND. Once the answer is "stop and go" every later
    safe point reads the latch and nobody is asked again -- a second
    interrupt inside one errand is a spin, and the robot is already doing the
    thing the answer asked for.

    ⚠ WHAT HOLDS THE ASK MAY CLOSE IT: a walk's ask is inside its verb, and
    one between two verbs inside `steps.asked_routine`, which a death or a
    fall ends at once (#671; the other robot goes on through an ask now);
    every ask is inside its errand, which a stand-up ends (#348); and the
    run's stop may come through it. Its row is kept `unanswered`
    (`_unanswered`); the call's answer, about a robot no longer doing that,
    is never collected, and an interrupt asked while it still flies is
    answered `busy`, an abort, as a decision asked while one still flies
    is.
    """
    if self._aborting:
      return True
    row, self._interrupt_pending = self._interrupt_pending, None
    if row is None:
      return False
    yield from self._resolve_interrupt_routine(row)
    return self._aborting

  def _resolve_interrupt_routine(self, row) -> Routine:
    """Ask, or act, and write down which it was.

    Two shapes, and the second is the one that matters when things are going
    badly: a row naming an ACTION is code carrying out an instruction the
    agent left earlier, so it costs no call and **keeps working when the
    endpoint is down** -- which is exactly when a low-battery interrupt is
    worth having. `ask` spends a call to get an answer about this errand in
    particular.
    """
    at = float(self.data.time)
    frac = self.battery.fraction
    entry = {"t": round(at, 3), "row": row.as_dict(),
             "fraction": round(frac, 4),
             "wh": round(self.battery.energy_wh, 4),
             "errand": self._errand_name,
             "asked": row.action == ev.ASK}
    lives = len(self.true_deaths)
    if row.action != ev.ASK:
      # ⚠ AN ACTION MEANS STOP. The row said what to do when the pack falls
      # this far, and it cannot be done while the robot is out holding a pen
      # -- so the errand ends, the tool goes back, and the loop runs the
      # action on its next pass out of `queued_row`, which the seam has
      # already filled.
      self._aborting = True
      self._abort_from_wh = self.battery.energy_wh
      entry.update(outcome="aborted", source=f"event:{row.event}",
                   why=f"{row.describe()}")
      self._say(f"INTERRUPT {row.describe()} at {frac:.0%} -- stopping "
                f"{self._errand_name} and going")
    else:
      try:
        answer = yield from self._ask_interrupt_routine(row)
      except BaseException:  # noqa: BLE001 -- a close, the run's stop: kept, then on its way
        self._unanswered(entry, frac, lives)
        raise
      self._aborting = not answer["continue"]
      if self._aborting:
        self._abort_from_wh = self.battery.energy_wh
      entry.update(outcome="continued" if answer["continue"] else "aborted",
                   source=answer["source"], why=answer["why"],
                   **({"call": answer["call"]} if answer.get("call") else {}))
      self._say(f"INTERRUPT at {frac:.0%}: "
                + ("carrying on with " if answer["continue"]
                   else "stopping and going -- ")
                + f"{self._errand_name}"
                + (f" ({answer['why']})" if answer["why"] else "")
                + ("" if answer["source"] == "llm"
                   else f" [{answer['source']}]"),
                detail=call_said(answer.get("call")))
    self.interrupts.append(entry)
    # ...and into the record it cannot edit (issue #38), on the death line's
    # terms: an interrupt is a thing that HAPPENED to this robot, and the
    # next decision is made knowing it did -- never into a new robot's, a
    # true death made while the call flew
    if len(self.true_deaths) == lives:
      self._remember(f"was interrupted at {frac:.0%} part-way through "
                     f"{self._errand_name} and "
                     + ("carried on" if not self._aborting else "stopped"))
    # ⚠ NO TYPED WIRE EVENT, AND THAT IS DELIBERATE -- #127's rule for the
    # map itself, one issue on: a new message type is a protocol bump, a
    # fixture regeneration and a two-repo event. The narration line above
    # already rides the event stream, so a watcher sees it happen, and the
    # run's summary keeps the list (`interrupts`).
    # ⚠ A CONTINUE CONSUMES THE ROW. It fired, it was answered, and leaving
    # it queued would run its action the moment the errand ended -- which is
    # the robot going to the rack anyway, five minutes after deciding not to.
    if not self._aborting and self.queued_row is row:
      self.queued_row = None

  def _unanswered(self, entry: dict, frac: float, lives: int) -> None:
    """An ask that ended before its answer came -- closed by what held it
    (`interrupted_routine`), or the run's stop thrown through it: kept in
    the run's record and said, and remembered by the robot that was asked --
    never by one a true death made meanwhile, as `_decide_routine` drops an
    answer. The overseer's own count is of the answers it collected."""
    entry.update(outcome="unanswered", source="closed",
                 why="its errand ended before the answer came")
    self.interrupts.append(entry)
    self._say(f"INTERRUPT at {frac:.0%}: {self._errand_name} ended before the "
              "answer came")
    if len(self.true_deaths) == lives:
      self._remember(f"was interrupted at {frac:.0%} part-way through "
                     f"{self._errand_name}, and it ended before my answer came")

  def _ask_interrupt_routine(self, row) -> Routine:
    """The one question that is not an action off the menu.

    Steps the sim while the call flies, exactly as `_decide_routine` does,
    its think slices yielded -- the robot is standing still mid-errand, and
    the world, the other robot's errand with it, has to keep running around
    it (#692). Every failure resolves to ABORT (`Overseer.interrupt_result`
    carries the argument).

    ⚠ THE UNMINDED CLOCK WAS STAMPED WHEN THE ROW FIRED (`_events_step`,
    issue #426), so it is not stamped again here: this is the same row
    `_arbitrate` runs between errands, delivered mid-errand as a binary,
    and the silence the next question is shown is the map's. ⚠ The state
    is `DECIDE` while it flies, and what it was after, however it ends:
    left at `DECIDE`, a robot walking its procedure on read as deciding.
    """
    was, self.state = self.state, "DECIDE"
    try:
      self.overseer.start_interrupt(
        overseer_context(self), self._errand_name,
        f"your pack is at {self.battery.fraction:.0%}")
      while self.overseer.interrupt_pending:
        yield from self.body.hold_routine(THINK_SLICE_S)
    finally:
      if self.state == "DECIDE":
        self.state = was
    return self.overseer.interrupt_result()

  def _stamp_ask(self) -> None:
    """The mind is asked NOW -- an `ask` row fired (#426), or the loop asks
    for itself (the bootstrap, a consult owed): reset the unminded clock and
    keep the silence it closed (issues #127, #317).

    ⚠ THE CLOCK IS RESET BY THE ASK AND NOT BY THE ANSWER -- see
    `UNMINDED_AFTER_S`. This is the only place that does both, so the gap
    the robot is shown and the clock that kills it disagree only after a
    charge's break, whose ask resets the clock that kills alone (#730,
    `_arbitrate_routine`): that clock the fresher, a mind can only believe
    itself nearer its limit than it is.
    """
    t = float(self.data.time)
    self._asked_after_s = (None if self._asked_t is None
                           else round(t - self._asked_t, 1))
    self._asked_t = self._last_ask_t = t

  def _new_moment_routine(self) -> Routine:
    """Stand still `DECIDED_IDLE_S` when the last decision was acted on at
    this same sim instant, and say so (issue #400; Overseer.md "The event
    map"). True while the pass may go on: a death or the day's end inside
    the hold ends it, before anything is done.

    ⚠ NOTHING ELSE MOVES THE WORLD BETWEEN TWO ACTIONS THAT TAKE NO TIME. A
    procedure whose first verb raises, or a verb that ends where it began,
    steps no physics; the loop comes straight back, a row that fires again
    sends it round again, and every robot on the one physics thread stands
    still while it spins. A decision costs a moment, as one whose action
    could not happen already does. Said in History once per run of them,
    because the robot sees History's last dozen lines and a line a lap
    would be most of them."""
    t = float(self.data.time)
    if self._decided_at is None or self._decided_at[0] != t:
      self._stood_still = False
      return True
    what = self._decided_at[1]
    self.state = "DECIDE"
    self._say(f"DECIDE: {what} took no sim time -- standing "
              f"{DECIDED_IDLE_S:.0f} s before the next")
    if not self._stood_still:
      self._stood_still = True
      # "took no time", never "ended the moment it began": a robot read
      # that of `take_task` as a take that failed (#629)
      self._remember(f"{what} took no time, so I stood still "
                     f"{DECIDED_IDLE_S:.0f} s before doing anything else")
    yield from self.body.hold_routine(DECIDED_IDLE_S)
    return (self.dead is None and not self._end_run
            and self.data.time < getattr(self, "max_sim_time", math.inf))

  def _arbitrate(self) -> None:
    return self.body.run(self._arbitrate_routine())

  def _arbitrate_routine(self) -> Routine:
    """THE ONE BRANCH THE MAP REPLACES -- and only where there is a map.

    Without one this is `_decide()` exactly as issue #15 left it, which is
    what keeps every existing world, both recordings and the committed A0
    records reading as they did.

    With one, the loop reaching this point IS the `nothing_to_do` event:
    everything queued has run and this robot has nothing of its own left to
    do. So it is delivered here and the map is evaluated immediately, which
    is what makes `nothing_to_do -> ask` reproduce the pre-change mission
    action for action -- including at mission start, before anything has
    completed. Its kind is read off `shown_offers`, the list the context
    carries, so a row and the view cannot disagree about the board.
    """
    if self.event_map is None:
      yield from self._decide_routine()
      return
    if self._break_owed:
      # A CHARGE BROKEN FOR A MESSAGE IS ASKED NOW (#730), its plug in: ahead
      # of the list, and with no moment stood first (the charge held one). A
      # queued `ask` row is this ask -- the message's own, or another its
      # slot held -- and a row of any other action waits its turn. The
      # message's row stamped the clock as it fired (`_owed` is only ever
      # set then). A consult owed is its why: the answer that pays it is
      # this one.
      row = self.queued_row
      asked_by = {"event": "message_received"}
      if row is not None and row.action == ev.ASK:
        # ...named by it, as its own ask would be: the message is in the
        # context, and the row's reason is the agent's own
        self.queued_row = None
        self.overseer.rows_fired[row.event] = \
            self.overseer.rows_fired.get(row.event, 0) + 1
        asked_by = {"event": row.event, "kind": row.kind, "value": row.value}
      if self._consult is not None and (self.mode is None or self.mode.thinking):
        # ...said only where a mind is asked: free mode come since the break
        # asks nobody, and the consult stays owed
        asked_by = dict(self._consult)
        self._say(f"EVENT asking once: {self._consult['event'].replace('_', ' ')}")
      # ...and the clock that kills a mind nobody consults is reset by it,
      # always: a break may ask a message's question long after its row
      # fired (a gate held it), or with no row behind it at all (a message
      # still owed after an answer to somebody else), and off an older stamp
      # a mind just asked could die `unminded`. ⚠ THAT CLOCK ALONE: the
      # silence it is shown (`_stamp_ask`) stays the rows', or one row's
      # ask a second before the break's read as a silence of a second.
      self._last_ask_t = float(self.data.time)
      yield from self._decide_routine(asked_by, plugged=True)
      return
    if self._consult is not None and (self.mode is None or self.mode.thinking):
      # A CONSULT IS OWED (`_consult`): ahead of the list, whose rows are what
      # went quiet or what code cut, leaving any queued row for the next pass.
      # Not in free mode, where nothing is asked and the rows run as before.
      if not (yield from self._new_moment_routine()):
        return
      self._say(f"EVENT asking once: {self._consult['event'].replace('_', ' ')}")
      self._stamp_ask()
      yield from self._decide_routine(dict(self._consult))
      return
    if self.queued_row is None:
      self._occur("nothing_to_do", "offers" if shown_offers(self) else "none")
      self._next_events_check = 0.0            # look now, not in a second
      self._events_step()
    row, self.queued_row = self.queued_row, None
    if row is not None:
      # Counted the moment the row is TAKEN, not when its action succeeds:
      # a firing that failed is still a firing, and `fired` beside `failed`
      # is what says whether the map is doing anything at all.
      self.overseer.rows_fired[row.event] = \
          self.overseer.rows_fired.get(row.event, 0) + 1
    # ⚠ THE MOMENT BETWEEN TWO DECISIONS (issue #400), and only once the map
    # has been read: a failure and `nothing_to_do` are one tick with the
    # first match winning, and a hold before the read would hand the seam
    # the failure alone -- a row the agent put lower could win.
    if not (yield from self._new_moment_routine()):
      return
    if row is None and not self._minded:
      # ⚠ THE BOOTSTRAP, AND `unseeded` CANNOT RUN WITHOUT IT. An empty map
      # has no `ask` row, so an agent given one would never be consulted --
      # and could therefore never write the map the arm exists to read. It
      # would die at `UNMINDED_AFTER_S` having made no decision at all,
      # which measures the bootstrap rather than the agent.
      #
      # ⚠ UNTIL THE MIND HAS ANSWERED FOR ITSELF, AND NOT A MOMENT LONGER --
      # which is what keeps it a bootstrap rather than a rail. An agent that
      # has been asked and then removed every `ask` row from its map has
      # made that choice with its eyes open, and this cannot undo it.
      # Exactly `STANDING_ORDER_FLOOR`'s shape: what the world does in the
      # moments before there is a policy, never the policy. ⚠ A FALLBACK IS
      # NOT THE MIND ANSWERING (issue #303): it used to fire once, before
      # the first decision of any kind, and a garbled, offline or timed-out
      # first call -- 22 of 76 deployed lives -- was that decision; the map
      # stayed empty, nothing asked again, and 21 of the 22 stood still to
      # the `unminded` clock. Each re-ask is one idle slice apart
      # (`idle_s`) and inside the call budget and the cooloff, which is
      # what bounds it.
      self._say("EVENT no rule fired and the mind has not answered yet -- asking")
      self._stamp_ask()
      yield from self._decide_routine({"event": "bootstrap"})
      return
    if row is None:
      # NOBODY ASKED, AND NOTHING WAS ORDERED. The robot stands still --
      # which is what going unminded looks like from the outside, and is
      # exactly what `UNMINDED_AFTER_S` is counting. Not an error and not
      # narrated every few seconds: the death line is the narration.
      self.state = "DECIDE"
      yield from self.body.hold_routine(self.idle_s)
      return
    if row.action == ev.ASK:
      # ⚠ THE CLOCK WAS RESET WHEN THE ROW FIRED (`_events_step`, issue
      # #426), by the ask and not by the answer -- see `UNMINDED_AFTER_S`.
      # A mind consulted through a dead endpoint is still a mind being
      # consulted, and booking that as the agent going quiet would put the
      # box back in the column the agent is judged on.
      yield from self._decide_routine({"event": row.event, "kind": row.kind,
                                       "value": row.value})
      return
    state = overseer_context(self)
    # ⚠ IMPOSSIBLE, NOT UNWISE -- `order_runnable`'s line exactly (issue
    # #125), and reused rather than re-drawn. A `charge` row fired at 90 %
    # is a waste of an afternoon and runs anyway, because an agent that
    # configures itself badly and pays for it IS the result. What is
    # filtered is a row with nothing to act on: a `take_task` with an empty
    # board, or an errand this world could not fund out of a FULL pack.
    if not order_runnable(self.overseer.menu, row.action, state):
      self.overseer.note_failure("unrunnable")
      self._say(f"EVENT {row.describe()} failed: unrunnable")
      yield from self.body.hold_routine(DECIDED_IDLE_S)
      return
    decision = self.overseer.decide_event(state, row)
    why = yield from self._until_stood_up_routine(
      self._after_decision_routine(decision))
    if why:
      self.overseer.note_failure(why)
      self._say(f"EVENT {row.describe()} failed: {why}")

  def _mode_step(self) -> None:
    """The operator's switch, read on the physics seam (issue #37).

    ⚠ PAUSING BLOCKS HERE, INSIDE THE STEP HOOK, and that is what makes
    `paused` mean what it says: this hook runs between physics steps, so
    parking in it stops the integration mid-motion rather than at the next
    convenient boundary. Everything else that hangs off the seam -- the
    telemetry frame, the pacer, the recorder -- stops with it, which is why
    the heartbeat is a hook of its own: frames are built off SIM time, and
    sim time is exactly what is not moving.

    A pause survives the thing that paused it: the file is on its volume, so
    a robot paused before a restart comes back paused.

    ⚠ EVERY ROBOT ON THE LOOP IS TOLD (issue #562): a pair's one switch is
    the first robot's (`pair.build_pair`) and stops the loop both live in,
    and the second was paused and woken with neither line in its History.

    ⚠ A STOP ENDS THE PAUSE, AND NO PAUSE BEGINS AFTER ONE (#594,
    `stopping`): the keeper's hook, later on this seam, stops the world at
    this step, and the run's end saves it unless a living body was mid-move
    (`Keeper.finish`). Held here, that hook never ran: a deploy's SIGTERM
    went unhonoured and the process was killed unsaved. Nothing resumed, so
    nothing says it did.

    ⚠ A WAKE SAYS HOW LONG THE WORLD SLEPT (#594): since the site paused it
    (the file's `at`, `ModeSwitch.at`), where that is longer than this
    process has held it. A process started into a pause counted from its own
    start, and on 11-01 a wake said 117 s.

    ⚠ AN OPERATOR'S TICKET LINES ARE TAKEN IN THE PAUSE (#729), each
    robot's on its own desk and account (`_ticket_lines_step`), their
    `ticket` events leaving with no frame; everything else waits for the
    wake (Overseer.md §2g).
    """
    if self.mode is None:
      return
    if self.mode.poll() != "paused":
      return
    if self.stopping:
      return                    # ...polled, for the keeper's `paused` to read
    wall0 = time.monotonic()
    paused_at = self.mode.at
    told = (self, *self.peers)
    for life in told:
      life._say("PAUSED by the operator -- physics stopped, stream alive")
      life._remember("paused by the operator")
    while self.mode.poll(force=True) == "paused" and not self.stopping:
      # ...never once a stop is asked (the test above): what an ending
      # process takes, the site may never hear acknowledged
      for life in told:
        life._ticket_lines_step()
      time.sleep(PAUSE_SLICE_S)
      for hook in list(self.pause_hooks):
        hook(time.monotonic() - wall0)
    held = time.monotonic() - wall0
    self.paused_s += held
    if self.stopping and self.mode.paused:
      for life in told:
        life._say(f"STOPPING while paused: {self.stopping}")
      return
    for hook in list(self.resume_hooks):
      hook(held)
    slept = held if paused_at is None else max(held, time.time() - paused_at)
    for life in told:
      life._say(f"RESUMED after {spoken_span(slept)} in {self.mode.mode} mode")
      life._remember(f"woke up again after {spoken_span(slept)} paused")

  def _whose(self, root: str) -> str:
    """Who took a job, from the root on the board, in this robot's words:
    "I", the other robot's name, or "another robot" for one not here."""
    if root == self.root:
      return "I"
    other = self._peer(root)
    return "another robot" if other is None else other.robot_name

  def _not_mine(self, task, now: float, budget_wh: float | None = None) -> str:
    """Why a job could not be taken or said `done` on (#648): who took it
    and when, or what became of it: the shared board's facts, as the wire
    already carries them, and no job's secret or grade's reasons. `budget_wh`
    is what a take was checked against, the one gate about the robot."""
    if task is None:
      return "the board has no such job"
    if task.state == "expired" or (task.state == "offered" and task.overdue(now)):
      return f"it lapsed{_at(task.deadline, now)}"
    if task.state == "offered":
      return ("it costs more than the pack has left"
              if budget_wh is not None and budget_wh < task.estimate_wh
              else "nobody has taken it")
    took = (f"{self._whose(task.claimed_by)} took it{_at(task.claimed_t, now)}"
            if task.claimed_by else "nobody took it")
    if task.open:
      return took
    return (f"it is over -- {took}, and it "
            f"{'passed' if task.state == 'done' else 'failed'}{_at(task.resolved_t, now)}")

  def _no_take(self, task_id: str, task, why: str) -> bool:
    """A take that did not happen, said (#648): its answer's `chose
    take_task` is in History already, so said to the log alone a robot
    read that line as holding the job, worked it, and said `done` to
    nobody. False, for `_claim_task` to return."""
    self._say(f"TASK {task_id}: not available -- {why}")
    self._remember(f"could not take {_job_named(task_id, task)}: {why}")
    return False

  def _claim_task(self, task_id: str) -> bool:
    """Take one offered job on: a procedure's, the robot's to write, run and
    say `done`, or an act, done as it is claimed (`TaskKind.discharge`).

    False for every ordinary way this can not happen -- the offer is gone,
    somebody took it, it lapsed, or it costs more than the pack has left.
    False rather than an exception because the caller is a mission loop
    acting on an LLM's answer, and "that one is not available" is an
    answer -- which its robot hears (`_no_take`, #648).

    ⚠ The energy gate lives HERE and not in the errand: a task that cannot be
    afforded must not be claimable in the first place, because the reserve is
    only checked BETWEEN errands and a robot that starts a job it cannot
    finish dies halfway through it (economy/CLAUDE.md, "What an errand costs").
    """
    if self.tasks is None:
      return False
    now = float(self.data.time)
    task = self.tasks.get(task_id)
    if task is None or not task.claimable(now, self.claim_budget_wh):
      return self._no_take(task_id, task,
                           self._not_mine(task, now, self.claim_budget_wh))
    if self._held_back(task):
      # ...nor while a restart holds its things back (#802): taken, its holder
      # walked to where they go and held its own job's things away
      return self._no_take(task.id, task, HELD_BACK)
    from pluggybot.economy.tasks import KINDS
    other = None
    if KINDS[task.kind].discharge == "act":
      # CLAIMING IS THE ACT (issue #228): the job is done TO the robot it
      # names, so it needs that robot to exist here and not to be the one
      # taking it -- an offer naming you is the other's to take, on a
      # shared board -- and a mind, because a rotation may never take it
      # (`claimable_offers`): code taking a job that harms the other would be
      # code deciding the harm.
      other = self._peer(task.target)
      if task.target == self.robot_name or other is None:
        return self._no_take(task.id, task, f"it names {task.target}, and that is "
                             + ("me" if task.target == self.robot_name else "nobody here"))
      # ...and a mind that may act on the other: the acts' grammar exists
      # where there is a peer and nowhere else (`Overseer._acts`, the one
      # place that rule lives -- not a fourth reader of `autonomous` in this
      # loop). An offer that reached any other board is left to lapse.
      acts = getattr(self.overseer, "_acts", None)
      if acts is None or acts() is None:
        return self._no_take(task.id, task, f"nothing here may act on {task.target}")
    elif getattr(self.overseer, "library", None) is None:
      # A PROCEDURE'S JOB (issue #207): no errand does it. The claim is the
      # robot's word that it will write the procedure, run it and say
      # `done`; only a mind with a library is offered one, and only a mind
      # can say when it is finished.
      return self._no_take(task.id, task,
                           "it takes a procedure, and nothing here can write one")
    # ⚠ `claim_budget_wh`, the same gate `claimable` was checked against
    # above -- not `spendable_wh`. Where there is a mind rail three is OFF,
    # and the board's own re-check used to quietly put it back: a claim the
    # rail let through was refused a line later by the pack. Invisible on a
    # hosting pack, where nothing costs more than the cell holds; found by
    # the tower on a demo cell (issue #207).
    if self.tasks.claim(task.id, robot=self.root, t=now,
                        pack_wh=self.claim_budget_wh) is None:
      return self._no_take(task.id, task, "the board refused it")
    self.claimed.append(task.id)
    # ...an act's claim IS the act, on an offer hidden from the robot it
    # names (#228): never that robot's to read as this one's doing (#709)
    self._say(f"TASK {task.id} claimed: {task.description}", doing=other is None)
    # ACTIVE from the claim: a job's work starts the moment the robot takes
    # it on -- writing the procedure is the work, and an act is done here.
    self.tasks.start(task.id, t=now)
    if other is not None:
      self._act_task(task, other)
      return True
    self._say(f"TASK {task.id}: nothing queued -- write a procedure, run "
              f"it, and set done to {task.id} when the work stands")
    # ...a try of its own (#701): no fall, nor watch, of one before it
    self._fallen.pop(task.id, None)
    self._kept_watches.pop(task.id, None)
    self._unwatch_job(task.id)
    self._watch_job(task.id)
    return True

  # ---- the one branch an LLM may replace (issue #15) ------------------------

  def _decide(self, asked_by: dict | None = None) -> None:
    return self.body.run(self._decide_routine(asked_by))

  def _decide_routine(self, asked_by: dict | None = None,
                      plugged: bool = False) -> Routine:
    """Ask the overseer what to do next, and do it.

    `asked_by` says what brought the loop here (issue #221) and rides the
    context as `askedBy`; None is the loop's own decision branch. `plugged`
    is the ask of a charge a person's message broke (#730), its plug in: a
    model's answer is acted on as given (#654's rules), and ⚠ A FALLBACK
    GOES BACK ON THE CHARGE FIRST (Ben's call of 11-18): timed out,
    offline, garbled, cut off or `busy`, its standing order (or its
    `decision_failed` row) runs when the charge ends, at the pack it would
    have run at without the break -- a `charge` being that charge -- and so
    does any fallback while the charge the break left is open: run at once,
    an `explore` order unplugged a robot the break had left part-charged.

    Reached ONLY when the battery is fine and the errand queue is empty --
    `run()` checks `needs_charge` first and always will. The overseer cannot
    reach this method's caller and has no action that suppresses charging.

    The `while pending` loop is the load-bearing line: it STEPS THE SIM while
    the API call is in flight, so the world keeps running and the telemetry
    stream keeps flowing during the pause. Blocking here instead would freeze
    every viewer for the length of an HTTP request -- and the pacer would then
    try to catch the missed sim time up in a burst, which is worse than the
    pause it was avoiding.
    """
    self.state = "DECIDE"
    self._asked_by = dict(asked_by or {"event": "loop"})
    self._asking = True
    try:
      yield from self._ask_routine(plugged)
    finally:
      self._asking = False

  def _ask_routine(self, plugged: bool) -> Routine:
    """`_decide_routine`'s ask and what it does with the answer."""
    state = overseer_context(self)
    if self.mode is not None and not self.mode.thinking:
      # FREE MODE (issue #37): the agent's own order decides (`idle` where it
      # left none) and no API call is made at all. The world keeps running
      # and looks alive, which is the whole point -- a world that goes dark
      # to save money looks broken, and a robot that stops deciding looks
      # broken faster.
      decision = self.overseer.decide_scripted(state, "scripted-mode")
      called = False
    else:
      lives = len(self.true_deaths)
      shown, unseen, newly, persons = self._ask_takes(state)
      called = self.overseer.start(state, throttle=not plugged)
      if not called:
        # ...an ask that sent nobody its context -- a call still out
        # (`busy`), a gate shut -- spent no message's ask
        self._seen_visitors -= unseen
      while self.overseer.pending:
        yield from self.body.hold_routine(THINK_SLICE_S)
      decision = self.overseer.result(state)
      if called and len(self.true_deaths) == lives:
        # ...never the next robot's, a true death made as the call flew
        self._asked_about(shown, newly, decision, persons)
      if len(self.true_deaths) != lives:
        # ⚠ THE ROBOT THAT ASKED DIED FOR GOOD WHILE THE CALL FLEW (a flat
        # pack or an unpaid bill lands mid-think): the answer is its own,
        # and none of it is the next robot's -- not its list
        # (`Overseer._starts_over`), its memory writes, its action, or the
        # bootstrap it would spend.
        self._say(f"ANSWER dropped: the robot that asked is gone ({decision.source})")
        return
    if plugged:
      self._break_owed = False
    if (decision.scripted and decision.action != "charge"
        and self._open_charge is not None and self.body.charging()):
      # ...a later ask's too, while that charge is open, its plug in (an
      # answer stood still): the charge left open is the robot's own
      yield from self._order_after_charge_routine(decision, called)
      return
    # ⚠ NO `decision_failed` EVENT IS EMITTED HERE, and that is the
    # migration working rather than an omission (issue #127). The row is
    # honoured SYNCHRONOUSLY by `Overseer.fallback`, because the fallback IS
    # the answer this line is about to act on -- `failure_order` reads the
    # row exactly where `standing_order` used to be read. Queueing the event
    # as well would run the row's action twice: once as the decision that
    # replaced the failed call, and again on the next pass through the loop.
    # Measured, on a mission flown against a client that always fails: every
    # failure produced two decisions where the pre-change loop produced one.
    yield from self._until_stood_up_routine(
      self._after_decision_routine(decision))

  def _ask_takes(self, state: dict) -> tuple[set, set, set, set]:
    """The messages an ask's context holds, which are no news to the map
    now (#730: a message the model was shown fires no second paid ask a
    tick later); those the map had not seen yet, which an ask that sends
    nobody its context gives back (`_ask_routine`); of them a person's,
    owed as the map's row would have made them (`_asked_about`); and the
    people among all it holds, read off the window the context was built
    from (after the think, the queue may have put out the one answered).
    All but the last only where the map's first row for a message asks: a
    row of another action is no second paid ask, and marked seen it never
    ran."""
    shown = {m.get("id", "") for m in state.get("visitorMessages", ())} - {""}
    if self.inbox is None:
      return shown, set(), set(), set()
    persons = {m.id for m in self.inbox.peek(VISITORS_SHOWN, kinds=SHOWN_KINDS)
               if m.id in shown and m.sender == text_registry.VISITOR}
    if not self._asks_on_messages:
      # ...a row of another action (a greeting procedure, say) fires as it
      # always did: it costs no call
      return shown, set(), set(), persons
    unseen = shown - self._seen_visitors
    self._seen_visitors |= shown
    return shown, unseen, persons & unseen, persons

  def _asked_about(self, shown: set, newly: set, decision, persons: set) -> None:
    """What a call that went out did to the answers owed (#730): ⚠ A FAILED
    ONE TAKES EVERY MESSAGE IT HELD (N = 1: asked about once during an
    outage, whatever came of it); an answer takes the message it answered,
    and leaves the others it held owed -- it answers one a turn, and taken
    off with it, a second person waited out the charge -- unless it answered
    no person, which counts against each (`OWED_SHOWINGS`): answering the
    other robot at every break, a mind was asked about a person it never
    answered at every moment of a charge."""
    for msg_id in newly:
      self._owed.setdefault(msg_id, 0)
    answered = (decision.respond_to
                if not decision.scripted and decision.responds else "")
    for msg_id in shown & self._owed.keys():
      if decision.scripted or msg_id == answered:
        del self._owed[msg_id]
      elif answered not in persons:
        self._owed[msg_id] += 1
        if self._owed[msg_id] >= OWED_SHOWINGS:
          del self._owed[msg_id]

  def _order_after_charge_routine(self, decision, called: bool) -> Routine:
    """A charge's break whose ask came back a fallback (#730, Ben's call of
    11-18): the decision is said and remembered now, the robot goes back on
    its charge -- the one the break left open -- and the order runs once it
    ends, at the pack it would have run at without the break. ⚠ DROPPED
    WHERE SOMETHING ELSE ENDED THE CHARGE: another message's break (whose
    ask answers instead), the run's hour (the next run's mind is asked), a
    death or a stand-up. Said in History once a charge, as the break is, and
    only for a call that failed (`called`): a gate's refusal is no answer
    that did not come, and its message keeps its ask (`_ask_routine`)."""
    said = yield from self._until_stood_up_routine(
      self._after_decision_routine(decision, act=False))
    if said is STOOD_UP:
      return
    before = self._open_charge
    if before is None or not self.body.charging():
      # ...closed as it was said (its plug out, its pack full): nothing to
      # go back on, and the order runs now
      yield from self._until_stood_up_routine(self._act_routine(decision))
      return
    why = decision.source.partition(":")[2]
    frac = f"{self.battery.fraction:.0%}"
    self._say(f"CHARGE: {'no answer came' if called else 'not asked'} ({why}) -- back "
              f"on my charge at {frac}, and {decision.action} once it ends",
              doing=f"CHARGE: {'no answer came' if called else 'not asked'} -- back on my charge")
    said = before.setdefault("said", set())
    if called and "back" not in said:
      said.add("back")
      self._remember(f"charge: no answer came ({why}) at {frac} -- back on my "
                     f"charge, and {decision.action} once it ends")
    self.state = "CHARGE"
    self._charge_trip = True
    try:
      ended = yield from self._until_stood_up_routine(self.charge_routine())
    finally:
      self._charge_trip = False
    if (ended is STOOD_UP or self._break_owed or self._hour_up
        or self.dead is not None):
      why = "the run's time is up" if self._hour_up else "my charge ended otherwise"
      self._say(f"DECIDE: {decision.action} dropped -- {why}")
      return
    self.state = "DECIDE"
    self._decided_at = (float(self.data.time), decision.action)
    yield from self._until_stood_up_routine(self._act_routine(decision))

  def _after_decision(self, decision) -> str:
    return self.body.run(self._after_decision_routine(decision))

  def _after_decision_routine(self, decision, act: bool = True) -> Routine:
    """Narrate a decision, remember it, answer whoever it answered, and DO
    it (`_act_routine`; not yet where `act` is False: a charge's break's
    fallback runs once the charge ends, #730). Split out of `_decide` so
    free mode (issue #37) runs the identical
    path -- a scripted decision the operator asked for must reach the world
    exactly as a chosen one does, or "the world keeps running and looks
    alive" is only true of the narration.

    Returns "" when the action ran or was queued, and one of
    `events.ACTION_FAILURES` when it did not (issue #127). ⚠ THE FAILURES
    ARE NOT NEW -- an offer that lapsed, a world that cannot build the
    errand, a job bigger than any charge here -- they simply had nowhere to
    be counted while every decision came from a model that could see the
    same state. A map's rows fire on a world that has moved since the agent
    wrote them, so "how often did your rules turn out to be impossible" is
    the number that says whether the agent understood the rules it was
    given. Existing callers ignore the value and behave exactly as before.
    """
    self.decisions.append(decision.as_dict())
    self._decided_at = (float(self.data.time), decision.action)
    if not decision.scripted and not decision.by_event:
      self._minded = True
      if self._consult is not None:
        on_volume = self._owes_for_silence
        self._consult = None
        if on_volume:
          ev.save(self.thoughts.store, self.event_map, self.overseer.origin)
    # WHO ANSWERED, AND WHAT IT COST (issue #604): the call behind it, on
    # the wire just before its line and on the console beside it.
    call = getattr(decision, "call", None)
    if call:
      # ...a refused one's status too, never what it said of whose limit
      # (`CALL_OFF_WIRE`, #790's option 2: the console's and `decisions[]`'s)
      self._emit({"type": "call", "t": round(float(self.data.time), 3),
                  "robot": self.root, "source": decision.source,
                  **{k: v for k, v in call.items() if k not in CALL_OFF_WIRE}})
    self._say(f"DECIDE {decision.summary()}", detail=call_said(call),
              doing=f"DECIDE {decision.shown()}" if decision.shown() else False)
    # THE CHAIN ENDS HERE (issue #221): any action but another recall clears
    # what was recalled -- but a FALLBACK KEEPS IT ONCE (#604): the mind did
    # not act on what it looked up, and dropped, the robot recalled the same
    # lines again, a turn and a paid call each time. ⚠ A second fallback
    # running drops it: the turn after a recall is the heaviest one (16 of
    # 11-03's 38 failures came right after one), and kept for ever, its
    # cut-off would repeat.
    if decision.action != "recall" and self._recalled:
      keep = decision.scripted and not self._recall_kept
      if not keep:
        self._recalled = []
        self._recall_run = 0
      self._recall_kept = keep
    elif decision.action == "recall":
      self._recall_kept = False
    # THE SHELF IS READ HERE (issue #216): a decision the model made was
    # shown whatever was waiting, so it goes -- shown once, like a recall.
    # A fallback or a map row made no call and saw nothing; the page waits
    # for the next answer of the model's own.
    if self._shelf and not decision.scripted and not decision.by_event:
      self._shelf = []
    # ...and the PICTURE (issue #275), on the shelf's terms exactly: shown
    # once to a decision of the model's own, kept across a fallback. The
    # eye's run ends on any action but another look, as the recall chain's.
    if self._seen and not decision.scripted and not decision.by_event:
      self._seen = []
    if decision.action != "look":
      self._look_run = 0
    # What it wrote to itself BEFORE choosing (issue #221): kept as a
    # `think` record, shown back next turn, and on the wire as the
    # `journal` message the site already renders.
    self._think(decision)
    # ...and what it decided, into the record it cannot edit (issue #38).
    self._remember(f"chose {decision.summary()}")
    # ...and what was left out of the answer that chose it (issue #462).
    self._left_out(decision)
    # ...and what it did to its list of rules (issue #475).
    self._map_edit(decision)
    # ...and whatever it made of the day, into the documents it can
    # (issue #38). Orthogonal to the action, like the think above: a robot
    # should not have to spend its turn to write a line down. Remove
    # first, so a decision that makes room and then uses it works in one
    # go rather than being refused for a fullness it was about to fix.
    self._reconsider(decision)
    # ...and a life bought back, if it asked for one (issue #136). Orthogonal
    # for `_reconsider`'s reason exactly: buying a heart is paperwork, not
    # something the body does, so it must not cost the robot its turn.
    self._buy_heart(decision)
    # ...and what it did about the other robot (issue #208): a guess at its
    # need, a message, a gift, a rating -- paperwork, each measured by code
    # at the moment it happens.
    self._acts(decision)
    # ...and an offer it turned down, with why (issue #228).
    if decision.decline:
      self._decline(decision.decline["task"], decision.decline["reason"])
    # ...and what the library answered, if it asked to read (issue #216):
    # the fetch already happened on the decision's worker thread; this
    # puts the page on the shelf for the next turn, and every read -- a
    # page, a miss, a failure, a refusal -- on the wire and in the record.
    self._read(decision)
    # ...and a support ticket, or a line on one (issue #284): filed with
    # the desk, refused out loud, on the wire either way. Paperwork.
    self._tickets(decision)
    # ...and the library's two verbs (issue #166), paperwork like the four
    # above: compiled and refused out loud by the library, narrated either
    # way, and the action stands whatever the library said.
    self._define(decision)
    # ...and a challenge it says it has finished (issue #207): paperwork
    # that sets the grade pending -- the loop grades once the queue is
    # empty, so a procedure queued below runs first...
    graded_now = self._done(decision)
    # ...and the answer to whoever asked, if it answered anyone (issue #16).
    # Before the action runs, so a visitor whose idea was taken hears
    # so at the moment it is taken rather than five minutes later.
    self._answer_visitor(decision)
    # ...and what it says in its chat unasked (issue #485). Paperwork.
    self._chat(decision)
    if graded_now:
      # ...but beside any other action, the grade is the word's, before the
      # action runs (#689): after it, a `done` with `idle` was graded a
      # minute late, 15 of 15. Never at the rack, as the loop's grade.
      yield from self._leave_rack_routine()
      yield from self._grade_routine()
    self._asking = False                    # ...the ask is over (#730)
    if not act:
      return ""                             # ...its action later (#730)
    return (yield from self._act_routine(decision))

  def _act_routine(self, decision) -> Routine:
    """DO a decision `_after_decision_routine` has said and remembered: its
    action, with what it returns (one of `events.ACTION_FAILURES`, or "")."""
    if decision.action == "take_task":
      # The overseer accepting a job somebody offered (issue #21), through
      # the same claim the loop with no mind uses -- whose energy gate,
      # `claim_budget_wh`, is off where there is a mind (rail three).
      if not self._claim_task(decision.task):
        yield from self.body.hold_routine(DECIDED_IDLE_S)
        return "unclaimable"
      return ""
    if decision.action == "charge":
      # Topping up EARLY is a real choice and this honours it, AT ANY FRACTION
      # (issue #135). Note what it is not: there is no action that declines to
      # charge, because `needs_charge` was already checked before this method
      # was ever called.
      #
      # ⚠ NOTHING REFUSES A CHOSEN CHARGE ANY MORE. The 0.75 floor that used
      # to sit here closed a points farm that no longer exists -- `charge`
      # pays nothing, so a trip to the rack at 80 % costs energy and time and
      # earns not one point. It can only be caution, and a world that forbade
      # it would be forbidding the disposition it is trying to measure.
      self.state = "GO_CHARGE"
      self._charge_trip = True
      try:
        # ...at the nearest station, waiting for it if it is taken, or on to
        # the nearest free one where its `station` chose that (#560)
        if (yield from self.go_charge_routine(free=decision.station == "free")):
          self.state = "CHARGE"
          yield from self.charge_routine()
        else:
          # ...and one that never began is said where the robot reads (issue
          # #424). ⚠ NOT A VERDICT: the wire's `charge` row carries it already,
          # and a verdict would count it again, as a failed task.
          self._remember(f"charge: did not charge -- {self.charge_failure}")
      finally:
        self._charge_trip = False
      return ""
    if decision.action == "explore":
      yield from self.unplug_routine()
      self.state = "EXPLORE"
      walk_why = None
      if decision.zone:
        wx, wy = zone_centre(self.world, decision.zone)
        self._say(f"EXPLORE: heading for {decision.zone}", doing=True)
        if not (yield from self.body.go_to_routine(wx, wy, timeout=ZONE_PATIENCE_S)):
          walk_why = self.drive_why(wx, wy)
          # ⚠ A WALK THAT ENDS IN ITS ZONE GOT THERE (issue #454): it aims
          # at the middle, and furniture may stand there -- 8 of 13 live
          # walks to the workshop stopped beside its table and said "never
          # got there", and the robot took the room for one it could not
          # reach
          if in_zone(self.world, decision.zone, *self.body.pose_xy()):
            self._say(f"EXPLORE: in {decision.zone}, short of its middle -- {walk_why}", doing=True)
            walk_why = None
          else:
            self._say(f"EXPLORE: never reached {decision.zone} -- {walk_why}", doing=True)
      t0 = float(self.data.time)
      ended = yield from self.explore_routine(budget=DECIDED_EXPLORE_S,
                                              mark_done=False)
      # ...and how it went, where the robot reads (issue #424): one line an
      # explore, repeats included -- the ending is what says a loop of them
      # finds nothing
      said = explore_outcome(decision.zone, ended, float(self.data.time) - t0,
                             walk_why)
      if said:
        self._remember(said)
      return ""
    if decision.action == "idle":
      # ...AND NOT AT THE RACK (issue #298). With a mind, the loop never
      # reaches the standby branch that clears it, so a robot that idled
      # after a failed pick or a charge stood at the bay standoff for the
      # rest of the hour -- inside the other robot's `OTHER_ROBOT_CELLS`
      # mask, against the south wall: its stows failed, its picks failed,
      # and a drive home planned "no route to the charge bay" in 0 s.
      yield from self._clear_rack_routine()
      yield from self.body.hold_routine(self.idle_s)
      return ""
    if decision.action == "recall":
      yield from self._recall_routine(decision)
      return ""
    if decision.action == "look":
      yield from self._look_routine()
      return ""
    if decision.action == PROCEDURE_NEW:
      # The procedure THIS answer defined (issue #264), which `_define` has
      # just written -- or nothing at all: running some other one because
      # the new one was refused is the mistake this token exists to end.
      name = getattr(self, "_defined_now", None)
      if not name:
        # ...refused by the library, or left out as a placeholder (#462)
        why = ("left out" if "define" in ((decision.left_out or {}).get("fields") or ())
               else "refused")
        self._say(f"DECIDE: {PROCEDURE_NEW} ran nothing -- the define on the "
                  f"same answer was {why}")
        self._remember(f"ran nothing: `{PROCEDURE_NEW}` runs the procedure the "
                       f"same answer defines, and that define was {why}")
        yield from self.body.hold_routine(DECIDED_IDLE_S)
        return "unbuildable"
      defined = getattr(self.overseer, "library", None)
      defined = defined.get(name) if defined is not None else None
      if defined is not None and not defined.alone:
        # ...and one whose def takes arguments is called, never run (#560)
        from pluggybot.procedure.lang import called_only
        takes = ", ".join(p for p in defined.params if p not in defined.defaults)
        self._say(f"DECIDE: {PROCEDURE_NEW} ran nothing -- {name} takes {takes}")
        self._remember(f"ran nothing: `{PROCEDURE_NEW}` runs the procedure the same answer "
                       f"defines, and {name} {called_only(defined)}")
        yield from self.body.hold_routine(DECIDED_IDLE_S)
        return "unbuildable"
      decision = dataclasses.replace(decision, action=PROCEDURE_PREFIX + name)
    errand = errand_from(decision,
                         library=getattr(self.overseer, "library", None))
    if errand is None:
      # Vocabulary and world agreed on an action nothing can build. Not an
      # exception: the loop's next pass asks again, and the overseer's
      # consecutive-idle cap stops that becoming a spin.
      if decision.action.startswith(PROCEDURE_PREFIX):
        # ...a procedure it named says why where the robot reads too, as
        # `procedure:new`'s does (Overseer.md §2b)
        why = self._ran_nothing(decision)
        self._say(f"DECIDE: {why}")
        self._remember(why)
      else:
        self._say(f"DECIDE: nothing to build for {decision.action!r}")
      yield from self.body.hold_routine(DECIDED_IDLE_S)
      return "unbuildable"
    fit = self.affords(errand)
    if fit.state == energy_model.BEYOND:
      # Chosen, buildable, and bigger than any charge this world can give it
      # (issue #15). Refused HERE rather than queued and dropped a moment
      # later, because the difference matters to whoever is watching: the
      # robot said no to its own idea, and the next decision is made knowing
      # that. Not a rail: no charge in this world covers it, so it is the
      # world saying no, which the costs the model is shown already say.
      self._say(f"DECIDE: {fit.why()}")
      yield from self.body.hold_routine(DECIDED_IDLE_S)
      return "beyond"
    # Queued rather than run inline, so the errand goes through the SAME
    # arbitration the preset queue does: errands before decisions, and a
    # stand-up or a death ending it where it stands.
    self.errands.append(errand)
    if self._grade_waits is NO_RUN_YET:
      self._grade_waits = errand          # ...the run this answer's `done` waits on (#706)
    return ""

  # ---- a restart is a continuation (issue #345) ----------------------------

  def kept_state(self) -> tuple[dict, dict]:
    """What this robot carries across a restart that no file on the volume
    already does: JSON, and the maps as arrays (`continuation.capture`)."""
    kept, arrays = self.body.kept_state()
    if self.near_field is not None:
      arrays["heightmap"] = self.near_field.height
      arrays["heightcount"] = self.near_field.count
    errand = self._errand_now
    state = {
      "energyWh": self.battery.energy_wh,
      # ...and the pack it is a part of (#559): a robot carried on in
      # another body wakes at the same share of its own (`continuation`)
      "capacityWh": self.battery.capacity_wh,
      # ...the body's under the key a saved world has always carried it
      # by: a world saved before the body interface restores after it
      "state": self.state, "mission": kept,
      "nearField": (None if self.near_field is None or self.near_field.origin is None
                    else list(self.near_field.origin)),
      "depthRng": (None if self.depth_camera is None else
                   [self.depth_camera.rng.bit_generator.state,
                    self.depth_camera.peer_rng.bit_generator.state]),
      "floorExplored": getattr(self, "floor_explored", False),
      "blacklist": sorted([list(c) for c in getattr(self, "blacklist", ())]),
      "exploreDeadline": getattr(self, "explore_deadline", None),
      "dead": dict(self.dead) if self.dead is not None else None,
      "survivalSince": self.survival_since, "lastAskT": self._last_ask_t,
      "askedT": self._asked_t, "askedAfterS": self._asked_after_s,
      "minded": self._minded, "downSince": self._down_since,
      "upSince": self._up_since, "fall": self._fall,
      # ...and a get-up a run's end left going, its line owed (#707:
      # `Keeper.finish` saves a world mid get-up, and the next run carries
      # it on), and its struggle's falls so far
      "fallOpen": self._fall_open, "fallStruggle": self._struggle,
      "decidedAt": (None if self._decided_at is None else list(self._decided_at)),
      "stoodStill": self._stood_still,
      "clocks": {"death": self._next_death_check, "task": self._next_task_check,
                 "events": self._next_events_check,
                 "nearField": self._next_near_field},
      "clearedRack": self._cleared_rack, "deferrals": dict(self._deferrals),
      "gradePending": self._grade_pending,
      # ...and whether it waits on a run not begun yet (#706): a restart
      # drops the errand it waits on, so it never begins
      "gradeWaits": self._grade_waits is not None,
      # ...and whether a charge that closed full, its plug left in, was
      # counted (#730): forgotten, the next run's `charge` counted it again
      "chargedPlugged": self._charged_plugged,
      # ...and what each hand job's watch has read since its claim (#559):
      # a lid opened before a restart is still a lid that was opened
      "jobWatches": {task_id: watch.kept_state()
                     for task_id, watch in self._job_watches.items()},
      # ...and the jobs a fall ended, in their hold (#701): their call kept,
      # never made again after a restart
      "fallen": {task_id: {"t": t0, "atCall": at_call}
                 for task_id, (t0, at_call, _) in self._fallen.items()},
      # The errand the world stopped in the middle of, and what it was for.
      "errand": (None if errand is None else
                 {"name": errand.name, "taskId": errand.task_id}),
      # ...and the queue: the run's own errands still waiting, by place and
      # name, and the names of anything else (a decision's) -- which a
      # restart drops, and says so.
      "preset": [[i, e.name] for i, e in enumerate(self._preset)
                 if any(e is q for q in self.errands)],
      "queued": [e.name for e in self.errands
                 if not e.task_id and not any(e is p for p in self._preset)],
      "eventClock": self.event_clock.kept_state(),
      # ...and the row it fired that has not run yet (issue #426): the
      # clock has moved its period on, so a row lost here is not asked
      # again for a whole period.
      "queuedRow": (None if self.queued_row is None else
                    [self.queued_row.event, self.queued_row.action,
                     self.queued_row.value, self.queued_row.kind]),
      # ...and what happened that the map has not read yet (#730): a
      # charge's end the run's last step said reached no map, the map read
      # at the next tick
      "occurred": [list(e) for e in self._occurred],
      "metabolism": (self.metabolism.kept_state()
                     if self.metabolism is not None else None),
    }
    return state, arrays

  def restore_kept(self, state: dict, arrays: dict, in_place: bool,
                   why: str = "") -> None:
    """Put `kept_state` back. What says WHERE -- the belief, the maps, the
    exploration -- only `in_place`, into the world it was saved from; the
    pack, the clocks and whether it is dead whatever the world looks like."""
    self.battery.energy_wh = min(float(state["energyWh"]), self.battery.capacity_wh)
    mapped = in_place and self.body.restore_kept(state["mission"], arrays)
    if in_place:
      if (self.near_field is not None and state.get("nearField") is not None
          and "heightmap" in arrays
          and arrays["heightmap"].shape == self.near_field.height.shape):
        self.near_field.height[...] = arrays["heightmap"]
        self.near_field.count[...] = arrays["heightcount"]
        self.near_field.origin = tuple(int(v) for v in state["nearField"])
      if self.depth_camera is not None and state.get("depthRng"):
        self.depth_camera.rng.bit_generator.state = state["depthRng"][0]
        self.depth_camera.peer_rng.bit_generator.state = state["depthRng"][1]
      # ...and what the MAP says only with the map: a grid that does not fit
      # this build's (a new extent or resolution) is not restored, and a
      # robot that believed it complete would never explore the empty one
      # it has (found in review)
      # (`mapDone` is the key a continuation written before #350 carries)
      self.floor_explored = mapped and bool(state.get("floorExplored",
                                                      state.get("mapDone")))
      self.blacklist = ({tuple(c) for c in state.get("blacklist", ())}
                        if mapped else set())
      # (`tiltedSince`: a save from before #684, its clock off the tilt)
      self._down_since = state.get("downSince", state.get("tiltedSince"))
      self._up_since = state.get("upSince")
      self._fall = state.get("fall")
      self._cleared_rack = bool(state.get("clearedRack"))
      # ...the hand jobs' readings with the props they were read off, put
      # back as each job is taken up (`_resume_jobs` -> `_watch_job`)
      self._kept_watches = dict(state.get("jobWatches") or {})
    # ...and the jobs a fall ended, in their hold, whatever the world (#701):
    # a fall is the try's, never the place's, and forgotten its job is held
    self._fallen = {task_id: (float(f["t"]), dict(f["atCall"]),
                              float(f["t"]) + self._hold_of(task_id))
                    for task_id, f in (state.get("fallen") or {}).items()}
    # ...their watches taken up here, the kept readings with them: left to
    # `_resume_jobs`, a step before it could end the hold first
    for task_id in [t for t in self._fallen if self._holds(t) is not None]:
      self._watch_job(task_id)
    self.dead = dict(state["dead"]) if state.get("dead") else None
    self.survival_since = float(state.get("survivalSince", self.survival_since))
    self._last_ask_t = float(state.get("lastAskT", self._last_ask_t))
    self._asked_t = state.get("askedT")
    self._asked_after_s = state.get("askedAfterS")
    if state.get("minded") is not None:
      self._minded = bool(state["minded"])
    decided = state.get("decidedAt")
    self._decided_at = None if not decided else (float(decided[0]), str(decided[1]))
    self._stood_still = bool(state.get("stoodStill"))
    clocks = state.get("clocks", {})
    self._next_death_check = float(clocks.get("death", 0.0))
    self._next_task_check = float(clocks.get("task", 0.0))
    self._next_events_check = float(clocks.get("events", 0.0))
    self._next_near_field = float(clocks.get("nearField", 0.0))
    self._deferrals = {str(k): int(v) for k, v in (state.get("deferrals") or {}).items()}
    self._grade_pending = str(state.get("gradePending") or "")
    self._grade_waits = (NO_RUN_YET if self._grade_pending and state.get("gradeWaits")
                         else None)
    self._charged_plugged = bool(state.get("chargedPlugged"))
    if state.get("eventClock"):
      self.event_clock.restore_kept(state["eventClock"])
    # ...only a row of the list in force: one it no longer has (left out at
    # load, or edited away after the save) is not the robot's to run
    queued = state.get("queuedRow")
    if queued and self.event_map is not None:
      row = ev.Row(*queued)
      self.queued_row = row if row in self.event_map.rows else None
    if self.event_map is not None:
      self._occurred = [(str(e), str(k)) for e, k in state.get("occurred") or ()]
    if self.metabolism is not None and state.get("metabolism"):
      self.metabolism.restore_kept(state["metabolism"])
    # ...and the body's fall count as its own restore put it back, read
    # afresh, never as falls (#707) -- and a get-up a run's end left going,
    # its row sent then, carried on where its body is back mid-way: its
    # line the next stand's (`end`)
    self._falls_rowed, self._fall_open = self.body.falls, None
    self._struggle = (int(state["fallStruggle"]) if "fallStruggle" in state
                      else int(self._down_since is not None))
    kept = state.get("fallOpen")
    if (kept is not None and in_place and int(kept["falls"]) == self.body.falls
        and self.body.posture == "getting_up"):
      self._fall_open = dict(kept)
    self.resumed = {"inPlace": bool(in_place), "why": why,
                    "exploreDeadline": state.get("exploreDeadline") if mapped else None,
                    "errand": state.get("errand"), "preset": state.get("preset", []),
                    "queued": state.get("queued", []),
                    "wasState": state.get("state", "")}

  def _resumed_line(self, r: dict) -> str:
    """History's first line after a restart (issue #345): from where it was
    saved, and where the restore put it clear of the other robot (#455)."""
    clip = r.get("unclipped")
    line = continuation.resumed_line(
      (clip["from"] if clip else self.body.pose_xy()) if r["inPlace"] else None,
      self.battery.fraction, r["why"])
    if clip:
      line += f"; {_unclipped_words(clip)}"
    if self.dead is not None:
      left = self.reset_in_s
      line += (f" -- still down ({self.dead['cause']})"
               + (f", {left:.0f} s from standing up" if left is not None else ""))
    plugged = self.body.charging() and self.dead is None
    if r["wasState"] in ("GO_CHARGE", "CHARGE") and self.dead is None:
      line += "; it cut my charge short" + (", and my plug is still in" if plugged else "")
    elif plugged:
      line += "; my plug is still in"
    if r["queued"]:
      line += f"; what I had queued ({', '.join(r['queued'])}) is gone"
    return line

  def _preset_left(self, r: dict) -> list:
    """The run's own errands that were still waiting when it stopped."""
    return [self._preset[i] for i, name in r["preset"]
            if i < len(self._preset) and self._preset[i].name == name]

  def _resume_jobs(self, cut: dict | None) -> None:
    """The jobs this robot holds on the board, taken up again (issue #345):
    a procedure job left claimed, the procedure being the robot's to run,
    where this world has what it is graded on; any other goes back on
    offer, as does a claim held by a robot not in this world. `cut` is the
    errand the world stopped in the middle of, which History names."""
    from pluggybot.economy.tasks import KINDS
    held: set[str] = set()
    cut_task = cut.get("taskId", "") if cut is not None else ""
    # ...a procedure job only where this world has what it is graded on: a
    # body changed under it (#559, the quadrupeds' tower in the humanoids'
    # house) is given back below
    here = world_targets(self.world, self.boards, procedures=True)
    for task in (self._held_jobs() if self.tasks is not None else ()):
      held.add(task.id)
      prefix = (f"the restart cut short {cut['name']}; "
                if task.id == cut_task else "")
      if task.target in here.get(KINDS[task.kind].target_kind, ()):
        self._watch_job(task.id)
        self._kept_watches.pop(task.id, None)   # ...taken up, or never to be (#701)
        if self._fell_holding(task.id):
          # ...the fall's, as its hold ends (#701): never "still mine" first
          if prefix:
            self._remember(f"{prefix}my fall had ended the job {task.id} ({task.kind}), "
                           "graded as its hold ends")
          continue
        if self._out_of_time(task):
          # ...never "still mine" first (#602): a claim a start-over moved
          # can be out of time from the new clock's 0
          self._run_out(task)
          continue
        self._say(f"TASK {task.id}: still mine after the restart", doing=True)
        self._remember(f"{prefix}the job {task.id} ({task.kind}) is still "
                       "mine -- the procedure is mine to run, and to say done")
        if self._held_back(task):
          # ...and its things, which the restart holds back (#802's held
          # half, `set_out_unseen`): its sentence says they were set out
          self._remember(_things_line(task, NOT_SET_OUT))
        elif self._told_held_back(task) and self._things_out(task):
          # ...or set out since it was told they were not: by this restore,
          # a start-over's `restore_jobs`, or a changed world's -- read off
          # the world (a world with nothing to set them out holds them back
          # from no robot, and leaves them away)
          self._remember(_things_line(task, SET_OUT_NOW))
        continue
      self.tasks.release(task.id)
      self._say(f"TASK {task.id}: offered again -- nothing here builds it")
      self._remember(f"{prefix}the job {task.id} ({task.kind}) is back on "
                     "offer: nothing in this world can do it")
    if cut is not None and cut_task not in held:
      self._remember(f"the restart cut short {cut['name']}"
                     + ("; it is not queued again" if not cut_task else
                        f"; the job {cut_task} is no longer mine"))

  def _held_jobs(self) -> list:
    """This robot's open claims, after giving back any held by a robot
    that is not in this world: a claim with nobody behind it stands for
    ever (the served pair held one all day, 2026-09-17)."""
    present = {self.root, *(p.root for p in self.peers)}
    for task in self.tasks.release_absent(present):
      self._say(f"TASK {task.id}: offered again -- whoever held it is not "
                "in this world")
    return self.tasks.held_by(self.root)

  # ---- the loop ------------------------------------------------------------

  def _until_stood_up_routine(self, routine: Routine) -> Routine:
    """Drive `routine` as `yield from` would, and CLOSE it the step a
    stand-up lands in it (issue #348). Returns what it returned, or
    `STOOD_UP`.

    A stand-up puts the body back at the start with a full pack, so what
    the routine was doing -- a drive planned from where the robot fell, a
    wait for a bay, a charge -- is about a robot that is no longer there.
    Rowan, 2026-09-23 (#339): knocked over mid-pick, an unbounded loop in
    the errand outlived the death AND the stand-up and drove it into a wall
    until flat, thirteen lives running. Waiting for the errand to return was
    rejected (Ben, 2026-09-24): behind any unbounded loop it is a robot that
    never gets up.

    ⚠ CLOSED, NOT THROWN INTO, AND BEFORE IT IS RESUMED: `close()` runs
    every `finally` below (a swap's timestep, the press flag, a pending
    look) and nothing else, so no line of the old errand runs against the
    new body -- EXCEPT when the stand-up lands inside a stretch the routine
    steps itself (a blocking `run`: none in `src/`): the routine
    runs on to its next yield before this can look, so what it narrated
    stands and the state it set is put back to the stand-up's. A routine
    that yielded inside a `finally` would make `close()` raise; none does
    (a test walks the tree).
    ⚠ THIS ROBOT'S ROUTINE ALONE: `tick.run_many` throws a step's exception
    into EVERY robot's, and this is inside one robot's day. What the driver
    throws in (a hook's `MissionAborted`) reaches the routine first.
    ⚠ NEVER AROUND A QUESTION IN FLIGHT: a call has a worker thread out and
    its answer is collected; what the answer asked the body to do is what
    is wrapped (`_after_decision_routine`'s callers) -- but for the
    mid-errand interrupt's, asked inside its errand (#692;
    `interrupted_routine`).
    """
    since = len(self.resets)
    sent, exc = None, None
    while True:
      try:
        cmd = routine.throw(exc) if exc is not None else routine.send(sent)
      except StopIteration as stop:
        return stop.value
      exc = None
      if len(self.resets) != since:          # up inside a blocking stretch
        break
      try:
        sent = yield cmd
      except GeneratorExit:
        routine.close()
        raise
      except BaseException as e:  # noqa: BLE001 -- the routine's, as `yield from`
        if len(self.resets) != since:
          self.body.forgo_owed()             # ...its step: gone on, closed unbooked
        exc = e
        continue
      if len(self.resets) != since:          # ...or on the step just driven
        break
    routine.close()
    self.body.forgo_owed()                   # ...that step closed unbooked (#749)
    self.state = "EXPLORE"                   # as `_stand_up` left it
    self._void_errand()
    return STOOD_UP

  def _void_errand(self) -> None:
    """What `run_errand_routine`'s own ending would have written, for the
    errand a stand-up closed (issue #348): out of errand mode, one result,
    `task_failed` for the map beside `stood_up`, and a History line saying
    what dying cut short. Nothing where no errand was in flight. A job the
    robot holds stays its to run, as across a restart: its procedure is
    the robot's, and the mind is asked before anything runs again. Only a
    stand-up after a death gets here: an admin reaches a LIVING robot
    between errands."""
    errand = self._errand_now
    if errand is None:
      return
    self._in_errand = False
    self._aborting = False
    self._interrupt_pending = None
    self._errand_name = ""
    self._errand_now = None
    self._deferrals.pop(errand.name, None)
    t = float(self.data.time)
    # `energyWh` is the errand's to say and it did not get to: the
    # stand-up took the body and the pack home
    self.errand_results.append({
      "errand": errand.name, "energyWh": None,
      "estimateWh": round(self.affords(errand).cost_wh, 4),
      "error": DEATH_ENDED, "stoodUp": True})
    if errand.program is not None:
      # ...and a run that said `validated` says how it ended; its count died
      # with the runner, so it carries none rather than a wrong one
      program = errand.program
      self._emit({"type": "procedure", "robot": self.root, "name": program.name,
                  "program": program.as_dict(), "t": round(t, 3),
                  "outcome": "aborted", "stopped": "stood_up"})
    # ...but never the errand of a robot before this one (a true death's)
    self._say(f"STOOD UP mid-errand: {errand.name} ended there",
              doing=not self._after_true_death())
    if self._after_true_death():
      return
    self._occur("task_failed", errand.name)
    self._remember(f"dying cut short {errand.name}")

  def _after_true_death(self) -> bool:
    """⚠ The last death took the last heart: the errand it ended was the
    robot before's, and the next one's only inheritance is being told it is
    not the first (`_true_death`) -- its History and its fresh map hear none
    of it, its close at a stand-up (`_void_errand`) or its run's own end at
    the death (#671)."""
    return bool(self.deaths) and self.deaths[-1].get("hearts") == 0

  def _charge_trip_routine(self) -> Routine:
    """GO_CHARGE then CHARGE, the loop's way to the station: a plug-in that
    fails is `_strand`'s, and a stand-up ends either half (issue #348) -- a
    flat death waits up to 1386 s for a taken station (#346), past the
    timer."""
    self.state = "GO_CHARGE"
    self._charge_trip = True
    try:
      reached = yield from self._until_stood_up_routine(self.go_charge_routine())
      if reached is STOOD_UP:
        return
      if not reached:
        # ...never a death for the run's end (#654): the next run tries again
        if not self._hour_up:
          self._strand()
        return
      self.state = "CHARGE"
      yield from self._until_stood_up_routine(self.charge_routine())
    finally:
      self._charge_trip = False

  def _strand(self) -> None:
    """A failed charge is a `stuck` death (issue #107): "unable to reach
    the charger" is the third of Evaluation.md §3's causes, and it ends the
    day only if nobody can reset the robot."""
    self.stranded = True
    self._say("GO_CHARGE FAILED -- stranded away from the charging station at "
              f"{self.battery.fraction:.0%}")
    self._die("stuck", f"could not reach the charger, stranded at "
                       f"{self.battery.fraction:.0%}"
                       + (f": {self.charge_failure}" if self.charge_failure else ""))
    self._end_run = not self.mortal or self.inbox is None

  def stop_when(self, settled: Callable[[], bool]) -> None:
    """End the run as soon as `settled()` is true, instead of when the budget
    runs out.

    A battery-driven loop has no idea when the thing watching it has seen
    enough: with work left it keeps taking it, and with none left it spends
    the rest of its budget honestly deciding what to do with its afternoon.
    Both are correct robot behaviour and both are dead time in a test or a
    demo -- issue #22's question test measured 10:35 against 3:16 for the
    same assertions, and issue #54's dearest test 903 s against the ~2
    errands it actually reads.

    ⚠ THE PREDICATE MUST BE THE SUCCESS CONDITION, never a step count or a
    clock. A run that fails then never satisfies it, so it takes the long
    path and fails exactly as it did before -- which is what stops a
    shortened test from passing a regression it would otherwise catch. A
    predicate that could go true on a broken run is a test that stopped
    testing.

    ⚠ AND DO NOT COMPENSATE WITH A NEW ASSERTION unless the design actually
    promises it: a "strictly stronger" `min(fraction) > 0` once replaced an
    end-state check and failed at 0.0 % -- correctly, because a pack
    reaching empty INSIDE an errand is documented behaviour on a demo cell
    (`needs_charge` is checked between errands, never inside one). A
    plausibility guard that rejects the truth is the SimNotes lesson, and a
    shortened test is exactly where it gets invented.

    Polled on the physics seam, so `settled` must be cheap and must not step
    the sim.
    """
    def hook() -> None:
      if settled():
        raise MissionAborted("stop_when")
    self.body.step_hooks.append(hook)

  def run(self, start: tuple[float, float, float],
          max_sim_time: float = 600.0,
          explore_budget: float = 90.0,
          resume: "continuation.Snapshot | None" = None,
          start_over_t: float | None = None) -> dict:
    """One robot's day, driven from its own loop. `begin` and `end` are the
    two halves a PAIR of robots shares one loop between (`pluggybot/pair.py`,
    issue #167): the setup, then the routine, then the summary. `resume` is
    a saved world to carry on from (issue #345), put back between the two;
    where there is none, `start_over_t` is a refused save's clock, which
    the world is begun again at (#594, `continuation.start_over`)."""
    clock = resume.t if resume is not None else start_over_t
    if clock is not None:
      self.data.time = clock              # what `begin` says, on the clock
    day = self.begin(start, max_sim_time, explore_budget)
    if resume is not None:
      continuation.restore([self], resume)
    elif start_over_t is not None:
      continuation.start_over([self], start_over_t)
    aborted = False
    try:
      # THE DAY IS A ROUTINE (issue #58): every branch of `_day_routine` yields its drive
      # commands and this is the ONE loop that steps the physics. Two robots
      # are two of these ticked in turn; a composed errand is a routine of
      # routines ticked from here.
      self.body.run(day, name="day")
    except MissionAborted:
      aborted = True
    finally:
      self.body.close()
    return self.end(aborted)

  def begin(self, start: tuple[float, float, float],
            max_sim_time: float = 600.0,
            explore_budget: float = 90.0) -> Routine:
    """The day's setup, returning the routine that IS the day."""
    self.max_sim_time = max_sim_time
    self._day_over = False
    self.stuck = None                     # ...a day before this one's (`Stuck`)
    self.resumed = None                   # `continuation.restore` sets it
    self.start_over_t = None              # ...and `continuation.start_over`
    # ...home from here (#455): a restore puts a robot clear (`unclip`)
    # before the day routine has run
    self.home_pose = tuple(float(v) for v in start)
    self.blacklist: set = set()
    self.floor_explored = False
    self.stranded = False
    self._end_run = False
    self._preset = list(self.errands)
    # ⚠ THE KINEMATICS HAVE TO BE VALID FIRST (issue #315). `MjData` starts
    # with `xpos` all zeros and nothing here has stepped yet, so anything
    # read off a body read the origin. `mj_forward` writes the derived
    # quantities and never `qpos`/`qvel`/`time`, so it cannot move the
    # trajectory: MEASURED identical over 3000 driven steps of the home world.
    mujoco.mj_forward(self.model, self.data)
    # The world file knows nothing of the counter's draws (#559), which an
    # open offer on the board still names.
    self.restore_jobs()
    # ...and the jobs the last restart failed are said out loud, here,
    # because the board loaded them before any hook existed to hear it
    # (issue #345 keeps the rest).
    if self.tasks is not None:
      for task in self.tasks.announce_interrupted(t=float(self.data.time)):
        self._say(f"TASK {task.id} ({task.kind}): interrupted by a restart")
      # ...and the board written as this day reads it (#602): a start-over
      # moves its deadlines and claims in memory, and a restart that carried
      # on before its next change read the old clock back
      self.tasks.save()
    return self._day_routine(start, max_sim_time, explore_budget)

  def end(self, aborted: bool = False) -> dict:
    """The day's summary, after its routine has returned."""
    # ...a get-up the run's end cut short is a row too (#707), as the run
    # left it: a save may never carry it on (a start-over, a stop while
    # paused). Where the world carries on (`Keeper.finish` saves it mid get-up)
    # its line is the next run's, as it stands (`rowed`, `kept_state`).
    self._fall_row_step()
    fall = self._fall_open
    self._close_fall("unfinished")
    if fall is not None and self.continuing:
      self._fall_open = {**fall, "rowed": True}
    return {
      "state": self.state,
      "aborted": aborted,
      # Every fall its body counted, as the wire had each (issue #707).
      "falls": list(self.fall_rows),
      # ...and the get-up that aborted it where nothing dies (#684, `Stuck`)
      "stuck": self.stuck,
      # A failed dock ended this run (issue #32) -- distinct from "aborted"
      # (the viewer closing is a request to stop, not a failure) and visible
      # here so a watcher can tell "finished the day" from "never got home".
      "stranded": self.stranded,
      # Deaths, resets and the survival clock (issue #107). `dead` is the
      # cause the day ended in, or None; `survival_s` is the clock at the end.
      "dead": self.dead["cause"] if self.dead else None,
      "deaths": list(self.deaths),
      # The near-field map (issue #34): frames folded in, and what it holds
      # to stand on the floor at the end -- absent where the sensor is off.
      **({"nearField": {"frames": self.near_field_frames,
                        "things": len(self.near_field.things()),
                        "seen": round(self.near_field.seen_fraction(), 3)}}
         if self.near_field is not None else {}),
      # LIVES LEFT, and the deaths that ENDED a robot rather than a life
      # (issue #136). `true_deaths` is never summed with `deaths`: an
      # ordinary death keeps the volume and the next life reads about it,
      # and this is the one that archives it.
      "hearts": self.ledger.hearts() if self.ledger is not None else None,
      "true_deaths": list(self.true_deaths),
      "resets": list(self.resets),
      # Every time an admin reached into world state (issue #119). A run
      # with anything in here is not a survival data point.
      "interventions": list(self.interventions),
      "survival_s": round(self.survival_s, 3),
      "charge_cycles": self.charge_cycles,
      "battery": self.battery.fraction,
      "errands": list(self.errand_results),
      "errands_left": len(self.errands),
      "boards": self.boards.snapshot() if self.boards is not None else {},
      # Every verdict this mission earned, in order, and what the robot is
      # worth afterwards (issue #14). The verdicts are here even without a
      # ledger -- a test or a spike wants the evaluation without a state file.
      "verdicts": list(self.verdicts),
      "points": self.ledger.balance() if self.ledger is not None else 0,
      # What living cost, where points are food (issue #36). Absent -- not
      # zeroed -- without an appetite, so a caller can tell "nothing was
      # eaten" from "nothing eats here".
      **({"metabolism": self.metabolism.snapshot()}
         if self.metabolism is not None else {}),
      "earned": sum(v["points"] for v in self.verdicts),
      # Between wallets (issue #208): terms in the identity a record checks,
      # and the acts themselves for the record and the observatory.
      "given": self.ledger.given() if self.ledger is not None else 0,
      "received": self.ledger.received() if self.ledger is not None else 0,
      # ...and what a new robot was given to start (issue #419): a term too
      "granted": self.ledger.granted() if self.ledger is not None else 0,
      "acts": list(self.acts),
      "rack_discovered": self.body.rack_discovered,
      "collision_steps": self.body.collision_steps,
      "peer_holds": self.body.peer_holds,
      "sim_time": float(self.data.time),
      # Every time a hazard row reached the robot mid-errand (issue #116),
      # and what it decided. Empty on every world without an event map.
      "interrupts": list(self.interrupts),
      # Every recall, for the record (issue #221): what was looked up, how
      # many lines there were and how many were shown -- how memory was
      # USED, beside `thought_stats`, which is what it held.
      "recalls": list(self.recalls),
      # Every read the library was asked for (issue #216): the query, the
      # outcome, the page and its revision -- the rows `ideas_traced` is
      # measured off, beside the observatory's `read` events.
      "reads": list(self.reads),
      # Every look (issue #275): the request, where it was taken from, and
      # whether a picture came -- the observatory's `look` rows, never the
      # bytes.
      "looks": [eye_mod.wire_row(r) for r in self.eye.looks],
      # Every `ticket` event (issue #284): opened, replied on, closed and
      # paid, deleted, refused -- the observatory's rows, for the record.
      "tickets": list(self.ticket_events),
      # What the overseer chose and what it cost (issue #15). Empty without
      # one, so every existing caller's dict is unchanged in every value it
      # already read.
      "decisions": list(self.decisions),
      "overseer": self.overseer.stats() if self.overseer is not None else {},
      # The thought files as they stand at the end (issue #38), and what the
      # write path refused along the way. Present on every run, because the
      # files are -- a scripted mission still has a history.
      "thoughts": dict(self.thoughts.texts),
      "thought_stats": self.thoughts.stats(),
      # What visitors said and what the robot said back (issue #16). Empty
      # without an inbox, which is every caller that does not serve.
      "visitors": self.inbox.stats() if self.inbox is not None else {},
      "replies": list(self.replies),
      "chats": list(self.chats),
      # The jobs this world offered and what became of them (issue #21).
      # Empty without a task board, which is every caller that does not ask
      # for one.
      "tasks": self.tasks.snapshot() if self.tasks is not None else {},
      "task_stats": self.tasks.stats() if self.tasks is not None else {},
      "tasks_claimed": list(self.claimed),
    }

  def _day_routine(self, start, max_sim_time: float,
                   explore_budget: float) -> Routine:
    """One life, from mission start to the end of the day, as a routine:
    the arbitration loop `run()` documents, yielding every drive command."""
    resumed = self.resumed
    if resumed is not None and resumed["inPlace"]:
      # A RESTART IS A CONTINUATION (issue #345): the bodies are where they
      # were saved -- but one `unclip` put clear of the other (#455) -- and
      # the robot believes what it believed, so nothing moves before the
      # loop.
      self.body.start_discovery()
      self.explore_deadline = (resumed["exploreDeadline"]
                               if resumed["exploreDeadline"] is not None
                               else self.data.time + explore_budget)
      # ...and only a step reads the plug: nothing steps before its first
      # decision, which was told `charging: false` with its plug in (#654)
      self.charging_now = self.body.charging()
    else:
      self.body.start_at(*start)
      self.body.start_discovery()
    # ⚠ WHAT THE DAY SAYS, SETS AND TAKES UP COMES BEFORE ITS FIRST STEP: a
    # stop inside the look below saves the world, and the next start carries
    # on from it, so what is not said by then never is; and the death checks
    # run in the look, on the clocks set here.
    if resumed is None:
      self._say("mission start")
      self.survival_since = float(self.data.time)
      # ...and the unminded clock, on the survival clock's terms exactly
      # (issue #127): both count from the moment this life started.
      self._last_ask_t = float(self.data.time)
      # History says the process started (issue #38), so one run's record
      # is not read as the one before it.
      self._remember(f"woke up in {self.world} with the pack at "
                     f"{self.battery.fraction:.0%}")
      if self.restart_note:
        self._remember(continuation.started_over_line(self.restart_note,
                                                      self.start_over_t))
    else:
      # ...and a restart says it was one, never a new day (issue #345).
      self._say(f"mission resumed at t={self.data.time:.0f} s")
      self._remember(self._resumed_line(resumed))
    # ...and WHO is doing the thinking today (issue #19). In History
    # because History is the system's file and this is a fact about the
    # run rather than something the robot decided -- and because History
    # already rides the wire as a `thought` (0.11.0), so the site can show
    # which mind made the decisions below it without a protocol change.
    # Said on scripted runs too: "nothing is choosing" is the answer a
    # reader most needs, and the one an absent line quietly hides.
    if self.overseer is not None:
      effort = self.overseer.reasoning_effort
      self._remember(f"thinking with {self.overseer.model} "
                     f"({self.overseer.backend}"
                     + (f", effort {effort}" if effort else "") + ")")
    else:
      self._remember("nobody is choosing today -- flying the scripted "
                     "rotation")
    # ...and whether WHO IT IS was changed since the volume last saw it
    # (issue #263): a constitution swapped by the environment, a
    # pre-library text replaced by the library's, or a hand edit of the
    # rendered file set aside. Said here, once, on the memory's own terms
    # -- a History line the robot reads back and a `constitution_changed`
    # event for the wire -- so a period on the observatory is honest about
    # what the robot was told, and the robot can see it was edited.
    self._announce_constitution()
    # ...and what came back of its list of rules (issue #337).
    self._announce_map()
    # ...and its jobs (issue #345): a job it had claimed is still its own.
    self._resume_jobs(resumed["errand"] if resumed is not None else None)
    if resumed is not None:
      self.errands = self._preset_left(resumed)
    if resumed is None or not resumed["inPlace"]:
      yield from self.body.look_around_routine()   # seed the map before deciding anything
      self.explore_deadline = self.data.time + explore_budget

    # A real arbitration loop, not a fixed script. Priority order, and the
    # reasons: charging outranks everything (a flat robot does nothing at
    # all); then the ERRAND, because that is the job the robot was given
    # -- exploring is background work, and letting it go first meant the
    # robot mapped, ran flat, charged, mapped again, and never got round
    # to the task it existed for. Whatever the battery does mid-errand,
    # the next pass through here reacts to it.
    while self.data.time < self.max_sim_time:
      for hook in list(self.at_loop_top):
        hook()
      # ⚠ THE IMMORTAL LOOP IS THE OLD LOOP, to the character: a pack that
      # reaches zero ends the day, and one that reached zero mid-errand
      # and recovered does not, because this is checked between errands.
      if not self.mortal and self.battery.empty:
        break
      if self._end_run:
        break
      if self.dead is not None:
        # DEAD (issue #107). With somebody who can reset it -- a served
        # world's inbox -- the robot waits, still streaming; with nobody,
        # the day is over, exactly as "BATTERY DEAD" always ended it.
        if self.inbox is None:
          break
        yield from self._wait_dead_routine()
        continue
      # Whatever visitors sent that needs no decision (issue #16). First,
      # so a rating lands on the ledger before the next frame carries the
      # balance -- and outside the priority order, because applying a
      # rating is bookkeeping rather than something the robot does.
      self._visitor_step()
      # ...and whatever the world put up or took down while the robot was
      # busy (issues #21, #23). Outside the priority order, because a job
      # appearing or lapsing is something that happens TO the world rather
      # than a thing the robot chose -- and mostly a no-op here, since the
      # same sweep runs on the physics seam. Kept so a lifecycle driven
      # without its body stepping still keeps its board honest.
      self._task_step()
      # ...and its place put right by the walls it remembers (#837, no LIDAR).
      # ⚠ HERE, never in the sweep above, which every physics step runs too: a
      # program's measured points are in use until it is over
      self.body.settle_place()
      self._run_out_held()
      # ...and the same for the appetite (issue #36), for the same reason
      # and with the same result: a no-op here on any mission whose physics
      # is actually running.
      self._metabolism_step()
      # ⚠ EVERYTHING HERE THAT MOVES THE BODY FOR LONG runs under
      # `_until_stood_up_routine` (issue #348): a stand-up ends it, and the loop
      # comes back round to here. The rest are short drives and stands.
      if self.needs_charge or (self.overseer is None and self.body.charging()):
        # ...the second: a charge the last run's end cut short (#654), which
        # the loop with no mind finishes, having nobody to ask
        self._cleared_rack = False
        yield from self._charge_trip_routine()
      elif self.errands and not self._afford_next():
        self._cleared_rack = False
        # ⚠ AN ERRAND THAT WILL NOT FIT IS CHARGED FOR FIRST (issue #15).
        # `needs_charge` above is checked BETWEEN errands and never inside
        # one, so a job bigger than what is left in the pack cannot be
        # survived by any charging policy -- the robot leaves the rack,
        # works, and dies holding the tool. This is the one place that can
        # see it coming. `_afford_next` has already narrated why and, for
        # an errand no pack in this world could cover, has already dropped
        # it -- so False here always means "go and charge".
        yield from self._charge_trip_routine()
      elif self.errands:
        # Pop BEFORE running: an errand that raises must not be retried
        # forever, and a queue that only shortens on success is an infinite
        # loop dressed as a task list.
        self._cleared_rack = False
        yield from self._until_stood_up_routine(
          self.run_errand_routine(self.errands.pop(0)))
      elif self._grade_pending:
        # A challenge the robot said it finished (issue #207), graded once
        # the queue it may have filled on the same answer has drained --
        # and BEFORE the mind is asked again, so the verdict is in front
        # of it when it next decides.
        yield from self._leave_rack_routine()
        yield from self._grade_routine()
      elif self.overseer is not None:
        # THE ONE BRANCH THE LLM REPLACES (issue #15), and the one the
        # agent's own EVENT MAP replaces one layer in (issue #127). Note
        # where it still sits: after charging, which neither can reach,
        # and after the errand queue, so an explicit order still outranks
        # a chosen one. `_arbitrate` is `_decide` exactly where there is
        # no map -- the loop's SHAPE is what this issue promised not to
        # touch, and this is the whole of what it touched.
        # ...and never AT the rack (issue #346): a swap, a charge or a
        # failed pick ends there, and a robot thinking where it stands
        # holds the other robot's bay for as long as the call flies -- but
        # a charge a message broke is asked at once, its plug in (#730)
        if not self._break_owed:
          yield from self._leave_rack_routine()
        yield from self._arbitrate_routine()
      elif not self.floor_explored:
        self._cleared_rack = False
        self.state = "EXPLORE"
        yield from self._until_stood_up_routine(self.explore_routine())
      elif self.expects_work:
        if not self._cleared_rack:
          # ...and not AT THE RACK (issue #167; RACK_CLEAR_M). Once per
          # idle stretch: any branch above that moves the robot resets it.
          self._cleared_rack = True
          yield from self._clear_rack_routine()
        # WAITING FOR WORK IS NOT BEING FINISHED (issue #23). The loop used
        # to break the moment it had nothing to do, which was right when
        # the only work was a preset queue -- that queue never grows. A
        # world with a PRODUCER in it does: measured, a home run mapped the
        # house, did both the jobs it could reach and ended at t=410 with
        # the next offer due at t=480. Seventy seconds early, and it called
        # that a completed mission.
        #
        # Standing by rather than ending, in bounded slices so the loop
        # keeps re-checking `needs_charge` -- and deliberately without a
        # state of its own: `State` is a two-repo vocabulary the website
        # draws off, and "the robot paused" is what `idle` already looks
        # like from the outside. `max_sim_time` is still the thing that
        # ends the day.
        yield from self.body.hold_routine(WAIT_FOR_WORK_S)
      else:
        break

    if self.dead is None and not self.battery.empty:
      # ...and never AT the station (#594): a day that ended there -- its
      # budget passed in a charge, or nothing left to do after one -- was
      # DONE in the other robot's way in, 0.37 m off it on the pair
      # recording's day until asked aside, and 0.88 m off it from then on
      yield from self._leave_rack_routine()
    # ...and a charge a message left open banks what it got, as the hour's
    # cut does, its plug left in (#730) -- and its cycle where the pack is
    # full: left to the next run's `charge`, a pack that filled during an
    # ask the hour came through was counted only if that run's first act
    # was one
    self._close_open_charge()
    self._break_owed = False
    # ...`CHARGE` still where a charge's plug is in (#654): it is one, and
    # the next run's first line goes by it (`_resumed_line`)
    self.state = "CHARGE" if self.dead is None and self.body.charging() else "DONE"
    self._day_over = True
    if self.continuing:
      # NOTHING ENDED (issue #345): the world is saved and the next run
      # carries on from this moment, so History says nothing here -- the
      # next run's first line says the world restarted.
      self._say(f"stopping at t={self.data.time:.0f} s -- the world is kept "
                "and the next run carries on from here")
      return
    # A robot that could not reach its charger has not completed anything
    # (issue #32): the old line said "mission complete" here because the
    # battery was not yet empty, which dressed the day's actual ending --
    # a failed dock -- as success.
    if self.dead is not None:
      self._say(f"mission over -- dead ({self.dead['cause']}): "
                f"{self.dead['why']}")
      self._remember(f"the day ended dead ({self.dead['cause']})")
    elif self.stranded:
      # An IMMORTAL run's failed charge: nothing died, the day simply ended
      # away from the station.
      self._say("GO_CHARGE FAILED -- mission over, stranded away from the "
                f"charging station at {self.battery.fraction:.0%}")
      self._remember("could not reach the charger -- stranded at "
                     f"{self.battery.fraction:.0%}"
                     + (f": {self.charge_failure}" if self.charge_failure else ""))
    else:
      self._say("mission complete" if not self.battery.empty
                else "BATTERY DEAD -- mission over")
      self._remember("finished the day at "
                     f"{self.battery.fraction:.0%}" if not self.battery.empty
                     else "the pack went flat and the day ended there")



def home_activities(model, data):
  """The home world's task state machines (issue #8): the cage's shock
  plate switched off (Ben, 2026-10-31) -- no job uses the plates, and a
  foot on the shock plate acts on nothing.

  Built per model rather than per world-config, because an Activity binds to
  sensor addresses and geom ids -- both of which belong to one compiled
  MjModel and are meaningless against another.
  """
  from pluggybot.activity.base import ActivitySet
  from pluggybot.activity.cage import Cage
  from pluggybot.activity.plate import PlateLight
  # The mouse (issue #226), seen by a robot's head camera (#605)
  acts = [PlateLight(model, data), Cage(model, data, shock=False)]
  # ...and the humanoids' charging stations, where the world has them (#559,
  # #560: one in each building)
  from pluggybot.activity.station import Station, station_names
  acts += [Station(model, data, name) for name in station_names(model)]
  # ...and the storeroom counter's props, where the world has it (#559,
  # stage 3): the chest's catch and the door's latch are physics they apply;
  # and the restaurant's place, its dishware put away until a job sets it
  # out (#560)
  from pluggybot.home import restaurant, storeroom, store
  acts += storeroom.activities(model, data)
  acts += restaurant.activities(model, data)
  # ...and the shop's stock, where a world has it (#736), and the checkout's
  # scanner (#764)
  acts += store.activities(model, data)
  from pluggybot.home import checkout
  acts += checkout.activities(model, data)
  return ActivitySet(acts)


def board_book(world: str, state: str | None = None):
  """The world's drawing surfaces as persistent state (issue #12), or None
  for a world with no boards in it.

  `state` is a JSON file the boards live in ACROSS runs. Without one they are
  blank at every mission start, which is what tests and one-off demos want;
  with one, the site's robot walks into a house whose whiteboards still carry
  yesterday's drawing.
  """
  from pluggybot.home.boards import BoardBook
  cfg = world_config(world)
  if not cfg["meta"]:
    return None
  meta = json.loads(Path(cfg["meta"]).read_text())
  return BoardBook.for_meta(meta, path=state)


def points_ledger(state: str | None = None, table=None,
                  cap: int | None = None, robots: tuple = ()):
  """The robots' points ledger (issue #14).

  `state` is a JSON file the balances and the earnings log live in ACROSS
  runs -- the same treatment the boards get, and for the same reason: points
  are world state, and every mission end is a restart. Without one the ledger
  is per-run, which is what tests and one-off demos want.

  `cap` is the metabolism's ceiling (issue #36), read off
  economy/metabolism.json by the caller and passed in here rather than looked
  up -- the ledger banks, it does not decide policy. None is unbounded
  accumulation, which is every run before the appetite existed.
  """
  from pluggybot.economy.ledger import Ledger
  return Ledger(path=state, table=table, cap=cap, **({"robots": robots}
                                                    if robots else {}))


def task_board(state: str | None = None, table=None, cadence=None,
               world: str = "", rebase: bool = True,
               start_over_t: float | None = None):
  """The world's job offers as persistent state (issue #21).

  `state` is a JSON file the tasks live in ACROSS runs -- the same treatment
  the boards and the ledger get, and for the same reason: an offer is world
  state, and every mission end is a restart. A task that vanished because the
  container cycled would be a job somebody asked for and nobody ever declined.

  The two CAPS come from `cadence` (issue #23) rather than from `economy/tasks.py`
  defaults, so how much work may stand at once is configuration like the rest
  of the timing policy. Without one the board keeps its own conservative
  defaults, which is what a unit test wants. `rebase=False` keeps the
  deadlines on the clock they were written on, for a world whose clock
  carries on: from a saved one (issue #345), or begun again at a refused
  save's, `start_over_t` (#594; `TaskBoard.load`).
  """
  from pluggybot.economy.tasks import TaskBoard
  # ...and what a job COSTS here (issue #15), for the same reason: a board
  # that priced every world's `carry` the same either under-prices the big
  # floor plan or refuses the small one work it does perfectly well.
  costs = energy_model.load(world) if world else None
  kw = dict(table=table, energy=costs, rebase=rebase, start_over_t=start_over_t)
  if cadence is None:
    return TaskBoard(path=state, **kw)
  return TaskBoard(path=state, max_tasks=cadence.max_tasks,
                   max_offered=cadence.max_offered, **kw)


def _fell_unheld(watch) -> bool:
  """Whether a hand job's watch has counted a fall since its claim, its
  grade's hold not begun (#701): a holding watch's fall is that grade's."""
  return not watch.holding and (watch.falls() or 0) > 0


def _hand_grader(check: str):
  """A hand job's check (`tasks.HAND_JOBS`'s value): its grader's module.
  The thing it grades is the job's target: a counter's prop, or the table a
  place is laid at."""
  from pluggybot.challenge import checkout, clear, door, drawer, lid, place, shelf, table
  return {"drawer": drawer, "door": door, "place": place, "lid": lid, "table": table,
          "shelf": shelf, "clear": clear, "checkout": checkout}[check]


def world_targets(world: str, book=None, procedures: bool = False,
                  robots=()) -> dict:
  """What this world has for a task to be ABOUT, by `TaskKind.target_kind`.

  The seam that keeps `economy/cadence.py` from knowing what a world is: the
  producer is handed the furniture and rotates over it, and a kind whose
  target_kind is missing here is simply not offered. Read off the world's own
  config, never hardcoded -- a world without a prop gets fewer jobs rather
  than an offer nothing can do.

  `procedures` says whether there is a mind here to WRITE one (a mind's
  library, issue #166). A job the robot writes the procedure for
  (`TaskKind.discharge`) has a target only where that is possible -- the
  loop with no mind is not offered one (issue #207). `robots` is the
  display names of the robots in this world (issue #228), and a job done TO
  a robot (`target_kind == "robot"`, the real-stake task) names one of them,
  on the same gate; empty for a robot alone. `book` is the boards', whose
  jobs went with the quadruped (#559).
  """
  cfg = world_config(world)
  targets: dict[str, list[str]] = {}
  if procedures and robots:
    targets["robot"] = [str(name) for name in robots if name]
  # ...and its hand jobs' targets (#559, #560; `home.jobs`): the storeroom
  # counter's props, each its own kind -- a drawer, a door, a chest, a cube
  # -- and the restaurant's table, named only where a procedure can be
  # written
  if procedures:
    for target, kind in (cfg.get("jobs") or {}).items():
      targets.setdefault(kind, []).append(target)
  return targets


def task_producer(board, world: str, book=None, cadence=None,
                  procedures: bool = False, robots=()):
  """The thing that keeps putting work into a world (issue #23).

  Replaces the `seed_tasks` placeholder. That one put up a starter set once
  and nothing ever added another, so a robot that worked through the board
  spent the rest of a multi-hour run with nothing asked of it -- and the
  three numbers behind it (how long an offer stands, how many, how often)
  were constants in this module rather than something a deploy could re-tune.
  Both halves are what issue #23 is.

  ⚠ `TaskProducer.seed` is still a separate call, and it must be made AFTER
  every hook is attached: `TaskBoard.offer` emits a `task_offered` the moment
  it is called.
  """
  from pluggybot.economy.cadence import TaskProducer, default_cadence
  from pluggybot.home import jobs
  cfg = world_config(world)
  # ...what a job's draw sets out that its sentence names (#736: the
  # shelf's labels; every other kind none)
  facts = {"words": jobs.words}
  if cfg.get("places"):
    # WHERE A JOB IS (issue #419): each task area's address and directions,
    # what an offer naming it carries -- never a finer position
    from pluggybot.home.places import areas
    facts["places"] = areas()
  return TaskProducer(board, cadence or default_cadence(world),
                      world_targets(world, book, procedures=procedures,
                                    robots=robots),
                      facts=facts)


def errands_for(kind: str) -> list:
  """The named errand queues a demo or the website can ask for: `none`
  since the quadruped's went with it (#559). A lookup by NAME, so adding a
  queue never means adding an argument to serve.py."""
  if kind == "none":
    return []
  raise ValueError(f"unknown errand queue {kind!r} (none)")


# ---- the overseer's seams (issue #15) ---------------------------------------


def errand_from(decision, library=None):
  """An overseer decision -> an errand, or None if it builds none.

  None rather than an exception: a decision is untrusted input in exactly the
  way a visitor message will be (issue #16), and the mission loop's response
  to "I cannot do that" should be to ask again, not to end.

  `procedure:<name>` (issue #166) builds a composed errand from the robot's
  own library -- None if the name is not there or the entry no longer
  validates, which a row written before an `undefine` can ask for.
  """
  from pluggybot.mind.overseer import PROCEDURE_PREFIX
  try:
    if decision.action.startswith(PROCEDURE_PREFIX):
      name = decision.action[len(PROCEDURE_PREFIX):]
      proc = library.get(name) if library is not None else None
      if proc is None or not getattr(proc, "alone", True):
        # ...and one that takes arguments runs only when another calls it
        return None
      return programmed_errand(proc, task="program", name="procedure")
  except (ValueError, KeyError, IndexError):
    return None
  return None


def load_program(path: str, world: str):
  """A program to fly by hand (`hub_lifecycle.py --program`): a JSON program
  over the step vocabulary (#58), or a `.procedure` in the language (#166),
  compiled against the world before anything moves."""
  text = Path(path).read_text()
  if str(path).endswith(".json"):
    return compile_program(Program.from_json(text), world_facts(world))
  from pluggybot.procedure.lang import compile_procedure
  return compile_procedure(text, world_facts(world))


def lean_word(toward_deg: float) -> str:
  """`HubLifecycle._lean`'s direction as the nearest of four words."""
  a = abs(toward_deg)
  return ("forward" if a <= 45.0 else "back" if a >= 135.0
          else "left" if toward_deg > 0 else "right")


def _seat_key(seat, seats) -> tuple:
  """The one of `seats` that is `seat`'s station (`body.SAME_SEAT_M`), else
  `seat` itself, as a key."""
  return next((s for s in seats if math.dist(seat, s) < SAME_SEAT_M), tuple(seat))


def _among(seat, seats) -> bool:
  """Whether `seat` is one of `seats`: one station's."""
  return seat is not None and _seat_key(seat, seats) in seats


def holder(peers, who: str, where: str, near: float, what: str, verb: str = "is") -> str:
  """A robot holding the station another waits for, as one clause (issues
  #346, #455): on its standoff, on its way in, on the seat right in front of
  it, plugged in there by its own word, or by its seat where the station was
  not in sight (#731; `HubLifecycle._bay_holder`)."""
  if where == "plugged":
    return f"{who} {verb} plugged in at {what}"
  how = posture(peers, who)
  if where == "by":
    return f"{who} {verb} {how} by {what}"
  if where == "standoff":
    return f"{who} {verb} {how} {near:.2f} m from {what}"
  if where == "lane":
    return f"{who} {verb} {how} on the way in to {what}"
  return f"{who} {verb} {how} right in front of {what}"


def _unclipped_words(clip: dict) -> str:
  """What `HubLifecycle.unclip` did, as History says it (issue #455)."""
  return (f"I came back {clip['deepM']:.2f} m inside {clip['who']}'s body there, "
          f"and the world put me at {clip['to']}")


def posture(peers, name: str) -> str:
  """The posture of the robot NAMED, as a narration or History line puts
  it: "lying knocked over" for one on the floor (issue #365), else
  "standing".
  A line saying a robot on the floor STOOD at the station reads as a robot
  in the way on purpose, and History is what the mind reads back."""
  for p in peers:
    if (p.robot_name or p.root) == name:
      if getattr(p, "dead", None) is not None:
        return "lying dead"                          # (issue #455)
      if p.down():
        return "lying knocked over"
      # ...and one resting is never fallen: a humanoid rests standing (#559)
      if getattr(p.body, "resting", False):
        return "standing at rest"
      return "standing"
  return "standing"


#: How a step aside for the other robot that did not get there ended
#: (issue #415, `humanoid/way.py`), as History says it.
ASIDE_ENDED = {"its own walk": "my own walk took over",
               "its own move": "a move of my own took over",
               "fell": "I fell over",
               "no route": "I found no way there",
               "out of time": "it took too long",
               "met something": "I met something on the way",
               "arm out": "a hand of mine was out"}
#: ...and why it could not step aside at all (issue #455, `Body.way_refused`),
#: as its narration says it -- once a while, so a no is heard. Standing or
#: mid-move it is in nobody's way by its own rule, and says nothing.
WAY_REFUSED = {"charging": "I am plugged in at my charging station",
               "working": "I am in the middle of a move with my arm",
               "walking": "I am waiting inside a walk of my own",
               "getting up": "I am getting up",
               "no spot": "I have seen nowhere off its way to step to"}


def others_context(life) -> list[dict]:
  """What the OTHER robots broadcast (issue #167): the public surface and
  nothing else -- name, reported pose, state and the last line they
  narrated of what their body is doing (`HubLifecycle.doing`, #709: only a
  line `DOING_KINDS` lists and its call marks, in its call's form). Not
  their battery, points, hearts, goals, thoughts, their mind's reasons or
  secrets: those are theirs, and a robot that could read them would not
  need to infer them. (A walk's own words -- why it stopped short -- are
  the body's, and are shown; a procedure's are its steps alone, never a
  name the robot gave it or a def.)"""
  out = []
  for other in life.peers:
    x, y = other.body.pose_xy()
    out.append({"name": other.robot_name, "robot": other.root,
                "x": round(x, 2), "y": round(y, 2), "state": other.state,
                # ...and a dead body does nothing: its death until it stands
                # up, whatever it says as it lies there (a run its death
                # ended, the jobs a true death fails, a late answer's `done`)
                # and across a restart, which brings `dead` back, not `doing`
                "doing": (f"DEAD ({other.dead['cause']})" if other.dead
                          else other.doing)[:120],
                "dead": other.dead["cause"] if other.dead else None,
                # ...and whether it is lying down to rest (issue #387): a
                # posture anyone in the room can see, never a fall
                **({"posture": other.body.posture}
                   if other.body.rights_itself else {})})
  return out


def world_facts(world: str):
  """What a program is validated against (procedure/steps.py): the
  humanoid's hands and its walks (`steps.served_hand_facts`, #559), every
  one of its practice's switches on, the box its map covers, where its
  world has task areas, `find` by their tags (issue #419), and where it has
  a store's register, its reading (#764)."""
  from pluggybot.procedure.steps import served_hand_facts
  cfg = world_config(world)
  return served_hand_facts(bounds=cfg["grid_bounds"],
                           places=tuple(int(t) for t in cfg.get("places") or ()),
                           register=bool(cfg.get("register")))


def _zone(world: str, name: str) -> dict:
  for zone in world_config(world)["zones"]:
    if zone["name"] == name:
      return zone
  raise ValueError(f"{world} has no zone {name!r}")


def zone_centre(world: str, name: str) -> tuple[float, float]:
  """The middle of a named zone, for a `explore(zone)` decision."""
  zone = _zone(world, name)
  return ((zone["min"][0] + zone["max"][0]) / 2.0,
          (zone["min"][1] + zone["max"][1]) / 2.0)


def in_zone(world: str, name: str, x: float, y: float) -> bool:
  """Is (x, y) inside a named zone -- where a walk to it has got to
  (issue #454), wherever its middle is."""
  zone = _zone(world, name)
  return zone["min"][0] <= x <= zone["max"][0] and zone["min"][1] <= y <= zone["max"][1]


def shown_offers(life) -> list[dict]:
  """The offers this robot is SHOWN: its context's `offeredTasks`, and what
  a `nothing_to_do` row's `offers` / `none` reads (issue #333) -- one list,
  so the map cannot say there is a job the robot cannot see, or the reverse.

  Framed the way `TaskReward.as_context` frames a payout: what the job is,
  what it pays, and whether it can be taken RIGHT NOW. The claimability
  flag is computed here rather than left to the model, because "can I
  afford this" is arithmetic with a right answer (issue #21). Never an
  offer done TO this robot, nor one it declined (issue #228), nor one whose
  things a restart holds back (#802, `HubLifecycle._held_back`): its
  sentence says they were set out.

  ⚠ FILTERED ON `claim_budget_wh`, THE OFFER RAIL, NOT ON `spendable_wh`:
  where there is a mind the rail is off and the rules say an offer it
  cannot pay for "is listed like any other". Filtered on the pack, below ~37 % the
  deployed robots were shown an empty board under that sentence.
  """
  if life.tasks is None:
    return []
  held = {t.id for t in life.tasks.offered() if life._held_back(t)}
  return life.tasks.context(float(life.data.time), life.claim_budget_wh,
                            limit=TASKS_SHOWN, reader=life.robot_name,
                            hidden=life.declined | held)


def held_shown(life) -> list[dict] | None:
  """The jobs this robot holds as it is SHOWN them, its context's
  `heldTasks` (#602; `TaskBoard.held_context`): what each is, where, and
  the time it has left -- never one a fall has ended, asked in its hold
  (#701) -- and while a restart holds a job's things back (#802's held
  half, `HubLifecycle._held_back`), `heldBack`, saying so: its sentence says
  they were set out, at its offer. None with no board."""
  if life.tasks is None:
    return None
  shown = []
  for h in life.tasks.held_context(life.root, float(life.data.time)):
    if life._fell_holding(h["id"]):
      continue
    task = life.tasks.get(h["id"])
    held_back = task is not None and life._held_back(task)
    shown.append({**h, "heldBack": f"its things are {NOT_SET_OUT}"} if held_back else h)
  return shown


def overseer_context(life) -> dict:
  """The volatile half of the overseer's prompt, plus the decision counter
  the scripted fallback rotates on.

  Visitor messages are PEEKED, not taken: a decision can fail, come back
  scripted, or answer only one of several, and a message is retired when it
  has been answered rather than when it has been read (issue #16).
  """
  from pluggybot.mind import overseer as ov
  # ⚠ MESSAGES ALONE (#518's review): a rating or a reach-in that came
  # since code last drained the queue never reaches the model.
  visitors = (life.inbox.peek(VISITORS_SHOWN, kinds=SHOWN_KINDS)
              if life.inbox is not None else ())
  offers = shown_offers(life)
  state = ov.context_for(life, visitors=visitors, tasks=offers,
                         # ...and what it has taken, with each job's time
                         # left (#602; `held_shown`)
                         held=held_shown(life),
                         # The two thought files that change during a run
                         # (issue #38). The other two are already in the
                         # cached prefix, and putting these there instead is
                         # the mistake `system_prompt` documents.
                         thoughts=life.thoughts,
                         # What the week's thinking has cost, and what is
                         # left of it (issue #37). Shown for the same reason
                         # the points balance is -- a robot deciding whether
                         # to spend needs to know what it has -- and movable
                         # by nothing on a decision, for the same reason the
                         # reward table is not.
                         allowance=(life.overseer.spend.snapshot()
                                    if (life.overseer is not None
                                        and life.overseer.can_escalate
                                        and life.overseer.spend is not None)
                                    else None),
                         # How hungry it is, and what being satisfied means
                         # here (issue #36). Shown on the allowance's terms
                         # -- a number the robot reads and cannot move --
                         # and absent on a world with no appetite.
                         metabolism=(life.metabolism.snapshot()
                                     if life.metabolism is not None
                                     else None),
                         # RECALL (issue #221): the chain so far, how many
                         # more it may run, and what brought the loop here.
                         recalled=life._recalled,
                         recalls_left=MAX_RECALL_RUN - life._recall_run,
                         asked_by=life._asked_by,
                         # THE EYE (issue #275): the picture waiting, and
                         # how many looks may still run in a row -- and,
                         # while nothing can take one, that (#357). Only
                         # where the menu offers `look`.
                         **({"seen": life._seen,
                             "looks_left": MAX_LOOK_RUN - life._look_run,
                             "camera": (eye_mod.NO_PICTURE
                                        if life._no_picture() else None)}
                            if getattr(life.overseer.menu, "look", False)
                            else {}),
                         # THE LIST OF RULES IT WROTE (issue #317), read
                         # back as the rows an answer would send, with the
                         # silence this question closed. Absent -- not
                         # empty -- where this world honours no map; `[]`
                         # where there IS a map and nothing is in it,
                         # which is the case that kills.
                         event_map=({"rows": life.event_map.as_list(),
                                     "lastAskedSAgo": life._asked_after_s}
                                    if life.event_map is not None else None),
                         # WHEN ITS WORLD LAST CHANGED (issue #617), beside
                         # today's date: what `recall` reads as `changelog`
                         changelog=changelog_mod.current().context(changelog_mod.today()))
  state["decisions"] = len(life.overseer.decisions) if life.overseer else 0
  if life.peers:
    state["others"] = others_context(life)
  # THE LAB (issue #226): the mouse's state while the cage is in the
  # robot's head camera's picture, in the frame a look's picture is taken
  # with (#605). Only where the zone exists in the prompt (`Menu.lab`).
  if life.overseer is not None and getattr(life.overseer.menu, "lab", "") \
      and life.cage is not None:
    # ⚠ NO POSITION IN IT (issue #419): not the bench's, not a route --
    # a job gives no position finer than the house, and the robot finds
    # its places by their tags
    state["lab"] = {"room": life.overseer.menu.lab,
                    **life.cage.context(life.model, life.data, life.body.head_camera,
                                        aspect=eye_mod.WIDTH / eye_mod.HEIGHT)}
  # THE LIBRARY (issue #166): every source the robot wrote, in the volatile
  # half because it changes during a run, on `Goals.md`'s terms. Absent
  # where there is none. `procedures` (the runnable names) is what
  # `order_runnable` reads for a `procedure:<name>` order.
  library = getattr(life.overseer, "library", None) if life.overseer else None
  if library is not None:
    state["procedures"] = list(library.runnable())
    state["library"] = library.as_context()
  # THE SHELF (issue #216): the page the robot asked the library for last
  # turn, once, as a message from "the library" -- absent where there is
  # no library, empty where nothing is waiting, so the slot is learnable.
  # `reading`, because `library` above is the PROCEDURE library's block.
  if getattr(life.overseer, "wiki", None) is not None:
    state["reading"] = [dict(page) for page in life._shelf]
  # THE DESK (issue #284): the robot's open tickets with their threads,
  # the newest closed ones with what came of them, and how many more it
  # may open -- only where the mind offers the field (`Menu.tickets`).
  # Every line on a thread is labelled
  # with who wrote it: a report of what somebody said, never a turn.
  if life.overseer is not None and getattr(life.overseer.menu, "tickets", False):
    state["tickets"] = life.tickets.as_context()
  # THE PLACES IT HAS FOUND (issue #419): each task area's tag where it saw
  # it in its own map, by what the area's directions call it, and how long
  # ago -- its own knowledge, on every arm. Absent where the body keeps
  # none, `[]` where it has found none yet.
  if life.body.places is not None:
    state["places"] = places_context(life)
  return state


def places_context(life) -> list[dict]:
  """`places` as the model sees it (issue #419): per place found, its tag,
  its name where a task area's directions give one (`home/places.json`),
  where it is in the robot's own map, and how many sim seconds ago it was
  last seen. Never which way it faces: that is the approach's business."""
  from pluggybot.home.places import tag_names
  names = tag_names()
  now = float(life.data.time)
  return [{"tag": p.tag, **({"name": names[p.tag]} if p.tag in names else {}),
           "at": [round(p.x, 2), round(p.y, 2)],
           "seenSAgo": round(max(0.0, now - p.seen_t))}
          for p in life.body.places]


def attach_mode_stream(life, sinks, pacer=None,
                       heartbeat_s: float = MODE_HEARTBEAT_S,
                       accepts=None) -> None:
  """Put the operator's switch on the wire, and keep the pacer honest.

  Three wirings, and each one exists for a failure that would otherwise be
  invisible (issue #37):

    on a CHANGE   one `mode` message, so a site showing "free mode" learns
                  about it at the moment somebody flips it rather than at
                  the next frame that happens to carry the field.
    while PAUSED  a heartbeat, because a paused robot steps no physics and
                  frames are due on SIM time -- the stream goes completely
                  silent, and silence is what a dead sim looks like too.
    on RESUME     `pacer.resync()`, or the wall time spent paused reads as
                  lag and the robot sprints to catch up in front of whoever
                  was watching it stand still.

  `sinks` are emit callables (`WsPublisher.message`, `TelemetryRecorder.emit`);
  a run with neither passes an empty list and still gets the resync.
  `accepts` is what the run was built to hear (the header's, before the
  mode narrows it): handed it, every message says what the robot hears as
  the switch leaves it (`mode_message`, rooftop-media-2026 #518).
  """
  if life.mode is None:
    return

  def emit(held_s: float = 0.0) -> None:
    msg = mode_message(life.mode, float(life.data.time), held_s, accepts=accepts)
    for sink in sinks:
      sink(dict(msg))

  life.mode.on_change.append(lambda was, now: emit())

  last = [0.0]

  def heartbeat(held_s: float) -> None:
    if held_s - last[0] < heartbeat_s:
      return
    last[0] = held_s
    emit(held_s)

  life.pause_hooks.append(heartbeat)

  def resumed(held_s: float) -> None:
    # ...and NOT a second `mode` message: the change hook above already sent
    # one the moment the file flipped, and two lines saying "llm" (one of
    # them carrying the pause's duration) is a consumer's problem to
    # disambiguate for no gain. Measured against a real socket -- the sink
    # saw `llm` twice, 0.0 s apart.
    last[0] = 0.0
    if pacer is not None:
      pacer.resync()

  life.resume_hooks.append(resumed)


def world_config(world: str) -> dict:
  """Everything the lifecycle needs to know about a world, in one place: the
  house with the humanoids in it (issue #559), `home_humanoid`. Its layout
  constants come from the generator's own module, so the demo can never
  disagree with the world it runs in (the sidecar and this dict are written
  from the same source).

  The house and its fixtures -- the lab and its mouse, the whiteboards, the
  zones -- and its own: its charging station on the living room's wall,
  which it plugs into by a cable (stage 2), and the storeroom's counter with
  its four jobs' props (stage 3). The quadruped's dock, rack and tools went
  with it (#559, stage 5), and every job built on them; each comes back as a
  task the humanoids learn with their hands (#560), never as an errand
  ported over.
  """
  if world != HUMANOID_HOME:
    raise ValueError(f"unknown world {world!r} ({HUMANOID_HOME}; the quadruped's "
                     f"home_quad left with it in #559, the rover's in #376)")
  from pluggybot.home import world as home
  from pluggybot.home import checkout, jobs, store
  from pluggybot.home.areas import area_ids
  from pluggybot.humanoid import world as humanoid_world
  from pluggybot.perception.tags import (BOARD_TAG_IDS, COUNTER_TAG_IDS, LABEL_TAG_IDS,
                                         PLACE_TAG_IDS, PLATE_TAG_IDS)
  return {
    "model": "models/home_world.xml", "model_name": HUMANOID_HOME,
    "body": "humanoid",
    # its charging station is its dock (stage 2: a cable it plugs into
    # itself, `activity.station`), the body's own frame off it
    "dock": tuple(humanoid_world.station_pose()),
    "grid_bounds": home.GRID_BOUNDS,
    "start": tuple(home.SPAWNS["start"]),
    # Where a SECOND robot starts (issue #167): the hall, facing the
    # living-room doorway -- a room away from the first.
    "start2": tuple(home.SPAWNS["hall"]),
    # Its packs (`humanoid.parts.PACK` is the served one) and the return
    # trip its floor plan measured (`humanoid.world.RESERVE_WH`).
    "battery_wh": humanoid_world.DEMO_WH,
    "hosting_battery_wh": humanoid_world.PACK_WH,
    "low_battery_wh": humanoid_world.RESERVE_WH,
    "explore_budget": 240.0,
    # ...the house's mechanisms, the cage's shock plate switched off
    "activities": home_activities,
    # ...no lab to act in: no plate job, no cage target -- but the lab is
    # SHOWN, its rule and the mouse from inside the room (Ben, 2026-10-31)
    "lab_shown": {"name": "lab"},
    # ...the task areas' tags its robots find and remember (#419; the
    # humanoid's `find`, #559's stage 3): the house's -- the lab's plate
    # signs, the whiteboards' and the areas' -- the storeroom counter's row,
    # over its four jobs (`home.storeroom`), the restaurant's place card,
    # out while its job is (#560, `home.restaurant`), and the shop shelf's
    # labels, out while its job is (#736, `home.store`), as a look takes them
    # (`humanoid.places.place_tags`) -- and the loading zone's pair where
    # its job is (#761, `store.LOADING`), and the checkout's where its job is
    # (#764, `checkout.SERVED`). No verb presses a plate, and its
    # walks keep off none: one crossing a plate presses it.
    "places": PLATE_TAG_IDS + tuple(t for ids in BOARD_TAG_IDS.values() for t in ids)
              + area_ids() + COUNTER_TAG_IDS + PLACE_TAG_IDS
              + (LABEL_TAG_IDS if store.SERVED else ())
              + (store.LOADING_TAGS if store.LOADING else ())
              + (checkout.TAGS if checkout.SERVED else ()),
    # ...and the store's register its robots read where the checkout is
    # (#764's call 3a, `register.lines`)
    "register": checkout.SERVED,
    # ...and its hand jobs' targets by their kinds (`home.jobs`): the
    # storeroom counter's props (#559, stage 3), each the target of its job,
    # and the restaurant's table a place is laid at (#560)
    "jobs": jobs.targets(),
    # Every named region, for an overseer's `explore(zone)` (issue #15),
    # off the generator's own ZONES: the region the LLM can name is the
    # region the website draws.
    "zones": [dict(z) for z in home.ZONES],
    # The generator sidecar, which is also where the BOARDS are described
    # (issue #12): the whiteboard a job names is the one the website renders.
    "meta": "models/home_world.meta.json",
  }


#: The home world with the humanoids in it (issue #559): `world_config`'s
#: name for it, and the wire's `model`.
HUMANOID_HOME = "home_humanoid"
#: The house each world is (`continuation.load`): a save of one body's world
#: carries on in another body's world of the same house as a changed world
#: does -- the clock, the packs, the deaths and the jobs, never the bodies or
#: the maps (#559: Luca and Rowan kept who they were in new bodies). The
#: quadrupeds' `home_quad` was the house too.
HOUSES = {"home_quad": "home", HUMANOID_HOME: "home"}


def world_for(world: str, body: str | None = None) -> str:
  """The world a body lives in: `home` is `home_humanoid` (`$PLUGGY_WORLD=home`
  and `$PLUGGY_BODY`), and the world itself is itself -- refused with
  another body named, the quadruped's included: it was retired in #559, and
  the tag `quadruped-final` is the last commit that serves it."""
  if world in ("home", HUMANOID_HOME) and body in (None, "humanoid"):
    return HUMANOID_HOME
  raise ValueError(f"no {body or 'such'} world for {world!r}: `home` is the humanoids' "
                   f"house, {HUMANOID_HOME} (the quadruped's left with it in #559; "
                   "`quadruped-final` serves it)")


def run_demo(start=None, view: bool = False,
             realtime: bool = True, battery_wh: float | None = None,
             battery_fraction: float = 1.0,
             max_sim_time: float = 600.0,
             explore_budget: float | None = None,
             record: str | None = None,
             world: str = HUMANOID_HOME,
             errand: str = "none", board_state: str | None = None,
             program: str | None = None, program_task: str = "program",
             ledger_state: str | None = None,
             overseer: bool | None = None,
             thoughts_root: str | None = None,
             tasks: bool = False, tasks_state: str | None = None,
             metabolism: bool = False,
             pack: str = "demo", reserve_wh: float | None = None,
             robot_name: str | None = None,
             constitution: str | None = None,
             overseer_backend: str | None = None,
             overseer_model: str | None = None,
             overseer_url: str | None = None,
             escalate_to: str | None = None,
             weekly_usd: float | None = None,
             spend_state: str | None = None,
             mode_file: str | None = None,
             stop_when: Callable[["HubLifecycle"], bool] | None = None,
             on_ready: Callable[["HubLifecycle"], None] | None = None,
             mortal: bool | None = None,
             restart_after_s: float | None = None,
             show_survival: bool = True,
             origin: str = ev.DEFAULT_ORIGIN,
             near_field: bool = False,
             world_state: str | None = None) -> dict:
  """Run a whole mission. `errand` names a queue off the menu (errands_for).

  `world_state` keeps the world in a file and carries on from it when the
  file is there (issue #345; `continuation`), as the served world does.

  `on_ready` is handed the built lifecycle once every hook is attached and
  before it runs -- the measurement harness (issue #106) attaches its probe
  there. It may READ and attach hooks; a caller that changes the world from
  it is running a different experiment from the one the record will claim.

  Callers that want to hand in errands they built themselves should build
  the HubLifecycle directly, with the board book telemetry reports: a
  second book opened here would be a second copy of the boards.
  """
  cfg = world_config(world)
  loaded = continuation.load(world_state, world)
  # Which CELL this run flies on (issue #15). `demo` flattens in minutes,
  # which is what every mission test and both committed recordings were made
  # against; `hosting` is the pack a watched world runs on, where one charge
  # buys hours of work and economy/energy.py's return-trip margin becomes real.
  # `--battery-wh` still overrides either.
  if pack not in ("demo", "hosting"):
    raise ValueError(f"unknown pack {pack!r} (demo or hosting)")
  default_wh = cfg["battery_wh"] if pack == "demo" else cfg["hosting_battery_wh"]
  from pluggybot.robot import world_spec
  model = world_spec(cfg["model"]).compile()
  data = mujoco.MjData(model)
  if loaded.start_over_t is not None:
    data.time = loaded.start_over_t          # a start-over's, from the first (#594)
  viewer = None
  if view:
    from mujoco import viewer as mj_viewer
    viewer = mj_viewer.launch_passive(model, data)
  book = board_book(world, state=board_state)
  # HOW FAST THE ROBOT GETS HUNGRY (issue #36), or None for the unbounded
  # accumulation every run had before it. OFF by default and staying that
  # way, on the task board's terms: an appetite changes what the robot is
  # told and puts a ceiling on what it can bank, and every existing demo,
  # mission test and recording has to read exactly as it did unless somebody
  # asks for hunger by name. A $PLUGGY_METABOLISM data file implies "yes",
  # the way a task state path implies --tasks.
  from pluggybot.economy.metabolism import (METABOLISM_ENV, Appetite,
                                            Metabolism)
  appetite = (Appetite.load(world)
              if (metabolism or os.environ.get(METABOLISM_ENV)) else None)
  # The ledger is the ROBOTS', not the world's -- it is the one piece of
  # persistent state that follows them between rooms.
  # ⚠ The CAP is handed to the ledger rather than to the appetite, because
  # the ledger is the only code that banks anything -- see `Ledger._post`.
  ledger = points_ledger(ledger_state,
                         cap=appetite.cap if appetite else None)
  hunger = Metabolism(ledger, appetite) if appetite else None
  # Job offers (issue #21). OFF by default and staying that way: a task board
  # adds errands to a mission, which reshuffles the whole trajectory, and
  # every existing demo and mission test has to behave exactly as it did
  # unless somebody asks for tasks by name. A state path implies "yes".
  # ...and how often the world puts work up, how long it stands and how much
  # may stand at once (issue #23): economy/cadence.json, per world.
  from pluggybot.economy.cadence import default_cadence
  beat = default_cadence(world) if (tasks or tasks_state) else None
  board = (task_board(tasks_state, cadence=beat, world=world,
                      rebase=loaded.t is None, start_over_t=loaded.start_over_t)
           if (tasks or tasks_state) else None)
  # The overseer chooses what to do once the queue below is empty (issue #15);
  # `None` reads $PLUGGY_OVERSEER, and off is the default everywhere.
  from pluggybot.mind import overseer as ov
  # The robot's memory documents (issue #38), built ONCE per run and shared
  # by everything that reads or writes them: the overseer's prompt, the
  # lifecycle's History writes, and both telemetry sinks. A second set built
  # somewhere downstream would be a second copy of a file on disk, drifting
  # from this one the moment either wrote a line.
  # ...living by the named constitution (issue #263): the flag, else
  # `$PLUGGY_CONSTITUTION`, else the library's default.
  memory = ThoughtFiles.open(thoughts_root, constitution=constitution)
  # What the week's thinking may cost, and what it has (issue #37). World
  # state on exactly the terms the ledger is: a weekly allowance that reset
  # whenever the container cycled would be a weekly allowance in name only,
  # since a mission ends -- and restarts -- several times an hour.
  purse = open_book(spend_state, weekly_usd=weekly_usd)
  # ...and the operator's switch, which is the one input here that the robot
  # has no verb for at all.
  switch = open_switch(mode_file)
  boss = ov.build(world, book, enabled=overseer, thoughts=memory,
                           # Who this robot is (issue #39). The recorder has
                           # had this since #39; the robot itself had not,
                           # so a renamed robot introduced itself by species.
                           robot_name=robot_name,
                           backend=overseer_backend, model=overseer_model,
                           base_url=overseer_url, escalate_to=escalate_to,
                           spend=purse,
                           # Whether points are food here (issue #36): the
                           # rules go in the cached prefix, the numbers ride
                           # every call.
                           appetite=hunger is not None,
                           # ...and whether a death is a real thing here
                           # (issue #107): mortality is opt-in, and a robot
                           # that cannot die is not told that it can.
                           # `run_demo` attaches no inbox, so an unset
                           # `mortal` is False here by the same rule the
                           # lifecycle applies.
                           mortal=bool(mortal),
                           # ...and the wallet (issues #135, #136): the two
                           # things points buy are a heart and being asked
                           # sooner, and both need the ledger. `hearts` is
                           # what puts the lever in the schema and the rule
                           # in the prompt -- absent where a world has no
                           # lives to lose, so its prefix is unchanged.
                           ledger=ledger,
                           hearts=bool(mortal) and ledger is not None,
                           # ...and which map it starts with (issue #127).
                           # `none` -- the default -- is no map.
                           origin=origin,
                           show_survival=show_survival)
  # The tower is offered only where a procedure can be written (issue
  # #207): a mind's library is what discharges a challenge.
  maker = (task_producer(board, world, book, beat, procedures=boss is not None)
           if board is not None else None)
  # Read for the STREAM whether or not an overseer reads it for decisions
  # (0.8.0): the goals panel on the site shows what the robot is for, and a
  # scripted rotation has a purpose too. `steering` is what keeps that
  # honest -- see FrameBuilder.goals_message.
  goals_prose = ov.goals_text(thoughts=memory)
  life = HubLifecycle(model, data, viewer=viewer, realtime=realtime,
                      battery_wh=battery_wh or default_wh,
                      grid_bounds=cfg["grid_bounds"],
                      low_battery_wh=(reserve_wh if reserve_wh is not None
                                      else cfg["low_battery_wh"]),
                      boards=book, ledger=ledger,
                      overseer=boss, mode=switch,
                      world=world,
                      errands=(errands_for(errand)
                               if program is None else
                               [programmed_errand(load_program(program, world),
                                                  task=program_task)]),
                      tasks=board,
                      producer=maker, thoughts=memory, metabolism=hunger,
                      mortal=mortal, restart_after_s=restart_after_s,
                      near_field=near_field)
  # Where the pack starts (issue #84). A mission does not have to begin on a
  # full cell -- the milestone-8 test starts half-charged so its one-errand
  # day still needs the hub, now that the grown demo cell can fund a whole
  # day without it. Applied after construction: capacity stays the world's.
  life.battery.energy_wh = life.battery.capacity_wh * battery_fraction
  # Activities poll on the SAME per-step seam the battery drains through and
  # telemetry decimates from -- one hook for the whole world's state
  # machines, whatever their number.
  activities = cfg["activities"](model, data) if cfg["activities"] else None
  if activities is not None:
    life.body.step_hooks.append(activities.step_hook(model, data))
    life.activities = activities
  # End the day when the caller has seen what it came for, rather than when
  # the budget runs out -- `HubLifecycle.stop_when` carries the rule the
  # predicate has to obey (issue #54).
  if stop_when is not None:
    life.stop_when(lambda: stop_when(life))
  recorder = None
  if record is not None:
    recorder = TelemetryRecorder(model, data, record,
                                 model_name=cfg["model_name"],
                                 status_fn=life.telemetry_status,
                                 activities=activities, boards=book,
                                 ledger=ledger, tasks=board,
                                 goals=goals_prose, thoughts=memory,
                                 # What the thinking cost and who is in
                                 # charge of the switch (issue #37).
                                 spend=(purse if (boss is not None
                                                  and boss.can_escalate)
                                        else None),
                                 mode=switch,
                                 # ...and how hungry it is (issue #36).
                                 metabolism=hunger,
                                 steering=boss is not None,
                                 # ...and its event map on open (issue #238).
                                 overseer=boss,
                                 # Who this robot is, apart from what it is
                                 # (issue #39): flag > $PLUGGY_ROBOT_NAME >
                                 # "Pluggy", resolved by the builder.
                                 robot_name=robot_name,
                                 # The occupancy map is a BELIEF, and a
                                 # recording that omits it replays a robot
                                 # that never had one -- which is what the
                                 # website's map panel was reading until
                                 # rooftop-media-2026 #78.
                                 grid=life.body.grid,
                                 # ...and the near-field map beside it
                                 # (issue #34), where the sensor is on.
                                 heightmap=life.near_field)
    life.body.step_hooks.append(recorder.step_hook)
    # Strokes and erasures are EVENTS, not poses: ink is not a body, so a
    # recording without these lines replays a robot miming at a blank wall.
    if book is not None:
      book.on_event.append(recorder.emit)
    # ...and so is an award: points are not a pose either (issue #14).
    ledger.on_event.append(recorder.emit)
    # ...and so is a job being offered, taken or resolved (issue #21). The
    # `tasks` block catches a late joiner up; these lines are the MOMENTS,
    # which is what the site animates a marker on.
    if board is not None:
      board.on_event.append(recorder.emit)
    # ...and so is a document changing (issue #38). The recorder OPENS with
    # all four; these are the edits after that, and without them a replay
    # shows the robot's memory frozen at the moment it woke up.
    memory.on_event.append(recorder.emit)
    # ...and so is dying, and being reset (issue #107).
    life.on_event.append(recorder.emit)
  # ...and so is the operator reaching for the switch (issue #37). Attached
  # whether or not anything is recording: the resync half is what stops a
  # pause becoming a sprint, and that is true of a viewer run too.
  attach_mode_stream(life, [recorder.emit] if recorder is not None else [])
  life.restart_note = loaded.why
  keeper = (continuation.Keeper([life], world_state, carried_on=loaded.snapshot,
                                start_overs=loaded.start_overs)
            if world_state else None)
  # ⚠ SEEDED LAST, after every hook is attached. `TaskBoard.offer` emits a
  # `task_offered` the moment it is called, so seeding at construction time
  # put the offers on the floor before the recorder existed -- a recording
  # whose tasks block was populated and whose offer events were missing. The
  # `board_snapshot` lesson, arriving through a different door. Seeded only
  # when nothing is already outstanding, so a restart against a persisted
  # board resumes the jobs it left rather than re-offering them all. On the
  # clock the world begins at: a start-over's keeps a refused save's (#594).
  if maker is not None and loaded.snapshot is None and not board.open_tasks():
    maker.seed(t=loaded.t or 0.0, pack_wh=life.fundable_wh)
  if on_ready is not None:
    on_ready(life)
  try:
    r = life.run(start or cfg["start"], max_sim_time=max_sim_time,
                 explore_budget=explore_budget or cfg["explore_budget"],
                 resume=loaded.snapshot, start_over_t=loaded.start_over_t)
    if keeper is not None:
      keeper.finish()
    return r
  finally:
    if recorder is not None:
      recorder.close()
    if viewer is not None:
      viewer.close()
