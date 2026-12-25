"""Where the commissioned fixture puts the robot (issue #476), the loop's
half: a charge that finds no station where the walk arrived is a robot
lost -- looked for, never the same walk again -- and every belief event is
a `drift` row on the wire, the ones the robot should know of in History.
Pinned on the stub's loop, nothing stepped. The humanoid's own looks, fixes
and search at its station are `test_station.py`'s; what they measure is
`scripts/station_spike.py --lost`."""

import math

from pluggybot.body import NOT_SEEN, StubBody
from pluggybot.lifecycle import DRIFT_EVERY_S, MAP_GONE, MAP_MOVED
from pluggybot.mind.thoughts import HISTORY
from pluggybot.navigator import wire_pose
from test_body import stub_life  # noqa: I001 -- tests/ is on sys.path


def _no_steps(result=True, into=None):
  """A routine that steps nothing: `result`, and its arguments into `into`."""
  def routine(*args, **kw):
    if into is not None:
      into.append(args)
    return result
    yield
  return routine


# ---- lost ---------------------------------------------------------------------


def test_a_charge_with_no_board_where_it_arrived_searches_and_docks_again():
  # Rowan walked to the same wrong place 31 times and died flat: no board
  # from the standoff the walk ARRIVED at is a loss, searched for, and the
  # standoff walked to again once a fixture put it right
  body = StubBody()
  life = stub_life(body=body)
  docks = []

  def dock():
    docks.append(1)
    body.on_charger = len(docks) > 1
    return NOT_SEEN if len(docks) == 1 else "stopped"
    yield

  body.dock_routine = dock
  body.finds_fixture = True
  assert life.go_charge() is True
  assert body.lost_at == ["station"] and len(docks) == 2
  assert body.went[-1] == body.went[-2], "the standoff was not walked to again"
  # ...and a walk back that gives up near the standoff lets the board decide,
  # as the first walk's does
  body = StubBody()
  life = stub_life(body=body)
  docks.clear()
  body.dock_routine = dock
  body.finds_fixture = True
  walks = []

  def walk(x, y, timeout=90.0, stop=None):
    walks.append((x, y))
    body.last_drive = {"why": "" if len(walks) == 1 else "stalled",
                       "goal": (float(x), float(y)), "seconds": 10.0,
                       "shortM": 0.0 if len(walks) == 1 else 0.3}
    return len(walks) == 1
    yield

  body.go_to_routine = walk
  assert life.go_charge() is True and len(docks) == 2 and len(walks) == 2
  # ...and found nowhere, the charge fails as it did, searched for once
  body = StubBody()
  life = stub_life(body=body)
  docks.clear()
  body.dock_routine = lambda: _no_steps(NOT_SEEN)()
  assert life.go_charge() is False
  assert body.lost_at == ["station"]


def test_no_board_from_near_the_standoff_is_a_loss_searched_once_a_charge():
  # Within NEAR_STANDOFF_M the board is in plain sight (#422), so none there
  # is a robot lost too: searched once a charge, and the walk's retries go
  # on after a search that found nothing
  body = StubBody()
  life = stub_life(body=body)
  walks = []

  def short(x, y, timeout=90.0, stop=None):
    walks.append((x, y))
    body.last_drive = {"why": "stalled", "goal": (float(x), float(y)),
                       "seconds": 10.0, "shortM": 0.3}
    return False
    yield

  body.go_to_routine = short
  body.dock_routine = lambda: _no_steps(NOT_SEEN)()
  assert life.go_charge() is False
  assert body.lost_at == ["station"] and len(walks) == 2
  # ...and walks that gave up FAR off, both of them, are a robot lost too
  # (#572): five of stage 2's lost flights never searched, their walks
  # finding no route through a map laid askew. Searched for once, from
  # where they ended -- never where the other robot is what stopped them.
  for why, searched in (("no_route", ["station"]), ("peer", [])):
    body = StubBody()
    life = stub_life(body=body)
    walks.clear()

    def far(x, y, timeout=90.0, stop=None, why=why):
      walks.append((x, y))
      body.last_drive = {"why": why, "goal": (float(x), float(y)),
                         "seconds": 1.0, "shortM": 6.0}
      return False
      yield

    body.go_to_routine = far
    assert life.go_charge() is False
    assert body.lost_at == searched and len(walks) == 2, why


def test_the_walk_to_the_station_is_given_the_time_its_length_takes():
  # #572: the walk home from the storeroom takes 70-117 s, and was given
  # 90; from across the street, stage 2's walks ran out of it twice
  from pluggybot.lifecycle import CHARGE_WALK_S, CHARGE_WALK_S_M
  for start in ((0.5, 0.0, 0.0), (25.0, 0.0, 0.0)):
    body = StubBody(pose=start)
    life = stub_life(body=body)
    patience = []

    def walk(x, y, timeout=90.0, stop=None):
      patience.append((timeout, math.hypot(x - start[0], y - start[1])))
      return True
      yield

    body.go_to_routine = walk
    life.go_charge()
    timeout, far = patience[0]
    assert timeout == max(CHARGE_WALK_S, CHARGE_WALK_S_M * far), (start, timeout, far)
  assert timeout > 120.0, "from 25 m off it was given the 90 s it always was"


def test_a_dock_that_saw_the_station_and_never_got_in_goes_again_once():
  # #572: 6 docks of 117 found after a search ended "not lined up", the
  # walker's step inside the seat; walked back to the standoff and in
  # again, once a charge -- and never for a station not seen, the search's;
  # from a walk that arrived, or one that gave up near enough (whose dock
  # with no station seen goes again with the walk's own retry, as before)
  cases = ((["not lined up", "stopped"], 2, True),
           (["not lined up", "not lined up", "stopped"], 2, False))
  for near in (False, True):
    for says, docks_n, charged in cases + ((([NOT_SEEN, NOT_SEEN], 1, False),) if not near
                                           else ()):
      body = StubBody()
      life = stub_life(body=body)
      docks, walks = [], []

      def dock(says=says):
        docks.append(1)
        said = says[len(docks) - 1]
        body.on_charger = said == "stopped"
        return said
        yield

      def walk(x, y, timeout=90.0, stop=None, near=near):
        walks.append((x, y))
        body.last_drive = {"why": "stalled" if near else "", "goal": (float(x), float(y)),
                           "seconds": 10.0, "shortM": 0.3 if near else 0.0}
        return not near
        yield
      body.dock_routine, body.go_to_routine = dock, walk
      assert life.go_charge() is charged, (near, says)
      assert len(docks) == docks_n, (near, says, docks)
      if not near:
        assert len(walks) == docks_n, (says, walks)


def _event(seq, why, before, after, truth, **kw):
  return {"seq": seq, "t": 5.0, "why": why, "before": wire_pose(before),
          "after": wire_pose(after), "truth": wire_pose(truth), **kw}


def _history(life) -> list[str]:
  return [ln for ln in life.thoughts.texts[HISTORY].splitlines() if ln.strip()]


def test_every_belief_event_is_a_drift_row_and_a_loss_is_history():
  body = StubBody()
  life = stub_life(body=body)
  rows = []
  life.on_event.append(rows.append)
  life._drift_due = math.inf                         # no sample in the way
  body.belief_events.append(_event(1, "lost", (1.0, 2.0, 0.0), (1.0, 2.0, 0.0),
                                   (3.0, 2.0, 0.0), fixture="station"))
  body.belief_events.append(_event(2, "fixed", (1.0, 2.0, 0.0), (3.0, 2.0, 0.3),
                                   (3.0, 2.0, 0.3), fixture="station", moved=True,
                                   dropped=True))
  body.belief_events.append(_event(3, "fixed", (3.0, 2.0, 0.3), (3.1, 2.0, 0.3),
                                   (3.1, 2.0, 0.3), fixture="station", moved=True,
                                   dropped=False))
  life._belief_step()
  life._belief_step()                                # ...each once
  drift = [r for r in rows if r.get("type") == "drift"]
  assert [r["why"] for r in drift] == ["lost", "fixed", "fixed"]
  assert drift[0]["errorM"] == 2.0 and drift[0]["pose"] == wire_pose((3.0, 2.0, 0.0))
  assert drift[1]["errorM"] == 0.0 and drift[1]["dropped"] and drift[1]["fixture"] == "station"
  assert all(r["robot"] == life.root and "seq" not in r for r in drift)
  said = _history(life)
  assert any("I did not find my charging station where I believed it was" in ln
             and "looking round for it" in ln for ln in said)
  # ...saying how far the station put it and what that cost, never a cause
  # it did not measure (#681: the map "laid askew" -- a fix measures the
  # belief, and one a last walk carried off had laid no askew map)
  assert any(ln.endswith("my charging station put me 2.0 m and 17 deg from where I "
                         f"believed I was: {MAP_GONE}") for ln in said), said
  assert not any("askew" in ln for ln in said)
  assert len(said) == 2, "a fix that kept the map went into History"
  # ...and the search after a loss ends in History, its fix's line or its own
  for seq, kw, words in ((5, dict(found=False, fixture="station"),
                          "I looked for my charging station for 156 s and did not see it"),
                         (6, dict(found=True, fixture="station", dropped=False),
                          "found my charging station, near where I believed I was"),
                         (7, dict(found=True, fixture="station", dropped=True), None),
                         (8, dict(found=False, ended="seen, never near", fixture="station"),
                          "for 156 s and saw it, but never got near enough to it to know "
                          "where I am")):
    body.belief_events.append(_event(seq, "searched", (3.1, 2.0, 0.3), (3.1, 2.0, 0.3),
                                     (3.1, 2.0, 0.3), seconds=156.4, **kw))
    life._belief_step()
    now = _history(life)
    assert (now[-1].endswith(words) if words else len(now) == len(said)), (seq, now[-1])
    said = now
  # ...and no pose of the truth's in what the robot reads
  assert not any("3.0" in ln for ln in said)


def test_a_fix_says_how_far_it_moved_the_belief_past_its_own_rounding():
  # #681's pair's review: every fix that moves the belief 10 cm or 2 deg now
  # writes History, and at "0.1 m" or "0 deg" one past its own threshold read
  # as one under it -- so cm under a metre, tenths of a degree under ten
  body = StubBody()
  life = stub_life(body=body)
  life._drift_due = math.inf
  for seq, after, words in ((1, (1.12, 2.0, math.radians(0.4)), "put me 12 cm and 0.4 deg"),
                            (2, (1.03, 2.0, math.radians(2.4)), "put me 3 cm and 2.4 deg"),
                            (3, (3.5, 2.0, math.radians(17.0)), "put me 2.5 m and 17 deg"),
                            # ...the unit chosen as rounded: never "100 cm" nor "10.0 deg"
                            (4, (1.997, 2.0, math.radians(9.96)), "put me 1.0 m and 10 deg")):
    body.belief_events.append(_event(seq, "fixed", (1.0, 2.0, 0.0), after, after,
                                     fixture="station", moved=True, dropped=True))
    life._belief_step()
    assert _history(life)[-1].endswith(f"my charging station {words} from where I believed I "
                                       f"was: {MAP_GONE}"), _history(life)[-1]


def test_a_fix_that_dropped_the_map_ends_the_explore_that_laid_it():
  # #681's pair's review: a stand-up's drop ends the explore that laid the map
  # (`_forget_world`); a fix's must too, or the loop believes one dock's view
  # explored, and the old map's frontiers stay blacklisted
  body = StubBody()
  life = stub_life(body=body)
  life._drift_due = math.inf
  life.floor_explored, life.blacklist = True, {(3, 4)}
  body.belief_events.append(_event(1, "fixed", (1.0, 2.0, 0.0), (1.05, 2.0, 0.0), (1.05, 2.0, 0.0),
                                   fixture="station", moved=True, dropped=False))
  life._belief_step()
  assert life.floor_explored and life.blacklist == {(3, 4)}, "a fix that kept the map"
  body.belief_events.append(_event(2, "fixed", (1.0, 2.0, 0.0), (1.3, 2.0, 0.0), (1.3, 2.0, 0.0),
                                   fixture="station", moved=True, dropped=True))
  life._belief_step()
  assert not life.floor_explored and life.blacklist == set()


def test_a_drift_sample_after_a_dropped_map_counts_its_verdicts_afresh():
  # #681's pair's review: the matcher's verdicts count from zero once a fix
  # drops the map, and a sample's `matched` is its period's growth -- read
  # against the old map's counts, 5 `ok` since the drop less 3 before it
  # said 2 (and 3 against 3, none)
  body = StubBody()
  life = stub_life(body=body)
  rows = []
  life.on_event.append(rows.append)
  life._drift_due = None
  body.match_counts = {"ok": 3}
  life._belief_step()                                # the period begins at 3
  body.match_counts = {"ok": 5}                      # ...the map dropped: 5 since
  body.belief_events.append(_event(1, "fixed", (1.0, 2.0, 0.0), (1.3, 2.0, 0.0), (1.3, 2.0, 0.0),
                                   fixture="station", moved=True, dropped=True))
  life._belief_step()
  life.data.time += DRIFT_EVERY_S
  life._belief_step()
  sample = [r for r in rows if r.get("type") == "drift" and r["why"] == "sample"][-1]
  assert sample["matched"] == {"ok": 5}, sample["matched"]


def test_a_map_refusing_every_scan_is_one_line_and_a_scan_that_fits_one_more():
  # Issue #697: the body's `refusing` and `matching` belief events
  # (`navigator.Refusals`) are drift rows, each ONE History line, said as
  # it is written. Each line states what the robot's own matcher knows --
  # never an act, the word "charge" nor where to go -- and "a minute" is
  # the constant's
  from pluggybot.lifecycle import MAP_MATCHING, MAP_REFUSING
  from pluggybot.navigator import REFUSED_TELL_S
  body = StubBody()
  life = stub_life(body=body)
  rows = []
  life.on_event.append(rows.append)
  life._drift_due = math.inf
  at = (4.0, 1.0, 0.0)
  body.belief_events.append(_event(1, "refusing", at, at, (6.0, 1.0, 2.1), seconds=60.0,
                                   verdict="inconsistent"))
  life._belief_step()
  life._belief_step()
  assert _history(life)[-1].endswith(MAP_REFUSING) and len(_history(life)) == 1
  assert MAP_REFUSING in life.status
  body.belief_events.append(_event(2, "matching", at, at, (4.0, 1.0, 0.0), verdict="found"))
  life._belief_step()
  assert _history(life)[-1].endswith(MAP_MATCHING) and len(_history(life)) == 2
  drift = [r for r in rows if r.get("type") == "drift"]
  assert [(r["why"], r["verdict"]) for r in drift] == [("refusing", "inconsistent"),
                                                       ("matching", "found")]
  assert drift[0]["errorM"] == 2.0 and drift[0]["seconds"] == 60.0
  assert MAP_REFUSING.startswith("My map has matched none of my scans for a minute")
  assert REFUSED_TELL_S == 60.0, "the line says a minute"
  for line in (MAP_REFUSING, MAP_MATCHING):
    words = set(line.lower().replace(",", " ").split())
    assert not words & {"charge", "charging", "station", "look", "explore", "ticket", "should",
                        "must", "go", "walk"}, line


def test_the_belief_against_the_truth_is_sampled_with_the_verdicts_since():
  # Every DRIFT_EVERY_S on the physics seam, with the matcher's verdicts
  # since the last: a jump (`relocated`) and a slide (all `ok`) read apart
  body = StubBody(pose=(1.0, 2.0, 0.0))
  life = stub_life(body=body)
  assert life._belief_step in body.step_hooks
  rows = []
  life.on_event.append(rows.append)
  body.match_counts = {"ok": 7}                      # ...a restored life's own
  life._belief_step()                                # ...the first a period on
  body.match_counts = {"ok": 17}
  life.data.time += DRIFT_EVERY_S
  life._belief_step()
  body.match_counts = {"ok": 32, "relocated": 1}
  life.data.time += DRIFT_EVERY_S - 1.0
  life._belief_step()
  life.data.time += 1.0
  life._belief_step()
  body.match_counts = {"ok": 3}                      # a map forgotten: from zero
  life.data.time += DRIFT_EVERY_S
  life._belief_step()
  samples = [r for r in rows if r.get("type") == "drift" and r["why"] == "sample"]
  assert [s["matched"] for s in samples] == [{"ok": 10}, {"ok": 15, "relocated": 1},
                                             {"ok": 3}]
  assert samples[0]["errorM"] == 0.0 and samples[0]["believed"] == wire_pose((1.0, 2.0, 0.0))
  assert samples[0]["posture"] == "standing" and samples[0]["state"] == life.state


def test_a_search_that_found_another_station_walks_to_that_one():
  # #560: three stations, and a lost robot fixes off whichever it sees and
  # charges there (`HumanoidBody._near_station_routine`). The loop's walk
  # goes again to the standoff of the station the search found -- the old
  # standoff, walked to again, was the station it never found
  from pluggybot.body import RackPose
  body = StubBody()
  life = stub_life(body=body)
  docks = []

  def dock():
    docks.append(1)
    body.on_charger = len(docks) > 1
    return NOT_SEEN if len(docks) == 1 else "stopped"
    yield

  def found_another(fixture, stop=None):
    body.lost_at.append(fixture)
    body.rack = body.rack_prior = RackPose(9.0, -4.0, 0.0)
    return True
    yield

  body.dock_routine, body.lost_routine = dock, found_another
  assert life.go_charge() is True and len(docks) == 2
  first, again = body.went[-2], body.went[-1]
  assert again == body.charge_standoff()[:2] != first, \
      f"walked to {again} again, not the station it found ({body.charge_standoff()[:2]})"


def _held_station_pair():
  """Two robots on stubs, the first's world two stations -- the house's and
  one 10 m off -- and the other robot standing on the house's seat."""
  from pluggybot.body import RackPose
  from test_two_minds import stub_pair  # noqa: I001 -- tests/ is on sys.path
  a, b = stub_pair()
  body = a.body
  body.x, body.y = 3.0, 2.0
  body.stations = {"station": RackPose(0.0, 0.0, 0.0), "station_mall": RackPose(10.0, 0.0, 0.0)}
  body.rack = body.rack_prior = body.stations["station"]
  body.peers_on = [body.stations["station"].to_world(0.0, 0.0)]
  hold = body.hold_routine

  def leaves(seconds):
    body.peers_on.clear()           # ...and leaves while one waits for it
    return hold(seconds)

  def dock():
    body.on_charger = True
    return "docked"
    yield
  body.hold_routine, body.dock_routine = leaves, dock
  return a, body


def test_a_charge_that_chose_a_free_station_passes_a_taken_one():
  # Ben's call (#560): a robot decides for itself whether to wait for a
  # taken station or go on to the nearest free one (a decided charge's
  # `station`), and waiting is the default -- an event-map row's charge and
  # a standing order's
  a, body = _held_station_pair()
  assert body.run(a.go_charge_routine(free=True)) is True
  mall = body.stations["station_mall"].to_world(0.5, 0.0)
  assert body.went[-1] == mall and body.went.count(mall) == 1, body.went
  assert any("on to the nearest free charging station" in line for line in a.log), a.log
  assert not any("WAIT:" in line for line in a.log), a.log


def test_a_charge_left_to_wait_waits_for_its_station():
  a, body = _held_station_pair()
  assert body.run(a.go_charge_routine()) is True
  assert body.went[-1] == body.stations["station"].to_world(0.5, 0.0), body.went
  assert any("WAIT:" in line for line in a.log) and \
      not any("nearest free" in line for line in a.log), a.log


def test_a_fix_that_moved_the_map_says_so_and_its_search_never_says_near():
  # #837: with no LIDAR a fix the walls agree with moves the map; History
  # says how far as a drop's line does, with what it did instead of what
  # went, and the search it ended never says the station was near
  body = StubBody()
  life = stub_life(body=body)
  life._drift_due = math.inf
  body.belief_events.append(_event(1, "fixed", (1.0, 2.0, 0.0), (1.12, 2.0, math.radians(0.4)),
                                   (1.12, 2.0, math.radians(0.4)), fixture="station", moved=True,
                                   dropped=False, map="moved", wallAxes="kept"))
  life._belief_step()
  said = _history(life)
  assert said[-1].endswith(f"my charging station put me 12 cm and 0.4 deg from where I believed I "
                           f"was: {MAP_MOVED}"), said
  assert MAP_GONE not in said[-1]
  body.belief_events.append(_event(2, "searched", (1.12, 2.0, 0.0), (1.12, 2.0, 0.0), (1.12, 2.0, 0.0),
                                   found=True, fixture="station", dropped=False, map="moved",
                                   seconds=40.0))
  life._belief_step()
  assert _history(life) == said, "a search whose fix moved the map was never near"
