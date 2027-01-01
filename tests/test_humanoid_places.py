"""The humanoid finds a place (issue #559, stage 3; `humanoid/places.py`):
the quadruped's search with the humanoid's look -- its head's navigation
camera, the place tags in it laid through its model of itself and its
stance into its map -- and the readings a procedure walks up to them by
(`find.*`). Each rule pinned with the robot set down where the rule asks, a
look or two rendered, nothing flown; the search across the house is
`scripts/solve.py --feature drawer`'s.
"""

import math

import mujoco
import numpy as np
import pytest

from pluggybot.home import storeroom
from pluggybot.mapping.places import Places
from pluggybot.procedure import axes
from pluggybot.procedure import steps as st
from test_plumb import LENS, hung  # noqa: I001 -- tests/ is on sys.path


@pytest.fixture(scope="module")
def counter():
  """The humanoids' house, one robot in the storeroom's doorway facing its
  counter -- turned a little off square, so its stance's turn is in every
  look -- its map begun: (model, data, body)."""
  from pluggybot.body import body_for
  from pluggybot.humanoid import world as hw
  model = hw.home_spec(first_at=(22.8, -3.0)).compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  body = body_for(model, data)
  body.start_at(22.8, -3.0, 0.15)
  body.run(body.hold_routine(0.5))
  yield model, data, body
  body.close()


def test_a_look_lays_the_counters_tags_where_they_are_and_the_row_its_facing(counter):
  """From the storeroom's doorway, 5 m off, the navigation camera reads the
  row's 120 mm tags; each goes into the map where it stands (its belief
  here the truth), and the row -- a fixture -- gives the wall's facing."""
  model, data, body = counter
  seen = body.mission.look_for_places()
  assert set(storeroom.TAGS.values()) <= set(seen)
  for prop, tag in storeroom.TAGS.items():
    p = body.places.get(tag)
    x, y, _, _ = storeroom.tag_at(prop)
    assert math.hypot(p.x - x, p.y - y) < 0.15, (prop, p.x, p.y)
  facing, how = body.places.facing(storeroom.TAGS["drawer"])
  assert how == "fixture" and abs(math.remainder(facing - math.pi, 2 * math.pi)) < math.radians(4)


def test_a_look_solves_a_tags_turn_upright_by_the_level_the_robot_believes(counter, monkeypatch):
  """A place's tag read alone, 45 deg off its face at 2 m: its facing is its
  turn about the vertical (`perception.plumb`), by the camera's attitude in the
  robot's MODEL OF ITSELF -- tipped 4 deg here where the sim's is not -- and
  never the detector's own rotation, mirrored here 90 deg off as a small tag's
  comes. A look that settles nothing leaves where it was seen from."""
  model, data, body = counter
  m, sm = body.mission, body.mission.odo.sm
  monkeypatch.setattr(m, "places", Places(ids=(93,)))
  kept = sm.d.qpos.copy()
  try:
    mujoco.mju_mulQuat(sm.d.qpos[3:7], np.array([math.cos(math.radians(2)), math.sin(math.radians(2)), 0, 0]),
                       kept[3:7])
    mujoco.mj_kinematics(sm.m, sm.d)
    eye = m._placed({}, [])[0]

    def off_eye(x, y, z):                # a point of the detector's frame, laid as a tag's is
      return m._placed({93: {"t": (x, y, z), "normal": (0, 0, 1)}}, [93])[1][93][0] - eye
    cam = np.stack([off_eye(1, 0, 0), off_eye(0, -1, 0), off_eye(0, 0, -1)], axis=1)
    ahead = math.atan2(-cam[1, 2], -cam[0, 2])
    turn = ahead + math.pi - math.radians(45)
    at = eye + (2 * math.cos(ahead), 2 * math.sin(ahead), -0.6)
    t = (cam.T @ (at - eye)) * (1, -1, -1)
    into = -np.array([math.cos(turn + math.pi / 2), math.sin(turn + math.pi / 2), 0.0])
    look = {"t": t, "yaw": math.radians(-45), "normal": (cam.T @ into) * (1, -1, -1),
            "corners": hung(at, turn, eye, cam), "lens": LENS}
    assert m.see_places({93: look}) == [93]
    facing, how = m.places.facing(93)
    assert how == "tag" and abs(math.remainder(facing - turn, 2 * math.pi)) < math.radians(1)
    m.places.forget()
    m.see_places({93: {**look, "corners": hung(at, turn, eye, cam, rolled=math.radians(10))}})
    facing, how = m.places.facing(93)
    assert how == "view" and abs(math.remainder(facing - ahead - math.pi, 2 * math.pi)) < 1e-6
  finally:
    sm.d.qpos[:] = kept
    mujoco.mj_kinematics(sm.m, sm.d)


def test_its_places_are_the_tags_its_world_puts_up(counter):
  """What a look records (`place_tags`, off the world it is in) is what its
  procedures may name in a `find` (`world_config`'s `places`): a tag on one
  list and not the other is a find that can never succeed."""
  from pluggybot.lifecycle import HUMANOID_HOME, world_config
  model, data, body = counter
  assert set(body.places.ids) == set(world_config(HUMANOID_HOME)["places"])


def test_find_says_where_it_found_its_place_in_the_map(counter):
  """`find` of a place in view: ok at once, and `find.x`, `find.y` and
  `find.facing` read where the robot remembers it -- what a procedure walks
  up to it by; a find that failed leaves no reading, and reading it says
  that find failed (#686)."""
  model, data, body = counter

  class Life:
    pass
  life = Life()
  life.body, life.data, life.model = body, data, model
  out = body.run(st._find(life, {"tag": storeroom.TAGS["door"], "x": 25.2, "y": -2.4,
                                 "patience": 30.0}))
  assert out["ok"], out
  p = body.places.get(storeroom.TAGS["door"])
  rep = life.reports["find"]
  assert (rep["x"], rep["y"]) == (p.x, p.y)
  assert rep["facing"] == body.places.facing(storeroom.TAGS["door"])[0]
  out = body.run(st._find(life, {"tag": 999, "x": 25.2, "y": -2.4, "patience": 1.0}))
  assert not out["ok"], out
  with pytest.raises(axes.NoReading, match="find.x has no reading: your last `find` failed"):
    axes.SENSORS["find.x"].read(life)


def test_places_ride_a_restart_with_the_map_and_go_at_a_true_death(counter):
  """Its places are kept with the map they are laid in (#419's rule): back
  with the map, gone with it, and forgotten at a true death."""
  model, data, body = counter
  body.mission.look_for_places()
  assert len(body.places)
  state, arrays = body.kept_state()
  kept = {p.tag: (p.x, p.y) for p in body.places}
  body.places.forget()
  body.restore_kept(state, arrays)
  assert {p.tag: (p.x, p.y) for p in body.places} == kept
  body.places.forget()
  body.restore_kept(state, {k: v for k, v in arrays.items() if k != "grid"})
  assert not len(body.places), "no map back, no places"
  body.restore_kept(state, arrays)
  body.forget_world()
  assert not len(body.places)


def test_the_humanoids_world_finds_what_it_puts_up():
  """Its world's places are the tags its world carries -- the counter's row
  among them -- and its procedures may name each in a `find`, reading
  where it found it."""
  from pluggybot.lifecycle import HUMANOID_HOME, world_config, world_facts
  from pluggybot.procedure import axes
  facts = world_facts(HUMANOID_HOME)
  assert set(storeroom.TAGS.values()) <= set(facts.places)
  assert set(facts.places) == set(world_config(HUMANOID_HOME)["places"])
  assert "find" in facts.verbs and set(axes.FIND_SENSORS) <= set(facts.sensors)


def test_a_nearer_look_settles_each_counter_tags_own_turn_off_the_detectors_corners(counter):
  """What the detector hands on is what the solve wants: from 2.4 m, 25 deg and
  more off their faces, one look gives each of the row's tags its own turn, no
  row fitted. With the corners the other way round or as (v, u), or the lens's
  numbers out of order or half as long, a look settles next to nothing, and the
  side the tag was seen from stands in for its turn, unsaid."""
  model, data, body = counter
  body.start_at(25.6, -1.0, -0.55)
  body.run(body.hold_routine(0.1))
  body.places.forget()
  body.mission.look_for_places()
  for prop, tag in storeroom.TAGS.items():
    p = body.places.get(tag)
    own = None if p is None else p.tag_facing
    assert own is not None, (prop, p)
    assert abs(math.remainder(own - math.pi, 2 * math.pi)) < math.radians(2), (prop, own)
