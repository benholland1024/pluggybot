"""AprilTags: real tag36h11 markers, generated and detected, and the one
registry of which id is which.

What real tags buy over the colour plates they replaced, in the order it
matters here:

  IDENTITY   every tag carries a decoded ID, so "which fiducial is this?"
             stops being a geometry puzzle. The stand-in had to guess by
             size and image position, and it guessed wrong once -- steering
             onto the charge bay's marker and dragging a module 22 cm
             toward the wrong bay. That class of bug is now impossible.
  POSE       one tag yields a full 6-DoF pose by PnP from its four corners,
             so range comes from the marker itself. No depth buffer, which
             also means no second render per look: on hardware there is no
             depth camera to consult, and now there needs to be none.
  ROBUSTNESS decoding is a thresholded, pattern-based pipeline with error
             correction (36h11 corrects up to 4 bit errors), rather than a
             colour key that any orange object could trip.

Tag sizes are a real design decision, not a detail: a tag36h11 must span
roughly 25-30 px before it decodes, so a marker's physical size sets the
range at which the robot can see it. A plate's sign is big because it is
read from across the lab; a rack's are read from the working pose.
"""

import io
import os
import threading
import warnings
import weakref
from pathlib import Path

import numpy as np

FAMILY = "tag36h11"
QUIET_CELLS = 1          # white margin around the tag, in tag cells -- the
                         # detector needs it to find the quad's outer edge
PIXELS_PER_CELL = 24     # render scale of the generated PNGs

# Tag identities. The whole point of real tags: these are decoded, not
# inferred from where a blob happened to sit in the frame. 0-19 were the
# rover's: its rack, charge bay and bays, its modules (a tool on legs
# carries no tag) and its built tools (#376 and #489 deleted them; not
# reused).
#: The house's three blocks in the workshop corner (issue #207;
#: `home/props.py`, the quadruped's tower, set out still): a block is a
#: 26 mm cube with the tag on every face (cube mapping), so its black edge
#: is 8/10 of the cube.
BLOCK_TAG_IDS = (20, 21, 22)
BLOCK_TAG_SIZE = 0.026 * 8 / 10
#: ...and the lab bench's two masses (issue #215; `home/props.py`), the same
#: 26 mm cube, the next two ids.
MASS_TAG_IDS = (23, 24)
# 25-34 and 47-52 were the quadruped's: its dock's board and its rack's bays
# (#559 deleted them; not reused).
#: The lab's three pressure plates (issue #419): one tag a plate, on a sign
#: at its far edge facing the room (`activity/cage.py`), what a robot finds
#: the plate by. 120 mm, read from across the lab: MEASURED off the nose
#: camera, square-on past 5 m and 70 deg off its face to 3.5 m.
PLATE_TAG_IDS = (35, 36, 37)
PLATE_TAG_SIZE = 0.120
#: The two whiteboards (issue #406): a pair a board, on the wall either side
#: of it level with its middle (`home/boards.py`), what a robot finds the
#: board by and fits its facing to (the baseline, #88's rule). The plates'
#: 120 mm, read from across a room.
BOARD_TAG_IDS = {"whiteboard_a": (38, 39), "whiteboard_b": (40, 41)}
BOARD_TAG_SIZE = 0.120
#: The house's areas (issue #407): a pair of tags either side of each, the
#: boards' size, on the workshop corner's wall behind the blocks and on the
#: bench's front behind its masses -- what a robot finds the area by and
#: fits its facing to; and one on the garden's east fence.
TOWER_TAG_IDS = (42, 43)
BENCH_TAG_IDS = (44, 45)
GARDEN_TAG_IDS = (46,)
AREA_TAG_SIZE = BOARD_TAG_SIZE
#: The drop-handle chest's knob (issue #466; activity/chest.py), a demo's and
#: the humanoids' storeroom counter's (#559): a 26 mm cube with its tag on
#: every face, as the blocks' are.
CHEST_TAG_IDS = (53,)
#: The hands' capability checks (issue #525; docs/Hands.md), a check's and
#: the humanoids' storeroom counter's (#559): the drawer's knob and the
#: door's lever wear the
#: chest's 26 mm cube with its tag on every face, as the cube to be placed
#: does; the mat it is placed on wears its own across its top, 80 mm wide.
DRAWER_TAG_IDS = (54,)
DOOR_TAG_IDS = (55,)
CUBE_TAG_IDS = (56,)
MAT_TAG_IDS = (57,)
MAT_TAG_SIZE = 0.080 * 8 / 10
#: The humanoid's charging station (issue #559; activity/station.py): a
#: pair either side of its cup at the cup's height, 60 mm, so
#: the head's colour camera sees both from its walk's end and from the seat
#: it plugs in at, and fits the station's facing to their baseline (#88).
STATION_TAG_IDS = (58, 59)
STATION_TAG_SIZE = 0.060
#: The storeroom's counter (issue #559, stage 3; home/storeroom.py): a row
#: on the wall above it, one over each thing a job is done to there -- the
#: chest, the drawers, the cupboard and the cube -- the areas' 120 mm, read
#: by the humanoid's navigation camera from across the room.
COUNTER_TAG_IDS = (60, 61, 62, 63)
#: The grown world's charging stations (issue #560; `humanoid.world.stations`):
#: the research center's and the mall's, a pair each as the house's is --
#: which pair a robot sees says which station it is looking at.
STATION_2_TAG_IDS = (64, 65)
STATION_3_TAG_IDS = (66, 67)
#: ...and its places' tags (`home/areas.py`), the areas' 120 mm: a pair
#: either side of the restaurant's pass, a pair on the shop's north wall,
#: the park's sign, one in each robot's room and one in the study room.
RESTAURANT_TAG_IDS = (68, 69)
SHOP_TAG_IDS = (70, 71)
PARK_TAG_IDS = (72,)
ROOM_TAG_IDS = (73, 74)
STUDY_TAG_IDS = (75,)
#: A table set (#560, `activity.dishware`): the plate's, the cup's and the
#: fork's, each printed on a face of its own -- the plate's floor, the cup's
#: lid, the fork's handle -- and the place card's, which a place is laid at;
#: each its black square, m. From 90: the ids after the places' are left for
#: the store's stock.
DISH_TAG_IDS = (90, 91, 92)
PLACE_TAG_IDS = (93,)
DISH_TAG_SIZES = {90: 0.048, 91: 0.040, 92: 0.019, 93: 0.080}
#: A table cleared (#757, `activity.clearing`): the second plate's, on its
#: floor as the plate's; the trash's -- the drink can's on its top and the
#: crumpled napkin's on its top (97 is kept for the folded napkin, a round of
#: its own); the tray's on its floor and the bin's on its side facing the
#: place -- each its black square, m. Clearing several tables starts at 100
#: and keeps to 199 (#758); the store's second block starts at 200.
CLEAR_TAG_IDS = (94, 95, 96, 98, 99)
CLEAR_TAG_SIZES = {94: 0.048, 95: 0.040, 96: 0.019, 98: 0.080, 99: 0.080}
#: The store's stock (#736, `activity.stock`): the candle's, on its top,
#: and the desk frame's, on its face (78 is the lamp's, its own round's);
#: and the shelf's slot labels, one on each slot's front edge, three on its
#: second board and three on its third, left to right as one faces it --
#: each its black square, m.
STOCK_TAG_IDS = (76, 77)
LABEL_TAG_IDS = (79, 80, 81, 82, 83, 84)
STOCK_TAG_SIZES = {76: 0.040, 77: 0.056, **{i: 0.040 for i in LABEL_TAG_IDS}}
#: ...and the loading zone's pair on its rack (#761, `home.store.LOADING`),
#: an area's size.
LOADING_TAG_IDS = (85, 86)
#: The shop's checkout (#764, `home.checkout`): a pair on the counter's face
#: toward the store, an area's 120 mm, left then right as one faces them; the
#: scanner's, under its window; and the bagging mat's, on its back corner,
#: lying flat as the cube's mat's does -- the first of the store's second
#: block, its first (76-89) full.
CHECKOUT_TAG_IDS = (87, 88)
SCANNER_TAG_IDS = (89,)
BAG_TAG_IDS = (200,)
#: ...and its items', the candle's and the desk frame's, each where and as
#: large as the shelf's stock wears it -- ids of their own, so beside a
#: stocking job's set-out a look tells the two jobs' things apart.
ITEM_TAG_IDS = (201, 202)
CHECKOUT_TAG_SIZES = {87: AREA_TAG_SIZE, 88: AREA_TAG_SIZE, 89: 0.040, 200: MAT_TAG_SIZE,
                      **{i: STOCK_TAG_SIZES[s] for i, s in zip(ITEM_TAG_IDS, STOCK_TAG_IDS)}}

#: The picture a tag detector decodes, pixels (the colour imager's and the
#: navigation camera's alike): what `spot`'s and `watch`'s texts count their
#: picture's sides off (`steps.SPOT_SIDE_TOP_DEG`).
PICTURE_W, PICTURE_H = 1280, 720
#: ...and the camera head's navigation camera's (#837): its pair camera's
#: whole sensor, an IMX296's 1456 x 1088, as `TagDetector`'s keywords. Its
#: world's offscreen buffer is sized for it (`model.OFFSCREEN`).
PAIR_PICTURE = {"width": 1456, "height": 1088}

# Physical marker sizes (m), edge of the BLACK tag -- what the detector is
# told, and what PnP scales its translation by. The plate carrying it is
# larger by the quiet zone.
SMALL_TAG_SIZE = 0.030

# Which physical size each id is, so one detection pass can serve markers of
# different sizes: PnP translation scales linearly with the assumed tag
# size, so a single decode can be rescaled per id exactly.
TAG_SIZES = {**{i: BLOCK_TAG_SIZE for i in BLOCK_TAG_IDS},
             **{i: BLOCK_TAG_SIZE for i in MASS_TAG_IDS},
             **{i: BLOCK_TAG_SIZE for i in CHEST_TAG_IDS},
             **{i: BLOCK_TAG_SIZE for i in (*DRAWER_TAG_IDS, *DOOR_TAG_IDS, *CUBE_TAG_IDS)},
             **{i: MAT_TAG_SIZE for i in MAT_TAG_IDS},
             **{i: STATION_TAG_SIZE for i in (*STATION_TAG_IDS, *STATION_2_TAG_IDS,
                                              *STATION_3_TAG_IDS)},
             **{i: PLATE_TAG_SIZE for i in PLATE_TAG_IDS},
             **{i: BOARD_TAG_SIZE for ids in BOARD_TAG_IDS.values() for i in ids},
             **{i: AREA_TAG_SIZE for i in (*TOWER_TAG_IDS, *BENCH_TAG_IDS, *GARDEN_TAG_IDS,
                                           *COUNTER_TAG_IDS, *RESTAURANT_TAG_IDS,
                                           *SHOP_TAG_IDS, *PARK_TAG_IDS, *ROOM_TAG_IDS,
                                           *STUDY_TAG_IDS, *LOADING_TAG_IDS)},
             **DISH_TAG_SIZES, **STOCK_TAG_SIZES, **CLEAR_TAG_SIZES,
             **CHECKOUT_TAG_SIZES}

TAG_DIR = Path("models/tags")


def plate_half_extent(tag_size: float) -> float:
  """Half-size of the plate that carries a tag of this size, including the
  quiet zone (the texture spans the whole plate face)."""
  cells = 8 + 2 * QUIET_CELLS               # tag36h11 is 8x8 with its border
  return tag_size * (cells / 8.0) / 2.0


def tag_image(tag_id: int) -> np.ndarray:
  """One tag36h11 bitmap with its white quiet zone, as a uint8 image."""
  from moms_apriltag import TagGenerator2
  tag = np.array(TagGenerator2(FAMILY).generate(tag_id), dtype=np.uint8)
  n = tag.shape[0]
  out = np.full((n + 2 * QUIET_CELLS, n + 2 * QUIET_CELLS), 255, dtype=np.uint8)
  out[QUIET_CELLS:QUIET_CELLS + n, QUIET_CELLS:QUIET_CELLS + n] = tag
  # Nearest-neighbour upscale: cell edges must stay hard. Interpolation here
  # is the segmentation-MSAA lesson in another costume -- a marker is data.
  return np.kron(out, np.ones((PIXELS_PER_CELL, PIXELS_PER_CELL), dtype=np.uint8))


def write_tag_pngs(directory: Path = TAG_DIR, ids=None) -> list[int]:
  """Write the house's tag PNGs -- the tower's blocks and the bench's
  masses -- or just `ids`. Returns the ids: the home world declares
  exactly these as its textures (a scene test holds every declared texture
  referenced), and what is put in at load (the station, the plates' signs,
  the counter's row) asks for its own by name.

  ⚠ A PNG ALREADY HOLDING THESE BYTES IS LEFT ALONE, AND ANY OTHER IS
  REPLACED WHOLE (issue #440): the suite runs the house's generator while
  other workers compile the house, and `Image.save` onto the file truncates
  it first -- they read an empty texture in 2 of 3 `-n 6` runs. Written
  beside it under a name no other writer shares (the workers all write the
  same files), then renamed over it."""
  from PIL import Image
  directory.mkdir(parents=True, exist_ok=True)
  ids = list(ids) if ids is not None else [*BLOCK_TAG_IDS, *MASS_TAG_IDS]
  for tag_id in ids:
    png = io.BytesIO()
    Image.fromarray(tag_image(tag_id)).save(png, format="PNG")
    path = directory / f"tag{tag_id}.png"
    if path.exists() and path.read_bytes() == png.getvalue():
      continue
    # Not `mkstemp`: its 0600 is renamed into models/, which the image copies
    # as root and reads as `pluggy` -- a texture the world cannot open.
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(png.getvalue())
    os.replace(tmp, path)
  return ids


def asset_xml(ids) -> str:
  """MJCF <asset> entries for the tag textures and their materials."""
  parts = []
  for tag_id in ids:
    # type="cube", not "2d": a 2d texture is mapped through geom texcoords,
    # which primitives do not carry -- a box painted that way renders flat
    # grey (measured: the plate looked blank and nothing ever decoded). Cube
    # mapping puts the same image squarely on every face, which is what a
    # printed marker glued to a plate looks like anyway.
    parts.append(
      f'<texture name="tagtex{tag_id}" type="cube" file="tags/tag{tag_id}.png"/>')
    parts.append(
      f'<material name="tagmat{tag_id}" texture="tagtex{tag_id}" '
      f'specular="0.05" shininess="0.05" reflectance="0"/>')
  return "\n    ".join(parts)


_DETECTOR = None


def _shared_detector():
  """One AprilTag detector for the whole process.

  Not an optimisation -- a crash fix. pupil-apriltags frees its tag family in
  `Detector.__del__` (apriltag_detector_destroy -> clear_families ->
  quick_decode_uninit), and a mission held TWO detectors (the rover's dock
  camera and its rack finder). When the second was collected the family
  was freed twice and the process took SIGSEGV, killing whole test runs at
  random.

  Worth recording how nearly this was missed: the same crash had shown up
  earlier as a stack dump printed AFTER pytest reported "120 passed", which
  read like harmless interpreter-shutdown noise and got waved off as
  cosmetic. It was the same double-free landing at a different moment. A
  segfault is never cosmetic; a green summary line printed before one does
  not mean the run was clean.

  Detection here is synchronous and single-threaded, so one detector serves
  every camera, and it is deliberately never destroyed: nothing frees it
  twice if nothing frees it at all -- not even at exit (`kept_detector`).
  """
  global _DETECTOR
  if _DETECTOR is None:
    _DETECTOR = kept_detector(families=FAMILY, nthreads=2, quad_decimate=1.0)
  return _DETECTOR


def kept_detector(**params):
  """A pupil-apriltags `Detector` never destroyed: the OS takes it back at
  exit. ⚠ ITS OWN `__del__` IS A USE-AFTER-FREE: it frees the tag families,
  then destroys the detector, which reads them (`quick_decode_uninit`) --
  at every exit, as the module's globals go, and a segfault wherever another
  thread had reused that memory first (#560: a drift flight in twenty, after
  writing its results; the deployed quadrupeds' restarts, 1 in 39). With
  freed memory overwritten it crashed every time (`test_tag_detector.py`)."""
  from pupil_apriltags import Detector

  class Kept(Detector):
    def __del__(self):
      pass

  return Kept(**params)


#: The renderers the detectors draw through, ONE per model and picture size
#: (#713): {(pid, id(model), height, width): [renderer, users]}. Each is ~210
#: MiB under osmesa (its GL context, MuJoCo's and Mesa's buffers), and a
#: pair's four cameras of one model drew one at a time on the physics thread
#: through four. ⚠ CLOSED WHEN ITS LAST USER IS (`TagDetector.close`, or one
#: collected unclosed): kept, the tests' many bodies of many models each held
#: one alive in a worker. The renderer holds its model, so the id is that
#: model's while the entry is here; ⚠ the pid, so a forked child builds its
#: own (no GL context survives a fork; what it inherited is as it was before
#: #713). One still kept at exit goes with this module, as an unclosed
#: detector's own renderer did.
_RENDERERS: dict[tuple[int, int, int, int], list] = {}
_getpid = os.getpid
#: Held across a draw (one scene and one context serve every camera of a
#: model) and every change here. Re-entrant: a detector collected unclosed
#: releases its use from inside whatever allocation set the cycle collector
#: off, a draw's included.
_RENDERERS_LOCK = threading.RLock()
#: Renderers whose last user was collected unclosed: closed at the next draw,
#: build or close (`_close_pending`), never inside the collection, which runs
#: at any allocation and on any thread -- between another renderer's
#: context made current and its draw included, which a close there would
#: leave with no context. Every tag draw here is on one thread (the physics
#: thread; a test's).
_PENDING: list = []
#: A renderer whose close failed: kept, as one never closed was before #713,
#: so that its own `__del__` never closes it with another's context current.
_UNCLOSED: list = []


def _renderer_for(model, height: int, width: int):
  """The renderer every camera of `model` draws a `height` x `width` picture
  through, built at the first one's need, and its key. One picture is the
  same bit for bit drawn through it after any other camera's or through a
  renderer of its own (#713, on osmesa; `test_shared_renderer.py`): a draw
  is `update_scene` and `render` back to back under the lock, and the scene
  keeps nothing of the last camera's."""
  import mujoco
  key = (_getpid(), id(model), int(height), int(width))
  with _RENDERERS_LOCK:
    _close_pending()
    entry = _RENDERERS.get(key)
    if entry is None:
      renderer = mujoco.Renderer(model, height, width)
      # ⚠ NO SHADOWS, NO REFLECTIONS (rooftop-media-2026 #296): under osmesa
      # a home frame cost 1113 ms with its sixteen shadow-casting lights and
      # 32 ms without, and a tag decode needs neither (SimNotes, "The tag
      # camera spent 97 % of its render on shadows"). `update_scene` keeps
      # the flags; the viewer and the filmstrips keep their shadows.
      for flag in (mujoco.mjtRndFlag.mjRND_SHADOW, mujoco.mjtRndFlag.mjRND_REFLECTION):
        renderer.scene.flags[flag] = 0
      entry = _RENDERERS[key] = [renderer, 0]
    entry[1] += 1
    return key, entry[0]


def _release_renderer(key, collected: bool = False) -> None:
  """One user of the renderer at `key` gone; the last closes it, at once
  where its detector was closed and at the next draw, build or close where
  it was `collected` unclosed (`_PENDING`)."""
  with _RENDERERS_LOCK:
    entry = _RENDERERS.get(key)
    if entry is not None:
      entry[1] -= 1
      if entry[1] <= 0:
        del _RENDERERS[key]
        _PENDING.append(entry[0])
    if not collected:
      _close_pending()


def _close_pending() -> None:
  """Close the pending renderers. One whose close fails is kept and said:
  it never fails a draw."""
  with _RENDERERS_LOCK:
    while _PENDING:
      renderer = _PENDING.pop()
      try:
        _close(renderer)
      except Exception as exc:  # noqa: BLE001
        _UNCLOSED.append(renderer)
        warnings.warn(f"a tag camera's renderer was not closed: {exc!r}",
                      RuntimeWarning, stacklevel=2)


def _close(renderer) -> None:
  """`renderer.close()` with its own GL context current. ⚠ MuJoCo 3.10's
  frees the context first and then the `MjrContext`, whose deletes go to
  whatever context is current: under osmesa, another renderer's, whose next
  picture then came out wrong in 626,450 of its 921,600 pixels (#713; on
  the GTX's EGL it came out the same). Leaves no context current, and every
  draw makes its own current first."""
  if renderer._gl_context:
    renderer._gl_context.make_current()
  renderer.close()


#: How many of a picture's rows are made gray at a time: a few stay in the
#: processor's nearest memory, where the whole picture's floats (7 MB a colour
#: at 1280 x 720) cost 2.5 times as much.
GRAY_ROWS = 16


def gray_of(rgb: np.ndarray) -> np.ndarray:
  """A picture's gray, (height, width) uint8: 0.299 R + 0.587 G + 0.114 B, cut
  to a whole count. ⚠ Added in that order, in doubles, as over the whole
  picture at once: a count lies a rounding away from its neighbour, and what
  is decoded hangs on it (`tests/test_tag_picture_cost.py`)."""
  height, width = rgb.shape[:2]
  gray = np.empty((height, width), dtype=np.uint8)
  sums, parts = np.empty((GRAY_ROWS, width)), np.empty((GRAY_ROWS, width))
  for top in range(0, height, GRAY_ROWS):
    rows = rgb[top:top + GRAY_ROWS]
    total, part = sums[:len(rows)], parts[:len(rows)]
    np.multiply(rows[:, :, 0], 0.299, out=total)
    total += np.multiply(rows[:, :, 1], 0.587, out=part)
    total += np.multiply(rows[:, :, 2], 0.114, out=part)
    gray[top:top + GRAY_ROWS] = total
  return gray


class TagDetector:
  """Renders one camera and decodes the AprilTags in it.

  Returns detections keyed by ID, each with the tag's translation in the
  CAMERA frame (x right, y down, z forward) from PnP, plus its centre pixel.
  """

  def __init__(self, model, camera_name: str, width: int = PICTURE_W,
               height: int = PICTURE_H, tag_size: float = SMALL_TAG_SIZE) -> None:
    self._key, self.renderer = _renderer_for(model, height, width)
    # its use released once: at `close`, or when it is collected unclosed
    # (not at exit: the module's renderers go with it)
    self._collected = weakref.finalize(self, _release_renderer, self._key, True)
    self._collected.atexit = False
    self.camera_name = camera_name
    self.width, self.height = width, height
    self.tag_size = tag_size
    fovy = float(model.camera(camera_name).fovy[0])
    f = (height / 2) / np.tan(np.radians(fovy) / 2)
    self.camera_params = (f, f, width / 2, height / 2)
    self.detector = _shared_detector()
    from pluggybot.perception.cull import Cull
    self._cull, self._cam = Cull(model), int(model.camera(camera_name).id)
    #: The picture's four sides, each plane's unit normal pointing in, camera
    #: frame: (left, right, top, bottom).
    x, y = width / 2 / f, height / 2 / f
    sides = np.array([[1.0, 0.0, -x], [-1.0, 0.0, -x], [0.0, -1.0, -y], [0.0, 1.0, -y]])
    self._sides_cam = sides / np.linalg.norm(sides, axis=1, keepdims=True)

  def detect(self, data) -> dict:
    """{tag_id: {"t": (x, y, z) in camera frame, "center": (u, v), "yaw": r,
    "normal": n}}; `n` is the tag's z axis in the camera frame, pointing
    INTO its face (away from a camera square-on), what "yaw" is read off.

    One render, one decode, all sizes: PnP translation is linear in the
    assumed tag size, so each id's pose is rescaled from the nominal size
    to its own. Cheaper than a pass per marker size, and exact.

    "yaw" is the tag PLANE's rotation about the camera's vertical, in
    radians: 0 when the tag faces the camera squarely, positive when the
    robot's heading is rotated positive (counter-clockwise) of the tag's
    normal. It comes from the same PnP pose as "t" (rotation is scale-free,
    so no per-size rescale). Measured convention check: a robot placed
    +10 deg off the charge approach heading reads +9.4 deg (issue #32).

    ⚠ Square-on it is a COIN FLIP (issue #88): a planar tag viewed along
    its normal has two mirrored PnP solutions, and the solver's pick swung
    a bay tag's yaw -7.5..+7 deg across 2 mm of robot pose while "t"
    held to a millimetre (the detector prints "more than one new minima"
    when it happens). Fit a facing to several tags' translations instead
    (`humanoid.charge.fit`, `mapping.places`); read one tag's yaw only
    when it is the only one there is, and a tag known to hang plumb by
    `perception.plumb`, off its "corners" (px) and the camera's "lens"
    ((fx, fy, cx, cy)).
    """
    return {d["id"]: {k: v for k, v in d.items() if k != "id"}
            for d in self.detect_all(data)}

  def detect_all(self, data) -> list[dict]:
    """Every decode in one render, as `detect`'s entries with their `id`.
    ⚠ A CUBE SHOWS ITS TAG ON EVERY FACE (`home.props.block_xml`), and
    keyed by id the last face decoded wins -- lying in front of one, that
    was its top seen edge-on, 16 mm over the face the robot faced (#407).
    Which face a decode is, is its `normal`; which way its edges run, its
    `edge` -- the tag's own x, along its face (#525: a knob's top seen from
    above says which way the knob is turned only by it)."""
    found = self.detector.detect(
      gray_of(self.frame(data)), estimate_tag_pose=True,
      camera_params=self.camera_params, tag_size=self.tag_size)
    out = []
    for det in found:
      tag_id = int(det.tag_id)
      scale = TAG_SIZES.get(tag_id, self.tag_size) / self.tag_size
      normal = np.asarray(det.pose_R) @ (0.0, 0.0, 1.0)
      out.append({
        "id": tag_id,
        "t": tuple(float(v) * scale for v in np.asarray(det.pose_t).ravel()),
        "center": (float(det.center[0]), float(det.center[1])),
        "yaw": float(np.arctan2(normal[0], normal[2])),
        "normal": tuple(float(v) for v in normal),
        "edge": tuple(float(v) for v in np.asarray(det.pose_R) @ (1.0, 0.0, 0.0)),
        "corners": tuple((float(u), float(v)) for u, v in det.corners),
        "lens": tuple(float(v) for v in self.camera_params),
      })
    return out

  def unseen(self, data) -> np.ndarray:
    """The geoms its picture shows nothing of: whole past one of its sides
    (`Cull.outside`). ⚠ Never a reflective one: MuJoCo draws one alone as a
    mirror, before the rest, the first it is given (`mjr_render`), so with
    that one left out another would be drawn so."""
    m = self._cull.model
    g = self._cull.outside(data, data.cam_xpos[self._cam],
                           self._sides_cam @ data.cam_xmat[self._cam].reshape(3, 3).T)
    # ...by its material (none, -1, reads the last)
    return g[np.append(m.mat_reflectance == 0.0, True)[m.geom_matid[g]]]

  def frame(self, data) -> np.ndarray:
    """The camera's colour frame, (height, width, 3) uint8: what it decodes.
    ⚠ What its picture shows nothing of (`unseen`) is not drawn, byte for
    byte the picture it was: each geom is drawn by itself, in the world's
    order (the see-through by distance, in a sort that keeps it), and no
    shadow or reflection of one falls in the picture (`_renderer_for` draws
    none). For the draw those geoms are in `cull.CULL_GROUP`, which no
    camera draws."""
    from pluggybot.perception.cull import CULL_GROUP
    if self.renderer is None:
      raise RuntimeError(f"{self.camera_name}'s tag detector is closed")
    with _RENDERERS_LOCK:
      _close_pending()
      group, unseen = self._cull.model.geom_group, self.unseen(data)
      was = group[unseen]
      try:
        group[unseen] = CULL_GROUP
        self.renderer.update_scene(data, camera=self.camera_name)
      finally:
        group[unseen] = was
      return self.renderer.render()

  def close(self) -> None:
    """Its use of the shared renderer released (the last user's closes it);
    a second close does nothing."""
    if self._collected.detach() is not None:
      _release_renderer(self._key)
    self.renderer = None
