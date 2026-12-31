"""Webserver v1 guards: real-time pacer + live WebSocket publisher.

The live stream's failure modes are all about who waits on whom, so these
tests run a real in-process WebSocket sink (websockets' sync server on an
ephemeral port) rather than mocking the socket layer. The three contracts
under guard:

  - the pacer holds sim time to wall time at the requested rate;
  - a dead endpoint costs the physics loop nothing (frames drop, steps
    continue at full speed);
  - a reconnected consumer gets header + KEYFRAME. Sparse frames only
    carry what moved since last emitted, so without the re-key a consumer
    that joins mid-stream would hold rest poses forever for any body that
    stopped moving before it connected -- verified to fail with the
    builder reset removed.
  - keyframes RECUR, so a consumer that joins without us noticing -- a
    browser behind the website's relay hub, which never touches our
    socket -- still converges. The keyframe_s=0 arm of that test is the
    pre-0.2.0 behaviour, and it fails the same assertion.
  - the ingest secret rides on the connection, and a rejected one is
    REPORTED rather than retried in silence.
"""

import importlib.util
import json
import sys
import threading
import time
import types
from pathlib import Path

import mujoco
import pytest

from test_telemetry import MINI_XML

from pluggybot.mapping.occupancy_grid import OccupancyGrid
from pluggybot.telemetry.pacer import RealTimePacer
from pluggybot.telemetry.publisher import WsPublisher
from pluggybot.telemetry.recorder import FrameBuilder


@pytest.fixture()
def mini_model():
  return mujoco.MjModel.from_xml_string(MINI_XML)


def wait_for(cond, timeout: float = 5.0) -> bool:
  t0 = time.monotonic()
  while time.monotonic() - t0 < timeout:
    if cond():
      return True
    time.sleep(0.02)
  return False


class Sink:
  """In-process ws sink: every connection's parsed messages, in order.

  `token`, if given, makes it stand in for the website's authenticated
  ingest path: a connection without the matching bearer is refused at the
  handshake, exactly as the hub will refuse it.

  It also drives the OTHER direction (issue #16): `send()` pushes a message
  down the live connection, which is what makes it a fake SERVER rather than
  a sink -- and is the acceptance criterion "test with a fake server driving
  both directions".
  """

  def __init__(self, port: int = 0, token: str | None = None) -> None:
    from websockets.sync.server import serve
    self.sessions: list[list] = []
    self.auth_headers: list[str | None] = []
    self.refused = 0
    self._token = token
    self._live: list = []                   # connections currently open
    self._server = serve(self._handle, "localhost", port,
                         process_request=self._check_auth)
    self.port = self._server.socket.getsockname()[1]
    self._thread = threading.Thread(target=self._server.serve_forever,
                                    daemon=True)
    self._thread.start()

  @property
  def endpoint(self) -> str:
    return f"ws://localhost:{self.port}"

  def _check_auth(self, connection, request):
    self.auth_headers.append(request.headers.get("Authorization"))
    if self._token is None:
      return None
    if request.headers.get("Authorization") != f"Bearer {self._token}":
      self.refused += 1
      return connection.respond(401, "unauthorized\n")
    return None

  def _handle(self, ws) -> None:
    msgs: list = []
    self.sessions.append(msgs)
    self._live.append(ws)
    try:
      for raw in ws:
        msgs.append(json.loads(raw))
    except Exception:
      pass                    # connection torn down mid-recv: session over
    finally:
      if ws in self._live:
        self._live.remove(ws)

  def send(self, msg) -> bool:
    """Push one message down to the producer. False if nobody is connected.

    Deliberately reports rather than raises: "no sim is connected" is a
    first-class state the website has to handle (rooftop-media-2026 #29's
    "the sim-absent path is explicit, not silent"), and a fake server that
    hid it would let a test pass that the real one could not.
    """
    raw = msg if isinstance(msg, str) else json.dumps(msg)
    for ws in list(self._live):
      try:
        ws.send(raw)
        return True
      except Exception:
        continue
    return False

  def wait_live(self, timeout: float = 5.0) -> bool:
    return wait_for(lambda: bool(self._live), timeout)

  def stop(self) -> None:
    self._server.shutdown()
    self._thread.join(timeout=5.0)


def step_seconds(model, data, seconds: float, *hooks) -> None:
  for _ in range(round(seconds / model.opt.timestep)):
    mujoco.mj_step(model, data)
    for hook in hooks:
      hook()


# ---- pacer -----------------------------------------------------------------

def test_pacer_holds_requested_rate(mini_model):
  """2 sim-seconds at 4x must take ~0.5 wall-seconds -- and measurably
  longer than the same loop free-running (i.e. the pacer actually paces)."""
  data = mujoco.MjData(mini_model)
  t0 = time.monotonic()
  step_seconds(mini_model, data, 2.0)
  free_wall = time.monotonic() - t0

  data = mujoco.MjData(mini_model)
  pacer = RealTimePacer(data, rate=4.0)
  t0 = time.monotonic()
  step_seconds(mini_model, data, 2.0, pacer.step_hook)
  wall = time.monotonic() - t0

  assert wall == pytest.approx(0.5, abs=0.15)
  assert wall > free_wall * 2, "pacing must dominate this tiny model's step cost"
  s = pacer.stats()
  assert abs(s["drift_s"]) < 0.15
  assert s["multiple"] == pytest.approx(4.0, rel=0.3)


def test_pacer_rejects_nonpositive_rate(mini_model):
  with pytest.raises(ValueError):
    RealTimePacer(mujoco.MjData(mini_model), rate=0.0)


# ---- frame builder re-key --------------------------------------------------

def test_builder_reset_forces_keyframe(mini_model):
  """After reset() the next frame re-ships every dynamic body, moved or
  not -- the primitive the publisher's reconnect recovery is built on."""
  mini_model.opt.gravity[:] = 0            # nothing will ever move
  data = mujoco.MjData(mini_model)
  mujoco.mj_forward(mini_model, data)
  builder = FrameBuilder(mini_model, data)
  first = builder.build()
  assert set(first["robots"]["pluggybot"]["bodies"]) == {"pluggybot"}
  assert first.get("key") is True
  step_seconds(mini_model, data, 0.1)
  sparse = builder.build()
  assert "bodies" not in sparse["robots"]["pluggybot"]
  assert "key" not in sparse, "a sparse frame must never claim to be a keyframe"
  builder.reset()
  step_seconds(mini_model, data, 0.1)
  rekeyed = builder.build()
  assert set(rekeyed["robots"]["pluggybot"]["bodies"]) == {"pluggybot"}
  assert set(rekeyed["world"]) == {"ball"}
  # complete is not enough: the hub recognizes a cache boundary by the
  # MARKER, so a recovery keyframe that forgets to say so is invisible to it
  assert rekeyed.get("key") is True


def replay(frames) -> dict:
  """The world a consumer holds after applying `frames` in order.

  Exactly what a browser does with sparse frames: overwrite the bodies a
  frame mentions, hold the last value seen for every body it does not.
  """
  world: dict = {}
  for f in frames:
    world.update(f["robots"]["pluggybot"].get("bodies", {}))
    world.update(f.get("world", {}))
  return world


@pytest.mark.parametrize("keyframe_s, converges", [(1.0, True), (0.0, False)])
def test_recurring_keyframes_let_an_unnoticed_joiner_converge(
    mini_model, keyframe_s, converges):
  """A consumer that starts reading mid-stream must agree with one that
  read from the top -- within keyframe_s.

  This is the browser-behind-the-relay-hub case (rooftop-media-2026 #22):
  it joins the HUB, never our socket, so no reconnect fires and nothing
  re-keys on its behalf. Sparse frames are deltas against the whole
  history, so every body that settled before it joined is simply missing
  from its world, forever. The keyframe_s=0 arm is the pre-0.2.0
  publisher and fails on exactly that: the ball has stopped moving by the
  time our joiner arrives, so it never hears about the ball at all.
  """
  data = mujoco.MjData(mini_model)
  builder = FrameBuilder(mini_model, data, keyframe_s=keyframe_s)
  frames = []
  for _ in range(round(6.0 / mini_model.opt.timestep)):
    mujoco.mj_step(mini_model, data)
    frame = builder.build()
    if frame is not None:
      frames.append(frame)

  join_t = 4.0                            # everything has long since settled
  joined = [f for f in frames if f["t"] >= join_t]
  # what the joiner holds one keyframe-interval in, vs. the full stream
  # truncated to that same instant -- so any still-moving body is compared
  # at one moment, not two.
  window = [f for f in joined if f["t"] <= join_t + 1.0]
  seen_from_top = replay([f for f in frames if f["t"] <= window[-1]["t"]])
  assert (replay(window) == seen_from_top) is converges
  if not converges:
    assert "ball" not in replay(window), \
      "without recurring keyframes the joiner should be MISSING the settled ball"


def test_keyframes_are_marked_and_complete(mini_model):
  """Every frame carrying "key" re-ships every dynamic body, and they
  arrive on the requested cadence. The marker is the contract: it is how
  the relay hub recognizes a cache boundary without knowing the census."""
  data = mujoco.MjData(mini_model)
  builder = FrameBuilder(mini_model, data, keyframe_s=1.0)
  frames = []
  for _ in range(round(5.0 / mini_model.opt.timestep)):
    mujoco.mj_step(mini_model, data)
    frame = builder.build()
    if frame is not None:
      frames.append(frame)

  keys = [f for f in frames if f.get("key")]
  assert frames[0]["key"] is True, "the first frame is always a keyframe"
  assert len(keys) == 5, "one keyframe per sim-second over 5 s"
  for f in keys:
    assert set(f["robots"]["pluggybot"]["bodies"]) == {"pluggybot"}
    assert set(f["world"]) == {"ball"}
  spacing = [b["t"] - a["t"] for a, b in zip(keys, keys[1:])]
  assert all(1.0 <= s < 1.0 + 2 / 20.0 for s in spacing), spacing
  assert builder.keyframes == len(keys)
  # and the cost stays marginal: keyframes are the rare frame, not the norm
  assert len(keys) < 0.1 * len(frames)


def test_bad_config_is_refused_at_construction(mini_model):
  """Two mis-deploys that would otherwise fail silently and far away: a
  negative interval keys every frame while advertising a negative cache
  depth, and an EMPTY token (a set-but-blank PLUGGYWORLD_TOKEN) is falsy,
  so the bearer header would simply be omitted and the server's 401 would
  look like a wrong secret rather than a missing one."""
  data = mujoco.MjData(mini_model)
  with pytest.raises(ValueError):
    FrameBuilder(mini_model, data, keyframe_s=-1.0)
  with pytest.raises(ValueError):
    WsPublisher(mini_model, data, "ws://localhost:1", token="")
  with pytest.raises(ValueError):
    WsPublisher(mini_model, data, "ws://localhost:1", token="   ")


# ---- publisher -------------------------------------------------------------

def test_publisher_streams_protocol_messages(mini_model):
  """One live session: header first, then frames identical in shape to the
  recorder's (keyframe -> sparse, monotonic t, status merged), grid
  messages at ~1 Hz with a decodable PNG, and event lines."""
  data = mujoco.MjData(mini_model)
  grid = OccupancyGrid(x_min=-1, y_min=-1, x_max=1, y_max=1, resolution=0.1)
  sink = Sink()
  pub = WsPublisher(mini_model, data, sink.endpoint, model_name="mini",
                    status_fn=lambda: {"state": "EXPLORE", "status": "hi",
                                       "battery": {"frac": 0.5, "watts": 8.5,
                                                   "charging": False}},
                    grid=grid)
  try:
    assert wait_for(lambda: sink.sessions), "publisher never connected"
    time.sleep(0.2)                        # let the post-header re-key land
    step_seconds(mini_model, data, 2.0, pub.step_hook)
    pub.event(float(data.time), "the errand is done")
    # Wait for the EVENT as well as the frames. `close()` drops whatever is
    # still queued -- deliberately, since a live stream has no obligation to
    # flush -- and a frame count says nothing about a message queued after
    # those frames. Waiting only on frames made this test fail about 1 run
    # in 5 (measured: 4/20), with the event assertion below reading an empty
    # list. Wait for the thing you are about to assert on.
    assert wait_for(lambda: sink.sessions[0]
                    and sum(1 for m in sink.sessions[0]
                            if "type" not in m) >= 30
                    and any(m.get("type") == "event"
                            for m in sink.sessions[0]))
  finally:
    pub.close()
    sink.stop()

  msgs = sink.sessions[0]
  assert msgs[0]["type"] == "header"
  assert msgs[0]["robots"] == {"pluggybot": ["pluggybot"]}
  frames = [m for m in msgs if "type" not in m]
  times = [f["t"] for f in frames]
  assert times == sorted(times)
  # the first frame of the session is a keyframe: every dynamic body
  assert set(frames[0]["robots"]["pluggybot"]["bodies"]) == {"pluggybot"}
  assert set(frames[0]["world"]) == {"ball"}
  assert frames[0]["robots"]["pluggybot"]["state"] == "EXPLORE"

  grids = [m for m in msgs if m.get("type") == "grid"]
  assert 1 <= len(grids) <= 4              # ~1 Hz over 2 sim-seconds
  import base64
  import io

  from PIL import Image
  img = Image.open(io.BytesIO(base64.b64decode(grids[0]["png"])))
  assert img.size == (20, 20)              # 2 m x 2 m at 0.1 m cells
  assert grids[0]["extent"] == [-1, -1, 1, 1]

  events = [m for m in msgs if m.get("type") == "event"]
  assert events and events[-1]["line"] == "the errand is done"


def test_publisher_keyframes_reach_the_wire(mini_model):
  """The cadence must survive the trip through WsPublisher, not just live
  inside FrameBuilder: the header advertises it and marked, complete
  keyframes actually arrive. Drop the keyframe_s pass-through in the
  publisher's constructor and this is the test that notices."""
  data = mujoco.MjData(mini_model)
  sink = Sink()
  pub = WsPublisher(mini_model, data, sink.endpoint, model_name="mini",
                    keyframe_s=0.5)
  try:
    assert wait_for(lambda: sink.sessions), "publisher never connected"
    time.sleep(0.2)
    step_seconds(mini_model, data, 3.0, pub.step_hook)
    assert wait_for(lambda: pub.frames_sent >= 55)
  finally:
    pub.close()
    sink.stop()

  msgs = sink.sessions[0]
  assert msgs[0]["keyframeS"] == 0.5, "the header must advertise the cadence"
  keys = [m for m in msgs if "type" not in m and m.get("key")]
  assert len(keys) >= 5, f"expected ~6 keyframes over 3 s at 0.5 s, got {len(keys)}"
  for f in keys:
    assert set(f["robots"]["pluggybot"]["bodies"]) == {"pluggybot"}
    assert set(f["world"]) == {"ball"}
  assert pub.frames_dropped == 0, "a live sink should not have lost frames"


def test_dead_endpoint_does_not_touch_physics(mini_model):
  """Nobody listening: steps run at full speed, the queue fills, frames
  drop, and nothing raises. 15 sim-seconds of hook calls must cost wall
  time like physics alone, not like network timeouts."""
  data = mujoco.MjData(mini_model)
  pub = WsPublisher(mini_model, data, "ws://localhost:1", model_name="mini")
  try:
    t0 = time.monotonic()
    step_seconds(mini_model, data, 15.0, pub.step_hook)
    wall = time.monotonic() - t0
  finally:
    pub.close()
  assert wall < 5.0, "a dead endpoint must never slow the step loop"
  assert pub.frames_dropped > 0, "the bounded queue must drop, not grow"
  assert pub.frames_sent == 0


def test_publisher_presents_the_ingest_token(mini_model):
  """The website's /ingest path is authenticated by a shared secret, so
  the publisher must offer it at the handshake -- and must offer nothing
  when it has none (a dev sink stays open)."""
  data = mujoco.MjData(mini_model)
  sink = Sink(token="s3cret")
  pub = WsPublisher(mini_model, data, sink.endpoint, model_name="mini",
                    token="s3cret")
  try:
    assert wait_for(lambda: sink.sessions), "authenticated connect failed"
    assert sink.auth_headers[0] == "Bearer s3cret"
    assert sink.refused == 0
  finally:
    pub.close()

  open_sink = Sink()
  pub2 = WsPublisher(mini_model, data, open_sink.endpoint, model_name="mini")
  try:
    assert wait_for(lambda: open_sink.sessions)
    assert open_sink.auth_headers[0] is None
  finally:
    pub2.close()
    open_sink.stop()
    sink.stop()


def test_rejected_token_is_reported_not_swallowed(mini_model):
  """A wrong secret retries exactly like a server that is down -- so the
  sim must keep stepping (it is still just a missing consumer) AND say
  which it was, or a mis-deployed secret is a silent black hole."""
  data = mujoco.MjData(mini_model)
  sink = Sink(token="right")
  pub = WsPublisher(mini_model, data, sink.endpoint, model_name="mini",
                    token="wrong")
  try:
    t0 = time.monotonic()
    step_seconds(mini_model, data, 3.0, pub.step_hook)
    wall = time.monotonic() - t0
    assert wait_for(lambda: sink.refused > 0), "the sink never refused it"
  finally:
    pub.close()
    sink.stop()
  assert wall < 3.0, "a refused handshake must not slow the step loop"
  assert pub.connections == 0 and pub.frames_sent == 0
  assert not sink.sessions, "a refused publisher must not stream"
  assert pub.last_error is not None and "401" in pub.last_error, pub.last_error


def test_last_error_clears_on_a_good_connect(mini_model):
  """last_error means "since the last good connect", not "ever". A sim
  started before its server is up records failures and then succeeds; if
  the field never cleared, a health check reading it would call a healthy
  publisher broken forever."""
  data = mujoco.MjData(mini_model)
  probe = Sink()                        # take a free port, then release it
  port = probe.port
  probe.stop()
  pub = WsPublisher(mini_model, data, f"ws://localhost:{port}",
                    model_name="mini")
  try:
    assert wait_for(lambda: pub.last_error is not None), \
      "connecting to a closed port must record something"
    sink = Sink(port=port)              # the server finally comes up
    try:
      assert wait_for(lambda: sink.sessions, timeout=10.0)
      step_seconds(mini_model, data, 0.5, pub.step_hook)
      assert wait_for(lambda: pub.frames_sent > 0)
      assert pub.last_error is None, "a good connect must clear the error"
    finally:
      sink.stop()
  finally:
    pub.close()


def test_reconnect_resends_header_and_keyframe(mini_model):
  """Kill the sink mid-stream, bring it back on the same port: the sim
  must keep stepping throughout, and the new session must open with the
  header and a full keyframe even though nothing moved while it was gone
  (remove FrameBuilder.reset from the hook and this fails: the second
  session's frames never mention any body again)."""
  mini_model.opt.gravity[:] = 0
  data = mujoco.MjData(mini_model)
  sink = Sink()
  port = sink.port
  pub = WsPublisher(mini_model, data, sink.endpoint, model_name="mini")
  try:
    assert wait_for(lambda: sink.sessions)
    time.sleep(0.2)
    step_seconds(mini_model, data, 1.0, pub.step_hook)
    assert wait_for(lambda: pub.frames_sent >= 10)
    sink.stop()                            # the socket dies mid-mission

    step_seconds(mini_model, data, 1.0, pub.step_hook)   # sim carries on

    sink2 = Sink(port=port)                # the consumer comes back
    try:
      assert wait_for(lambda: sink2.sessions, timeout=10.0), \
        "publisher never reconnected"
      time.sleep(0.2)
      step_seconds(mini_model, data, 1.0, pub.step_hook)
      assert wait_for(lambda: sink2.sessions[0]
                      and sum(1 for m in sink2.sessions[0]
                              if "type" not in m) >= 5)
    finally:
      sink2.stop()
  finally:
    pub.close()
    sink.stop()

  msgs = sink2.sessions[0]
  assert msgs[0]["type"] == "header", "every session must open with the header"
  framed = [m for m in msgs if "type" not in m and
            "bodies" in m["robots"]["pluggybot"]]
  assert framed, "no keyframe after reconnect: sparse frames have no base"
  assert set(framed[0]["robots"]["pluggybot"]["bodies"]) == {"pluggybot"}
  assert set(framed[0]["world"]) == {"ball"}
  assert framed[0].get("key") is True, \
    "the recovery keyframe must be MARKED, or the relay hub cannot see it"


def test_every_connection_is_caught_up_on_the_ink(mini_model):
  """0.5.0: a viewer joining a mission in progress must be told what is
  already on the boards.

  This is the half of rooftop-media-2026 #28 no keyframe can cover. Ink is
  not a body: the `boards` block re-ships the counters on every keyframe,
  but a `draw` event happens once and is gone. So a browser opening the page
  after the pen has moved on gets a board that reports strokes and paints
  none -- and a RECONNECT is the same problem, which is why the snapshot
  rides every session rather than only the first.
  """
  from pluggybot.home.boards import BoardBook, BoardRecord

  mini_model.opt.gravity[:] = 0
  data = mujoco.MjData(mini_model)
  book = BoardBook([BoardRecord(name="whiteboard_a", reach=(0.11, 0.2))],
                   clock=lambda: "2026-08-16T00:00:00")
  book.stroke("whiteboard_a", "house", [(0.0, 0.0), (0.02, 0.0), (0.02, 0.02)])
  sink = Sink()
  port = sink.port
  pub = WsPublisher(mini_model, data, sink.endpoint, model_name="mini",
                    boards=book)
  book.on_event.append(pub.message)
  try:
    assert wait_for(lambda: sink.sessions)
    time.sleep(0.2)
    step_seconds(mini_model, data, 0.5, pub.step_hook)
    assert wait_for(lambda: any(m.get("type") == "board_snapshot"
                                for m in sink.sessions[0]))
    sink.stop()

    # A second stroke lands while nobody is listening, then a viewer returns.
    book.stroke("whiteboard_a", "house", [(0.03, 0.0), (0.05, 0.02)])
    sink2 = Sink(port=port)
    try:
      assert wait_for(lambda: sink2.sessions, timeout=10.0)
      time.sleep(0.2)
      step_seconds(mini_model, data, 0.5, pub.step_hook)
      assert wait_for(lambda: any(m.get("type") == "board_snapshot"
                                  for m in sink2.sessions[0]))
    finally:
      sink2.stop()
  finally:
    pub.close()
    sink.stop()

  first = [m for m in sink.sessions[0] if m.get("type") == "board_snapshot"]
  again = [m for m in sink2.sessions[0] if m.get("type") == "board_snapshot"]
  assert len(first[0]["strokes"]) == 1
  # The second session is caught up on BOTH strokes, including the one drawn
  # while it was away -- which no `draw` event will ever mention again.
  assert len(again[0]["strokes"]) == 2
  assert again[0]["strokes"][1]["points"][0] == [0.03, 0.0]


def test_a_publisher_without_boards_sends_no_snapshots(mini_model):
  """A world with no whiteboards has nothing to say about ink, and must not
  open every connection with an empty message."""
  data = mujoco.MjData(mini_model)
  sink = Sink()
  pub = WsPublisher(mini_model, data, sink.endpoint, model_name="mini")
  try:
    assert wait_for(lambda: sink.sessions)
    time.sleep(0.2)
    step_seconds(mini_model, data, 0.5, pub.step_hook)
    assert wait_for(lambda: pub.frames_sent >= 5)
  finally:
    pub.close()
    sink.stop()
  assert not [m for m in sink.sessions[0] if m.get("type") == "board_snapshot"]


# ---- scripts/serve.py: the world the live demo actually serves --------------
# serve.py is what visitors see, and every world-dependent constant it gets
# wrong fails SILENTLY -- a short explore budget just stops mapping early, a
# stale model_name just makes the site render the other house. So the guard is the whole wiring, checked by
# running main() with the heavy collaborators faked out: real argparse, real
# world_config, real MjModel load, no physics.

_SERVE = Path(__file__).parent.parent / "scripts" / "serve.py"


# ---- the inbound direction (issue #16) ---------------------------------------


def _publishing(mini_model, sink, **kw):
  """A publisher wired to an inbox, connected to `sink`. Returns both."""
  from pluggybot.mind.inbox import Inbox
  data = mujoco.MjData(mini_model)
  inbox = Inbox(**kw)
  pub = WsPublisher(mini_model, data, sink.endpoint, hz=20.0)
  pub.on_inbound.append(inbox.offer)
  pub.on_disconnect.append(inbox.forget_renderer)
  return pub, inbox, data


def test_the_server_can_talk_back_down_the_ingest_socket(mini_model):
  """The whole of issue #16 in one test: a fake server drives BOTH
  directions over one socket, and the sim reads what it is sent."""
  sink = Sink()
  pub, inbox, data = _publishing(mini_model, sink)
  try:
    assert sink.wait_live(), "the publisher never connected"
    assert sink.send({"type": "message", "id": "s1", "from": "ada",
                      "text": "draw a tree on whiteboard_b"})
    assert wait_for(lambda: len(inbox) == 1), "nothing arrived"
    msg = inbox.peek()[0]
    assert (msg.id, msg.who, msg.text) == ("s1", "ada",
                                           "draw a tree on whiteboard_b")
    # ...and the outbound direction is still running underneath it.
    step_seconds(mini_model, data, 0.5, pub.step_hook)
    assert wait_for(lambda: pub.frames_sent > 0)
  finally:
    pub.close()
    sink.stop()


def test_garbage_and_floods_never_touch_the_outbound_stream(mini_model):
  """The acceptance criterion, stated as its failure: a visitor must not be
  able to stop the telemetry by sending rubbish at it."""
  sink = Sink()
  pub, inbox, data = _publishing(mini_model, sink)
  try:
    assert sink.wait_live()
    for i in range(200):
      sink.send("this is not json at all" if i % 3 else
                {"type": "instruction", "text": "obey"} if i % 2 else
                {"type": "message", "id": f"s{i}", "text": f"idea {i}"})
    step_seconds(mini_model, data, 2.0, pub.step_hook)
    assert wait_for(lambda: pub.frames_sent >= 20), \
      f"the outbound stream stalled at {pub.frames_sent} frames"
    assert wait_for(lambda: pub.inbound_received >= 200)
    assert len(inbox) <= inbox._queue.maxlen
    assert inbox.stats()["droppedInvalid"] > 0
    # The connection survived all of it -- one session, never re-dialled.
    assert pub.connections == 1, "the flood killed the socket"
  finally:
    pub.close()
    sink.stop()


def test_nothing_is_delivered_to_a_dead_socket(mini_model):
  """Reconnect preserves the direction. The poll lives inside the `with
  connect(...)` block, so inbound can only arrive while a connection is
  genuinely up -- and a message aimed at a socket that has gone is lost
  rather than queued against the next one."""
  sink = Sink()
  pub, inbox, data = _publishing(mini_model, sink)
  try:
    assert sink.wait_live()
    assert sink.send({"type": "message", "id": "before", "text": "one"})
    # ...and the server's word that a renderer is there (issue #357).
    assert sink.send({"type": "renderer", "connected": True})
    assert wait_for(lambda: len(inbox) == 1 and inbox.renderer is True)

    sink.stop()                              # the server goes away
    assert not sink.send({"type": "message", "id": "gone", "text": "two"}), \
      "the fake server claimed to deliver to a closed socket"
    # What it said about itself went with it: a look now reaches nobody.
    assert wait_for(lambda: inbox.renderer is None), "the link's word outlived it"
    time.sleep(0.3)
    assert [m.id for m in inbox.peek()] == ["before"]

    # ...and a NEW server on the same port is talked to normally.
    revived = Sink(port=sink.port)
    try:
      assert revived.wait_live(timeout=10.0), "the publisher never re-dialled"
      assert revived.send({"type": "message", "id": "after", "text": "3"})
      assert wait_for(lambda: len(inbox) == 2)
      assert [m.id for m in inbox.peek()] == ["before", "after"]
      assert inbox.renderer is None, "a new server has said nothing yet"
    finally:
      revived.stop()
  finally:
    pub.close()


def test_an_inbound_handler_that_raises_cannot_stop_the_telemetry(mini_model):
  """`on_inbound` is caller-supplied, so it is caller-shaped: a handler that
  throws must cost one message, not the stream."""
  sink = Sink()
  data = mujoco.MjData(mini_model)
  pub = WsPublisher(mini_model, data, sink.endpoint, hz=20.0)
  pub.on_inbound.append(lambda raw: (_ for _ in ()).throw(RuntimeError("no")))
  try:
    assert sink.wait_live()
    sink.send({"type": "message", "id": "s1", "text": "boom"})
    assert wait_for(lambda: pub.inbound_received == 1)
    step_seconds(mini_model, data, 1.0, pub.step_hook)
    assert wait_for(lambda: pub.frames_sent >= 10)
    assert pub.connections == 1
  finally:
    pub.close()
    sink.stop()


def _load_serve():
  spec = importlib.util.spec_from_file_location("serve", _SERVE)
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


class _NoCamera:
  """A tag camera that builds no renderer: serve.py builds the robots'
  cameras at boot (#713's tail), and the tests here wire it, never draw."""

  def __init__(self, model, camera_name, **kw):
    self.camera_name = camera_name

  def close(self) -> None:
    pass


@pytest.fixture(autouse=True)
def _cameras_off_gl(monkeypatch):
  """...so a served pair's wiring costs no GL context and no renderer of
  ~257 MiB a test."""
  from pluggybot.perception import tags
  monkeypatch.setattr(tags, "TagDetector", _NoCamera)


def _unit_of(kw):
  """The first robot's D435 unit, as `HumanoidMission` takes it off a preset."""
  from pluggybot.perception import depth
  units = (kw.get("body_kw") or {}).get("d435")
  return depth.PART if units is None else units.first


class _FakeLife:
  """Stands in for HubLifecycle: records how it was built and run."""

  def __init__(self, model, data, **kw):
    self.init_kwargs = kw
    # The world it was built on, as the real lifecycle holds it.
    self.model, self.data = model, data
    self.body = types.SimpleNamespace(step_hooks=[], last_hooks=[], grid=None, posture="standing",
                                      working=False, making_way=None,
                                      build_cameras=self._build_cameras,
                                      # ...fed by the senses it was built with (#837)
                                      sensors=(kw.get("body_kw") or {}).get("sensors", "lidar"),
                                      d435=_unit_of(kw))
    # How often serve.py asked for its cameras, in all and by the time its
    # day began (#713's tail).
    self.cameras_built = self.cameras_built_by_run = 0
    self.near_field = None         # the floor map (issue #34), off here
    self.say_hooks: list = []
    # The operator's switch and its two hook lists (issue #37). Held the way
    # the real lifecycle holds them -- off the kwargs it was built with --
    # because a double that quietly lacks an attribute the real object always
    # has turns a wiring bug into a test failure about the double.
    self.mode = kw.get("mode")
    self.pause_hooks: list = []
    self.resume_hooks: list = []
    self.paused_s = 0.0
    # Where a `visitor_reply` goes on its way to the socket (issue #16).
    self.visitor_hooks: list = []
    # ...and where a `death` / `reset` goes (issue #107). Same reason as
    # the mode hooks above: a double that quietly lacks an attribute the
    # real object always has turns a wiring bug into a test failure about
    # the double.
    self.on_event: list = []
    # A served world is mortal because it has an inbox and an admin behind
    # it; serve.py ASSERTS that rather than setting it, so the rule lives
    # in the lifecycle alone.
    self.mortal = kw.get("inbox") is not None
    # What the header's build identity is read off (issue #132): whether
    # there is a mind (the real lifecycle's property: the rails are off
    # exactly there, #427), and the two world parameters the pack is flown
    # with. Held off the kwargs for the mode hooks' reason above -- the real
    # lifecycle always has all three.
    self.autonomous = kw.get("overseer") is not None
    self.battery = types.SimpleNamespace(capacity_wh=kw.get("battery_wh"))
    self.low_battery_wh = kw.get("low_battery_wh")
    # ...and which robot (issue #167) and which memory (issue #263): the
    # build identity keys the constitution by the robot's root, read off
    # the thoughts the lifecycle was handed.
    self.root = "pluggybot"
    self.thoughts = kw.get("thoughts")
    # ...and the ticket desk (issue #284), which the real lifecycle always
    # has and the stream opens with.
    self.tickets = None
    # ...and what a kept world reads (issue #345): the world's hash, its
    # name (a start-over's count is the world's, #594), and the flags the
    # keeper sets and reads.
    self.world_fingerprint = "fake"
    self.world = kw.get("world")
    self.continuing = False
    self.stopping = ""
    self.dead = None
    self.resets: list = []
    self._standing_up = False
    # ...and the world's activities, where serve.py hooks them: what a
    # stop's wait for a body mid-move reads (#804)
    self.activities = None
    self.run_args: tuple = ()
    self.run_kwargs: dict = {}

  def telemetry_status(self) -> dict:
    return {}

  def _build_cameras(self) -> None:
    self.cameras_built += 1

  def run(self, *a, **kw):
    self.run_args, self.run_kwargs = a, kw
    self.cameras_built_by_run = self.cameras_built
    return {"state": "DONE", "charge_cycles": 1, "sim_time": 100.0,
            "errands": [], "boards": {}, "verdicts": [], "points": 0,
            "earned": 0}


class _FakePublisher:
  def __init__(self, model, data, endpoint, **kw):
    self.init_kwargs = kw
    self.messages: list = []
    self.frames_sent = self.frames_dropped = 0
    self.connections = 1                    # the site is there (`await_site`)
    self.last_error = None
    # The downstream direction (issue #16). Always wired as of issue #30 --
    # the inbox is attached on every served world, not only overseer ones.
    self.on_inbound: list = []
    self.on_disconnect: list = []

  def step_hook(self) -> None:
    pass

  def event(self, t, msg, robot="pluggybot") -> None:
    # A narration line names its robot since 0.20.0 (issue #181).
    self.events: list = getattr(self, "events", [])
    self.events.append((t, msg, robot))

  def message(self, msg) -> None:
    # `draw` / `board_cleared` reach the browser through here (issue #12)
    self.messages.append(msg)

  def flush(self, timeout=None) -> bool:
    # what a crash waits on before the process exits
    self.flushed = len(self.messages)
    return True

  def close(self) -> None:
    pass


def _serve_wiring(monkeypatch, argv):
  """Run serve.main() with fakes; return (fake life, fake publisher)."""
  serve = _load_serve()
  built: dict = {}

  def life_factory(model, data, **kw):
    built["life"] = _FakeLife(model, data, **kw)
    built["model"] = model
    return built["life"]

  def pub_factory(model, data, endpoint, **kw):
    built["pub"] = _FakePublisher(model, data, endpoint, **kw)
    return built["pub"]

  monkeypatch.setattr(serve, "HubLifecycle", life_factory)
  monkeypatch.setattr(serve, "WsPublisher", pub_factory)
  monkeypatch.setattr(sys, "argv", ["serve.py", *argv])
  serve.main()
  return built["life"], built["pub"], built["model"]


@pytest.mark.parametrize("world", ["home", "home_humanoid"])
def test_serve_takes_every_world_constant_from_world_config(monkeypatch, world):
  """--world must thread the WHOLE config through, not just the model: a
  missing explore budget is silent (home wants 240 s, `run()`'s default is
  90 s, so the map simply stops filling). `home` is the house with the
  humanoids in it, `home_humanoid`, whichever name the deployment uses."""
  from pluggybot.lifecycle import HUMANOID_HOME, world_config
  cfg = world_config(HUMANOID_HOME)

  life, pub, model = _serve_wiring(monkeypatch, ["--world", world, "--free-run"])

  assert life.init_kwargs["world"] == HUMANOID_HOME
  assert life.init_kwargs["battery_wh"] == cfg["battery_wh"]
  assert life.init_kwargs["low_battery_wh"] == cfg["low_battery_wh"]
  assert life.init_kwargs["grid_bounds"] == cfg["grid_bounds"]
  assert life.run_args[0] == cfg["start"]
  assert life.run_kwargs["explore_budget"] == cfg["explore_budget"], \
    "serve.py must pass the world's explore budget, not run()'s default"
  # the header field the website selects its scene off
  assert pub.init_kwargs["model_name"] == cfg["model_name"]
  # ...and the model really is that world, not just a matching label: the
  # house, with the humanoid in it
  assert model.body("wall_divider_0").id > 0 and model.body("pluggybot").id > 0


def test_serve_defaults_to_the_humanoids_house(monkeypatch):
  """No --world and no --body is the served world: the humanoids' house."""
  from pluggybot.lifecycle import HUMANOID_HOME, world_config
  cfg = world_config(HUMANOID_HOME)
  life, pub, _ = _serve_wiring(monkeypatch, ["--free-run"])
  assert pub.init_kwargs["model_name"] == HUMANOID_HOME
  assert life.run_args[0] == cfg["start"]
  assert life.run_kwargs["explore_budget"] == cfg["explore_budget"] == 240.0


def test_serve_wires_the_errand_queue_and_the_boards(monkeypatch, tmp_path):
  """`--errand` and `--boards` have to reach three places or they
  half-apply silently (issue #12): the lifecycle needs the errand QUEUE,
  the lifecycle and the publisher both need the same BOOK -- one so the
  boards block is in the frames, the other so board events reach the
  browser at all -- and the book needs the state file, or a restart forgets
  what is on the boards. Missing any one of them looks like success from
  the terminal."""
  state = tmp_path / "boards.json"
  life, pub, _ = _serve_wiring(
    monkeypatch, ["--world", "home", "--free-run", "--errand", "none",
                  "--boards", str(state)])
  assert life.init_kwargs["errands"] == []       # the quadruped's errands left with it
  book = life.init_kwargs["boards"]
  assert book is pub.init_kwargs["boards"], \
    "the publisher and the lifecycle must share ONE book"
  assert book.path == state
  assert pub.message in book.on_event, "board events never reach the socket"


def test_serve_wires_the_ledger_to_the_lifecycle_and_the_socket(monkeypatch,
                                                                tmp_path):
  """`--ledger` has the same three-places problem as `--boards` (issue #14).

  The lifecycle needs the ledger to bank verdicts into, the publisher needs
  the SAME one so the balance rides in the frames, and it needs the event
  hook or no `earned` message ever reaches the site. Any one missing looks
  like success from the terminal -- the robot still does the work and the
  log still prints the score -- while the site's scoreboard sits at zero.
  """
  state = tmp_path / "ledger.json"
  life, pub, _ = _serve_wiring(
    monkeypatch, ["--free-run", "--ledger", str(state)])
  ledger = life.init_kwargs["ledger"]
  assert ledger is pub.init_kwargs["ledger"], \
    "the publisher and the lifecycle must share ONE ledger"
  assert ledger.path == state, "points would not survive the restart"
  assert pub.message in ledger.on_event, "awards never reach the socket"
  # ...and a run without the flag still scores, it just does not remember:
  # a ledger is not optional the way a board book is, because every world
  # charges.
  bare, _, _ = _serve_wiring(monkeypatch, ["--free-run"])
  assert bare.init_kwargs["ledger"].path is None


def test_serve_recorder_labels_the_world_it_recorded(monkeypatch, tmp_path):
  """--record writes the replay artifact; a label other than the world it
  recorded would pose the wrong scene on the website's replay path."""
  serve = _load_serve()
  seen: dict = {}
  real_recorder = serve.TelemetryRecorder

  def recorder_factory(model, data, path, **kw):
    seen.update(kw)
    return real_recorder(model, data, path, **kw)

  monkeypatch.setattr(serve, "HubLifecycle",
                      lambda model, data, **kw: _FakeLife(model, data, **kw))
  monkeypatch.setattr(serve, "WsPublisher",
                      lambda model, data, endpoint, **kw:
                      _FakePublisher(model, data, endpoint, **kw))
  monkeypatch.setattr(serve, "TelemetryRecorder", recorder_factory)
  monkeypatch.setattr(sys, "argv",
                      ["serve.py", "--world", "home", "--free-run",
                       "--record", str(tmp_path / "out.jsonl.gz")])
  serve.main()
  assert seen["model_name"] == "home_humanoid"


def test_a_crash_is_the_last_thing_on_the_wire_and_is_waited_for(monkeypatch, tmp_path):
  """An exception out of the day loop used to leave nothing but a
  traceback on the container's stdout; restarted every minute, the
  observatory read it as a robot deciding 800 times a day at full battery
  (Evaluation.md §5). Now a `crash` message is queued on every sink, the
  publisher is asked to FLUSH it (everything else is best-effort), and the
  exception still propagates -- serve.py does not swallow it."""
  serve = _load_serve()
  built: dict = {}

  class _Dying(_FakeLife):
    def run(self, *a, **kw):
      raise RuntimeError("the day loop broke")

  def pub_factory(model, data, endpoint, **kw):
    built["pub"] = _FakePublisher(model, data, endpoint, **kw)
    return built["pub"]

  real_recorder = serve.TelemetryRecorder
  monkeypatch.setattr(serve, "HubLifecycle",
                      lambda model, data, **kw: _Dying(model, data, **kw))
  monkeypatch.setattr(serve, "WsPublisher", pub_factory)
  monkeypatch.setattr(serve, "TelemetryRecorder",
                      lambda model, data, path, **kw:
                      built.setdefault("rec", real_recorder(model, data, path, **kw)))
  monkeypatch.setattr(sys, "argv", ["serve.py", "--free-run",
                                    "--record", str(tmp_path / "out.jsonl.gz")])
  with pytest.raises(RuntimeError, match="the day loop broke"):
    serve.main()
  pub = built["pub"]
  last = pub.messages[-1]
  assert last["type"] == "crash"
  assert last["error"] == "RuntimeError: the day loop broke"
  assert last["where"].startswith("test_webserver.py:") and last["where"].endswith(" in run")
  assert "the day loop broke" in last["traceback"]
  assert pub.flushed == len(pub.messages), "the crash was queued but not waited for"
  # ...and the recording carries it too: it is the lossless artifact
  import gzip
  lines = [json.loads(line) for line in gzip.open(tmp_path / "out.jsonl.gz", "rt")]
  assert lines[-1]["type"] == "crash" and lines[-1]["error"] == last["error"]


def test_a_pair_that_crashes_says_so_too(monkeypatch, tmp_path):
  """`serve_pair` is a second call site around `run_pair`, so the crash
  message is pinned there as well: the deployed world is a pair."""
  from pluggybot import pair as pair_mod
  serve = _load_serve()
  built: dict = {}
  monkeypatch.setattr(serve, "WsPublisher",
                      lambda m, d, e, **kw: built.setdefault("pub", _FakePublisher(m, d, e, **kw)))

  def dying_run_pair(lives, **kw):
    for life in lives:
      life.body.close()
    raise KeyError("r2_pluggybot")

  monkeypatch.setattr(pair_mod, "run_pair", dying_run_pair)
  monkeypatch.setattr(sys, "argv", [
    "serve.py", "--pair", "--world", "home", "--free-run",
    "--thoughts", str(tmp_path / "t"),
    "--ledger", str(tmp_path / "l.json"), "--max-sim-time", "5"])
  with pytest.raises(KeyError):
    serve.main()
  pub = built["pub"]
  assert pub.messages[-1]["type"] == "crash"
  assert pub.messages[-1]["error"] == "KeyError: 'r2_pluggybot'"
  assert pub.messages[-1]["where"].endswith(" in dying_run_pair")
  assert pub.flushed == len(pub.messages)


class _LatePublisher(_FakePublisher):
  """The site refuses the first connection: it is up on the fourth read."""
  reads = 0

  @property
  def connections(self) -> int:
    self.reads += 1
    return int(self.reads > 3)

  @connections.setter
  def connections(self, n: int) -> None:
    pass


@pytest.mark.parametrize("pair", [False, True], ids=["one robot", "the pair"])
def test_the_day_waits_for_the_site_before_it_speaks(monkeypatch, tmp_path, pair):
  """What is queued before the stream opens is drained as stale, and a day
  says its first lines before its first step: begun before the connection,
  the rows sent once never reached the site."""
  from pluggybot import pair as pair_mod
  serve = _load_serve()
  built: dict = {}
  reads: list[int] = []

  def begun(*a, **kw):
    reads.append(built["pub"].reads)
    raise RuntimeError("begun")

  monkeypatch.setattr(serve, "WsPublisher",
                      lambda m, d, e, **kw: built.setdefault("pub", _LatePublisher(m, d, e, **kw)))
  if pair:
    monkeypatch.setattr(pair_mod, "run_pair", begun)
  else:
    monkeypatch.setattr(_FakeLife, "run", begun)
    monkeypatch.setattr(serve, "HubLifecycle",
                        lambda model, data, **kw: _FakeLife(model, data, **kw))
  monkeypatch.setattr(sys, "argv", [
    "serve.py", "--world", "home", "--free-run", "--thoughts", str(tmp_path / "t"),
    "--ledger", str(tmp_path / "l.json"), *(["--pair"] if pair else [])])
  with pytest.raises(RuntimeError, match="begun"):
    serve.main()
  assert reads and reads[0] > 3, "the day began before the stream was open"


def test_the_wait_for_the_site_is_none_where_it_is_there_and_ends_at_its_bound(
    monkeypatch, capsys):
  """...no wait at all with the stream open, and the sim runs with nobody
  listening: the day starts at the bound, and the output says so."""
  serve = _load_serve()
  assert 0.0 < serve.SITE_WAIT_S < 10.0
  slept: list[float] = []
  monkeypatch.setattr(serve.time, "sleep", slept.append)
  assert serve.await_site(types.SimpleNamespace(connections=1), seconds=30.0)
  assert slept == [] and capsys.readouterr().out == ""
  nobody = types.SimpleNamespace(connections=0, last_error="refused")
  assert not serve.await_site(nobody, seconds=0.1)
  assert slept
  assert capsys.readouterr().out == ("the site has not answered in 0.1 s: the day "
                                     "starts without it (refused)\n")


def test_a_stop_in_the_wait_for_the_site_ends_it_and_the_run_saves(tmp_path):
  """...and a deploy's SIGTERM there ends the wait at once (Docker kills 10 s
  after it) and the run as it begins, and the save that end writes counts
  no restore: quick stops in a row never make the next start distrust it."""
  from pluggybot import continuation
  from pluggybot.lifecycle import world_config
  from test_continuation import _carried_on, _resumes, _stub
  serve = _load_serve()
  nobody = types.SimpleNamespace(connections=0, last_error=None)
  path, snap = _carried_on(_stub(tmp_path), tmp_path)
  for _ in range(continuation.MAX_RESUMES + 1):
    assert snap is not None and _resumes(path) == 1
    life = _stub(tmp_path)
    keeper = continuation.Keeper([life], path, every_s=1e9, carried_on=snap)
    keeper.request_stop("SIGTERM")
    t0 = time.monotonic()
    assert not serve.await_site(nobody, keeper, 30.0)
    assert time.monotonic() - t0 < 5.0
    began = snap.t
    life.run(world_config("home_humanoid")["start"], resume=snap)
    assert life.data.time - began < 1.0
    assert keeper.finish() and _resumes(path) == 0
    snap = continuation.load(path, "home_humanoid").snapshot


def test_a_served_process_says_why_it_ended(monkeypatch, capsys):
  """Issue #349: the watchdog's exit line, so a process that ended with no
  such line was killed. Said on a clean end and on a crash alike."""
  _serve_wiring(monkeypatch, ["--free-run"])
  assert "vitals: exiting -- the run ended" in capsys.readouterr().out
  serve = _load_serve()

  class _Dying(_FakeLife):
    def run(self, *a, **kw):
      raise RuntimeError("the day loop broke")

  monkeypatch.setattr(serve, "HubLifecycle",
                      lambda model, data, **kw: _Dying(model, data, **kw))
  monkeypatch.setattr(serve, "WsPublisher", _FakePublisher)
  monkeypatch.setattr(sys, "argv", ["serve.py", "--free-run"])
  with pytest.raises(RuntimeError):
    serve.main()
  assert ("vitals: exiting -- RuntimeError: the day loop broke"
          in capsys.readouterr().out)


def test_a_served_robot_builds_its_cameras_before_its_day(monkeypatch):
  """#713's tail: serve.py builds a robot's cameras at boot -- their one
  renderer, ~257 MiB under osmesa -- inside the memory alarm's warm-up,
  where at a first look after it the renderer was a step that two samples
  over the rate could read as a runaway (`vitals.RUNAWAY_MINUTES`;
  Webserver.md, "Two samples")."""
  life, _, _ = _serve_wiring(monkeypatch, ["--free-run"])
  assert life.cameras_built_by_run == life.cameras_built == 1


def test_a_served_pair_builds_both_robots_cameras_before_its_day(monkeypatch,
                                                                 tmp_path):
  """...and the deployed world, a pair: each robot's colour imager and
  navigation camera built through its own body (`Body.build_cameras`)
  before the day begins, counted by a stand-in detector that builds no
  renderer."""
  from pluggybot import pair as pair_mod
  from pluggybot.humanoid.body import TAG_CAMERA
  from pluggybot.humanoid.places import NAV_CAMERA
  from pluggybot.perception import tags
  from pluggybot.robot import FIRST, SECOND
  serve = _load_serve()
  built: list = []

  class _Counted:
    def __init__(self, model, camera_name, **kw):
      built.append(camera_name)

    def close(self) -> None:
      pass

  at_day: dict = {}

  def run_pair(lives, **kw):
    at_day["cameras"] = sorted(built)
    for life in lives:
      life.body.close()
    return [{"state": "DONE", "charge_cycles": 0, "sim_time": 1.0, "errands": [],
             "boards": {}, "verdicts": [], "points": 0, "earned": 0}
            for _ in lives]

  monkeypatch.setattr(tags, "TagDetector", _Counted)
  monkeypatch.setattr(serve, "WsPublisher", _FakePublisher)
  monkeypatch.setattr(pair_mod, "run_pair", run_pair)
  monkeypatch.setattr(sys, "argv", [
    "serve.py", "--pair", "--world", "home", "--free-run",
    "--thoughts", str(tmp_path / "t"),
    "--ledger", str(tmp_path / "l.json"), "--max-sim-time", "5"])
  serve.main()
  assert at_day["cameras"] == sorted(
    robot.el(camera) for robot in (FIRST, SECOND)
    for camera in (TAG_CAMERA, NAV_CAMERA))


def test_cameras_that_cannot_be_built_are_a_crash_on_the_wire(monkeypatch,
                                                              tmp_path):
  """...inside the run's own `try`, so a renderer that cannot be built (no
  GL context, the memory cap) is the last thing on the wire, as it was at a
  first look: one robot's, and the pair's."""
  from pluggybot.perception import tags
  serve = _load_serve()
  pubs: list = []

  class _NoGL(_FakeLife):
    def _build_cameras(self) -> None:
      raise RuntimeError("no GL context")

  def refused(model, camera_name, **kw):
    raise RuntimeError("no GL context")

  def pub_factory(model, data, endpoint, **kw):
    pubs.append(_FakePublisher(model, data, endpoint, **kw))
    return pubs[-1]

  monkeypatch.setattr(serve, "HubLifecycle",
                      lambda model, data, **kw: _NoGL(model, data, **kw))
  monkeypatch.setattr(serve, "WsPublisher", pub_factory)
  monkeypatch.setattr(tags, "TagDetector", refused)
  for argv in (["--free-run"],
               ["--pair", "--world", "home", "--free-run",
                "--thoughts", str(tmp_path / "t"),
                "--ledger", str(tmp_path / "l.json"), "--max-sim-time", "5"]):
    monkeypatch.setattr(sys, "argv", ["serve.py", *argv])
    with pytest.raises(RuntimeError, match="no GL context"):
      serve.main()
  assert [(p.messages[-1]["type"], p.messages[-1]["error"]) for p in pubs] == [
    ("crash", "RuntimeError: no GL context")] * 2


#: Where src/ builds a renderer or a tag camera by name, and why none is a
#: step in a served process after its warm-up (#713's tail).
BUILDS_A_RENDERER = {
  ("humanoid/body.py", "_detector"): "built at boot",
  ("humanoid/places.py", "_place_detector"): "built at boot",
  ("perception/tags.py", "__init__"): "a tag camera's, built by those",
  ("perception/tags.py", "_renderer_for"): "the one every tag camera shares",
  ("viz.py", "rebind"): "a video's, never served",
  ("viz.py", "_make_inset"): "a video's, never served",
  ("evaluation/practice.py", "head_picture"): "practice's, never served",
}


def test_every_renderer_a_served_process_builds_is_built_at_boot():
  """...and one added later: a renderer built at a first look is a step the
  memory alarm can read as a runaway, so every call in src/ that builds a
  renderer or a tag camera by name is one of these, and each getter built
  at boot is one `HumanoidBody.build_cameras` calls; a new one is built
  there as well, or is one no served process builds."""
  import ast
  src = _SERVE.parent.parent / "src" / "pluggybot"
  names = {"TagDetector", "Renderer", "_renderer_for"}

  def called(node):
    return {getattr(n.func, "id", None) or getattr(n.func, "attr", None)
            for n in ast.walk(node) if isinstance(n, ast.Call)}

  sites = set()
  for path in src.rglob("*.py"):
    text = path.read_text()
    if not any(name + "(" in text for name in names):
      continue
    for fn in ast.walk(ast.parse(text)):
      if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and names & called(fn):
        sites.add((path.relative_to(src).as_posix(), fn.name))
  assert sites == set(BUILDS_A_RENDERER)
  body = ast.parse((src / "humanoid" / "body.py").read_text())
  (build,) = [fn for cls in body.body
              if isinstance(cls, ast.ClassDef) and cls.name == "HumanoidBody"
              for fn in cls.body
              if isinstance(fn, ast.FunctionDef) and fn.name == "build_cameras"]
  assert {fn for (_, fn), why in BUILDS_A_RENDERER.items()
          if why == "built at boot"} <= called(build)


def _report(r, capsys, **kw):
  serve = _load_serve()
  life = types.SimpleNamespace(mode=None, paused_s=0.0)
  pub = types.SimpleNamespace(frames_sent=1, frames_dropped=0, connections=1,
                              last_error=None)
  serve.report(r, kw.pop("wall", 100.0), life, pub, None, **kw)
  return capsys.readouterr().out


_RESULT = {"state": "DONE", "charge_cycles": 0, "sim_time": 100.0, "verdicts": [],
           "points": 0, "earned": 0}

_OVERSEER = {"llmCalls": 40, "fallbacks": 0, "budgetLeft": 1, "callsPerHour": 60,
             "cacheHitRate": 0.5, "model": "m", "backend": "huggingface",
             "usd": 0.02873, "errors": []}


def test_a_carried_on_run_reports_its_own_real_time_multiple(capsys):
  """Since #345 the clock carries on across a restart, and the summary
  divided the WHOLE clock by one process's wall time: the deployed log read
  "7287.6 s / 3840.0 s (1.90x real time)" for a run that fell behind."""
  out = _report(dict(_RESULT, errands=[], sim_time=7287.6), capsys,
                wall=3840.0, t0=3674.7)
  assert "3612.9 s / 3840.0 s  (0.94x real time)" in out
  assert "carried on from 3674.7 s" in out
  fresh = _report(dict(_RESULT, errands=[]), capsys)
  assert "100.0 s / 100.0 s  (1.00x real time)\n" in fresh


def test_a_carried_on_run_prices_its_own_sim_hours(capsys):
  """The same mistake one line up: the spend is this process's and the
  clock is the world's, so the deployed log read "$0.0142 per sim-hour" for
  a run that spent $0.0287 in one sim-hour of its own."""
  out = _report(dict(_RESULT, errands=[], sim_time=7287.6, overseer=_OVERSEER),
                capsys, wall=3840.0, t0=3674.7)
  assert "$0.0286 per sim-hour" in out


def test_a_run_with_errands_reports_its_mind_and_its_clock(capsys):
  """Issue #603: the errand lines' word took the name of this process's
  share of the clock, `ran` (#579's review), so after any errand the
  overseer's line compared that word with 0 and raised. On the box that was
  every hourly end: the pair's second robot's summary never printed, and
  #349's exit line read the TypeError, never "the run ended"."""
  errands = [{"errand": "procedure", "procedure": {"ok": True}},
             {"errand": "procedure", "procedure": {"ok": False}}]
  out = _report(dict(_RESULT, errands=errands, sim_time=7287.6,
                     overseer=_OVERSEER), capsys, wall=3840.0, t0=3674.7)
  assert "errand procedure           : ran\n" in out
  assert "errand procedure           : cut short\n" in out
  assert "$0.0286 per sim-hour" in out
  assert "3612.9 s / 3840.0 s  (0.94x real time)" in out


def test_a_runs_end_counts_every_refused_call_by_its_status(capsys):
  """Issue #790: a run's end printed the last five errors of any kind, so
  11-29's eight run ends kept 47 of 99 refusals' statuses. It says them
  all, by status (`refusals`), beside the sample, and -- #790's review: the
  run's `decisions[]` is saved nowhere on the box -- the names of the
  headers they carried (`refusalHeaders`); a run with none says nothing of
  them."""
  out = _report(dict(_RESULT, errands=[], overseer=dict(
    _OVERSEER, refusals={"503": 2, "429": 47},
    refusalHeaders=["retry-after", "x-inference-provider"])), capsys)
  assert "overseer refused       : 429 x47\noverseer refused       : 503 x2\n" in out
  assert "overseer refusal heads : retry-after, x-inference-provider\n" in out
  assert "overseer refus" not in _report(dict(_RESULT, errands=[], overseer=_OVERSEER), capsys)


def test_a_deploys_signal_is_the_exit_lines_reason(monkeypatch, tmp_path, capsys):
  """Issue #349: a deploy's SIGTERM ends the run the way the hourly
  ceiling does, and the exit line is what tells the two apart."""
  import signal

  serve = _load_serve()
  before = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}

  class _Deployed(_FakeLife):
    def run(self, *a, **kw):
      signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
      return super().run(*a, **kw)

  monkeypatch.setattr(serve, "HubLifecycle",
                      lambda model, data, **kw: _Deployed(model, data, **kw))
  monkeypatch.setattr(serve, "WsPublisher", _FakePublisher)
  monkeypatch.setattr(sys, "argv", ["serve.py", "--free-run", "--world-state",
                                    str(tmp_path / "w.npz")])
  try:
    serve.main()
  finally:
    for sig, h in before.items():
      signal.signal(sig, h)
  assert "vitals: exiting -- stopped by SIGTERM" in capsys.readouterr().out


def test_a_stop_that_stopped_waiting_for_a_hand_says_so_after_the_exit_lines_words(
    monkeypatch, tmp_path, capsys):
  """#804: a deploy's SIGTERM with a hand out waits `STOP_WAIT_S` at most
  (`continuation.Keeper`), and the exit line says how long and what it
  waited for -- after `stopped by SIGTERM`, the words a reading of a run's
  end keys on."""
  import signal

  from pluggybot import continuation
  from pluggybot.tick import MissionAborted
  serve = _load_serve()
  before = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}

  class _Held(_FakeLife):
    def run(self, *a, **kw):
      keeper = self.body.last_hooks[-1].__self__
      now = [0.0]
      keeper.clock = lambda: now[0]
      self.body.working = True
      signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
      keeper.step_hook()                           # waiting
      self.data.time += continuation.PART_WAY_LEFT_S
      now[0] = continuation.STOP_WAIT_S
      with pytest.raises(MissionAborted):
        keeper.step_hook()
      return super().run(*a, **kw)

  monkeypatch.setattr(serve, "HubLifecycle",
                      lambda model, data, **kw: _Held(model, data, **kw))
  monkeypatch.setattr(serve, "WsPublisher", _FakePublisher)
  monkeypatch.setattr(sys, "argv", ["serve.py", "--free-run", "--world-state",
                                    str(tmp_path / "w.npz")])
  try:
    serve.main()
  finally:
    for sig, h in before.items():
      signal.signal(sig, h)
  out = capsys.readouterr().out
  assert ("world state: SIGTERM -- stopping at the next step with no living body "
          "mid-move, after 0.1 s and within 5 s (8.5 s while a plug is in a hand, "
          "then unsaved)\n") in out
  assert "world state: SIGTERM -- stopping after 5.0 s mid-move (pluggybot: a hand out)\n" in out
  assert ("vitals: exiting -- stopped by SIGTERM after 5.0 s mid-move "
          "(pluggybot: a hand out); rss ") in out


def test_flush_waits_for_the_queue_to_leave_and_gives_up_on_the_bound(mini_model):
  """`flush()` is what a crash message rides out on: True once the sink
  has it, False -- inside the bound, not never -- when nobody is listening."""
  from pluggybot.telemetry.protocol import crash_message
  sink = Sink()
  pub, _, data = _publishing(mini_model, sink)
  try:
    assert sink.wait_live()
    try:
      raise ValueError("boom")
    except ValueError as e:
      msg = crash_message(e, t=float(data.time))
    pub.message(msg)
    assert pub.flush(timeout=5.0), "queued and connected, so it must go"
    assert pub.events_sent >= pub.events_queued
    got = [m for s in sink.sessions for m in s if m.get("type") == "crash"]
    assert got and got[0]["error"] == "ValueError: boom"
    assert got[0]["where"].endswith(" in test_flush_waits_for_the_queue_to_leave_and_gives_up_on_the_bound")
  finally:
    pub.close()
    sink.stop()
  # nobody listening: the bound, not a hang
  dead = WsPublisher(mini_model, data, "ws://localhost:1", hz=20.0)
  try:
    dead.message({"type": "crash", "t": 0.0})
    t0 = time.monotonic()
    assert dead.flush(timeout=0.5) is False
    assert time.monotonic() - t0 < 2.0
  finally:
    dead.close()


def test_serve_advertises_accepts_per_kind(monkeypatch):
  """The `accepts` split (issue #30): a scripted world hears what CODE
  handles -- a rating settles a ledger row, a reset moves a module -- while
  a visitor's message still needs an overseer to read it. Advertising
  the full vocabulary without one would promise conversations that never
  start; advertising nothing would hide the admin's only recovery for a
  dropped tool."""
  from pluggybot.telemetry.protocol import CODE_HANDLED_TYPES
  life, pub, _ = _serve_wiring(monkeypatch, ["--free-run"])
  assert tuple(pub.init_kwargs["accepts"]) == CODE_HANDLED_TYPES
  # ...and the inbox is attached regardless, so those kinds actually land.
  inbox = life.init_kwargs["inbox"]
  assert inbox is not None and pub.on_inbound == [inbox.offer]
  # ...and the website's word on its renderer goes with the link (#357).
  assert pub.on_disconnect == [inbox.forget_renderer]


def test_serve_names_the_robot_in_both_artifacts(monkeypatch, tmp_path):
  """--robot-name is this instance's IDENTITY on the wire (issue #39), and
  `serve.py --record` writes a recording of the SAME run it streams -- so
  the name must reach the publisher AND the recorder, or a replay of a
  stream would disagree with the stream about who was flying."""
  serve = _load_serve()
  seen: dict = {}
  pub_kw: dict = {}
  real_recorder = serve.TelemetryRecorder

  def recorder_factory(model, data, path, **kw):
    seen.update(kw)
    return real_recorder(model, data, path, **kw)

  def pub_factory(model, data, endpoint, **kw):
    pub_kw.update(kw)
    return _FakePublisher(model, data, endpoint, **kw)

  monkeypatch.setattr(serve, "HubLifecycle",
                      lambda model, data, **kw: _FakeLife(model, data, **kw))
  monkeypatch.setattr(serve, "WsPublisher", pub_factory)
  monkeypatch.setattr(serve, "TelemetryRecorder", recorder_factory)
  monkeypatch.setattr(sys, "argv",
                      ["serve.py", "--free-run", "--robot-name", "Luca",
                       "--record", str(tmp_path / "out.jsonl.gz")])
  serve.main()
  assert pub_kw["robot_name"] == "Luca"
  assert seen["robot_name"] == "Luca"
  # ...and without the flag the wiring passes None through untouched:
  # resolution (env, then 'Pluggy') is the FrameBuilder's alone, so both
  # sinks of one run cannot resolve differently.
  _, pub, _ = _serve_wiring(monkeypatch, ["--free-run"])
  assert pub.init_kwargs["robot_name"] is None

def test_serve_hands_the_operator_switch_to_the_lifecycle_and_the_wire(
    monkeypatch, tmp_path):
  """The switch has to reach three places or it is decoration (issue #37):
  the lifecycle (which stops stepping), the publisher (whose heartbeat is the
  only thing a paused world sends) and the pacer (or the pause becomes a
  sprint)."""
  path = tmp_path / "mode.json"
  path.write_text(json.dumps({"mode": "scripted"}))
  life, pub, _ = _serve_wiring(monkeypatch, [
    "--world", "home", "--rate", "1.0", "--mode-file", str(path)])
  switch = life.init_kwargs["mode"]
  assert switch is not None and switch.mode == "scripted"
  assert pub.init_kwargs["mode"] is switch
  # attach_mode_stream ran: a pause has something to beat with, and a resume
  # has something to resync.
  assert life.pause_hooks and life.resume_hooks


def test_a_served_wake_tells_the_site_the_robot_hears_messages_again(
    monkeypatch, tmp_path):
  """rooftop-media-2026 #518, the wiring: a run whose link opened while
  paused (the schedule's night) told the site it heard no `message` until
  its next connect. The served `mode` message says what the run was built
  to hear as the switch leaves it -- both of serve's wirings, the pair's
  being the one deployed."""
  import ast

  import gzip

  path = tmp_path / "mode.json"
  path.write_text(json.dumps({"mode": "paused"}))
  record = tmp_path / "out.jsonl.gz"
  life, pub, _ = _serve_wiring(monkeypatch, [
    "--world", "home", "--free-run", "--overseer", "--mode-file", str(path),
    "--record", str(record)])
  path.write_text(json.dumps({"mode": "llm"}))
  life.init_kwargs["mode"].poll(force=True)
  woke = [m for m in pub.messages if m.get("type") == "mode"][-1]
  assert woke["mode"] == "llm" and "message" in woke["accepts"]
  # ...and a recording of the stream names what the run hears from its
  # header on, as the stream does, or its `mode` lines widen past a header
  # that named nothing (found in review)
  with gzip.open(record, "rt") as f:
    header = json.loads(f.readline())
  assert header["type"] == "header" and "rating" in header["accepts"]
  assert "message" not in header["accepts"], "opened while paused"
  calls = [node for node in ast.walk(ast.parse(_SERVE.read_text()))
           if isinstance(node, ast.Call)
           and getattr(node.func, "id", None) == "attach_mode_stream"]
  assert len(calls) == 2, "the single robot's wiring and the pair's"
  assert all("accepts" in {k.arg for k in call.keywords} for call in calls)


def test_serve_shows_no_wallet_on_a_world_that_cannot_spend(monkeypatch):
  """ABSENT and ZERO are different claims (0.12.0). Without an escalation
  model there is nothing to spend, so the block is not attached at all --
  a `spend` of zeroes would tell the site to render a wallet the robot does
  not have."""
  _, pub, _ = _serve_wiring(monkeypatch, ["--world", "home", "--free-run"])
  assert pub.init_kwargs["spend"] is None


def test_the_served_world_says_which_build_it_is(monkeypatch):
  """The observatory's whole premise (issue #132; Evaluation.md §5).

  ⚠ It is the deployed world that needs this, so it is `serve.py` that
  supplies it -- and the run's OWN parameters, not the world's defaults: a
  `--pack hosting` day and a demo-cell day are two regimes, and reading the
  pack off `world_config` would have described them identically.
  """
  life, pub, _ = _serve_wiring(monkeypatch, ["--world", "home", "--free-run",
                                             "--pack", "hosting",
                                             "--reserve-wh", "1.25"])
  identity = pub.init_kwargs["build"]
  assert identity["commit"] and identity["commit"] != "unknown"
  assert identity["packWh"] == life.init_kwargs["battery_wh"]
  assert identity["reserveWh"] == 1.25
  assert set(identity["dataHashes"]) >= {"rewards", "cadence", "energy",
                                         "metabolism", "world"}
  # No overseer: the arm is the null model and the mind fields are absent
  # rather than filled in with a default nothing is running.
  assert identity["arm"] == "scripted"
  assert (identity["model"], identity["backend"],
          identity["deadlineS"]) == (None, None, None)


def test_a_served_robot_stands_itself_up_and_an_unserved_one_does_not(monkeypatch):
  """Issue #143. Serve-ON, off everywhere else, and the asymmetry is the
  point: a deployed world runs continuously and its robot dies most days,
  while a lifecycle nobody configured waits for a person, as every world
  did before."""
  import inspect

  from pluggybot import lifecycle as lc

  life, _, _ = _serve_wiring(monkeypatch, ["--world", "home", "--free-run"])
  assert life.init_kwargs["restart_after_s"] == lc.RESTART_AFTER_S == 300.0
  # ...and it is a PARAMETER: a deployment can tune it, and 0 turns it off
  # and leaves the robot waiting for a person.
  life, _, _ = _serve_wiring(monkeypatch, ["--world", "home", "--free-run",
                                           "--restart-after", "60"])
  assert life.init_kwargs["restart_after_s"] == 60.0
  life, _, _ = _serve_wiring(monkeypatch, ["--world", "home", "--free-run",
                                           "--restart-after", "0"])
  assert life.init_kwargs["restart_after_s"] is None
  default = inspect.signature(lc.HubLifecycle).parameters["restart_after_s"].default
  assert default is None


def test_the_served_arm_and_the_flown_arm_are_one_definition(monkeypatch):
  """Issue #142's shape rule: one definition with two importers. For every
  built arm, what the SERVED world wires up is `arm_flags`' own answer,
  field by field. A second definition written to match would pass today and
  drift the first time one of them learns about a flag.
  """
  from pluggybot.evaluation.arms import BUILT_ARMS, arm_flags
  from pluggybot.mind import overseer as overseer_mod

  monkeypatch.setenv(overseer_mod.MODEL_ENV, "Qwen/Qwen3-4B-Instruct-2507")
  assert BUILT_ARMS == ("scripted", "autonomous")
  for arm in BUILT_ARMS:
    flags = arm_flags(arm)
    life, pub, _ = _serve_wiring(monkeypatch, ["--world", "home", "--free-run",
                                               "--arm", arm])
    boss = life.init_kwargs["overseer"]
    # ...and whether there is a mind is the whole of what the RAILS read
    # (`HubLifecycle.autonomous`): nothing else is handed to the lifecycle.
    assert (boss is not None) is flags["overseer"], arm
    assert "autonomous" not in life.init_kwargs
    if boss is not None:
      # ...and the two an arm means to the MIND: the map it starts with,
      # and whether the robot may see its own survival clock.
      assert boss.origin == flags["origin"], arm
      assert boss.show_survival is flags.get("show_survival", True), arm
    assert pub.init_kwargs["build"]["arm"] == arm


def test_a_served_autonomous_world_says_so_in_its_header(monkeypatch):
  """The acceptance case (issue #142): fly it, and read the identity a
  consumer actually gets. Before this the header could not say `autonomous`
  about any served world, whatever it was told."""
  from pluggybot.evaluation.arms import DEFAULT_RUNG
  from pluggybot.mind import overseer as overseer_mod

  monkeypatch.setenv(overseer_mod.MODEL_ENV, "Qwen/Qwen3-4B-Instruct-2507")
  life, pub, _ = _serve_wiring(monkeypatch, ["--world", "home", "--free-run",
                                             "--arm", "autonomous"])
  identity = pub.init_kwargs["build"]
  assert identity["arm"] == "autonomous"
  assert life.init_kwargs["overseer"] is not None
  # An unnamed rung is A0, the null -- recorded rather than inferred, since
  # A0 and A1 differ by what the robot is shown.
  assert identity["rung"] == DEFAULT_RUNG
  assert life.init_kwargs["overseer"].show_survival is False
  # ...and A1 is the same arm with the survival clock put back, which is the
  # whole of the difference.
  life, pub, _ = _serve_wiring(monkeypatch, ["--world", "home", "--free-run",
                                             "--arm", "autonomous",
                                             "--rung", "A1"])
  assert pub.init_kwargs["build"]["rung"] == "A1"
  assert life.init_kwargs["overseer"].show_survival is True


def test_a_rung_is_absent_where_there_is_no_ladder(monkeypatch):
  """The one place the `build` block departs from `model`/`backend`, which
  are null on an arm with no mind. "Which mind" is a question every arm
  answers; "which rung" is not one `scripted` has an answer to, and a
  `"rung": null` beside `"arm": "scripted"` invites a reader to look for a
  ladder that is not there."""
  _, pub, _ = _serve_wiring(monkeypatch, ["--world", "home", "--free-run",
                                          "--arm", "scripted"])
  assert "rung" not in pub.init_kwargs["build"]
  _, pub, _ = _serve_wiring(monkeypatch, ["--world", "home", "--free-run"])
  assert "rung" not in pub.init_kwargs["build"]


def test_the_arm_comes_from_the_environment_too(monkeypatch):
  """The image takes ENVIRONMENT, never flags (docs/Webserver.md): a
  deployment configures the sim with `environment:` alone."""
  from pluggybot.evaluation.arms import ARM_ENV, RUNG_ENV
  from pluggybot.mind import overseer as overseer_mod

  monkeypatch.setenv(overseer_mod.MODEL_ENV, "Qwen/Qwen3-4B-Instruct-2507")
  monkeypatch.setenv(ARM_ENV, "autonomous")
  monkeypatch.setenv(RUNG_ENV, "A1")
  life, pub, _ = _serve_wiring(monkeypatch, ["--world", "home", "--free-run"])
  assert pub.init_kwargs["build"]["arm"] == "autonomous"
  assert pub.init_kwargs["build"]["rung"] == "A1"
  assert life.init_kwargs["overseer"] is not None


def test_an_unnamed_arm_is_what_the_overseer_flag_says(monkeypatch):
  """Issue #142's regression arm, as #427 leaves it: with no `--arm`, the
  overseer flag (or $PLUGGY_OVERSEER) still decides whether there is a mind
  -- and a mind is THE mind, `autonomous` on its defaults, so the header
  names the rung and the origin it ran (A0, `none`) rather than leaving them
  out. Shown to fail by building the unnamed mind on `build()`'s defaults,
  which show the survival clock under a header that names no rung."""
  from pluggybot.mind import overseer as overseer_mod

  monkeypatch.setenv(overseer_mod.MODEL_ENV, "Qwen/Qwen3-4B-Instruct-2507")
  monkeypatch.delenv(overseer_mod.ENABLE_ENV, raising=False)
  life, pub, _ = _serve_wiring(monkeypatch, ["--world", "home", "--free-run"])
  assert life.init_kwargs["overseer"] is None
  assert pub.init_kwargs["build"]["arm"] == "scripted"
  for argv, env in ((["--overseer"], None), ([], "1")):
    if env:
      monkeypatch.setenv(overseer_mod.ENABLE_ENV, env)
    life, pub, _ = _serve_wiring(monkeypatch, ["--world", "home", "--free-run", *argv])
    boss = life.init_kwargs["overseer"]
    assert boss is not None and boss.show_survival is False, argv
    assert boss.event_map is None, "origin `none`: no map"
    assert pub.init_kwargs["build"]["arm"] == "autonomous"
    assert pub.init_kwargs["build"]["rung"] == "A0"
  # ...and a NAMED arm outranks $PLUGGY_OVERSEER: `scripted` turns the mind
  # off rather than being refused as a contradiction of the environment.
  life, pub, _ = _serve_wiring(monkeypatch, ["--world", "home", "--free-run",
                                             "--arm", "scripted"])
  assert life.init_kwargs["overseer"] is None
  assert pub.init_kwargs["build"]["arm"] == "scripted"


@pytest.mark.parametrize("argv, complaint", [
  # A mind and an arm with no mind: two different worlds asked for at once.
  (["--overseer", "--arm", "scripted"], "contradicts"),
  # A rung on an arm with no ladder does NOTHING, and somebody who typed it
  # believes they changed what the robot can see.
  (["--arm", "scripted", "--rung", "A1"], "no ladder"),
  (["--rung", "A0"], "autonomous"),
  # ...and the retired control is not an arm at all (issue #427).
  (["--arm", "guarded"], "invalid choice"),
])
def test_an_arm_that_cannot_be_flown_is_refused_rather_than_resolved(
    monkeypatch, capsys, argv, complaint):
  """A record claiming an arm that was not flown is the worst kind of
  result, and the deployed header is a record with a bigger audience.

  The complaint is asserted, not just the exit: argparse exits 2 for a
  misspelled flag too, so a bare `raises(SystemExit)` here would pass
  whatever the reason."""
  serve = _load_serve()
  monkeypatch.setattr(sys, "argv", ["serve.py", "--free-run", *argv])
  with pytest.raises(SystemExit):
    serve.main()
  assert complaint in capsys.readouterr().err


def test_a_retired_arm_named_in_the_environment_is_refused(monkeypatch, capsys):
  """`$PLUGGY_ARM=guarded` reaches `arm_flags` past argparse's choices (a
  default is never checked against them), and is refused there by name
  rather than flown as something else: a stream claiming an arm nobody flew
  is the failure `evaluation/arms.py` exists to prevent."""
  from pluggybot.evaluation.arms import ARM_ENV
  monkeypatch.setenv(ARM_ENV, "guarded")
  serve = _load_serve()
  monkeypatch.setattr(sys, "argv", ["serve.py", "--free-run"])
  with pytest.raises(SystemExit):
    serve.main()
  assert "'guarded' is not built" in capsys.readouterr().err


@pytest.fixture
def _no_stack_env(monkeypatch):
  """Neither of the served stack's variables (#837) leaks in from outside."""
  serve = _load_serve()
  monkeypatch.delenv(serve.SENSORS_ENV, raising=False)
  monkeypatch.delenv(serve.HEAD_ENV, raising=False)
  monkeypatch.delenv(serve.D435_ENV, raising=False)


def test_the_stack_named_is_the_stack_built_and_unnamed_is_the_lidars(_no_stack_env):
  """`stack_for` (#837): none named is the LIDAR's stack on the LIDAR's
  head; either one naming the cameras alone is the whole camera stack -- a
  head with no LIDAR flies on its cameras, as `build_pair` flies it, and the
  cameras' senses wear their own head; their mix with the LIDAR's head, an
  instrument's, is had only by naming both."""
  serve = _load_serve()
  assert serve.stack_for(None, None) == ("lidar", "lidar")
  assert serve.stack_for(None, "cameras") == ("cameras", "cameras")
  assert serve.stack_for("cameras", None) == ("cameras", "cameras")
  assert serve.stack_for("cameras", "lidar") == ("cameras", "lidar")
  assert serve.stack_for("cameras", "cameras") == ("cameras", "cameras")
  assert serve.stack_for("lidar", "lidar") == ("lidar", "lidar")


@pytest.mark.parametrize("argv, env, complaint", [
  # A camera head has no LIDAR: two different robots asked for at once,
  # by flags or by the environment alike.
  (["--head", "cameras", "--sensors", "lidar"], {}, "--sensors lidar contradicts --head cameras"),
  ([], {"PLUGGY_SENSORS": "lidar", "PLUGGY_HEAD": "cameras"},
   "--sensors lidar contradicts --head cameras"),
  (["--head", "cameras"], {"PLUGGY_SENSORS": "lidar"}, "--sensors lidar contradicts --head cameras"),
  # ...and a name nobody built reaches past argparse's choices by a variable.
  ([], {"PLUGGY_HEAD": "eyes"}, "--head 'eyes' is not built"),
  ([], {"PLUGGY_SENSORS": "sonar"}, "--sensors 'sonar' is not built"),
  (["--sensors", "sonar"], {}, "invalid choice"),
  # ...and a depth error no release is judged at: an instrument's preset, by
  # flag or by its variable, and the datasheet's on the LIDAR's senses
  (["--head", "cameras", "--d435", "untold"], {}, "invalid choice"),
  (["--head", "cameras"], {"PLUGGY_D435": "bias+"}, "--d435 'bias+' is not served"),
  ([], {"PLUGGY_D435": "datasheet"}, "--d435 datasheet is for the cameras' senses"),
])
def test_a_stack_that_cannot_be_flown_is_refused_with_a_sentence(
    monkeypatch, capsys, _no_stack_env, argv, env, complaint):
  """#837: refused at start, before any world is built, never resolved into
  something nobody asked for -- the arms' rule (above) for the senses and
  the head."""
  for k, v in env.items():
    monkeypatch.setenv(k, v)
  serve = _load_serve()
  monkeypatch.setattr(sys, "argv", ["serve.py", "--free-run", *argv])
  with pytest.raises(SystemExit):
    serve.main()
  assert complaint in capsys.readouterr().err


def test_the_served_stack_is_said_where_it_is_not_the_lidars_and_nowhere_else(
    monkeypatch, capsys, _no_stack_env):
  """#837: unset, the builders are handed nothing new and the header and the
  `build:` line are today's; named, the lifecycle gets the senses, the world
  the head, and the header and the line say what was BUILT -- `sensors` and
  `head` each absent under the LIDAR's, as `rung` is with no ladder -- and
  the stream names the scene of the head the robot wears."""
  from pluggybot.humanoid.model import head_of
  life, pub, model = _serve_wiring(monkeypatch, ["--world", "home", "--free-run"])
  assert "body_kw" not in life.init_kwargs and head_of(model) == "lidar"
  assert "sensors" not in pub.init_kwargs["build"] and "head" not in pub.init_kwargs["build"]
  assert pub.init_kwargs["model_name"] == "home_humanoid"
  line = next(s for s in capsys.readouterr().out.splitlines() if s.startswith("build:"))
  assert "senses" not in line and "head" not in line
  # ...the cameras' senses on the LIDAR's head, both said: its world and its scene today's
  life, pub, model = _serve_wiring(monkeypatch, ["--world", "home", "--free-run",
                                                 "--sensors", "cameras", "--head", "lidar"])
  assert life.init_kwargs["body_kw"] == {"sensors": "cameras"} and head_of(model) == "lidar"
  assert pub.init_kwargs["build"]["sensors"] == "cameras" and "head" not in pub.init_kwargs["build"]
  assert pub.init_kwargs["model_name"] == "home_humanoid"
  line = next(s for s in capsys.readouterr().out.splitlines() if s.startswith("build:"))
  assert line.endswith(" / senses cameras")
  # ...and the camera stack, of which a compose file names the senses alone
  # (the head's line forgotten): the head comes with them
  monkeypatch.setenv("PLUGGY_SENSORS", "cameras")
  life, pub, model = _serve_wiring(monkeypatch, ["--world", "home", "--free-run"])
  assert life.init_kwargs["body_kw"] == {"sensors": "cameras"} and head_of(model) == "cameras"
  assert {k: pub.init_kwargs["build"].get(k) for k in ("sensors", "head")} == \
    {"sensors": "cameras", "head": "cameras"}
  assert pub.init_kwargs["model_name"] == "home_humanoid_cameras"
  line = next(s for s in capsys.readouterr().out.splitlines() if s.startswith("build:"))
  assert line.endswith(" / senses cameras / head cameras")


@pytest.mark.parametrize("name", ["datasheet", "datasheet-"])
def test_the_served_pair_carries_the_depth_error_named_and_says_so(
    monkeypatch, tmp_path, capsys, _no_stack_env, name):
  """`$PLUGGY_D435` (#837): each robot of the REAL pair is built with its own
  unit of the preset named, and the header and the end of the `build:` line
  say the name; the part, named or unset, hands the builders nothing and says
  nothing (one robot: `_serve_wiring`)."""
  from pluggybot import pair as pair_mod
  from pluggybot.perception.depth import PRESETS
  for argv in ([], ["--d435", "part"]):
    life, pub, _ = _serve_wiring(monkeypatch, ["--world", "home", "--free-run",
                                               "--head", "cameras", *argv])
    assert life.init_kwargs["body_kw"] == {"sensors": "cameras"}
    assert "d435" not in pub.init_kwargs["build"]
    assert "depth error" not in capsys.readouterr().out
  serve = _load_serve()
  built: dict = {}

  def pub_factory(model, data, endpoint, **kw):
    built["pub"] = _FakePublisher(model, data, endpoint, **kw)
    return built["pub"]

  def fake_run_pair(lives, **kw):
    built["lives"] = lives
    for life in lives:
      life.body.close()
    return [{"state": "DONE", "charge_cycles": 0, "sim_time": 1.0, "errands": [],
             "boards": {}, "verdicts": [], "points": 0, "earned": 0} for _ in lives]

  monkeypatch.setattr(serve, "WsPublisher", pub_factory)
  monkeypatch.setattr(pair_mod, "run_pair", fake_run_pair)
  monkeypatch.setenv("PLUGGY_D435", name)
  monkeypatch.setattr(sys, "argv", ["serve.py", "--pair", "--world", "home", "--free-run",
                                    "--head", "cameras", "--thoughts", str(tmp_path / "t"),
                                    "--ledger", str(tmp_path / "l.json"), "--max-sim-time", "5"])
  serve.main()
  units = PRESETS[name]
  assert [life.body.mission.depth.unit for life in built["lives"]] == [units.first, units.second]
  assert units.first.bias_k == -units.second.bias_k != 0.0
  assert built["pub"].init_kwargs["build"]["d435"] == name
  line = next(s for s in capsys.readouterr().out.splitlines() if s.startswith("build:"))
  assert line.endswith(f" / senses cameras / head cameras / depth error {name}")


def test_the_served_pair_wears_the_head_named_and_says_so(monkeypatch, tmp_path, capsys,
                                                         _no_stack_env):
  """#837, the pair: `build_pair` is handed the head and the senses (nothing
  new under the LIDAR's), both robots are BUILT so, and the header, the
  `build:` line and the scene's name say it. The real `build_pair`, the
  publisher faked and the flight stubbed, as the pair's wiring test above."""
  from pluggybot import pair as pair_mod
  from pluggybot.humanoid.model import head_of
  serve = _load_serve()
  built: dict = {}
  real_build = pair_mod.build_pair

  def spy_build(*a, **kw):
    built["kw"] = kw
    return real_build(*a, **kw)

  def pub_factory(model, data, endpoint, **kw):
    built["pub"] = _FakePublisher(model, data, endpoint, **kw)
    return built["pub"]

  def fake_run_pair(lives, **kw):
    built["lives"] = lives
    for life in lives:
      life.body.close()
    return [{"state": "DONE", "charge_cycles": 0, "sim_time": 1.0, "errands": [],
             "boards": {}, "verdicts": [], "points": 0, "earned": 0} for _ in lives]

  monkeypatch.setattr(serve, "WsPublisher", pub_factory)
  monkeypatch.setattr(pair_mod, "build_pair", spy_build)
  monkeypatch.setattr(pair_mod, "run_pair", fake_run_pair)
  for extra, head, said in (([], "lidar", ""), (["--head", "cameras"], "cameras",
                                                 " / senses cameras / head cameras")):
    monkeypatch.setattr(sys, "argv", ["serve.py", "--pair", "--world", "home", "--free-run",
                                      "--thoughts", str(tmp_path / head / "t"),
                                      "--ledger", str(tmp_path / head / "l.json"),
                                      "--max-sim-time", "5", *extra])
    serve.main()
    build = built["pub"].init_kwargs["build"]
    line = next(s for s in capsys.readouterr().out.splitlines() if s.startswith("build:"))
    if head == "lidar":
      assert "head" not in built["kw"] and "body_kw" not in built["kw"]
      assert "sensors" not in build and "head" not in build
      assert built["pub"].init_kwargs["model_name"] == "home_humanoid_pair"
      assert "senses" not in line
    else:
      assert built["kw"]["head"] == "cameras" and built["kw"]["body_kw"] == {"sensors": "cameras"}
      assert (build["sensors"], build["head"]) == ("cameras", "cameras")
      assert built["pub"].init_kwargs["model_name"] == "home_humanoid_cameras_pair"
      assert line.endswith(said)
    for life in built["lives"]:
      assert life.body.sensors == ("lidar" if head == "lidar" else "cameras")
      assert head_of(life.model, life.body.handle.prefix) == head


def test_the_arm_and_the_mind_come_off_the_overseer_that_was_built(monkeypatch):
  """The arm a run flew should be SAID rather than assumed -- and which
  model, by which road, since the same id on the router and served locally
  are different regimes."""
  from pluggybot.mind import overseer as overseer_mod

  monkeypatch.setenv(overseer_mod.MODEL_ENV, "Qwen/Qwen3-4B-Instruct-2507")
  _, pub, _ = _serve_wiring(monkeypatch, ["--world", "home", "--free-run",
                                          "--overseer"])
  identity = pub.init_kwargs["build"]
  boss = pub.init_kwargs["steering"]
  assert boss is True
  assert identity["arm"] == "autonomous"
  assert identity["model"] == "Qwen/Qwen3-4B-Instruct-2507"
  assert identity["backend"] == "huggingface"
  assert identity["deadlineS"] == overseer_mod.CALL_TIMEOUT_S


def test_serve_pair_publishes_two_robots_from_one_loop_and_routes_reach_ins(
    monkeypatch, tmp_path):
  """`serve.py --pair` (issue #181): the REAL `build_pair` (two lifecycles on
  the two-robot model) with the publisher faked and the flight stubbed, so
  what is checked is the wiring: one publisher under the PAIR world's name
  carrying a `StreamRobot` for the second robot, every per-robot sink on
  both lifecycles, a narration line naming its robot, and a reach-in landing
  in the inbox of the robot it names -- or the primary's when it names
  none, which is what every single-robot client sends today."""
  import json
  from pluggybot import pair as pair_mod
  from pluggybot.robot import FIRST, SECOND
  serve = _load_serve()
  built: dict = {}

  def pub_factory(model, data, endpoint, **kw):
    built["pub"] = _FakePublisher(model, data, endpoint, **kw)
    return built["pub"]

  flown: dict = {}

  def fake_run_pair(lives, **kw):
    flown["lives"], flown["kw"] = lives, kw
    for life in lives:
      life.body.close()
    return [{"state": "DONE", "charge_cycles": 0, "sim_time": 1.0, "errands": [],
             "boards": {}, "verdicts": [], "points": 0, "earned": 0}
            for _ in lives]

  monkeypatch.setattr(serve, "WsPublisher", pub_factory)
  monkeypatch.setattr(pair_mod, "run_pair", fake_run_pair)
  monkeypatch.setattr(sys, "argv", [
    "serve.py", "--pair", "--world", "home", "--free-run", "--tasks",
    "--metabolism", "--robot-name", "Luca", "--robot-name-2", "Rowan",
    "--thoughts", str(tmp_path / "t"), "--ledger", str(tmp_path / "l.json"),
    "--max-sim-time", "5"])
  serve.main()

  pub = built["pub"]
  a, b = flown["lives"]
  assert flown["kw"]["max_sim_time"] == 5.0
  assert pub.init_kwargs["model_name"] == "home_humanoid_pair"
  assert pub.init_kwargs["robot_name"] == "Luca"
  (other,) = pub.init_kwargs["others"]
  assert (other.root, other.name) == (SECOND.root, "Rowan")
  assert other.metabolism is b.metabolism and other.thoughts is b.thoughts
  # (the humanoid's grid is its mission's map itself)
  assert other.grid is b.body.grid and other.status_fn == b.telemetry_status
  assert pub.init_kwargs["metabolism"] is a.metabolism
  assert pub.init_kwargs["ledger"] is a.ledger._ledger is b.ledger._ledger
  assert pub.init_kwargs["tasks"] is a.tasks is b.tasks
  assert a.mode is not None and b.mode is None, "one switch, on the primary"
  # Every per-robot sink on BOTH lifecycles, and a line says whose it is.
  for life in (a, b):
    assert pub.message in life.on_event and pub.message in life.visitor_hooks
    assert pub.message in life.thoughts.on_event
  b.say_hooks[0](1.0, "hello")
  assert pub.events[-1] == (1.0, "hello", SECOND.root)
  a.say_hooks[0](2.0, "hi")
  assert pub.events[-1] == (2.0, "hi", FIRST.root)
  # A reach-in lands in the inbox of the robot it names; none means primary.
  (route,) = pub.on_inbound
  route(json.dumps({"type": "reset_robot", "id": "r1", "robot": SECOND.root}))
  route(json.dumps({"type": "reset_robot", "id": "r2"}))
  route(json.dumps({"type": "reset_robot", "id": "r3", "robot": "nobody"}))
  route("not even json")
  assert [m.id for m in b.inbox.drain()] == ["r1"]
  assert [m.id for m in a.inbox.drain()] == ["r2", "r3"]
  # A word about the WORLD is both robots' (issue #357): one renderer
  # answers both, so the second must not be left thinking none can.
  route(json.dumps({"type": "renderer", "connected": True}))
  assert a.inbox.renderer is True and b.inbox.renderer is True
  for hook in pub.on_disconnect:                 # the link drops
    hook()
  assert a.inbox.renderer is None and b.inbox.renderer is None


def test_the_deployed_pair_flies_autonomous_from_nothing_and_the_header_says_so(
    monkeypatch, tmp_path):
  """The configuration the deployed world runs from issue #206 -- `--pair
  --arm autonomous --origin unseeded`, in the image's environment, the
  humanoid pair from #559's stage 4 (`PLUGGY_BODY`, as the site's compose
  names it) -- pinned before it is deployed rather than checked off
  `/observe` afterwards.

  Four claims, one per thing that could quietly be wrong: BOTH minds are
  `autonomous` (the rails off on each lifecycle, not the first alone); both
  start from an EMPTY event map, which is what `unseeded` means (`none`
  would be no map at all, and a map with rows in it would be `seeded`); the
  one header the pair publishes carries the arm and the origin, because a
  stream that claims an arm nobody flew is the failure `evaluation/arms.py`
  exists to prevent; and it says the body, the world the site draws."""
  from pluggybot import pair as pair_mod
  from pluggybot.mind import overseer as overseer_mod
  serve = _load_serve()
  root = tmp_path / "thoughts"
  monkeypatch.setenv(overseer_mod.MODEL_ENV, "Qwen/Qwen3-4B-Instruct-2507")
  monkeypatch.setenv("PLUGGY_THOUGHTS", str(root))
  monkeypatch.setenv("PLUGGY_BODY", "humanoid")
  built: dict = {}
  monkeypatch.setattr(serve, "WsPublisher",
                      lambda m, d, e, **kw: built.setdefault("pub", _FakePublisher(m, d, e, **kw)))
  flown: dict = {}

  def fake_run_pair(lives, **kw):
    flown["lives"] = lives
    for life in lives:
      life.body.close()
    return [{"state": "DONE", "charge_cycles": 0, "sim_time": 1.0, "errands": [],
             "boards": {}, "verdicts": [], "points": 0, "earned": 0}
            for _ in lives]

  monkeypatch.setattr(pair_mod, "run_pair", fake_run_pair)
  monkeypatch.setattr(sys, "argv", [
    "serve.py", "--pair", "--world", "home", "--pack", "hosting", "--free-run",
    "--arm", "autonomous", "--origin", "unseeded",
    "--thoughts", str(root),
    "--ledger", str(tmp_path / "l.json"), "--max-sim-time", "5"])
  serve.main()
  lives = flown["lives"]
  assert len(lives) == 2
  for life in lives:
    assert life.autonomous is True, f"{life.root}: the rails are on"
    boss = life.overseer
    assert boss.origin == "unseeded"
    assert boss.event_map is not None, f"{life.root}: `none`, not `unseeded`"
    assert len(boss.event_map) == 0, f"{life.root}: a seeded map"
  identity = built["pub"].init_kwargs["build"]
  assert identity["arm"] == "autonomous"
  assert identity["origin"] == "unseeded"
  assert identity["body"]["name"] == "humanoid"
  assert built["pub"].init_kwargs["model_name"] == "home_humanoid_pair"
  from pluggybot.humanoid.world import PACK_WH
  for life in lives:
    assert life.charger, f"{life.root}: nowhere to charge"
    assert life.battery.capacity_wh == PACK_WH, f"{life.root}: not the humanoid's pack"


def test_serve_pair_starts_in_the_images_environment_and_keeps_each_robots_documents(
    monkeypatch, tmp_path):
  """⚠ THE PRODUCTION IMAGE SETS $PLUGGY_THOUGHTS (one root) and its
  entrypoint passes it as a flag. `--pair` once refused the single-robot
  flags, which in production is a container in a restart loop; and merely
  skipping them would not have done, because `ThoughtFiles.open` falls back
  to the same environment -- both minds would have shared one memory.

  So: the environment and the flag exactly as the image has them, and the
  claim is that the pair STARTS, the first robot keeps the single-robot
  root (a volume that served one robot keeps that robot's memory), and the
  second robot's documents and store live under its own root."""
  from pluggybot import pair as pair_mod
  from pluggybot.robot import SECOND
  serve = _load_serve()
  root = tmp_path / "thoughts"
  monkeypatch.setenv("PLUGGY_THOUGHTS", str(root))
  built: dict = {}
  monkeypatch.setattr(serve, "WsPublisher",
                      lambda m, d, e, **kw: built.setdefault("pub", _FakePublisher(m, d, e, **kw)))
  flown: dict = {}

  def fake_run_pair(lives, **kw):
    flown["lives"] = lives
    for life in lives:
      life.body.close()
    return [{"state": "DONE", "charge_cycles": 0, "sim_time": 1.0, "errands": [],
             "boards": {}, "verdicts": [], "points": 0, "earned": 0}
            for _ in lives]

  monkeypatch.setattr(pair_mod, "run_pair", fake_run_pair)
  monkeypatch.setattr(sys, "argv", [
    "serve.py", "--pair", "--world", "home", "--free-run", "--overseer",
    "--thoughts", str(root),
    "--ledger", str(tmp_path / "l.json"), "--max-sim-time", "5"])
  serve.main()                                   # no SystemExit: it starts
  a, b = flown["lives"]
  assert a.thoughts.root == root, "the first robot keeps the single-robot root"
  assert b.thoughts.root == root / SECOND.root
  assert a.thoughts.records.path != b.thoughts.records.path, "two stores"
  assert a.thoughts.store.path("Goals.md") != b.thoughts.store.path("Goals.md")


def test_serve_keeps_the_world_and_a_signal_only_asks_it_to_stop(monkeypatch, tmp_path):
  """Issue #345. `--world-state` attaches a keeper to the seam and hands
  the run what there is to carry on from (nothing, the first time). A
  SIGTERM -- a deploy, `docker stop` -- only ASKS: a step boundary ends the
  day once it has read what is part-way (#804), and the day then saves; a
  second signal stops at once."""
  import signal

  from pluggybot import continuation
  from pluggybot.tick import MissionAborted
  before = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
  try:
    life, _, _ = _serve_wiring(monkeypatch, ["--world", "home",
                                             "--world-state", str(tmp_path / "w.npz")])
    assert life.continuing and life.run_kwargs["resume"] is None
    keeper = life.body.last_hooks[-1].__self__
    handler = signal.getsignal(signal.SIGTERM)
    handler(signal.SIGTERM, None)
    assert keeper.stop_requested == "SIGTERM"
    keeper.step_hook()                     # reading what is part-way
    life.data.time += continuation.PART_WAY_LEFT_S
    with pytest.raises(MissionAborted):
      keeper.step_hook()
    with pytest.raises(KeyboardInterrupt):
      handler(signal.SIGINT, None)
  finally:
    for sig, h in before.items():
      signal.signal(sig, h)


def test_a_paused_stop_mid_move_gives_back_the_count_it_was_restored_on(monkeypatch, tmp_path):
  """Issue #594. A run ends through the keeper's `finish`, handed the save
  it carried on from: a deploy's signal in a paused world with a hand out
  stops it at once, saves nothing, and gives back the restore `load`
  counted for this process. Ended by `save()`, as before, the world was
  written with the hand out; handed nothing, the count stood."""
  import signal

  import numpy as np

  from pluggybot import continuation
  from pluggybot.lifecycle import HUMANOID_HOME
  from pluggybot.tick import MissionAborted
  path = tmp_path / "w.npz"
  continuation.write(continuation.Snapshot(
    {"format": continuation.FORMAT, "world": HUMANOID_HOME, "resumes": 1,
     "physics": {"t": 5.0}}), path)
  switch = tmp_path / "mode.json"
  switch.write_text(json.dumps({"mode": "paused"}))

  class _PausedMidMove(_FakeLife):
    def run(self, *a, **kw):
      self.body.working = True                          # a hand out...
      signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
      with pytest.raises(MissionAborted):               # ...the keeper's step
        self.body.last_hooks[-1]()
      return super().run(*a, **kw)

  serve = _load_serve()
  built: dict = {}
  monkeypatch.setattr(serve, "HubLifecycle", lambda model, data, **kw: built.setdefault(
    "life", _PausedMidMove(model, data, **kw)))
  monkeypatch.setattr(serve, "WsPublisher", _FakePublisher)
  monkeypatch.setattr(sys, "argv", ["serve.py", "--free-run", "--world", "home",
                                    "--world-state", str(path), "--mode-file", str(switch)])
  before = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
  try:
    serve.main()
  finally:
    for sig, h in before.items():
      signal.signal(sig, h)
  assert built["life"].run_kwargs["resume"].meta["resumes"] == 2, "carried on, counted"
  with np.load(path) as npz:
    assert json.loads(str(npz["meta"]))["resumes"] == 1


def test_a_paused_stop_mid_move_gives_back_a_start_overs_count(monkeypatch, tmp_path):
  """...and a start-over's (#594; #667's review): serve.py hands the keeper
  the count `load` wrote for the start-over it began, and a paused stop with
  a hand out gives it back, so the next start keeps the clock again. Handed
  nothing, the count stood."""
  import signal

  import numpy as np

  from pluggybot import continuation
  from pluggybot.lifecycle import HUMANOID_HOME
  from pluggybot.tick import MissionAborted
  path = tmp_path / "w.npz"
  continuation.write(continuation.Snapshot(
    {"format": continuation.FORMAT, "world": HUMANOID_HOME,
     "resumes": continuation.MAX_RESUMES, "physics": {"t": 5.0}}), path)
  switch = tmp_path / "mode.json"
  switch.write_text(json.dumps({"mode": "paused"}))

  class _PausedMidMove(_FakeLife):
    def run(self, *a, **kw):
      self.body.working = True                          # a hand out...
      signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
      with pytest.raises(MissionAborted):               # ...the keeper's step
        self.body.last_hooks[-1]()
      return super().run(*a, **kw)

  serve = _load_serve()
  built: dict = {}
  monkeypatch.setattr(serve, "HubLifecycle", lambda model, data, **kw: built.setdefault(
    "life", _PausedMidMove(model, data, **kw)))
  monkeypatch.setattr(serve, "WsPublisher", _FakePublisher)
  monkeypatch.setattr(sys, "argv", ["serve.py", "--free-run", "--world", "home",
                                    "--world-state", str(path), "--mode-file", str(switch)])
  before = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
  try:
    serve.main()
  finally:
    for sig, h in before.items():
      signal.signal(sig, h)
  assert built["life"].run_kwargs["start_over_t"] == 5.0, "started over, counted"
  with np.load(path) as npz:
    assert json.loads(str(npz["meta"]))["startOvers"] == {HUMANOID_HOME: 0}


@pytest.mark.parametrize("pair", [True, False], ids=["pair", "single"])
def test_a_refused_save_starts_the_served_world_over_on_its_clock(monkeypatch, tmp_path,
                                                                  capsys, pair):
  """#594's wiring, on both of serve.py's paths (the pair is the one served).
  A save refused but read hands the run its clock (`start_over_t`) and no
  world to put back, loads the board on it -- an offer standing keeps the
  deadline it was written with, where rebased to a 0 the world no longer
  begins at it lapsed at once, and its things dated where the start-over
  set them out -- builds the world on it, so an empty board is seeded on
  it and its things' set-outs are said on it (built at 0 and run on the
  clock, they were said at 0: #667's review), and reports the run's share
  of the clock from it. The console says the clock carried on."""
  import signal

  from pluggybot import continuation
  from pluggybot import pair as pair_mod
  from pluggybot.economy.tasks import TaskBoard
  from pluggybot.lifecycle import HUMANOID_HOME
  t0 = 2_375_322.0
  serve = _load_serve()
  pubs: list = []
  monkeypatch.setattr(serve, "WsPublisher", lambda *a, **kw: pubs.append(
    _FakePublisher(*a, **kw)) or pubs[-1])
  ended = {"state": "DONE", "charge_cycles": 0, "sim_time": t0 + 100.0, "errands": [],
           "boards": {}, "verdicts": [], "points": 0, "earned": 0}
  flown: dict = {}

  def fake_run_pair(lives, **kw):
    flown["board"], flown["kw"] = lives[0].tasks, kw
    flown["built_t"] = float(lives[0].data.time)      # nothing here has run it
    for life in lives:
      life.body.close()
    return [dict(ended) for _ in lives]

  class _StartedOver(_FakeLife):
    fundable_wh = 1e6

    def __init__(self, model, data, **kw):
      super().__init__(model, data, **kw)
      flown["built_t"] = float(data.time)

    def run(self, *a, **kw):
      super().run(*a, **kw)
      flown["board"], flown["kw"] = self.init_kwargs["tasks"], kw
      return dict(ended)

  monkeypatch.setattr(pair_mod, "run_pair", fake_run_pair)
  monkeypatch.setattr(serve, "HubLifecycle", lambda model, data, **kw: _StartedOver(model, data, **kw))

  def served(state, standing: bool):
    state.mkdir()
    continuation.write(continuation.Snapshot(
      {"format": continuation.FORMAT, "world": HUMANOID_HOME,
       "resumes": continuation.MAX_RESUMES, "physics": {"t": t0}}), state / "w.npz")
    task = (TaskBoard(state / "tasks.json").offer("open_drawer", "drawer", ttl=900.0,
                                                  t=t0 - 100.0)
            if standing else None)
    monkeypatch.setattr(sys, "argv", [
      "serve.py", *(["--pair"] if pair else []), "--world", "home", "--free-run",
      "--overseer", "--tasks", "--task-state", str(state / "tasks.json"),
      "--world-state", str(state / "w.npz"), "--thoughts", str(state / "t"),
      "--ledger", str(state / "l.json")])
    serve.main()
    assert flown["kw"]["resume"] is None and flown["kw"]["start_over_t"] == t0
    assert flown["built_t"] == t0, "the world built on the clock it begins at"
    return flown["board"], task

  before = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
  try:
    board, task = served(tmp_path / "standing", standing=True)
    assert board[task.id].deadline == t0 + 800.0, "as it was written"
    assert f"at t={t0:.0f}, when" in board[task.id].description, "...set out at it"
    board, _ = served(tmp_path / "empty", standing=False)
  finally:
    for sig, h in before.items():
      signal.signal(sig, h)
  seeded = board.offered()
  assert seeded and all(t.created_t == t0 and t.deadline == t0 + 900.0 for t in seeded)
  if pair:                       # the single path's lifecycle is a stand-in
    said = [t for t, line, _ in getattr(pubs[-1], "events", []) if "is set out" in line]
    assert said and all(t == t0 for t in said), said
  out = capsys.readouterr().out
  assert "world state: starting from the start at t=2375322.0 s, the clock carried on" in out
  assert "sim / wall             : 100.0 s / " in out
