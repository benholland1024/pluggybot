# The sensors (`src/pluggybot/perception/`; Parts.md's table)

The rules for the LIDAR and the scan it lays, what a sensor's cast leaves out,
the depth camera and the near field, and the cameras and their renderer (#807;
the root `CLAUDE.md` says how this file loads, and holds the rule that what
feeds an estimate is the parts', never the sim's). What `measure` reads off the
depth picture (`box.py`, `depth.py`'s pictures) is `procedure/CLAUDE.md`'s; a
tag watched (`watch.py`) too.

## The LIDAR (`lidar.py`; `tests/test_lidar.py`)

- **The humanoid's LIDAR is a Livox Mid-360S, upside down in its head, and its
  map is laid from its points laid flat** (the head built round it is
  `humanoid/CLAUDE.md`'s, the grid's update `mapping/CLAUDE.md`'s) (#581;
  `perception/lidar.py`, `HumanoidSpec.lidar_z`, `model._head`,
  `HumanoidMission._scan`/`maps`, `tests/test_lidar.py`; Parts.md, "The LIDAR";
  SimNotes, "The 3D LIDAR on the head", "The band served" and "The sensor in
  the head"): a frame is 15 rings 4 deg apart, -52 to +4, 360 bearings each
  (Ben's call 3: 30 ran the served pair at 0.97-1.15x real time on the deploy
  box, 15 at 1.17-1.42x; as served, 1.40-1.41x), ONE `mj_multiRay`, with its
  sheet's range and angle noise and its 0.1 m blind zone (no reading, as a
  self-hit is none); its robot's own returns dropped, another robot's split out
  (#316), its noise its robot's own (`imu.seed_for`).
- ⚠ **A ROBOT MAY HAVE NO LIDAR FEEDING IT** (#837; `navigator.SENSORS`,
  `body.body_for(sensors=)`, `tests/test_sensors.py`; SimNotes, "The switch"):
  under `sensors="cameras"` `Navigator.lidar` is a `NoSensor`, every read of
  which raises `SensorAbsent`, so a new reader of the LIDAR says what it does
  under "cameras" too (a camera answer, a stand-in claiming nothing unmeasured,
  or a refusal in true words), with its row in SimNotes' table, and is never
  wrapped in `getattr` or `hasattr`. ⚠ The passive judge (`judge=True`,
  "cameras" only) draws on its own stream (`lidar-judge`) and writes
  `judge_log` alone, which nothing under `src/` reads (a test reads every use);
  its safety net (`net=True`, an instrument's, never served) answers only the
  front stop's box and a step's and a bow's room, each said in `net_log`.
- ⚠ **WITH NO LIDAR THE OTHER ROBOT IS FOUND IN THE DEPTH, NEVER NAMED BY THE
  SIM** (#837 lane B; `peers.py`, `HumanoidMission._found_peers`,
  `Body.placed`, `tests/test_peer_by_camera.py`; SimNotes, "The other robot by
  camera"): under "cameras" the D435 splits no pixel by geom; a body is looked
  for where the robot's WORD and the offset its last sighting taught put it,
  and its whole cluster, feet to head, leaves the map for the drive; ⚠ 0.45
  m wide at most to begin, 0.55 to go on within 2 s of a sighting (a robot
  head-on reads 0.45-0.46 m). ⚠ An
  offset is taught only by a level frame on its feet -- never seen, only
  once three frames running hold the body (one frame's edge of furniture
  taught 1.7 m), and never while over the run its place moved less than half
  its word's walk of 0.10 m or more (furniture beside a walking robot taught
  1.9 m; ⚠ a still thing by a robot whose word walked less still teaches; a
  word jumped is no walk: the run begins again) -- and goes at either
  belief's jump (its own by the SUM of its corrections since, ⚠ the walls'
  turns under a degree left out, `_walls_turn`: a charge's added up to 3 deg
  and dropped a right place); a down word or this
  robot's own fall loosens the gate to 1.5 m until it is seen (⚠ a loose
  track that keeps its offset is taught by one frame there). ⚠ ANY OTHER
  TAUGHT TRACK IS NEVER TAUGHT BY A BODY A BODY'S WIDTH OFF ITS PLACE
  (`RETEACH_JUMP_M`, 0.54 m: one frame moved a track 0.79 m onto a
  station's charger box, B50; ⚠ FIXED, never grown with the gate, main's
  ruling: a wrong lesson moves the place a hand keeps off, a refused right
  one only leaves
  the old offset, so after a long walk unseen a right move past it waits
  for a belief's jump) unless this robot's own belief is YOUNG after its fall
  (`placing.Window.young`: a window's first 60 s, or until both ways are fixed,
  ⚠ never all of it: it stands open till its robot has walked, and an hour's
  stand would let furniture teach); one holding the place the track was taught at
  (0.3 m) three frames running while its word walked away drops the offset
  (`held_still`, its run kept: the lesson was a thing). ⚠ A BODY CUT BY THE
  PICTURE'S SIDE EDGE (`EDGE_COLS`, 2 columns; a frame's points are its
  picture's valid pixels in reading order, `columns`) TEACHES NO OFFSET -- no
  first sighting, no loose track, no taught one: its middle lies on the side
  in view, toward the picture's middle, which at a station is the seat (B50)
  -- and keeps a taught track fresh (`PeerTrack.seen`), ⚠ unless `young`, as
  the far rule (a stale offset under a belief a fall left off is the worse
  error), ⚠ but a cut blob never re-anchors a robot unaccounted, `young` or
  not (a new offset off floor merely measured free; it cost one frame, 6
  times, in B50's flights). ⚠ Kept off the map
  UNSEEN (root "", nobody seen): a first sighting until it holds, two bodies
  alike in a gate (neither taken: a wrong find teaches a wrong offset), one
  plugged in pressed to its station, one seen that a frame misses or finds
  only a body's width off (0.5 m round its track's place: missed head-on at 0.8 m,
  its body was laid as a wall the other planned round), a body a taught
  track refused, and while a robot is
  unaccounted every body near its word on floor the map holds measured free.
  ⚠ A hand's look keeps the arm off the first five of those where they were
  kept (`unnamed_seen`, `keep_out`), ⚠ and off a robot no look holds where its
  track places it while that is `sure`: by both robots' walks since the
  lesson, the other's its word's PATH (`word_walked`), never how far it has
  got. ⚠ Under "lidar" none of it runs.
- ⚠ WHAT A HAND HOLDS IS NO RETURN (#682, Ben's call 5;
  `HumanoidMission.HELD_DROP_M`, `HELD_DEPTH_M`, `HELD_LOW_M`, `_held_drop`,
  `Lidar.band`'s `drop`): every return within 0.16 m of a grip that reads held
  -- in the depth camera's frame, 0.12 for its knees' and arms' memories and
  0.20 for the planner's layer (#805) -- placed off the robot's model of
  itself, never the simulator's geoms, is neither a point nor a ray that went
  on (a bearing it stopped reads nothing, never free): seen, 7 of 10 holding
  poses never arrived, the front stop backing the robot off its own plate. ⚠
  THE LIDAR'S RADIUS LIES BETWEEN TWO MEASURES (#762;
  `tests/test_self_filter.py`): over what a carried candle's own returns need
  at ONE sigma of its range noise -- its farthest point the rings reach at the
  carry pose and the 3 cm the model may be off the true grip, 0.154 (at 0.12,
  #736's candle fired the front stop on a fifth of the scans carried and every
  carried walk crawled) -- and narrow enough for the front stop to see the
  pass's edge beside a carried fork or plate as its walk begins (its nearest
  point 0.13-0.27 m from the grip: at 0.16 the front stop still fired on it in
  every trip it did at 0.12; at 0.25 in three of five, on a third as many
  scans, and the walk turned into it, the fork on the pass's face twice as
  often). ⚠ SO IT LEAVES WHAT IT CANNOT COVER: a candle still fires the front
  stop on 1-6 % of the scans carried, and a fork's head (0.24 at two sigmas) is
  laid in the map on a fifth to a half of them. ⚠ THE DEPTH CAMERA'S IS #682'S
  FOR ITS KNEES' AND ARMS' MEMORIES, a cup or a candle whole (its noise a few
  mm): a plate's rim and a fork's head stay in what a reach's swing, its trunk
  and a step's knee room are judged against (at 0.20 the pass laid no better;
  SimNotes). ⚠ BUT THE PLANNER'S LAYER LEAVES OUT 0.20 (`HELD_LOW_M`, #805;
  SimNotes, "The planner's layer and what a hand carries"), every piece a job
  carries whole and no more, to the cm (the plate's rim, 0.198): at 0.12 a
  carried plate's far rim and a fork's head were laid in it as walls wherever
  the robot stood and turned with them, and beside a table they shut the walk
  out, "no route" (#758's reference; its two flights flew the same to the bit
  at 0.20 and 0.25). ⚠ ANY GRIP THAT READS HELD, a handle held fast or the plug
  too: until its lift the robot cannot tell a piece from a handle.
- ⚠ THE MAP'S SCAN IS THE BAND (`Lidar.band`): per bearing the nearest surface
  0.15-2.2 m over the floor, levelled through the IMU's tilt and set over the
  floor by its model of itself -- the fences, the tables, the couch with the
  walls -- ⚠ its floor rising 2 deg a metre out (`BAND_RISE`: walking, the
  IMU's tilt is off 1.8 deg at its 95th percentile, and the floor 6.9 m out
  read 0.22 m up), ⚠ laid while the trunk is within `MAP_TIP_RAD` (12 deg) of
  the posture its legs hold, bowed too, never while the get-up has it (`maps`;
  gated on level, a bowed robot neither mapped nor matched). ⚠ A SURFACE IS
  READ BY ITS RETURNS' MEDIAN, never the nearest return (the least of a dozen
  read every wall 6 cm short). ⚠ A BEARING IS FREE ONLY OFF A RAY THAT STAYED
  IN THE BAND TO MAX RANGE AND BROUGHT NOTHING BACK: behind stage 1's post one
  ray peeking past laid its bearing free to 8 m through the wall behind, every
  bearing round as the robot turned; a return the part dropped is no reading,
  and the band's floor RISES to meet a ray under level. ⚠ A SCAN IS LAID FROM
  WHERE THE SENSOR IS, levelled (`Scan.origin`): bowed 52 deg it is 0.54 m
  ahead of its place upright, and laid from that place, free bearings ran up to
  0.5 m through the wall behind.
- ⚠ ITS RAYS SKIP ITS OWN HOUSING (`Lidar._housing`, the unit's own body): cast
  from inside it, every ray met it. The level ring stays for the instruments
  and as the Navigator's default scan; nothing the humanoid decides reads it
  since #572's stage 3. ⚠ NO CUTOFF ON THE CAST: MuJoCo culls a plane by its
  centre.

## The cast's cull (`cull.py`; `test_cull.py`)

- ⚠ A GEOM PAST A SENSOR'S REACH IS LEFT OUT OF ITS CAST, WELDED TO THE WORLD
  OR NOT (`perception.cull.Cull`, #560, #775; the LIDAR's and the depth
  camera's): every geom costs every ray, reachable or not, a body with no
  bounding-volume tree in full (the place's dishware) -- judged afresh each
  cast where the cast meets it. ⚠ NEVER, FOR ITS DISTANCE, THE SENSOR'S OWN
  ROBOT, NOR A ROBOT THE DEPTH CAMERA FILTERS: it reads them past its range
  gate (`self_fraction`, and whether its peer stream draws), so a geom that
  moves leaves a depth frame only past the farthest such robot in its view
  (`Cull.farthest`). Every
  reading is as it was before #775, bit for bit, noise streams included
  (`test_cull.py`); ⚠ but against no cull at all, #560's welded cull parts the
  pair's depth camera's `self_fraction` and peer draws (never its z or points)
  where a far wall hides the other robot past the gate, 9 and 7 of 600 pair
  poses (SimNotes, "The cull for what moves"). ⚠ WHAT IS PUT AWAY IS IN NO CAST
  (`cull.PARKED_GROUP`, 3; the restaurant's dishware between its jobs): every
  cast leaves the group out, the cull off or on, and MuJoCo's cameras draw
  groups 0-2 alone. ⚠ AND A CAST LOSES NO BODY IT MEETS (#657;
  `cull.static_inertials`; SimNotes, "A ray through a body MuJoCo's cull left
  out"): MuJoCo 3.10's `mj_multiRay` skips a body by a sphere misplaced where
  its inertial frame is turned, and rays went through 6 % of a dining table's
  top (a 7 cm short `measure`), so EVERY BODY WELDED TO THE WORLD stands on an
  `<inertial>` unturned on the middle of its box, its mass and inertia as
  compiled -- the house's written into its file by its generator, what a world
  puts in at load set by `cull.fix_static_inertials` (`home_spec`,
  `counter.model_of`), and a `storeroom.redraw` copies only what moves; a test
  reads every such body in every world. A body that moves keeps the bug (at
  worst 1.2 % of a fork's rays): its inertia is physics.
- ⚠ A CAST SKIPS THE BODIES WITH NOTHING LEFT TO CAST, AND THE DEPTH CAMERA'S
  LEAVES OUT WHAT STANDS WHOLLY OUTSIDE ITS PICTURE (`Cull.idle`,
  `Cull.outside`; SimNotes, "What no ray can meet"): `mj_multiRay` tests every
  ray against every body and walks its geoms, ruled out or not, so a depth
  frame cost 18.0 ms and costs 7.2, a LIDAR band 14.0 and 9.9, bit for bit the
  same. ⚠ Outside is the geom's whole box past one of the four sides by
  `SIDE_M` (1 mm): the outermost pixels' rays run IN the sides, so what reaches
  half a millimetre in is read; every robot's parts go by it, at any distance.
  ⚠ A body is skipped only with EVERY geom left out or put away, never with one
  left. ⚠ For the call the model itself says so (`geom_group`, `body_geomnum` 0,
  `body_bvhadr` -1), and all three go back in a `finally`: left written, a body
  has no geoms to whatever walks them (a set-out, `dishware.parked`). So no
  cast runs off the physics thread, and nothing off it reads a model.

## The IMU (`imu.py`)

- **An ICM-42688-P, the tilt read off it** (`imu.Attitude`, #386; the
  root's sensors rule): ⚠ SETTLED AT REST, THE HEADING IS HELD
  (`imu.HeadingHold`, #593; the odometry's, the filter untouched): resting
  `HOLD_AFTER_S` (30 s) after anything moved it -- a motion command, a hand
  out, a get-up, a warp (`HumanoidMission._settled`) -- its heading turns
  by nothing while the IMU agrees nothing turns it, and the gyro's offset
  is learned and taken off from then on. A humanoid stopped turns on as it
  settles (0.34 deg/s 20 s after a turn on the spot), and held from the
  rest's 8.6 s it was off by up to 3.6 deg, from 30 s 1.5-2.6; unheld, no
  scan matched, its offset turned it 3 deg a minute. ⚠ Off the motion
  command alone, a stand-up's warp began the hold at once: 2.36 deg off
  where a boot's was 1.60.

## The depth camera, the near field and the cameras

- ⚠ **THE D435'S ERROR IS A SETTING OF THE CAMERA, THE PART AS BUILT BY
  DEFAULT, TO THE BIT** (#837's B52; `depth.Unit`, `PRESETS`,
  `body_for(d435=)`, `tests/test_d435_unit.py`; SimNotes, "The D435 at its
  datasheet's error"): every depth camera a body builds takes its robot's
  unit; a gate stated in the camera's noise reads `DepthCamera.noise_k`, the
  TOLD figure, never `NOISE_K` or a number made of it (but the margin it
  keeps may be the part's own, as the camera map's `wall_floor`, which is
  `LOW_MIN_Z` at the part's figure: `humanoid/CLAUDE.md`), and nothing reads a
  unit's bias or `scale` (a robot cannot know its own; what it learns of them
  comes off its walls and its floor: `mapping/`, `humanoid/`). The part's draws are as before
  the setting: a new error term draws off a stream of its own, and none for
  the part. `serve.py --d435` serves `part`, `datasheet` and `datasheet-`
  alone (`SERVED_D435`): an instrument's preset is never a served name.
- ⚠ THE HUMANOID'S CAMERA CASTS UNCULLED (`depth.UNCULLED`): cast to its 3 m
  range MuJoCo skips a plane past 2.75 m from its anchor, and the bare floor's
  camera saw no floor.
- **The near-field height map: no return is NOT a reading, and nothing that
  decides reads the map** (issue #34; `perception/depth.py`, `heightmap.py`):
  an out-of-range pixel is UNKNOWN — the LIDAR's "free to max range" inverted —
  and an unmeasured cell is unseen, never floor. The map is built and streamed
  (`heightmap` beside `grid`, `HeightMapSampler`) so a day of it can be read on
  the observatory before anything depends on it. ⚠ **The peer channel is not
  the exception** (#328): `DepthFrame.peers` is the SENSOR's answer, the map is
  never given a peer point, and a rule that read the height map would be the
  first one. `tests/test_near_field.py` pins each rule. ⚠ **The humanoid's
  planner reads the D435, never the height map**: the camera's points between
  0.08 (more at a told error over the part's: `humanoid/CLAUDE.md`) and
  1.35 m are a layer of its own the planner plans round
  (`HumanoidMission._fold_low`, the quadruped's rules, #387) -- within 1.8 m,
  three frames of evidence, never beside what the LIDAR maps, each rule after a
  stray cell shut a door (`tests/test_humanoid_served.py`), and nothing within
  `HELD_LOW_M` (0.20 m) of a grip that holds (#682, #762, #805; the LIDAR's
  self filter, above). KEPT beside the band, MEASURED (#581's stage 2): it adds
  the tops of the bed and the couch, which the band outlines from where it
  stands, and what lies under the band's floor (the flight's first riser);
  nothing it laid was first seen nearer than 0.8 m.
- **The robot's cameras render without MSAA** (`offsamples="0"`, issue #110):
  with it on, #110's GPU (a GTX 1660 SUPER) renders one static scene to
  different images, and five identical scripted days gave three trajectories. ⚠
  THAT IS THE RASTERISER'S (#440): Mesa's Intel driver and llvmpipe (osmesa,
  the deployed box) render it identically every time, so
  `tests/test_render_determinism.py` pins the fix, and its premise per
  rasteriser (`MSAA_VARIES`; where it varies it renders until it does, as most
  of the GTX's renders are one image; an unmeasured one warns, never fails).
  Sensor noise is deterministic per physics step and per body (`senses.Noise`:
  crc32 seeds off one key, never `hash()`), and a restart saves the noise
  generators' STATE.
- **Which way a place's tag faces is solved UPRIGHT** (`plumb.py`; SimNotes, "An
  upright tag's turn"), never read off the detector's own rotation (`pose_R`:
  mirrored mostly under 26 px a side, reversed at any size): its turn about the
  vertical alone, by the camera's attitude as the robot BELIEVES it. ⚠ THE
  LEVEL STAYS IN DOUBT BY A DEGREE (`LEVEL_RAD`, a walk's error; taken as
  exact, 8 turns of 2,711 came out 10-57 deg wrong). ⚠ ONLY FOR A TAG THAT
  HANGS PLUMB: every place's does, on nothing with a joint
  (`tests/test_places.py` reads them all, put away and set out); a thing's tag
  (`spot`, `watch`) is not one.
- **The tag cameras** (`tags.py`): ⚠ THE TAG CAMERA RENDERS WITHOUT SHADOWS:
  under osmesa a 1280×720 home frame cost 1113 ms with its sixteen
  shadow-casting lights and 32 ms without (`tests/test_render_context.py`). ⚠ AND
  ONLY WHAT REACHES INTO ITS PICTURE (`TagDetector.unseen`,
  `tests/test_tag_picture_cost.py`; SimNotes, "A tag camera draws only what
  stands in its picture"), the same bytes: so neither a shadow nor a reflection
  may be drawn, which would fall in from outside, and a reflective geom is never
  left out (MuJoCo makes the first it is given its one mirror). ⚠ A
  MODEL'S TAG CAMERAS DRAW THROUGH ONE RENDERER (#713; `tags._renderer_for`,
  `tests/test_shared_renderer.py`): a renderer each, ~210 MiB under osmesa, the
  pair held four; every picture is the same bit for bit through the one, in any
  order, a draw under its lock. ⚠ IT IS CLOSED WITH ITS LAST USER
  (`TagDetector.close`; one collected unclosed at the next draw, build or
  close, never inside the collection): kept, the tests' bodies of many models
  would each hold one in a worker. ⚠ AND WITH ITS OWN GL CONTEXT CURRENT
  (`tags._close`): MuJoCo 3.10's close sends its deletes to whatever context is
  current, and under osmesa another renderer's next picture came out wrong in
  626,450 of 921,600 pixels. ⚠ Its key carries the process: a forked child
  builds its own. ⚠ A served process builds the cameras at boot
  (`Body.build_cameras`): a renderer built at a first look is a step the memory
  alarm can read as a runaway (`telemetry/CLAUDE.md`, the vitals).
