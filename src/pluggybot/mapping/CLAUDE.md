# The map (`src/pluggybot/mapping/`)

The rules for the scan matcher, the occupancy grid's update, walking into the
unknown and how a place merges (#807; the root `CLAUDE.md` says how this file
loads, and holds the commissioned station's rule and what the rover paid for;
the LIDAR's band is `perception/CLAUDE.md`'s, and the served world's grid
against `occupancy_grid.MAX_CELLS` `home/CLAUDE.md`'s).

## The occupancy grid's update (`OccupancyGrid.update`; #581)

- ⚠ A scan's evidence is added and clipped over the run of cells it touched,
  bit for bit as over the whole grid (#755; `add_evidence`,
  `tests/test_grid_update_cost.py`): so nothing else may leave a cell outside
  ±5 or at -0.0, which no later scan elsewhere puts right.
- ⚠ NEARER THAN WHERE ITS STEEPEST RAY COMES DOWN THROUGH THE BAND'S FLOOR
  (`Scan.free_from`, about 1 m) A BEARING CLEARS NO WALL
  (`OccupancyGrid.update`): its rays pass over what is lower, and cleared a low
  thing mapped from afar; it lays floor where no wall was seen, or a robot amid
  cells it never saw from afar -- every boot, every stand-up -- found no
  frontier to explore. ⚠ NOR BEHIND ANOTHER ROBOT NEARER THAN THE ROOM (the
  rings over its head read the wall beyond), NOR ANY TILTED PAST
  `CLEARS_TILT_RAD` (30 deg: bowed, the steepest rings turn past straight down
  onto the bearings behind, and a low box 2 m behind was cleared on 8 bearings
  of 9). ⚠ A RAY RUNNING ALONGSIDE THE SURFACE IT ENDS ON, WITHIN `GRAZE_M`
  (0.15 m) TIMES cos(slant) OF IT, CLEARS A WALL ONLY AT `sin(slant) **
  GRAZE_POWER` (4) OF A CLEAR (#712; `OccupancyGrid.update`'s `graze_m`;
  SimNotes, "A thin wall met at a graze"): laid 7-10 cm off, the alley's
  grazing rays erased the research center's 4 cm south wall, and the map's walk
  from the mall read 26 m for 43. ⚠ NEVER A VETO: vetoed, every copy of a wall
  that a belief a few cm off had laid was kept, and the belief held to it. ⚠
  ITS SLANT IS READ OFF A NEIGHBOUR'S END AT LEAST `SLANT_CHORD_M` (0.15 m)
  AWAY, THE LARGER SINE WHERE BOTH WAYS READ ONE (`_slant`): off the next end
  the range noise read a near wall as a graze, and so did an edge's jump; and
  the one way where only one reads (a graze's far ray has a miss beside it).

- ⚠ **A SCAN'S EVIDENCE IS ADDED AND CLIPPED OVER THE RUN OF FLAT CELLS IT
  TOUCHED, BIT FOR BIT THE WHOLE GRID'S ADD AND CLIP** (#755;
  `add_evidence`, `tests/test_grid_vectorization.py`): the whole-grid passes
  were ~3 ms of a 5.5 ms depth frame on the served house's grid. ⚠ Never
  `np.unique` (slower than the passes on a 40k grid) nor `np.add.at` (it
  rounds each weight into the cell in turn), and nothing else may leave a
  cell outside ±5 or at -0.0: an untouched cell is never clipped again. ⚠ It
  and the low layer's floor pass write through `flat_view`, which refuses a
  layer that is not C-contiguous: `reshape` copies one, and the writes were
  lost.

## The scan matcher (`scan_match.py`, #386; SimNotes, "The map stays true under drift")

- ⚠ **Under `sensors="cameras"` there is no matcher and no scan** (#837;
  SimNotes, "The switch"): the belief is the legs' and the IMU's, corrected
  by a station's fix, in heading alone by the walls and, as it stands, in
  place alone by the faces it sees (both below); the D435
  maps, each level frame a scan from its eye into this update
  (`HumanoidMission._fold_map`, `MAP_BIN_RAD`): a wall only from
  `wall_floor` up (`humanoid/CLAUDE.md`), it
  stays until a ray passes through its cell, ⚠ nearer than a bearing's first
  return (the blind strip: about 0.57 m ahead of the pelvis) a cell is freed
  by rays passing over it, never measured, and a wall there never cleared,
  and ⚠ the points found to be another robot's (`_found_peers`: a body's shape
  near where it says it is, never the sim's word) never reach it, while one
  farther off its word than the gate is laid in as walls (SimNotes, "The other
  robot by camera"); `plan_frontier`
  reads the planning grid (`only-near` before any floor is freed); and
  `_walls()` is keyed on the frame folded, never `_next_scan`, which no scan
  moves.
- **Every scan the body maps is matched against the robot's own map before it
  is fused, and the matched pose IS the belief** — what the map is laid
  through, the planner plans from and the other robot is told (issue #386;
  `mapping/scan_match.py`, `Navigator._match`; SimNotes, "The map stays true
  under drift"). Gauss–Newton on the map's signed distance, and every piece's
  measured failure is at its constant: odometry is a ROBUST prior (held
  plainly, a wheel pump ran the pose 3.4 m); a direction the walls do not fix
  keeps odometry's estimate; a fit the map disagrees with, or one that slid
  past `MAX_STEP_M`, is searched round (±0.6 m, ±6°) and refused, NOT FUSED,
  if nothing agrees; and a scan is fused only once the robot has moved
  (docked, fusing every scan walked the map 0.15 m) -- ⚠ NEVER ON TIME ALONE
  BUT IN AN ANCHOR'S WINDOW, laid there as they come (#741's option 4, #681;
  `ScanMatcher.fuses`): laid every 5 s standing still, a kept map's docked
  belief walked 13 cm to 43 cm in an hour and the counter's 0.8-8.8 cm in 28
  minutes; laid only as it moves, 13.1 cm flat and 0.4-0.8. ⚠ A BOW'S VIEW IS
  LAID ONLY ONCE THE FEET MOVE: laid where the sensor moved, the far check
  lost 4 docks the base made, and every drift flight was redrawn for no gain.
  ⚠ A FIT THE WALLS ONLY PARTLY AGREE WITH IS SEARCHED (#681; SimNotes, "The
  storeroom keeps an error"): one that held a direction, or whose weakest
  direction rests on under `DOUBT_WEAK_SHARE` (a tenth) of its points, with
  under `DOUBT_HELD_SHARE` (95 %) of them on walls, is searched too, and a
  pose found there is taken at `DOUBT_FOUND_SHARE` (90 %) with every
  direction fixed, never one the rule would doubt again -- at the storeroom's
  counter the side walls kept a fit 0.3-0.4 m off `ok`, and the copy it laid
  kept the error for hours. ⚠ NEVER ON A FIT'S SHARE ALONE: a copy of the
  room already in the map lowers a RIGHT belief's share as an error does, and
  doubted under 80 %, the search took the copy (35 of 40 poses round the
  counter on a live map of 11-09, the base none); a right belief by a copy
  rests its weakest direction on 0.12-0.30 of its points, the counter's
  errors on 0.05-0.19. ⚠ A SLID FIT'S SEARCH IS TAKEN ONLY WHERE IT SLID
  (`DOUBT_SLID_*`, 8 cm and 1.5 deg: it slid toward one copy, the search
  found another). ⚠ ONLY WHERE NO OTHER PLACE IN ITS WINDOW EXPLAINS THE SCAN
  AS WELL (`DOUBT_RIVAL_SHARE`: a place `UNIQUE_M` off at 90 % of the best's
  points on walls refuses it): along a sidewalk every place scores alike, and
  taking the best walked a belief 5.95 m off; ⚠ AND THAT PUTS `DOUBT_GAIN`
  (1.2) TIMES AS MANY POINTS ON WALLS AS THE FIT IT WOULD REPLACE (on open
  ground the search's places gained 1.00-1.11, coin tosses that moved a
  belief 10 cm; the counter's take-backs 1.21-2.1). ⚠ AT MOST ONCE IN
  `DOUBT_EVERY` (10) SCANS, a search being ~25 ms (kept state, `doubtWait`;
  afresh at a fix or a relocation, never at `fuse_next`, which runs at every
  scan not mapped). ⚠ FOUND NOTHING, IT IS WHAT IT WAS, correction and all
  (`doubted`, laid in as `ok`; `FIT_TAKEN` for an instrument counting
  matches, the doubt's `found` among them, and `ok` counts neither): left out
  of the map, doubted scans starved new ground, and from the mall's station
  no walk found a route. Not doubted: an error toward a wall whose far side
  was never seen (unseen cells are no information). ⚠ A ROBOT ITS MAP KEEPS
  REFUSING SEARCHES WIDER (#422): `LOST_RUN` (10) refusals running -- any
  other verdict breaks the run -- search 2 m and 15° round the belief
  (`_relocate`), over PLACES (candidates `UNIQUE_M` apart at any heading),
  and a pose is taken only where no second place explains the scan as well
  (`RIVAL_SHARE`) AND the next wide search finds the same correction -- once,
  on a sidewalk whose thin wall the map had eroded (#401), it jumped 1.8 m
  along it. ⚠ UP FROM A FALL A TAKE STANDS ONLY WHERE A WIDER LOOK HOLDS NO
  BETTER PLACE (#681's fourth round; `ScanMatcher.fell`, `_outdone`, `_look`,
  `_put`, `fallen`; SimNotes, "A get-up moves the body past the search's
  window"): a get-up moves the body with the odometry held (at the
  storeroom's counter a median 0.87 m, past the search's 0.6 m in 72 falls of
  84), and unchecked, the search's best inside its window -- or the fit
  itself, left half a metre east, or the wide search's best in its reach, the
  body 2.47 m off -- was the place where the counter's face lies on the wall
  0.6 m behind it: 76 % on walls, every direction fixed, `ok` ever after (19
  falls of 84 ended 0.4-1.1 m off; live on 11-14, four of five, kept 33-87
  minutes). So until a take stands (or a fix, a warp, the belief
  `FALLEN_NEAR_M`, 2 m, from where it stood up, or its `FALLEN_LOOKS`, 6,
  spent, the last made only to find again), once in `LOST_RUN` scans a take
  -- the fit's or its search's -- or a fit that slid is given a look: the
  wide search's own places with the take one more of them. Outdone, the scan
  is refused by a verdict of its own (`outdone`: not laid in, and breaking
  the plain run of refusals as any other verdict does), and the best,
  unrivalled, is taken once the NEXT LOOK finds it again -- never the plain
  wide search, which looks at any heading at `FOUND_SHARE` and came two scans
  on. ⚠ A PLACE, NEVER A POSE: a take under `UNIQUE_M` from the best, or from
  a rival of the best, stands (a copy of the room a step away explains more
  than the room does: refused for any better pose, a right belief was moved
  onto it at 7 poses of 7) -- ⚠ but while a place waits, only as that place
  itself (`_near`), between two looks and at the look that finds it again (a
  find 0.43 m from the truth was taken and slid back onto the place refused;
  one 0.30 m from it stood where the base was right). The price, measured and
  kept: a wrong place under `UNIQUE_M` from the truth stands (the cube's end
  of the counter has one 0.38-0.40 m east, 1 fall of 84) -- taken back by its
  pose, 12-14 right finds of 40 on a live map moved onto a copy 0.25 m off. ⚠
  ITS PLACES AT THE DOUBT'S BAR, AT THE TAKE'S HEADING, ON THE WIDE SEARCH'S
  OWN LATTICE (`DOUBT_FOUND_SHARE`, `UNIQUE_RAD`; the heading is the IMU's,
  right to 1.6 deg in 84 falls): by the hall's flight a scan from the truth
  puts 0.61-0.75 of its points on walls and poses turned 14-16 deg 0.78-0.96
  -- weighed at `FOUND_SHARE` at any heading, a right belief up from a fall
  was refused at 11 places of 7,840 and moved at 3; with the lattice laid at
  the take's heading alone (a third of the work), moved at 3: the wide search
  keeps one candidate a place, at the heading the scan fits it best. ⚠ A FIT
  THAT ONLY SLIDES IS LOOKED ROUND (no take, and no refusal of the wide
  search's run: 563 scans in a minute, 0.86 m off). ⚠ TWO PLACES THE LOOK
  CANNOT TELL APART REFUSE EVERY TAKE, neither taken -- and its looks spent,
  such a take is the base's again (the bound's price; a fit that only slid
  would else be looked round for good). ⚠ THE WIDE SEARCH'S OWN TAKE, AND THE
  SEARCH AT EVERY HEADING'S, IS CHECKED BY THE NEXT LOOK (`_put`: the doubt
  begins again where the belief was put, its looks and its 2 m). ⚠ UP FROM A
  FALL AN ANCHOR'S WINDOW IS OVER (#741's review; `ScanMatcher.fell`): laid
  unmatched at a belief the get-up moved, its scans lay the room again where
  it is not (measured when the lost search's fix still opened one: shoved a
  second after it, 17 scans laid and 1.30 m off). ⚠ ONLY UP FROM A FALL: a
  robot that has not fallen is matched as it was, verdict for verdict (202
  recorded falls replayed with the doubt off: the base's). ⚠ IT BELIEVES THE
  MAP: a copy of the room `UNIQUE_M` or more away that explains more than the
  room takes a fallen robot's belief, right or not (a test states it; no pose
  of 160 on the live maps of 11-08/09), and where the truth explains under
  0.9 of a scan the look holds no place and the take is the base's. A look is
  ~40 ms, as the wide search is. ⚠ UP FROM A FALL, A WIDE SEARCH THAT FINDS
  NOTHING LOOKS AT EVERY HEADING (#690's net; `ScanMatcher.fell`, armed by
  `HumanoidMission._stood_up`; `TURNED_*`; SimNotes, "A heading lost in a
  fall, searched for at every heading"): its next `TURNED_SEARCHES` (6, the
  last only to confirm), ~0.11 s each, a pose taken as the wide search takes
  one and found again carried by odometry, any scan that fits or a warp
  ending it, a fall starting the run of refusals again -- ⚠ ONLY AFTER THE
  SERVED SEARCH (run first, it refused 10 of its right relocations in the
  lobby, whose scan turned half round fits as well as the truth), ⚠ ITS RIVAL
  A FIND `TURNED_RIVAL_SHARE` (0.8) AS GOOD (at 0.9 the half turn, better
  than the truth, was taken once, 3 m and 180 deg off), and ⚠ ONLY WITHIN
  `TURNED_NEAR_M` (0.5 m) OF WHERE THE BELIEF STOOD UP (walked on, it took 5
  of 118 onto that half turn). There it refuses about half the lobby's
  knocked get-ups. ⚠ THE STATION LAYS THE MAP AFRESH: its dock's fix drops
  the map (the root's commissioned station rule; with no LIDAR a switch may
  keep it, `humanoid/CLAUDE.md`) and the next
  `ANCHORED_SCANS` (30) scans are laid at the belief it put right, unmatched
  (`ScanMatcher.anchored`, #422, #681) -- ⚠ NEVER THE LOST SEARCH'S, which
  walks on at once: its window laid the legs' reckoning into the fresh map,
  and the far check's docks ended 1.9-3.1 cm off at the median against 0.7 --
  and `start_at` closes the window. ⚠ ONLY A FIX THAT DROPS THE MAP OPENS ONE
  (a test reads the code): kept, the region round the station held the offset
  of the belief that laid it and took the belief back as the window closed
  (the lobby on the save of 11-22: 10-11 cm within 3 minutes), and #741's
  relay, which laid again what the fix's next scan saw, left the storeroom's
  error to come back at the counter (SimNotes, "A station's fix that moves
  the belief drops the map"). ⚠ THE WINDOW'S SCANS ARE LAID AS THEY COME, ten
  a second: held to one every 5 s, it lasted 146 s docked and the legs
  carried a belief 3 cm through it, the region laid along it; a window of one
  scan slid the fits 3 cm along the lobby on walls one scan thick. ⚠ A RETURN
  NEARER THAN `MATCH_MIN_M` (1 m) IS NO POINT OF THE FIT (#581's stage 2):
  what the hands work on, struck by a ring or two at the part's noisiest --
  matched, the band's matcher moved a dock's belief 40-67 cm in 16-19 s; and
  every return short of the LIDAR's 8 m reach is (`MATCH_RANGE_M`, #560: at
  the C1's 6.5 m the park's middle, 8 m from any fence, went unpinned). ⚠ NOT
  HELD AT THE STATION: after a step toward the seat the tags are out of view,
  and the belief carries the station between looks -- held on odometry alone,
  it drifted 4-7 cm over two steps and a seat came out 7 cm wrong. The run,
  what it found and the window are kept state (a save from before #681's pair
  restores its window closed: it was a kept map's). ⚠ A scan is still laid in
  at half its points on walls: a stricter bar kept the living room from being
  laid over, and refused the scans that re-lay an eroded wall. ⚠ No BLAS
  product (einsum's own loop); the field is kept state. ⚠
  `Navigator(match=False)` is a measurement's switch, never a deployment's.

## The heading from the walls (`walls.py`, #837 lane C; SimNotes, "The heading from the walls")

- ⚠ **Under `sensors="cameras"` alone, once a level frame, BEFORE its points
  reach the layer or the map** (`HumanoidMission._walls_turn`, in
  `_layer_step` ahead of `_fold_low` and `_fold_map`): it turns the belief's
  heading and never its place (`facehold.py`'s, below). Under the LIDAR
  `HumanoidMission.walls` is None and nothing of it runs.
- ⚠ **And once a second as it stands, a hand at work or not** (D50, lane D;
  `_hold_step`, `stands=True`; SimNotes, "The heading held while it stands"), on
  the frame the place hold reads, bowed or level, never one a booked look took:
  without it the gyro's offset ran a working stand 12 deg off. ⚠ A turn the
  offset explains (`_ran_on`: `imu.BIAS_MAX` times the time since the heading
  was put right, `WallHeading.right_t`, or a step was asked, `RAN_ON_MAX_RAD`
  0.5 deg at most: it moves a hand on its way in one tick) is a DRIFT TAKEN
  BACK (`odo.take_back`, into `odo.offset`), never a correction: ⚠ what is
  counted in `odo.corrected` is summed by every near memory, which empties at 3
  deg of it in small turns as in one (the other robots' tracks hear none of a
  booked look's under `WALLS_TOLD_RAD`). A larger one is a correction, counted.
  ⚠ The place hold reads the pose AFTER that turn, or gives the old heading
  back as a correction. ⚠ Such a look opens no doubt (`see(doubting=)`: a
  door's leaf stood before for three seconds would turn the belief), and with
  no wall in view nothing moves: no drift is guessed.
- ⚠ **As it stands with its plug in, and only then (never in the step back that
  pulls it out), a run of `PLUGGED_RUN_M` (0.5 m) is a wall** (D50;
  `see(least=)`): the balancer creeps the body round until no longer one is in
  view, the heading hold takes the creep for its gyro's offset, and the belief
  stood 1.4-7.7 deg off after 25 minutes (0.1-0.4 with it). ⚠ Within
  `GATE_MIN_RAD` alone, however wide the gate (outside it it is `short`, and
  opens no doubt), only where no run of `RUN_MIN_M` speaks, and it teaches no
  axes: a cart's side or an open leaf turns it by a degree at most, which its
  station's own wall turns back; the other robot's front is `crooked`. ⚠ A
  thing of 0.8 m goes through the whole gate, as anywhere: with no wall in view
  4 deg wide after five minutes, 10 after ten.
- ⚠ **At a plain rest the walls' filter is TOLD its heading is held** (D50;
  `see(held=)`: the heading hold still, no plug in): the error it expects
  stays within `GATE_MIN_RAD`, or what it was, and its gate alone widens. It
  reckoned on with the offset it had wrong while the belief turned by nothing,
  and after 20 min to 2 h with no wall in view the true walls were refused
  until the next charge. ⚠ Plugged in it is told that too (`see(plugged=)`),
  and time passes whatever the heading does: the body creeps there. `HELD_RAD`
  may tell neither: a heading is the last frame's to the bit where a robot's
  frames fall on its odometry's ticks (one place of five, kept from one arm's
  move to the next), and there a charge of 25 minutes ended 0.9-7.6 deg off.
- ⚠ **It rests on an ASSUMPTION: a building's walls are square to each
  other** (every wall of the served house is, `home/world.py` `_wall_run`, so
  this world cannot refute it). A face off the axes is refused (`off_axis`,
  `disagree`), never turned to.
- ⚠ **Its gates are the part's noise, never a number tuned on a flight**:
  each face is judged against the camera's own `noise_k` at its range from
  the eye's 3-D place (`faces(eye=, noise_k=)`); the fit is BARE total least
  squares (with the noise taken out of the scatter the heading locked out at
  the datasheet's 2 %: `_fit`).
- ⚠ **The axes are never told, and are taught by no run under
  `TEACH_MIN_M`** (1.5 m: a 0.84 m run 3.3 deg off taught them wrong, and
  every true wall after was refused). The heading is told only by the
  commissioned start (`known`, at `_build_drivers`) and a station's fix
  (`fixed`; the unplug's look after its step back `known`, its turn the
  creep's, the body's: `HumanoidBody.fix_at_unplug`).
- ⚠ **What forgets what** (a default for Ben): a stand-up and a true death
  forget the axes (`Body.forget_world`, `WallHeading.forget`), a true death
  the gyro's offset and scale too (`new_robot=True`); a station's fix keeps
  both when it agrees with them and forgets the axes when it does not
  (`wallAxes` on its `fixed` row); the unplug's look weighs neither.
- ⚠ **The doubt reopens the heading and the gyro's offset, never the axes**
  (`_doubt`, `DOUBT_S` 3 s of `DOUBT_FRAMES` agreeing `off_axis` frames):
  without the offset reopened, a wrong take was pulled back and the error
  drifted on to 1.1 deg, the offset held sure. ⚠ It RUNS: a gap over
  `DOUBT_S` starts a new one, a known heading, a fix or a forgetting ends
  it, and one run its length past the widest gate is ended, never kept (a
  slanted wall stood before grew it every frame, into the save). A fix that
  forgets the axes reopens the offset too.
- ⚠ **What the heading hold learns at a rest comes off the walls' offset**
  (`WallHeading.held`, every frame, off `odo.hold.bias`): the walls' offset
  is what the hold leaves, or it counts the hold's again after every rest.
- ⚠ **Told a camera noisier than the part's (`noise_k` over
  `depth.NOISE_K`), the filter also learns the unit's bias** (C101,
  `WallHeading(unit=True)`, `unit_bias`; SimNotes, "The D435's bias, learnt
  from the walls"): each run read through its `lean`, off its own points; the
  sheet's bound the prior, the sign told by nothing. ⚠ One wall at one offset
  teaches nothing of it. ⚠ A run's error counts once in `RUN_FRAMES`: counted
  every frame, the estimate was sure of a wrong number. ⚠ Nothing is learnt
  of it where the robot stands (one view, one fixed pattern: `VIEW_M`,
  `VIEW_RAD`, never the heading hold's word); what it does not yet know of
  it widens the gate and the disagreement by each run's `lean`; and what
  doubts the axes (`_doubt`, a refused fix) opens it again, the axes tied
  to it (`_doubt_unit`: zeroed, they stayed where the wrong one put them).
  ⚠ Walls that disagree never do: a face askew beside a wall reads the
  same. It corrects the
  heading alone, never a depth reading; it rides `kept_state`, a stand-up
  keeps it (the camera is the same) and a true death begins it again. At the
  part's figure the filter is the four numbers it was, to the bit.
- Every frame's verdict is counted (`WallHeading.counts`, the drift samples'
  `matched` as `walls_<why>`); a turn of `WALLS_TOLD_RAD` (1 deg) or more is a
  `walls` belief event, a `drift` row. Its state rides `kept_state`
  (`wallHeading`).

## The place held while it stands (`facehold.py`, #837 lane C; SimNotes, "The place held while it stands")

- ⚠ **Under `sensors="cameras"` alone, once a second while the robot stands,
  the faces its D435 sees hold its PLACE, along their normals**
  (`HumanoidMission._hold_step`, `FaceHold`): planted feet creep under a
  hand's pull, up to 13 cm a stand, and no leg counts it. ⚠ It asks for no
  frame and draws no noise -- it reads the one the step before took, before
  the hooks a save is taken in -- so a flight it never moved is the flight
  without it. ⚠ A run is read only sound (`walls.judge`), its near END, of
  what this frame saw of it, within 0.6 m along it of the point nearest the
  robot (`END_M`: a near wall 0.7-1.7 mm off, 10-11 at the datasheet's where
  it is over 1 m), within 4 deg and 6 cm of a face held, that face's first
  three looks moving nothing: loosened, each let a wrong word move the
  belief. ⚠ Never by its middle: a counter's front beside the robot was
  refused for 48 s of a pull, and nothing held the belief. ⚠ A
  face is known by the hold's own heading (`FaceHold.yaw`), never the
  belief's, which runs on wherever no wall is taken (12 deg off in four
  minutes). ⚠ A step asked, a fall, a place put right by anything else and a
  plug in its port drop the faces: plugged in, its dock and its unplug read
  the creep by the station. ⚠ What reads a move of the belief as a step of
  its feet takes `odo.corrected` off first (`HumanoidBody._held_routine`). ⚠
  Its move is no JUMP: the near memories and the other robots' tracks forget at
  10 cm of that SUM since they last read it, and no pull reads one, so what each
  last read moves with it (`_no_jump`): left out, a stand's trunk is judged
  against nothing (#763).
  Its state rides `kept_state` (`faceHold`).

## The walls it remembers (`facehold.py`, #837 lane D; SimNotes, "The walls it remembers")

- ⚠ **Under `sensors="cameras"` alone, the building's walls are remembered from
  stand to stand** (`KnownWalls`, off the looks the stand's hold reads,
  `_hold_step`): a stand's faces go at the next step, and what the legs had lost
  by then stayed in the belief, 43 cm in an hour's work at one counter. Learnt
  from three looks of one stand at a run of 1.0 m or more (⚠ the stock cart
  moves, and has a side of 0.80 m); known again within 15 cm (`KNOWN_M`), the
  most ever paid each way (⚠ not less: within 10 a repeated hour lost the place
  for good at 8 of 10 starts). ⚠ From there to twice that its way is silent: the
  storeroom counter's front and the wall behind it stand 0.6 m apart -- but the
  restaurant's pass counter and its wall 0.28, and from 13 cm off the one is taken
  for the other. ⚠ Silent too, until the next pass, where two known of one way
  disagree by over 3 cm. ⚠ What a silenced way owes nobody knows: within 5 m of
  a wall known of it (`ROOM_M`) it learns nothing new until one is read again, the
  pass between or not. ⚠ Further off, in another room, it learns as the belief has
  it: one silenced at the pass counter left the storeroom's walls unlearnt until a
  station.
- ⚠ **IT MOVES NOTHING AS IT READS: the day loop's own pass pays what is owed,
  whole** (`Body.settle_place`, beside `_task_step` in
  `HubLifecycle._day_routine`, ⚠ never in it: every physics step runs that too).
  Inside a program a point it has measured would be off by what was paid. Nor
  with its plug in, nor as it steps aside; and nothing under 1 cm (`PAID_M`).
- ⚠ A wall is kept as a POINT of it and how far it reaches, never as a distance
  from the world's origin (0.1 deg of the axes is 5 cm at the storeroom); and
  less what its way owes by the look that saw a known one last, said out loud or
  not: kept where the belief had it, one first seen beside a wall known disagreed
  with that from then on, and the way was silent for good.
- ⚠ Cleared wherever its place is put afresh (`_close_placing`: a station's fix,
  one it agreed with too; a map forgotten; a warp), and silent from a fall, or a
  hang of `placing.HUNG_M`, until then. ⚠ NEVER WITHOUT THE MIDDLE BETWEEN ITS
  SOLES (`odometry.BOTH_TICKS`): in a recorded hour repeated three times and begun
  at ten places the walls alone lost the place for good at three, both at none.
  It rides `kept_state` (`knownWalls`), put back only with its map. A payment is
  a `relocated` belief event with `walls`, and a row's `wallsPaid`: no robot is
  told it.

## Placed again after a fall (`placing.py`, #837 lane C; SimNotes, "Placed again after a fall")

- ⚠ **Under `sensors="cameras"` alone, opened as a get-up stands**
  (`HumanoidMission._open_placing`, from `_stood_up`); under the LIDAR
  `HumanoidMission.placing` is always None and nothing of it runs.
- ⚠ **Nothing is laid into the map while a window is open** (`_fold_map`): laid
  at the belief the get-up moved, every wall seen went in twice (450-1,000
  cells a fall until a fix dropped the map). ⚠ The planner's layer is laid
  through it for the front stop, but planned over as the fall left it
  (`_plan_low`, a doubting plan's `_old_walls` too), and put back so as the
  window closes (`_placing_low`, kept with the window): left as laid, a line
  0.30 m off a wall walled a robot in past the halo escape, and its charge and
  search gave up (c73-headfall). ⚠ In a window the layer holds the map's walls
  too (`_fold_low`; with none open it is kept 15 cm off them): no frame stamps
  one then, so past `FRESH_M` of walk the one in full view is old, and in
  neither: no stop fired before it. ⚠ What the layer learnt in the window goes
  at the close, whatever closed it but a walk's stall (below), and at a fit that
  moves the belief (left where the belief was, a wall stood a second time beside
  the way, where nothing clears it); the next frames lay again only what is in
  view.
- ⚠ **A walk that gets nowhere ends the window, and goes on** (C148;
  `HumanoidMission._end_search`, `Navigator.drive_to_routine`): an obstacle
  first laid in the window stops the walk, and the plan, which has it not, comes
  back through it. `STAGNATION_S` (10 s) without `NEW_ROUTE_M` (0.5 m) gained
  closes the window (`stalled`) and plans again, the clock afresh: once a
  window, the next stall is the walk's end. ⚠ A window opened under the walk, a
  fall on its way, has the clock whole: the get-up and the hand-over are one
  step of that walk, and 10.5 s of them closed it 0.1 s after it had opened. ⚠ A
  halt gains nothing there: it drops the plan, and the straight line read for
  it, or a creep along the wall, began the clock afresh at each (22 and 36 s at
  one wall). ⚠ This close alone leaves the layer as the window laid it, at the
  belief as it stands: put back, a fence 0.5 m ahead was in neither plan nor
  front stop (floor seen often takes 8 frames to be a thing again), and the
  robot walked on against it. ⚠ Never as it hangs by an arm or steps aside, for
  another robot's wait, hold or body on the goal, nor at its stand-in.
- ⚠ **A window's wall point stands above the frame's OWN floor, never above
  the IMU's level** (`placing.above_floor`, in `_placing_step` alone): a
  get-up leaves the attitude 1.5-3 deg off, the floor 2-4 m out then reads in
  the wall band, and a fit on it moved a belief 0.25 m the wrong way. A frame
  with fewer than `FLOOR_MIN_N` floor points gives the window nothing. ⚠ The
  map (`_fold_map`), the walls' heading and the planner's layer still level
  by the IMU alone.
- ⚠ **The belief moves only along a way the fit fixes** (`Window._judge`:
  the peak's spread under `TIGHT_SD_M`, no rival over `RIVAL_SHARE` further
  than `RIVAL_AXIS_M` along it, `MIN_ON_WALLS` points on walls ⚠ and
  `MIN_SHARE` of all it holds, at the first fits as at the second look (one in
  ten of 800 points on a thing the map lacks moved a right belief 1.3-1.7 m),
  the best not on the search square's edge, whatever way is judged), as a `relocated`
  belief event -- the LIDAR's word on the wire, never a new one; the heading
  is the walls' (`walls.py`), never the fit's, so its turns are tried about
  where the belief stands (`Window.fit`'s `about`: about the window's centre,
  the offset took up the turn's swing, 13 cm at 5 m), and a walls turn while a
  window is open turns its gathered points with the belief
  (`Window.turned`, about where the belief stands). ⚠ An untypical get-up
  leaves the belief where the fall began and searches `WIDE_HALF_M` round
  it, NEVER round the back fall's move: a front fall's body lay 1.2 m from
  that move, and a wall aliased 1.8 m behind won the fit (C71's
  door:front90). ⚠ A narrow window whose best lands on its edge widens to
  `WIDE_HALF_M` (`Window.widen`): the gate let in a body 0.51 m from the
  move, and a corridor ran its best to the edge every fit.
- ⚠ **The get-up's move (`GETUP_M`) is a measured constant of a back fall's
  get-up**, applied only where `placing.typical` reads the get-up as that
  kind off the robot's own IMU and clock (`_fallen_at`, set in `_fell`),
  never off the fall row; its numbers are draws 0-9's, never a judgment's.
- ⚠ **It ends by METRES walked, never by a clock, and two ways fixed end
  nothing** (C148): from `AGAIN_M` (4 m) on, its second look fits all it saw
  from where the window opened, as if no way had been fixed (`Window.fit`'s
  `again`), and is taken only where it fixes both ways at once; else `BOUND_M`
  (10 m) ends it as it stands. A served robot up from a fall stands 5-11 min
  for its mind before one view: 60 s ended every window there unplaced, and a
  way the first wall fixed wrong was never judged again (53 falls: 26 ended
  over 0.30 m off, 8 now). ⚠ Metres its legs walked: neither the fall's turn
  and the get-up's move (2 m as a fold counts them) nor a fix's jump
  (`_walked_here`). ⚠ One definition of the bound (`Window.ends`), read where
  frames are fitted and as the robot stands (`_hold_step`: a hand's work fits
  none). ⚠ An open window ends no stand: the place and the heading
  are held in it. It closes too at a station's look (one that agrees,
  `HumanoidBody._fix_at`'s no-move branch; one that moves the belief, through
  `forget_map`, or closed where it keeps the map). However it closes, the map
  is laid again. A second fall closes it (`fell`) and opens it afresh, and a warp
  (`HumanoidBody.start_at`: `unclip` keeps the map) closes it and forgets
  the fall it read: its points were placed at the old belief. ⚠ None opens
  over a map with fewer wall cells round it than `MIN_ON_WALLS` (the move
  still applies): it could only end at the bound, the map held for nothing.
- ⚠ **Upright again after HANGING BY AN ARM its place is searched too** (C148;
  `HumanoidMission._hangs`, `_open_hung`; SimNotes, "Hung by an arm"): its
  legs walking, an arm held (`Reach.held`) and its trunk too far off its
  posture to map (`maps`), its legs step on and are counted, its body with them
  or not (2.3 m in 76 s, 1.5 m off for good). ⚠ What was counted so decides,
  never a clock: summed (`hung_by`, which rides a save) to `placing.HUNG_M`
  (0.30 m; 12 s come to 0.24) it opens a WIDE window at the first level
  picture, before that is laid, and a fall from there opens a wide one whatever
  its get-up. ⚠ The belief takes none of that count: put back at every tick
  (`odo.correct`, `_no_jump`), so a walk it hangs in ends "stalled" in 10 s
  and never arrives where its body is not, nor runs past the 1.5 m a search
  reaches (2.0 m off, 28 tries of 28 stayed wrong); a step's own measure (`_by_legs`)
  counts on. ⚠ An arm held with the trunk upright is any other walk. Whatever
  puts its place right or searches it afresh forgets the sum
  (`_close_placing`); the bound and a walk's stall do not. Every row has how long it hung, s
  (`hungS`, `Body.hung_s`: nothing else marks it while its walk goes on). Never
  the LIDAR's robot.
- ⚠ The window and the fall it read ride a restart (`placing`,
  `placingPoints`, `fallenAt`), restored only with the map it fits to, its
  field laid out round where it opened (`fieldAt`): laid round a moved centre
  it fits otherwise.

## Walking into the unknown, and places

- **A robot walks into the unknown** (issue #381's walking stage;
  `mapping/optimistic.py`, `Navigator.OPTIMISTIC`, on in `HumanoidMission`;
  SimNotes, "Walking into the unknown"): it plans through floor it has not seen
  at `UNKNOWN_COST` a metre, a known wall grown by the inflation (into the
  unknown too) is not floor, and no route at all means the walls it saw enclose
  the goal. The search is scipy's compiled Dijkstra on a 10 cm lattice
  (`BLOCK`: a gap keeps a path while 3 map cells wide), BUILT ONCE PER GRID
  SHAPE, a plan only writing its weights -- ⚠ pure-Python A* through the
  unknown measured 0.5-10 s a far plan. A map still growing is progress
  (`MAP_GROWTH_CELLS`). `go_to_routine(stop=)` asks a callable every
  `STOP_EVERY_S` and ends as `DRIVE_STOPPED`, never one of `DRIVE_GAVE_UP`.
- ⚠ **With no LIDAR a wall the D435 laid is law while FRESH, and evidence
  after** (#837; `HumanoidMission._old_walls`, `FRESH_M`, `TURN_M`,
  `optimistic.doubted_costs`; SimNotes, "The switch"): each wall cell keeps
  the walk at which a frame last hit it (the belief's path plus `TURN_M` a
  radian turned: the error grows at the turns), and a plan the walls shut off
  (the second plan's too, next bullet) runs ONCE more with those last hit over
  `FRESH_M` of walk back as costly ground: a door an old copy of its jamb
  pinched costs a few metres, a wall its thickness. Fresh walls, the layer and other robots stay law; the walk's
  record counts what it leaned on (`oldWall`); the stamps ride a save. ⚠ The
  walk is counted from where it was LAST COUNTED, once over `WALK_GRAIN_M` (1
  cm; `_count_walk`), never from frame to frame: a standing belief's tremble was
  0.53 m a minute, and four minutes on a charger made every wall out of its
  picture old. ⚠
  The front stop reads the FRESH walls in its box beside the layer, never the
  old ones (`HumanoidMission._camera_blocked`): `_walls()` keeps the layer off
  the map's walls, so a jamb only the map held stopped nothing and a hand met
  it; an old copy would stop a walk at a wall a drifted belief laid. ⚠ Under
  the LIDAR none of it is reached (`Navigator._doubted_costs` is None, the
  camera's front stop never runs): that map is matched scan by scan. ⚠ The
  FIFTH doubting plan in a row that brought the belief no `DOUBT_NEARER_M`
  (0.5 m, straight line) nearer the goal than when the count began ends the
  walk `no_route` (`DOUBT_RUN_MAX`, `doubtRun` in the record; a plan with
  every wall as law resets the count, and coming that much nearer counts
  afresh): 40 in a row once walked a robot at a real wall, one gap between
  its old copies at a time; a walk nearing its goal through doubted walls is
  ended by its own budget.
- ⚠ **With no LIDAR a second plan is made beside today's, and taken where
  today's finds no way or it saves `SECOND_SAVES`** (15 of the planner's own
  cost, a metre of mapped floor being 1; #837; `Navigator._second_way`,
  `HumanoidMission._lone_walls`, `optimistic.second_costs`; SimNotes, "The door
  its own map shuts"): a LONE wall cell -- worth no more than one hit
  (`LONE_MAX`, 0.9), no wall in the eight round it, never the layer's -- is
  dear and not shut (200 a metre over it, 4 round it), and every other wall's
  keep-off is 6 cells, its 7th 4 a metre more, so a way keeps today's distance
  where there is room. Never made where today's costs under 15 over the
  straight line to the goal. ⚠ ANOTHER ROBOT IS ASKED FIRST (#415;
  `Navigator._ask_first`): where its disc alone cuts today's way, or the second
  plan's, a drive's plan ends there and the drive asks it aside (one over
  `PAST_M` off once it is within it: a far one is walked up to first); told no,
  or with nobody it can ask, the second and the doubting plan go round it for
  the rest of that walk. A plan made outside a drive goes round at once. ⚠ A
  ROBOT MAKING WAY ITSELF FINISHES THAT before its walk is planned round anybody
  (`Navigator.making_way`; `ASIDE_BUDGET_S` at most): its walk's first command
  ended the step it had said yes to, and the two stood face to face in the
  doorway until both walks ran out. ⚠ The second plan keeps nothing from plan
  to plan and nothing in a save: a lone cell that is a real wall is hit again
  as the robot nears it -- so none is made while a placing window is open, when
  no picture lays or clears a cell. ⚠ It is no doubting
  plan: the doubting run goes on through it, and `oldWall` counts none of it. ⚠
  The front stop knows nothing of it: a lone cell still FRESH inside its box
  stops the walk as any fresh wall does. ⚠ A goal inside a wall's keep-off gets
  today's stand-in this side of a shut door, which is a way: no second plan.
  Under the LIDAR none is made (`_second_costs` is None). A flight's row says
  when a walk's plans turned to it (`secondWays`, `Body.second_ways`) and how
  many plans it made or held back, those no walk made too (`secondPlans`): with
  neither, it touched none. A record nothing reads.
- ⚠ **With no LIDAR a wall may go on past its seen end, and a plan pays to
  pass there** (#837; `optimistic.end_tolls`, `END_TOLL_M` 2, `END_REACH_M` 1.2;
  SimNotes, "A wall goes on past its seen end"): unpriced, 81 % of first walks
  to the storeroom followed a fence away from its open gate and went round the
  building. Laid once a plan on the lattice all three of its searches read
  (`Navigator._lattice_route`): a search it did not reach would take that way
  again. A price, never a wall, and never in the map or a save. ⚠ The reach
  stands between two harms: at 1 m a way steps past the priced cells, at 1.5 a
  door already seen beats the next one along its wall (35 of 180 first walks
  looked into the lab before the storeroom). ⚠ A doorway is judged by the two
  walls beside it, each seen for 0.8 m, never by what was seen between them.
  Under the LIDAR `_end_tolls` is None. What else prices a way pays none
  (`walks_m`, a search's order). A flight's row counts the ways that PAID
  (`tollPlans`), never the flights the toll turned.
- **A place is a tag merged by identity, never by distance, in the robot's own
  map** (#419; `places.py`; the find is `humanoid/CLAUDE.md`'s): its facing off
  its fixture's drawing (two signs of the row), else its own turn off a look that
  settles it (`perception/plumb.py`, its rule in `perception/`), else where it
  was seen from. ⚠ A save's `tagFacing`, from before that solve, is never read
  back: it could be mirrored, and a blend of looks keeps it. ⚠ A find's walk back
  to a sign read alone goes to the side it was last seen from, never to the front
  that turn gives (`expected`: no floor it has stood on, maybe), and no further
  round than 50 deg off its face (`WALK_OFF_RAD`: from 1.8 m the shelf's lower
  labels are read to 55 deg, its upper ones to 60; not to be loosened).
