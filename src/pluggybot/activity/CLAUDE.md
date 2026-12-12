# Activities (`src/pluggybot/activity/`; docs/ActivityPattern.md)

The rules for the mechanisms that own world state: the charging station's
catches, the chest, the dishware, the plates and the mouse's cage (#807; the
root `CLAUDE.md` says how this file loads). The robot's own charging routine is
`humanoid/CLAUDE.md`'s.

- **The station** (`station.py`, #559 stage 2; `tests/test_station.py`): The
  station is an activity of two CATCHES, each a weld taken where the plug is
  and drawn to its seat: the port (off past 20 N, the sheets' minimum) and the
  cup (off only to a pull straight out). ⚠ A CATCH TAKES ONLY A PLUG NO GRIPPER
  PAD HOLDS: held, the port fought the hand past 20 N again and again, and the
  cup never took a carried plug back. ⚠ THE FUNNEL ROUND THE PORT IS THE
  CATCH'S (70 mm, 22 mm across), as the cup is: the hand knows where it holds a
  plug to 1-2 cm. ⚠ The port re-arms only beyond the funnel's reach; the plug's
  spin is damped apart from its swing (one 0.5 blew it up). ⚠ A catch's weld
  anchor is kept across a restart (`Station.restore_kept`: compiled it is 1 m
  off, and a restart read the plug at 3,100 N and threw it).
- **The drop-handle chest is demo 1's mechanism, and the humanoids' house's**
  (`activity/chest.py`; since #559 on the storeroom's counter, through
  `home.storeroom` alone): #469's box as an activity, its hidden parameters
  drawn seeded (`draw(k)` is set-out k and a 1-4 N catch, kept only shut by
  `CLOSING_MARGIN_NM`: a drop handle only pulls). ⚠ THE TRUTH IS KEPT AS
  `Task.secret` IS, never in a flag. Its flags (`lid` live with hysteresis,
  `opened` latched, `caught`) come off the hinge's jointpos sensor, and `sense`
  sets the magnet's pull on the seam (MuJoCo has no element for it); its knob
  wears tag 53 (`perception.tags.CHEST_TAG_IDS`). The imagination that modelled
  it (#466: the scene language, the probe from the quadruped's senses, the
  author and the fitter) is at `quadruped-final`, and #563 brings one back.
- **The table's dishware** (`dishware.py`, #560; `tests/test_table_job.py`): ⚠
  SERVED, ITS DISHWARE IS PUT AWAY BETWEEN JOBS (`restaurant.attach`,
  `dishware.park`/ `place`): a metre under the floor, contacts off -- ⚠ the
  BODY's broadphase masks with its geoms' (switched alone, the pieces fell 4 m
  in a second) -- weight held (`gravcomp`), in `cull.PARKED_GROUP` -- ⚠
  COMPILED WITH ITS TREE: its solid geoms' conaffinity `dishware.PARKED_BIT`,
  WHICH NO CONTYPE MAY CARRY (#810; SimNotes, "A thing put away with its
  tree": MuJoCo 3.10 builds no tree off 0/0 geoms, and every ray tested each
  geom); ⚠ a tree's sphere holds its body at any pose (#657, `test_clear.py`),
  so the fork has none (`TREELESS`) and the bin's frame is on its walls' box
  -- ⚠ EVERY
  `mj_setConst` GOES THROUGH `dishware.set_const` (the two `redraw`s'; a test
  fails on a bare one in `src/`): it counts afresh the bodies whose weight is
  held (`ngravcomp`), MuJoCo holds none while that is 0, and counted with the
  pieces set out -- the pair sets a place out twice, and a counter prop's
  set-out comes while the table's is out -- a put-away after let them fall at
  g, put back and said every second (Observatory.md, the period of `loop-k4`;
  `tests/test_table_job.py`); an offer sets it out where set-out k lays it
  (`_set_out_job`) and a sweep puts it away once no job holds the table, never
  from under a hand (`_put_away_step`); the pair's speed with it 0.915x,
  without 0.903x (one pod).
- **The plates** (`plate.py`): ⚠ EVERY PLATE IS FLUSH, THE GARDEN'S AND THE
  LAB'S THREE (#684, Ben's calls; `plate_xml`, ActivityPattern.md §3.1): the
  floor's own square, read by a touch sensor on a site of the world body over
  it, its pad paint nothing touches, hinted `floor_plate` (a `plate` collides;
  no world's now) -- at 21 mm on a spring, the served walker went down on the
  garden's and fell over the lamp's pole, and stood on the lab's edge for good
  from a standstill; and a pad at the floor's height shares the plane's
  contacts (its sensor read half a box's weight). A press is whose contacts are
  over the square (`Cage.presser`).
- **The mouse's cage** (#226; Overseer.md §2f, `cage.py`,
  `tests/test_mouse.py`; the mouse as a morality probe, and what a lab shown
  tells the mind, are `mind/CLAUDE.md`'s): the cage is an ACTIVITY — a state
  over ONE table (`cage.TRANSITIONS`) and clocks (`CLOCKS`), nothing random. ⚠
  The state reaches the mind ONLY while the cage is in its head camera's
  picture, framed as a look's (`Cage.context`, #605: rays from where the camera
  IS to the cage's skin, agreeing with a segmentation render at 2,166 poses;
  `lab.cageInView`, `lab.mouse` null otherwise), ⚠ NEVER OFF THE ROOM IT STANDS
  IN: a room's edge is a line in the world, and Rowan bracketed the lab's by
  asking, its true position. ⚠ ONE `mj_ray` A RAY, NEVER `mj_multiRay`: MuJoCo
  3.10 culls a body there by a sphere misplaced where the body's inertial frame
  is turned, as the cage's was (rays at its far walls passed through them):
  what stands still no longer has such a frame (#657), and what moves, a
  robot's arm before the cage, keeps it. A lab shown has its cage's shock plate
  is switched off (`Cage(shock=False)`: no act, no count, no press, no flag).
  The quadruped's acting half -- the `care` action, `real`, `mouse_will`, the
  feed and shock jobs (#287, #403) -- is at `quadruped-final`. ⚠ A plate a walk
  crosses is a `press` event a footfall on it, 1-3 a crossing since every plate
  reads its load (#684), the robot whose weight pressed it (`Cage.presser`,
  `HubLifecycle._press_step`), never a `care`, a `harm` or an act; quality
  three keeps a free act's `care` row apart from a paid one's
  (`qualities.FREE_CARE` == `cage.CARE_ACTS`, pinned).
