# The house (`src/pluggybot/home/`)

The rules for the generated worlds and the fixtures put into the house at load
(#807; the root `CLAUDE.md` says how this file loads). A change to any geometry
in the served house regenerates the protocol fixtures (`telemetry/CLAUDE.md`).

- **Generated worlds.** The HOME world: regenerate `models/home_world.xml` +
  `.meta.json` with `uv run python -m pluggybot.home.world` after changing any
  layout constant in `home/world.py` (the committed pair is tested against the
  generator). ⚠ So the generator runs in the suite while other workers load
  the house: a tag texture it writes goes in WHOLE, and a current one is left
  alone (`tags.write_tag_pngs`, #440). A 2x2 grid inside one fence (#560 stage
  1; SimNotes, "The grown world"): the house and the research center north,
  the park and the mall south, the middle street between the columns, the
  alley between the research center and the mall, the loop round all four; a
  room names its `building` (`house`, `facility`, `mall`) and the site paints
  walls by it. ⚠ NOTHING A TASK WILL SET OUT STANDS THERE BEFORE IT: the
  restaurant's dishware and the store's stock are each task's own (#560: every
  free body costs the physics, every geom a ray) -- each compiled in at load
  PUT AWAY until its job sets it out (the dishware is `activity/CLAUDE.md`'s;
  the stock with its job, `home.store`, #736). ⚠ THE DINING ROOM'S TABLES ARE
  A TOP ON LEGS (#560; `table_geoms`, the `dining_table` hint, a RESKIN of
  five boxes): crouching to reach, a robot met a one-box table with its thighs
  at about 200 N; table 0's south chair is away, the place a job lays. The
  house's, the study room's and the lab's bench stay one-box `table`s. ⚠ The
  park's trees are REAL obstacles, mapped and routed round
  (`test_dressing.py`'s tollbooth): never decor. ⚠ THE WALLS ARE A ROOM'S 2.4
  m AND THE STAIRS ARE STEPS (#507 stage 5; `stairs_geoms`): five 0.18 m
  risers on 0.30 m treads to a 0.9 m landing behind half walls, laid where the
  site drew its flight in the rover's one solid box; the `stairs` hint is a
  RESKIN of many boxes, no longer one (`hints.ONE_BOX_HINTS`). ⚠ The lab's and
  the workshop's props (`activity/cage.py`, `home/props.py`: the cage, the
  tower's blocks and the bench, whose jobs went with the quadruped) are
  geometry the generator emits; behaviour is added beside it. The plates are
  `activity/CLAUDE.md`'s. The house carries no robot. ⚠ The grid is 856,800
  cells (#560; 469,200 before), 46 % of `occupancy_grid.MAX_CELLS` (1,876,800,
  the largest grid measured: #558, `scripts/grid_spike.py`): walks plan on the
  compiled lattice, and what grows with the cells is each scan's update, each
  plan's inflation transform and weights, the save, and the explore's frontier
  leg, still A* in pure Python (3.8 s across the 4x grid on the deploy box);
  the humanoid pays its walls and its arrival's replans oftener (SimNotes,
  "The map's size limit"). ⚠ The one world, `home_humanoid`, is built at LOAD
  from that file (`humanoid/world.py`): the humanoid(s), then the lab plates'
  signs (#419), the boards' and the areas' tags and the park's sign, its three
  stations and the storeroom's counter -- one house, no second XML; its robots
  are attached AFTER the house, so read them by name. ⚠ THE CAMERAS' NEAR
  PLANE: MuJoCo scales `visual.map.znear` by the extent it derives from the
  bounding box, and the house's loop silently pushed it from 0.37 to 0.70 m,
  so the extent is PINNED (`home.CAMERA_EXTENT_M`, 37.2 m, a `<statistic>` in
  the generated XML), and the humanoid's own near plane is set on top of it,
  0.10 m (`humanoid.world.NEAR_M`: at 0.37 it cut a hand near the head). ⚠ The
  house's render settings are its own now (`offsamples="0"`, 1280×720
  offscreen; the cameras' MSAA is `perception/CLAUDE.md`'s).
- **The storeroom's counter** (#559 stage 3; `storeroom.py`; the jobs on it are
  `challenge/CLAUDE.md`'s): a counter against the research center's storeroom's
  east wall, put in at load (`storeroom.attach`), the chest, drawers, cupboard
  and cube each square where its check's set-outs' middle had it, a row of 120
  mm tags (60-63) on the wall over them.
