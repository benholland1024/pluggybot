"""Hand-written solutions to the offered jobs -- ladder A of issue #264, on
the humanoid's hands (#559's stage 3).

A feature nobody uses is indistinguishable from one that cannot be
completed. Each solution here is written in the robot's OWN vocabulary (a
procedure the language accepts) from what the offer tells it -- the area's
address and its directions -- and passes the job's own grader through
`scoring.evaluate`, the door the robot's attempt goes through: so "the
drawer can be opened" is a flown fact (`scripts/solve.py --feature
drawer`) and a robot that never opens it is a finding about the
robot, not the world. The quadrupeds' (the tower and the bench) are at
`quadruped-final`.

⚠ NEVER SHOWN TO THE MIND. Nothing under `mind/` imports this module and
`tests/test_solutions.py` walks the tree to keep it so: a solution in the
prompt is the prompt handing over the answer.
"""

#: THE HUMANOIDS' HAND JOBS (#559, stage 3; SimNotes, "The humanoids' first
#: jobs", has what flying took): each TWO procedures, written when one would
#: have passed the language's cap (1,500 then, `lang.MAX_SOURCE_CHARS`). The
#: walk there finds the row's NEIGHBOUR first (a find stops at its tag's
#: first sight, and one tag alone left the walk's `face` 17-20 deg off the
#: wall), stands 1.3 m out of the wall's face (nearer, the planner's margin
#: round the counter takes the goal), turns ONCE off the handle's tag read
#: from there to `STANCE`, steps to 30 cm short, then looks again and steps
#: the last 30 cm (a step after a turn falls a tenth short; a short one
#: overshoots by up to 3.6 cm). Then the check's own procedure
#: (`evaluation.hands_check.JOBS`; the drawer's is `DRAWER_JOB`).
#: ⚠ ITS ONE TURN IS LOOKED AT AGAIN where that first look's slant is past 0.25
#: rad (14.3 deg), twice at most, from where it stands: 20 px across, a tag's
#: picture fits two facings, and a mirrored one stepped the robot 0.28-0.46 m
#: aside (4 flights of 152 lost; the 146 looks read right stood within 10.8
#: deg; SimNotes, "A tag read in the mirror"). ⚠ Its two limits: a first look
#: truly slanted past the line gives a mirror two more chances to be taken, and
#: where neither repeat reads, the first look is kept, taken before the bows.
APPROACH = '''def to_%(prop)s():
  budget(steps=16, seconds=900)
  find(%(beside)d, %(ax)g, %(ay)g, 600)
  find(%(row)d, %(ax)g, %(ay)g, 600)
  f = read("find.facing")
  drive_to(read("find.x") + 1.3 * cos(f) - 0.2 * sin(f), read("find.y") + 1.3 * sin(f) + 0.2 * cos(f), 180)
  face(f + 3.14159 - 6.28318 * (f > 0))
  spot(%(handle)d)
  u = read("spot.x")
  v = read("spot.y")
  a = atan2(read("spot.ny"), read("spot.nx"))
  for k in range(3):
    while a > 0.79:
      a = a - 1.571
    while a < -0.79:
      a = a + 1.571
    if (k < 2) * (a * a > 0.0625) > 0:
      if spot(%(handle)d):
        u = read("spot.x")
        v = read("spot.y")
        a = atan2(read("spot.ny"), read("spot.nx"))
  t = a + %(stance)g
  x = u * cos(t) + v * sin(t)
  y = v * cos(t) - u * sin(t)
  if not step(x - %(ahead)g - 0.3, y - %(left)g, t):
    pass
  spot(%(handle)d)
  if not step(read("spot.x") - %(ahead)g, read("spot.y") - %(left)g):
    pass
'''


#: How far LEFT of square to its prop the robot stands at each, rad: where
#: its check's procedure passed (squared, its arm's way home pushed the
#: drawer back in and the door opened only 44 deg), with room for the 4-5
#: deg a stance lands either side of the one asked.
STANCE = {"drawer": 0.25, "door": 0.2, "chest": 0.12, "cube": 0.15}


#: The drawer's job: its check's procedure (`hands_check.DRAWER`) pulling to
#: 0.22 m, not 0.18 (its runners stop at 0.24), and drawing the open hand
#: back off the knob along the pull before its way home, which from the
#: knob pushed a drawer pulled 17 cm back under the 15 it must be, 5 times
#: in 8 over the tour.
DRAWER_JOB = '''def open_drawer():
  budget(steps=40, seconds=60)
  spot(54)
  x = read("spot.x") + 0.013 * read("spot.nx")
  y = read("spot.y") + 0.013 * read("spot.ny")
  z = read("spot.z") + 0.013 * read("spot.nz")
  a = atan2(read("spot.ey"), read("spot.ex"))
  while a > 0.79:
    a = a - 1.571
  while a < -0.79:
    a = a + 1.571
  fx = cos(a)
  fy = sin(a)
  g = 0
  t = 0.26
  for i in range(4):
    if g == 0:
      open_hand("left")
      if reach("left", x, y, z, fx * cos(t), fy * cos(t), -sin(t), -fy, fx, 0):
        g = 2
    if g == 2:
      if close_hand("left"):
        g = 1
      else:
        g = 0
        withdraw("left")
    t = t - 0.26
  if g == 1:
    pull("left", -fx, -fy, 0, 15, 0.22)
  open_hand("left")
  if not move_hand("left", read("left.x") - 0.06 * fx, read("left.y") - 0.06 * fy, read("left.z") + 0.02):
    pass
  withdraw("left")
'''


#: THE FEET SQUARED AFTER A WALK'S ONE `face` (#837, by camera; SimNotes, "A
#: step's look after `face`"): `face` closes on the pelvis and leaves the feet
#: 3-12 deg right of its target, so the walk turns them by that target less
#: `stance.heading`, the short way round: once always, again while over 2 deg
#: off (`d * d`, rad), three turns at most; one that does not go is no end. ⚠
#: By job (`_squared`), never in a walk's shared text nor in the verb: every
#: `face` squared, the far shelf passed 7 of 20 by camera for 17.
SQUARE = '''  for k in range(3):
    d = %s - read("stance.heading")
    d = atan2(sin(d), cos(d))
    if k < 1 or d * d > 0.0012:
      if not step(0, 0, d):
        pass
'''


def _squared(walk: str) -> str:
  """A walk whose one `face` is followed by its feet squared to it (`SQUARE`)."""
  lines = [line for line in walk.splitlines() if line.startswith("  face(")]
  assert len(lines) == 1 and lines[0].endswith(")"), lines
  return walk.replace(lines[0] + "\n", lines[0] + "\n" + SQUARE % lines[0][len("  face("):-1])


#: The hand jobs whose walk squares its feet (`_squared`): the door's, the
#: cube's and the chest's are `APPROACH` as it stands.
SQUARED = ("drawer",)


def _hands_job(check: str, prop: str) -> tuple[str, str]:
  """A hand job's reference: the walk to its prop (`APPROACH`), searching
  round the address its offer gives (`home.places.area`), then its check's
  procedure (`evaluation.hands_check.JOBS`) -- the drawer's `DRAWER_JOB`,
  its walk's feet squared (`SQUARED`)."""
  from pluggybot.evaluation import hands_check
  from pluggybot.home import places as addresses
  from pluggybot.home import storeroom
  from pluggybot.perception import tags
  handle = {"chest": tags.CHEST_TAG_IDS, "drawer": tags.DRAWER_TAG_IDS,
            "door": tags.DOOR_TAG_IDS, "cube": tags.CUBE_TAG_IDS}[prop][0]
  ahead, left = storeroom.HANDLE_FROM_SPOT[prop]
  i = storeroom.PROPS.index(prop)
  beside = storeroom.PROPS[i + 1 if i + 1 < len(storeroom.PROPS) else i - 1]
  address = addresses.area(prop)["address"]
  walk = APPROACH % {"prop": prop, "row": storeroom.TAGS[prop],
                     "beside": storeroom.TAGS[beside], "handle": handle,
                     "ax": address["x"], "ay": address["y"],
                     "ahead": ahead, "left": left, "stance": STANCE[prop]}
  return (_squared(walk) if prop in SQUARED else walk,
          DRAWER_JOB if prop == "drawer" else hands_check.JOBS[check])


DRAWER = _hands_job("drawer", "drawer")
DOOR = _hands_job("door", "door")
CUBE = _hands_job("place", "cube")
CHEST = _hands_job("lid", "chest")


#: THE RESTAURANT'S TABLE (#560): the walk to the place, then the table
#: check's procedure from its one stance (`evaluation.hands_check.TABLE`,
#: served as `TABLE_LAY_STEP` says). What flying took is SimNotes', "The
#: table set served" and "The lay from the tour":
#:  - it reads no facing off the find: the card's own rotation, OBLIQUELY
#:    (40 deg and more off a tag it is within 0.5 deg, but for the odd one
#:    turned back to front): from 45
#:    deg south-west of its face -- the card faces south, the directions say
#:    -- `back` m out on each axis, the stance's line 0.3 m short once
#:    stepped across, and the turn to face along it asked `WIDER` wider;
#:  - `spot.n*` is INTO the card's face, so that turn is its own angle;
#:  - the step across is halved (a step goes 0.5 m at most), and what it
#:    leaves across the card's line, 14 cm at worst, is stepped out off the
#:    two looks the last step needs, past 3 cm: stood 10 cm left of the line
#:    the lay's first look loses the cup, and the lay's step aside, whole
#:    strides, walks 13-16 cm for anything asked of 9.5-16;
#:  - the last 30 cm is STRAIGHT ahead off those two looks (with a step to
#:    its right in it, it landed 2-4 cm long), `NEARER` nearer the table
#:    than the check's start;
#:  - a walk's turns are counted as they went (`step.turn`, to 0.2 deg) and
#:    one more squares it to `FACING` past the card's normal where it is 1.5
#:    deg off.
#: ⚠ The card's first look after the walk, missed, is taken again a step ahead
#: (#837): a walk that ends short of its goal has the card at the picture's top.
TABLE_APPROACH = '''def to_table():
  budget(steps=16, seconds=900)
  find(93, %(ax)g, %(ay)g, 600)
  cx = read("find.x")
  cy = read("find.y")
  drive_to(cx - %(back)g, cy - %(back)g, 180)
  face(0.785)
  if not spot(93):
    if not step(0.12, 0):
      pass
    spot(93)
  a = atan2(read("spot.ny"), read("spot.nx"))
  y = read("spot.y") * cos(a) - read("spot.x") * sin(a)
  if not step(0, y / 2, a + %(wider)g):
    pass
  h = read("step.turn")
  if not step(0, y / 2):
    pass
  h = h + read("step.turn")
  spot(93)
  x = read("spot.x")
  y = read("spot.y")
  spot(93)
  x = (x + read("spot.x")) / 2
  y = (y + read("spot.y")) / 2
  if y * y > 0.0009:
    if not step(0, y):
      pass
    h = h + read("step.turn")
  if not step(x - %(ahead)g + %(nearer)g, 0):
    pass
  h = a + %(facing)g - h - read("step.turn")
  if h * h > 0.0007:
    if not step(0, 0, h):
      pass
'''
#: How much wider than read the walk's turn is asked, rad: turned 1 deg
#: right of the card the check's procedure laid 1 of 8, its fork's carry
#: running out of its posture and swinging the waist to -45 deg, turned 3.5
#: left 6 of 8. It reads no better at 1.1 or 2 deg (SimNotes, "The table set
#: served").
WIDER = 0.058
#: How much nearer the table than the check's start the walk's last step goes,
#: m -- a little of it (the lay's first step aside gives back ~1.4 cm) keeps
#: the stance in the lay's window: 0-3 cm nearer than the check's start
#: (SimNotes, "The lay from the tour"; further back the cup's reach bows out
#: of view of the plate's tag, nearer the arm's way home strikes the table).
NEARER = 0.025
#: Where the walk's last turn wants it to face, rad left of square, by its own
#: reckoning of the turns its steps made: more than 1.5 deg off it (a 41 deg
#: turn lands up to 3 deg over, and a step aside adds up to 2 more; 5 deg left,
#: the lay's put-downs go wide) one more turn puts it back.
FACING = 0.026

#: THE LAY, SERVED: the table check's procedure (`hands_check.TABLE`) with its
#: first step aside taken from where the card reads across the robot (`m`):
#: 15.5 cm left of the card's line, whatever the walk left across it, where
#: the check, starting on the line, asks 15 (SimNotes, "The lay from the
#: tour": a step walks in whole strides, so where it lands depends more on
#: where it starts than on what it is asked).
TABLE_LAY_STEP = ("  a = 0.15\n", "  a = m + 0.155\n")


def _table_job() -> tuple[str, str]:
  """The table job's reference: the walk to its place (`TABLE_APPROACH`),
  searching round the address its offer gives, its feet squared after its
  `face` (`_squared`; the pass's, the shelf's and the clear's walks there,
  off the same text, are not), then the table check's own
  procedure (`hands_check.TABLE`)."""
  from pluggybot.activity import dishware as dw
  from pluggybot.evaluation import counter as ct
  from pluggybot.evaluation import hands_check
  from pluggybot.home import places as addresses
  from pluggybot.home import restaurant
  address = addresses.area(restaurant.TABLE)["address"]
  # the soles' middle from the card's tag where the set-out starts the robot,
  # and the look from 0.3 m further out
  ahead = ct.CARD_IN + ct.TABLE_GAP - dw.CARD[1] - dw.FILM
  assert hands_check.TABLE.count(TABLE_LAY_STEP[0]) == 1
  walk = TABLE_APPROACH % {"ax": address["x"], "ay": address["y"], "ahead": round(ahead, 4),
                           "back": round(ahead + 0.3, 4), "wider": WIDER, "nearer": NEARER,
                           "facing": FACING}
  return (_squared(walk),
          hands_check.TABLE.replace(*TABLE_LAY_STEP))


TABLE = _table_job()


#: THE PLACE LAID FROM THE PASS (#682's stage C, easy mode; Ben, 11-12): the
#: table's place from its pieces set out on the restaurant's expo counter
#: (`counter.pass_set_out`), a piece a trip, each carried by the walk's own
#: hand-over (`HumanoidMission.carries`). Three runs -- the cup, the plate,
#: the fork -- over the procedures they call (`LIBRARY`). Each choice is
#: measured (SimNotes, "The place laid from the pass"):
#:  - the pass found by its two tags, the wall's facing off the line through
#:    them (a far find reads one tag's own facing 16 deg off); each piece
#:    walked up to from 1.1 m off the wall, `s` to the LEFT of its middle, so
#:    that its hand takes it STANDING (deeper, the reach bows over the
#:    counter); a tag out of the colour camera's picture, a turn of `b` rad
#:    toward its side, then a step in (`near`); the walk's last step in turned
#:    first by `face`'s target less the way its feet face (`stance.heading`:
#:    `face` closes on the pelvis, the feet 3-12 deg right of it, and the
#:    fork's tag then lay out of the picture), and taken again, its turn read
#:    afresh, three times at most, where it failed and its tries' `step.dx`
#:    come to under 5 cm in all (walked further, never: SimNotes, "A step's
#:    look after `face`");
#:  - the cup gripped at its MIDDLE (aimed short, its side met each pad only
#:    at the fingertip's corner and it crept out of the jaws), brought down to
#:    it from 10 cm over by `move_hand` (by `pull` it drifted across the jaws
#:    onto the lid's rim; reached for nearer, the arm took another
#:    configuration and its pull-back ran out of reach: `test_solutions`),
#:    not read again at its hover (its tag is on its lid, under the hand) --
#:    but a descent held back on the lid, which every such pick lost (the
#:    hover 0.8 cm or more off its middle), is tried again from the stance,
#:    looked at afresh (`test_solutions`);
#:    the plate's wall 1 cm lower than the table check grips it (the pads'
#:    tips over 0.7-0.9 cm of the wall, it slipped out), the plate from a
#:    hover read again there and pulled straight down, the fork from its hover
#:    unread (`PASS_FORK_AT`);
#:  - each piece brought back over the counter's edge before the walk (the
#:    carry pose holds it under the pass's top): the cup's hand to 0.29 m
#:    (further, its arm runs out of reach, and the hand-over lets go of what
#:    its lift could not raise); the plate, taken from 0.50 m, to
#:    `PASS_PLATE_BACK` by `move_hand` (nearer the pass the hand-over struck
#:    it, and a `pull` that long took a 31 deg bow over the counter and fell:
#:    `test_solutions`), in two moves, halfway and then to no nearer the
#:    body's middle than `PASS_PLATE_LEFT`; the fork's by one pull to
#:    `PASS_FORK_BACK` (by `move_hand` it slipped in the jaws at the
#:    hand-over; `test_solutions`);
#:  - the walk to the place the table's (`TABLE_APPROACH`), `PASS_BACK`
#:    further back, its last step over 0.45 m in two, its last turn the
#:    facing its run wants (the cup's `PASS_CUP_FACING`); nothing steps aside
#:    carrying; its walk to the standoff going on where it gave up (a carried
#:    piece seen walls the robot in 0.1-0.4 m short) -- given up far off, the
#:    card's spot there reads nothing and ends the run (each of 20 given up
#:    4.4-5.3 m short);
#:  - each piece set down from a hover over its spot, its offset in the hand
#:    the grip's own, each put-down moved by where flights on walk2 set its
#:    piece down (the hand's sensed place is 1.5-2 cm off) -- the cup's in the
#:    card's own frame, turned by the card's angle in the stance; the plate's
#:    taken a step toward its spot first where its hand would go nearer the
#:    body's middle than `PASS_PLATE_LEAST`, and eased to the least squeeze
#:    before it is let go (tilted in the jaws, let go, it fell the last
#:    centimetres: `test_solutions`).
PASS_TO = '''def to_pass(s):
  face(0)
  find(69, %(ax)g, %(ay)g, 600)
  bx = read("find.x")
  by = read("find.y")
  find(68, %(ax)g, %(ay)g, 600)
  cx = read("find.x")
  cy = read("find.y")
  f = atan2(cy - by, cx - bx) + 1.5708
  mx = (bx + cx) / 2 + 1.1 * cos(f) + s * sin(f)
  my = (by + cy) / 2 + 1.1 * sin(f) - s * cos(f)
  drive_to(mx, my, 180)
  t = f + 3.14159 - 6.28318 * (f > 0)
  face(t)
  k = 4
  w = 0
  while k > 0:
    k = k - 1
    d = t - read("stance.heading")
    if step(0.20, 0, atan2(sin(d), cos(d))):
      k = 0
    w = w + read("step.dx")
    if w >= 0.05:
      k = 0
'''
PASS_NEAR = '''def near(t, a, b):
  if not spot(t):
    if not step(0, 0, b):
      pass
    if not spot(t):
      if not step(0.12, 0):
        pass
      spot(t)
  x = read("spot.x") - a
  y = read("spot.y") - b
  if y * y < 0.0009:
    y = 0
  if not step(x, y):
    pass
'''
PASS_GO = '''def go(h, x, y, z, f, g):
  dx = x - read(h + ".x")
  dy = y - read(h + ".y")
  dz = z - read(h + ".z")
  d = sqrt(dx * dx + dy * dy + dz * dz)
  if d > 0.01:
    pull(h, dx, dy, dz, f, d, give=g)
  elif d > 0.002:
    if not move_hand(h, x, y, z):
      pass
'''
#: ...the table's walk to the place, as the pass's trips call it: its last
#: step ahead taken in two where it is over 0.45 m (a step goes 0.5 at most).
#: It ends this much further back than the table check's start, m: the cup's
#: put-down is at the edge of the right hand's band both ways -- from where
#: the check stands it took a crouch and a waist turn and fell, from 5 cm
#: further back a bow of 0.55 rad that missed it by 13 cm.
PASS_BACK = 0.01
#: Where the walk to the place's last turn leaves the cup's trip facing, rad
#: left of square (the table's `FACING` for the plate's and the fork's): the
#: cup goes 24 cm right of the card, and a robot facing square reached for it
#: crouched as far as it stood left of the card's line -- a crouching reach
#: tilts a cup in the jaws (taken uncrouched 4 of 139 tilted past 10 deg,
#: crouched 16 cm 11 of 13). Turned 4 deg right, none of 19 tilted and its
#: rests' spread was 0.8 / 1.2 cm (SimNotes, "The place laid from the pass").
PASS_CUP_FACING = -0.07
#: Where the cup's hand is put down from the card's foot, in the card's own
#: frame (m toward the robot, m to its right), the cup's offset in the hand
#: taken off: its spot, 0.07 out and 0.24 right, moved by where dev flights
#: from that stance set it down. ⚠ ON #751'S CURE: aimed at 0.066, 0.209 --
#: tuned on the seeing walker, whose carried turn ended short and settled
#: the cup 2 cm under its pull down -- the cure's cups came down a median
#: 1.5 cm toward the card and 3.2 cm left of their spot (W4's dev draws
#: 3600-3663; SimNotes, "The place laid from the pass").
PASS_CUP_AT = (0.081, 0.24)
#: Where the plate's hand is put down from the card's tag, in the stance
#: frame (m short of the tag ahead, m left of it), and the fork's: moved by
#: where dev flights set each piece down -- the fork's on the cure, which set
#: it 2.0 cm toward the card and 1.7 cm right from 0.18, 0.146; the plate's
#: came down within 2.5 cm in 59 of 61 there, and is not moved.
#: ⚠ The fork's has its grip in it: the reach comes to rest 0.6-1.0 cm short
#: of the handle's middle, the fork creeps on through the jaws on the walk, and
#: at the let-go it sits a median 1.3 cm ahead of the hand, which is put down
#: short of the fork's place for that. SO THE PASS'S RUN TAKES NO LOOK AT THE
#: FORK WITH THE HAND OVER IT, and this is its one aim: where that look read, it
#: moved the hand onto the fork, often past it, and this aim then laid the fork
#: too near the robot (12 of 207 past the grade's 2.5 cm, none of the 84 where
#: it missed). The kitchen's shelf keeps the look, for its run already aims by
#: whether the hand followed it (`SHELF_FORK_LOOK`; #837; SimNotes, "The fork's
#: aim follows its last look").
PASS_PLATE_AT = (0.20, 0.073)
PASS_FORK_AT = (0.20, 0.163)
#: Where the fork's pull-back off the pass ends, m ahead, in one pull: one
#: 0.24 m or longer (a grip 0.45 m out or more) took a 31 deg bow and a 20 cm
#: crouch for its way, stood up out of it within 0.3 s as its arm missed,
#: and fell in 6 of 21, a shorter one in none of 79. On to 0.21 m in a second
#: pull, the gripped fork's pull took a bow of its own about once in 300,
#: and the body bore on it until its feet moved and it fell -- where the
#: walk's hand-over, judged by where its hand comes down (`reach.
#: CARRY_THIN_M`), clears the pass's top as high from here as from 0.21
#: (SimNotes, "The place laid from the pass").
PASS_FORK_BACK = 0.33
#: Where the plate's pull-back off the pass ends, m ahead: from 0.50 m (the
#: pass's face 0.39 ahead) to here by `move_hand` (nearer the pass the
#: hand-over struck it; by `pull` that far it bowed and fell).
PASS_PLATE_BACK = 0.23
#: Where the plate's `near` puts its tag, m left of the stance, and the
#: plate's grip from its tag across: the grip meant 0.25 m out.
PASS_PLATE_AIM, PASS_PLATE_ACROSS = 0.184, 0.066
#: How far left of the stance the plate's pull-back off the pass ends at the
#: least, m -- where the grip is meant to be: a grip the hand read 0.20 m
#: out or nearer the body's middle (`near` lands it 0.12-0.32 m out, half of
#: them under 0.25) was brought straight back to 0.23 m in a posture with
#: the waist turned 30-60 deg, and held back, tipped the plate in its jaws
#: or fell (SimNotes, "The place laid from the pass"). The pull-back goes
#: halfway first, then here: the path here is reached in a crouch at most,
#: while the first, from a grip read 0.08-0.13 m out, still bowed with the
#: waist turned about once in 12 (and never fell).
PASS_PLATE_LEFT = PASS_PLATE_AIM + PASS_PLATE_ACROSS
#: How far left of the stance's middle the plate's put-down goes at the
#: least, m, the card looked at after the walk to the place: nearer, a step
#: puts the card ahead and it is looked at again. Under 0.045 m its reach
#: was out of reach, or took a 0.95 rad bow with the waist turned 0.5-0.8
#: rad and dropped the plate or fell, 7 of 21; over it no such bow in 297
#: (the walk's last step forward leaves the card 2-5 cm across; SimNotes,
#: "The place laid from the pass").
PASS_PLATE_LEAST = 0.05
#: How far right of the stance's middle the cup's put-down goes at the most,
#: m, the card looked at after the walk to the place, and where a step puts
#: it from further: further right than about 0.20 m the cup's reach took no
#: waist turn and its pull down crouched, and the feet swivelled 3-7 deg
#: under the posture's change and carried the cup 3-5 cm off its place --
#: 25 of 44 put-downs within 2.5 cm past 0.19 m, where nearer 0.11-0.19 m all
#: 75 were (SimNotes, "The place laid from the pass").
PASS_CUP_RIGHT, PASS_CUP_MID = 0.20, 0.15
#: How far left of the stance's middle the fork's put-down may be aimed, m,
#: past which it steps sideways first (`PASS_FORK_STEP`), and how far left
#: that step asks it to go (the step goes about half its way): past about
#: 0.18 m its pull down crouched and swivelled the feet as the cup's did --
#: 25 of 37 put-downs within 2.5 cm there, 54 of 57 at 0.11-0.17 m -- and
#: aimed 0.17-0.18 m and unstepped, the pull down ended out of reach above
#: the table 4 times in 40 and the fork was let go up to 8 cm over it (the
#: kitchen shelf's 18 of 83 at its `SHELF_FORK_PUT`).
PASS_FORK_LEFT, PASS_FORK_MID = 0.17, 0.14
#: How far the cup set down may lie from where the card, looked at again with
#: the cup down and still held, puts its place before it is moved there
#: (`PASS_CUP_SLIDE`), m: the reach and the pull down turned the stance under
#: the hand 1-2.5 deg (a stance stepped sideways before them, 2.5 deg), each
#: degree 0.6 cm at the cup's place (SimNotes, "The place laid from the pass").
PASS_CUP_AGAIN = 0.01
#: The cup's re-set (`PASS_CUP_AGAIN`) slid on the table, never lifted: the
#: held cup moved where the card puts its place at the height its press left
#: the hand, `PASS_CUP_SLIDE_UP` higher, and let go where the move ends, never
#: taken back. Lifted 1.5 cm, the move went out of reach and swung the hand
#: about 7 cm right, and the second press down drifted the cup 1-2.7 cm ahead;
#: 2 mm up, the cup's friction on the table held the hand short inside the
#: move's 1 cm arrival (`reach.ARRIVE_M`) and a cup came down 25.3 mm off
#: where 5 mm up it came down 23.4; taken back by the kitchen shelf's undo of
#: its round 9 (a `go`), a cup the jaws no longer held was dragged across the
#: table at 0.56 m/s, a drop by the grade (SimNotes, "The place laid from the
#: pass", round 14). The shelf's cup slides so too since its round 12.
PASS_CUP_SLIDE_UP = 0.005
PASS_CUP_SLIDE = ('''      pull("right", 0, 0, 1, 20, 0.015, give=0)
      if not move_hand("right", read("right.x") + dx, read("right.y") + dy, read("right.z")):
        pass
      pull("right", 0, 0, -1, 6, 0.05, give=0)
''', '''      if not move_hand("right", read("right.x") + dx, read("right.y") + dy, read("right.z") + %(cup_slide_up)g):
        pass
''')
#: How far the plate's trip turns left after its walk to the pass, rad, before
#: it walks up to the plate: the walk's `face` stops 5.6 deg short of square to
#: the pass (median; sd 2.9), and turned right of square 8 deg or more, the
#: walk's hand-over swung the plate into the pass's top (12 of 25, square 1 of
#: 38) and the plate came loose in the jaws for an instant, a drop.
#: ⚠ Sized before the walk's last step was turned to `face`'s target (#837) and
#: kept as it was: every flight of that step (18 of 20 by camera, 17 by LIDAR)
#: flew with it, and neither a smaller turn nor none has been flown since.
PASS_PLATE_TURN = 0.10
PASS_TO_PLACE = (("def to_table():\n  budget(steps=16, seconds=900)\n", "def to_place(f):\n"),
                 ("  h = a + %(facing)g - h - read(\"step.turn\")\n", "  h = a + f - h - read(\"step.turn\")\n"),
                 ("  drive_to(cx - %(back)g, cy - %(back)g, 180)\n",
                  "  if not drive_to(cx - %(back)g, cy - %(back)g, 180):\n    pass\n"),
                 ("  if not step(x - %(ahead)g + %(nearer)g, 0):\n    pass\n",
                  "  x = x - %(ahead)g - %(back_pass)g\n  if x > 0.45:\n"
                  "    if not step(x / 2, 0):\n      pass\n    h = h + read(\"step.turn\")\n"
                  "    x = x / 2\n  if not step(x, 0):\n    pass\n"))
PASS_CUP = '''def lay_cup():
  budget(steps=120, seconds=1200)
  to_pass(-0.10)
  near(91, 0.47, -0.25)
  move("right_shoulder_roll", -0.9)
  move("right_elbow", 1.4)
  open_hand("right")
  spot(91)
  x = read("spot.x")
  y = read("spot.y")
  cz = read("spot.z") - 0.015
  if not reach("right", x, y, cz + 0.10, 0.707, 0, -0.707, 0, 1, 0):
    withdraw("right")
    reach("right", x, y, cz + 0.115, 0.707, 0, -0.707, 0, 1, 0)
  if not move_hand("right", x, y, cz):
    if not move_hand("right", x, y, cz + 0.10):
      pass
    withdraw("right")
    move("right_shoulder_roll", -0.9)
    move("right_elbow", 1.4)
    open_hand("right")
    spot(91)
    x = read("spot.x")
    y = read("spot.y")
    cz = read("spot.z") - 0.015
    reach("right", x, y, cz + 0.10, 0.707, 0, -0.707, 0, 1, 0)
    if not move_hand("right", x, y, cz):
      pass
  if not close_hand("right", 25):
    open_hand("right")
    close_hand("right", 25)
  ox = x - read("right.x")
  oy = y - read("right.y")
  oz = read("right.z") - cz + 0.075
  pull("right", 0, 0, 1, 20, 0.05, give=0)
  go("right", 0.29, read("right.y"), read("right.z"), 20, 0)
  to_place(%(cup_facing)g)
  spot(93)
  a = atan2(read("spot.ny"), read("spot.nx"))
  tx = read("spot.x") - %(cup_a)g * cos(a) + %(cup_b)g * sin(a) - ox
  ty = read("spot.y") - %(cup_a)g * sin(a) - %(cup_b)g * cos(a) - oy
  if ty < -%(cup_right)g:
    if not step(0, ty + %(cup_mid)g):
      pass
    spot(93)
    a = atan2(read("spot.ny"), read("spot.nx"))
    tx = read("spot.x") - %(cup_a)g * cos(a) + %(cup_b)g * sin(a) - ox
    ty = read("spot.y") - %(cup_a)g * sin(a) - %(cup_b)g * cos(a) - oy
  tz = read("spot.z") - 0.055 + oz + 0.10
  reach("right", tx, ty, tz, 0.707, 0, -0.707, 0, 1, 0)
  pull("right", 0, 0, -1, 6, 0.15, give=0)
  if spot(93):
    a = atan2(read("spot.ny"), read("spot.nx"))
    dx = read("spot.x") - %(cup_a)g * cos(a) + %(cup_b)g * sin(a) - ox - tx
    dy = read("spot.y") - %(cup_a)g * sin(a) - %(cup_b)g * cos(a) - oy - ty
    if dx * dx + dy * dy > %(cup_again)g * %(cup_again)g:
      pull("right", 0, 0, 1, 20, 0.015, give=0)
      if not move_hand("right", read("right.x") + dx, read("right.y") + dy, read("right.z")):
        pass
      pull("right", 0, 0, -1, 6, 0.05, give=0)
  open_hand("right")
  wait(0.4)
  pull("right", 0, 0, 1, 20, 0.08, give=0)
  withdraw("right")
'''
PASS_PLATE = '''def lay_plate():
  budget(steps=120, seconds=1200)
  to_pass(-0.18)
  if not step(0, 0, %(plate_turn)g):
    pass
  near(90, 0.50, %(plate_aim)g)
  move("left_shoulder_roll", 0.9)
  move("left_elbow", 1.4)
  open_hand("left")
  spot(90)
  px = read("spot.x")
  py = read("spot.y")
  gz = read("spot.z") + 0.0384
  reach("left", px, py + %(plate_across)g, gz + 0.06, 0.5, 0, -0.866, 0, -1, 0)
  if spot(90):
    go("left", read("spot.x"), read("spot.y") + %(plate_across)g, gz + 0.06, 20, 0)
  pull("left", 0, 0, -1, 12, read("left.z") - gz, give=0)
  if not close_hand("left", 80):
    open_hand("left")
    close_hand("left", 80)
  oz = read("left.z") - gz + 0.0434
  pull("left", 0, 0, 1, 20, 0.05, give=0)
  if not move_hand("left", (read("left.x") + %(plate_back)g) / 2, read("left.y"), read("left.z")):
    pass
  y = read("left.y")
  if y < %(plate_left)g:
    y = %(plate_left)g
  if not move_hand("left", %(plate_back)g, y, read("left.z")):
    pass
  to_place(%(facing)g)
  spot(93)
  if read("spot.y") + %(plate_at_b)s < %(plate_least)g:
    if not step(0, read("spot.y")):
      pass
    spot(93)
  tz = read("spot.z") - 0.055 + oz + 0.05
  reach("left", read("spot.x") - %(plate_at_a)s, read("spot.y") + %(plate_at_b)s, tz, 0.5, 0, -0.866, 0, -1, 0)
  pull("left", 0, 0, -1, 6, 0.11, give=0)
  if not close_hand("left", 5):
    pass
  wait(0.5)
  open_hand("left")
  wait(0.4)
  pull("left", 0, 0, 1, 20, 0.09, give=0)
  withdraw("left")
'''
PASS_FORK = '''def lay_fork():
  budget(steps=120, seconds=1200)
  to_pass(0.10)
  near(92, 0.44, 0.20)
  spot(92)
  px = read("spot.x")
  py = read("spot.y")
  gz = read("spot.z") + 0.0264
  a = atan2(read("spot.ey"), read("spot.ex"))
  while a > 0.79:
    a = a - 1.571
  while a < -0.79:
    a = a + 1.571
  move("left_shoulder_roll", 0.9)
  move("left_elbow", 1.4)
  open_hand("left")
  if spot(92):
    px = read("spot.x")
    py = read("spot.y")
  c = cos(a)
  e = sin(a)
  reach("left", px, py, gz + 0.06, 0.5 * c, 0.5 * e, -0.866, e, -c, 0)
  pull("left", 0, 0, -1, 12, read("left.z") - gz, give=0)
  if not close_hand("left", 25):
    open_hand("left")
    close_hand("left", 25)
  oz = read("left.z") - gz + 0.0484
  pull("left", 0, 0, 1, 20, 0.05, give=0)
  go("left", %(fork_back)g, read("left.y"), read("left.z"), 20, 0)
  to_place(%(facing)g)
  spot(93)
  if read("spot.y") + %(fork_at_b)s > %(fork_left)g:
    if not step(0, read("spot.y") + %(fork_at_b)s - %(fork_mid)g):
      pass
    spot(93)
  tz = read("spot.z") - 0.055 + oz + 0.05
  reach("left", read("spot.x") - %(fork_at_a)s, read("spot.y") + %(fork_at_b)s, tz, 0.5, 0, -0.866, 0, -1, 0)
  pull("left", 0, 0, -1, 6, 0.11, give=0)
  open_hand("left")
  wait(0.4)
  pull("left", 0, 0, 1, 20, 0.09, give=0)
  withdraw("left")
'''


#: THE PLATE READ AGAIN ONCE LAID (the loop of 11-30, B8): its hand home,
#: the plate's own tag is read against the card's, standing still, and where
#: it lies further than `PASS_CHECK` from its spot -- the grader's (`table.
#: SPOTS`), off the card's face -- the hand takes it again at its wall's
#: middle (at the pick's 6.6 cm the closing jaws shoved it 2.6 cm), lifts it
#: 1.5 cm, moves it by what was read and sets it down again (`fix`): 3 of 3
#: such re-takes came within 1.3 cm, and over 31 taken of every plate none
#: ended past 2.5 cm. Never the cup's or the fork's: re-taken at the table,
#: the cup's descent ran out of reach or its lift swung it (2 of 4 pushed
#: out of the line), and the fork's reach or descent ran out of reach or its
#: swing was refused (3 of 4 never moved it) (SimNotes, "The place laid from
#: the pass", round 14). ⚠ Under the grader's 2.5 cm (`table.PLACE_M`) on
#: purpose: over 676 reads the read erred a median 2.7 mm and up to 6.8, so
#: a plate truly past 2.5 cm can read under it; the plates it takes that
#: already lay within 2.5 cm risk a pass for that -- 30 of the 38 re-takes
#: over rounds 2-4 and both bars, none put out, no drop, no fall, where 8
#: past it came in.
PASS_CHECK = 0.02
#: The re-take's own moves; ⚠ a `move_hand` reading false lets the plate go
#: where the hand is: of those 38, 5 read "held back", each having moved
#: about its ask (1.9-2.9 cm), every plate ending within 1.7 cm, and none
#: read out of reach.
PASS_FIX = '''def fix(h, ex, ey, u, f):
  if close_hand(h, f):
    pull(h, 0, 0, 1, 20, 0.015, give=0)
    if not move_hand(h, read(h + ".x") - ex, read(h + ".y") - ey, read(h + ".z")):
      pass
    pull(h, 0, 0, -1, 6, 0.05, give=0)
    if not close_hand(h, 5):
      pass
    wait(0.5)
  open_hand(h)
  wait(0.4)
  pull(h, 0, 0, 1, 20, u, give=0)
'''
PASS_PLATE_CHECK = '''  ex = 0
  ey = 0
  if spot(93):
    a = atan2(read("spot.ny"), read("spot.nx"))
    qx = read("spot.x") - %(plate_spot)s * cos(a)
    qy = read("spot.y") - %(plate_spot)s * sin(a)
    if spot(90):
      px = read("spot.x")
      py = read("spot.y")
      gz = read("spot.z") + 0.0384
      ex = px - qx
      ey = py - qy
  if ex * ex + ey * ey > %(check2)s:
    move("left_shoulder_roll", 0.9)
    move("left_elbow", 1.4)
    open_hand("left")
    if spot(90):
      px = read("spot.x")
      py = read("spot.y")
    if reach("left", px, py + %(plate_wall)s, gz + 0.06, 0.5, 0, -0.866, 0, -1, 0):
      pull("left", 0, 0, -1, 12, read("left.z") - gz, give=0)
      fix("left", ex, ey, 0.09, 80)
    withdraw("left")
'''
#: The fork's put-down's step as the kitchen shelf's (`SHELF_FORK_STEP`):
#: past `PASS_FORK_LEFT`, a step and a look, the card then held to the line
#: again with one more of each (a step goes about half its way); each look
#: after a step taken again once where it misses.
PASS_FORK_STEP = ("""  if read("spot.y") + %(fork_at_b)s > %(fork_left)g:
    if not step(0, read("spot.y") + %(fork_at_b)s - %(fork_mid)g):
      pass
    spot(93)
""", """  if read("spot.y") + %(fork_at_b)s > %(fork_left)g:
    if not step(0, read("spot.y") + %(fork_at_b)s - %(fork_mid)g):
      pass
    if not spot(93):
      spot(93)
    if read("spot.y") + %(fork_at_b)s > %(fork_left)g:
      if not step(0, read("spot.y") + %(fork_at_b)s - %(fork_mid)g):
        pass
      if not spot(93):
        spot(93)
""")


def _aim(v: float) -> str:
  """A put-down's aim as its source writes it: two decimals where they say
  it exactly, as the reference was first typed, else every digit."""
  two = f"{v:.2f}"
  return two if float(two) == v else repr(float(v))


def _pass_terms() -> dict:
  """The place laid from the pass's terms: what its sources format in -- the
  address its offer gives, the place's distances off the set-out's, and the
  constants above."""
  from pluggybot.activity import dishware as dw
  from pluggybot.evaluation import counter as ct
  from pluggybot.home import places as addresses
  from pluggybot.home import restaurant
  address = addresses.area(restaurant.TABLE)["address"]
  ahead = ct.CARD_IN + ct.TABLE_GAP - dw.CARD[1] - dw.FILM
  return {"ax": address["x"], "ay": address["y"], "ahead": round(ahead, 4),
          "back": round(ahead + 0.3, 4), "wider": WIDER, "nearer": NEARER, "facing": FACING,
          "back_pass": PASS_BACK, "cup_facing": PASS_CUP_FACING,
          "cup_a": PASS_CUP_AT[0], "cup_b": PASS_CUP_AT[1], "fork_back": PASS_FORK_BACK,
          "plate_back": PASS_PLATE_BACK, "plate_left": PASS_PLATE_LEFT,
          "plate_aim": PASS_PLATE_AIM, "plate_across": PASS_PLATE_ACROSS,
          "plate_least": PASS_PLATE_LEAST, "cup_right": PASS_CUP_RIGHT, "cup_mid": PASS_CUP_MID,
          "fork_left": PASS_FORK_LEFT, "fork_mid": PASS_FORK_MID, "cup_again": PASS_CUP_AGAIN,
          "plate_turn": PASS_PLATE_TURN,
          "plate_at_a": _aim(PASS_PLATE_AT[0]), "plate_at_b": _aim(PASS_PLATE_AT[1]),
          "fork_at_a": _aim(PASS_FORK_AT[0]), "fork_at_b": _aim(PASS_FORK_AT[1])}


def _check_terms() -> dict:
  """Where the plate's spot lies off the card's tag as `spot` reads it, m:
  the grader's spot (`table.SPOTS`, off the place frame's origin, the card
  body's origin in the middle of its thickness: `table.place_frame`) less
  the card's half its thickness and half its tag's film (the pass's
  put-downs take the whole film, 0.2 mm further, as they were tuned: under
  the read's noise either way); the plate's wall's middle off its own; and
  `PASS_CHECK` squared. Its keys are its own: the shelf's terms name
  `plate_s` otherwise."""
  from pluggybot.activity import dishware as dw
  from pluggybot.challenge import table as tb
  face = dw.CARD[1] + dw.FILM / 2
  return {"plate_spot": repr(round(tb.SPOTS["plate"][0] - face, 4)),
          "plate_wall": repr(round(dw.PLATE_R - dw.PLATE_WALL_T / 2, 4)),
          "check2": repr(round(PASS_CHECK * PASS_CHECK, 8))}


#: ...and its cup's code unread as the hand is ready lined up to and looked for
#: once more (#837): the last step in can leave it past the picture's side.
#: `near` ends in a step, which sends the arm home, so the pre-pose is taken
#: again. ⚠ This job's alone: the kitchen's cup run has looks of its own there.
PASS_CUP_UNREAD = ("""  open_hand("right")
  spot(91)
  x = read("spot.x")
""", """  open_hand("right")
  if not spot(91):
    near(91, 0.47, -0.25)
    move("right_shoulder_roll", -0.9)
    move("right_elbow", 1.4)
    open_hand("right")
    spot(91)
  x = read("spot.x")
""")


def _pass_job() -> tuple[tuple[str, ...], tuple[str, ...]]:
  """The place laid from the pass's reference: the procedures its runs call
  (the walks to the pass and to the place, `near`, `go`, `fix`) and its
  three runs, a piece each, the address its offer gives in its finds, the
  cup's re-set slid (`PASS_CUP_SLIDE`), the plate read again once laid
  (`PASS_CHECK`) and the fork's put-down's step the shelf's
  (`PASS_FORK_STEP`)."""
  place = TABLE_APPROACH
  for old, new in PASS_TO_PLACE:
    assert place.count(old) == 1, old
    place = place.replace(old, new)
  terms = {**_pass_terms(), **_check_terms(), "cup_slide_up": PASS_CUP_SLIDE_UP}
  assert PASS_FORK.count(PASS_FORK_STEP[0]) == 1 and PASS_CUP.count(PASS_CUP_SLIDE[0]) == 1
  assert PASS_CUP.count(PASS_CUP_UNREAD[0]) == 1
  return ((PASS_TO % terms, place % terms, PASS_NEAR, PASS_GO, PASS_FIX),
          (PASS_CUP.replace(*PASS_CUP_SLIDE).replace(*PASS_CUP_UNREAD) % terms, (PASS_PLATE + PASS_PLATE_CHECK) % terms,
           PASS_FORK.replace(*PASS_FORK_STEP) % terms))


#: ⚠ The pass's library and runs fill a library to its cap (`text.
#: MAX_PROCEDURES`, 8: five procedures and three runs), as every flight and
#: test that defines the whole kind in one `Library` does: another helper, or
#: a run that keeps an extra def, is refused "library is full" there.
PASS_LIBRARY, PASS = _pass_job()


#: THE PLACE LAID FROM THE KITCHEN'S SHELF (#682's stage C, the full task;
#: Ben, 11-26): the pass's three runs over the procedures they call, each
#: trip begun at the kitchen's shelf instead (`counter.shelf_set_out`) -- the
#: kitchen found off the pass's two tags, across the wall from the pass and
#: through the staff door beside it, the walk's planner finding the way -- and
#: each piece laid as the pass lays it. What the shelf changes, each measured
#: (SimNotes, "The place laid from the kitchen's shelf"):
#:  - the walk stands `SHELF_ACROSS` behind the pass's tags, where `spot`
#:    reads each piece at the first look (on the shelf's 0.96 m board the
#:    cup's lid reads only within about 0.6 m), its last leg straight in, and
#:    `SHELF_S` to the left, so `near` steps little or nothing across;
#:  - `near` stands `SHELF_NEAR_BACK` further off each piece than the pass's;
#:  - the left hand's pre-pose rolled out to `SHELF_LEFT_ROLL` before its
#:    elbow bends to `SHELF_LEFT_ELBOW`: the pass's 0.9 and 1.4 hold the
#:    gripper on the board's front edge;
#:  - the cup is read before the right hand's pre-pose, and again after it
#:    only where it is seen (stood 0.43 m from the cup, the pre-posed gripper
#:    came between the camera and the cup's lid and the look failed); its
#:    retries bring the hand straight back to `SHELF_CUP_BACK` before they
#:    withdraw it (from the hover over the cup, the way home rose into the
#:    board above and was held there);
#:  - the cup's and the fork's look after `near` that misses turns
#:    `SHELF_LOOK_TURN` toward the piece and looks again, and so does the
#:    fork's after its left pre-pose, the pre-pose taken again; where all
#:    three of `near`'s looks at the fork miss, it turns `SHELF_NEAR_TURN`;
#:  - each thin piece brought back clear of the board and lowered to
#:    `SHELF_STOW_Z` before the walk, the fork by a `pull` that holds its
#:    line and turn, its hand at least `SHELF_FORK_LEFT` left of the middle;
#:  - each piece put down only while its hand still holds it (`SHELF_HELD`);
#:  - the pass's plate read again once laid (`PASS_PLATE_CHECK`, `fix`) and its
#:    cup's re-set slid on the table (`PASS_CUP_SLIDE`), since round 12;
#:  - the fork's put-down stepped toward the middle first past the shelf's own
#:    line, `SHELF_FORK_PUT`, and held to it again after its step
#:    (`SHELF_FORK_STEP`), and aimed by whether its last look at the fork was
#:    followed, a look the pass's run does not take (`SHELF_FORK_LOOK`);
#:  - no plate turn after the walk (`PASS_PLATE_TURN`'s reason is the pass's
#:    `face`, which stopped short turning the other way).
SHELF_TO = '''def to_shelf(s, t, a, b):
  face(0)
  find(69, %(ax)g, %(ay)g, 600)
  bx = read("find.x")
  by = read("find.y")
  find(68, %(ax)g, %(ay)g, 600)
  cx = read("find.x")
  cy = read("find.y")
  f = atan2(cy - by, cx - bx) + 1.5708
  mx = (bx + cx) / 2 - %(first)g * cos(f) + s * sin(f)
  my = (by + cy) / 2 - %(first)g * sin(f) - s * cos(f)
  if not drive_to(mx, my, 300):
    pass
  if not drive_to(mx - %(last)g * cos(f), my - %(last)g * sin(f), 60):
    pass
  h = f + 3.14159 - 6.28318 * (f > 0)
  face(h)
  near(t, a, b, h)
'''
#: The shelf's own `near`, called by `to_shelf` with the heading `h` it gave its
#: `face`: its third look, the last, comes after a turn by that heading less the
#: feet's own (`face` leaves them up to 18 deg off, and the fixed turn before it
#: does not know it), never a step; a last step that ended false and left the
#: feet more than 0.2 rad off is squared to `h` -- ⚠ once the first look missed,
#: to the heading the robot stood at for the look that read, whatever its turns
#: did: squared to `face`'s, it turned the cup back out of the picture.
SHELF_NEAR = '''def near(t, a, b, h):
  if not spot(t):
    if not step(0, 0, b):
      pass
    if not spot(t):
      if not step(0, 0, b + h - read("stance.heading")):
        pass
      spot(t)
    h = read("stance.heading")
  x = read("spot.x") - a
  y = read("spot.y") - b
  if y * y < 0.0009:
    y = 0
  if not step(x, y):
    d = h - read("stance.heading")
    if d * d > 0.04:
      if not step(0, 0, d):
        pass
'''
#: How far behind the pass's tags the walk to the shelf stands, m, across the
#: wall from them: the shelf's front is 2.65 m behind the wall's face, and a
#: walk that stops its pelvis 2.0 m behind left the pieces 0.67-0.72 m from
#: the soles' middle, past what a look reads (every first look failed). It
#: stops first `SHELF_FIRST` behind and walks the rest straight in: come from
#: the staff door, the walk ended turned 40 deg off the shelf, and the `face`
#: after it stopped 5-13 deg short, the cup outside the picture's side.
SHELF_ACROSS, SHELF_FIRST = 2.2, 1.4
#: The left hand's pre-pose before its reach, rad: the shoulder rolled out
#: first, then the elbow bent -- on the robot's model of itself no part of
#: the arm meets a board's front edge 0.33-0.36 m ahead of the pelvis on the
#: way, and the gripper ends 1.03-1.17 m up, over the 0.96 m board and under
#: the one above. The pass's 0.9 and 1.4 hold the gripper 0.40 m ahead at
#: 0.93-0.97 m: two forks of four stopped short there, caught on the edge.
SHELF_LEFT_ROLL, SHELF_LEFT_ELBOW = 1.2, 1.9
#: Where a cup's retry brings its hand back to before it withdraws it, m
#: ahead: in front of the board above, which the way home from the hover over
#: the cup rose into (13-39 N) and was held under.
SHELF_CUP_BACK = 0.25
#: How much further from each piece than the pass's `near` puts it the
#: shelf's does, m: `near`'s step goes past what it asks (a median 1.2 cm for
#: the cup, 3.6 for the plate, 1.0 for the fork, at most 5.6), and stood that
#: near, the shelf board's edge met the left pre-pose (125 N) and the cup's
#: lid left the picture's side.
SHELF_NEAR_BACK = 0.03
#: Where the cup's or the fork's look after `near` misses, the turn toward it
#: before it looks again, rad -- the cup's to the right, the fork's to the
#: left: `near`'s step went 2x across where asked and left the cup 35 deg off
#: the facing, at the picture's side. The fork's look after its left
#: pre-pose turns so too where it misses, the pre-pose taken again: that look
#: missed exactly where the fork stood past 32 deg left (18 of 384 trips),
#: the pre-pose having turned the robot right 3 deg, and the reach then aimed
#: at the look from before the turn landed the grip 1.8 cm along the fork and
#: 2.6 across it -- 11 of those 18 lost the fork (SimNotes, "The place laid
#: from the kitchen's shelf").
SHELF_LOOK_TURN = 0.15
#: Where all three of `near`'s looks at the fork miss, the turn toward it
#: before it looks again, rad: arrived turned 6-10 deg right of the shelf and
#: turned further by the looks' bows, the robot still had the fork past the
#: picture's side after `near`'s own 0.20 rad turn and step (4 of 384 trips,
#: the fork's run ended unpicked). The walk and its `near` read false where
#: that last look misses, and where the walk never found the pass's tags: the
#: run then spends two turns and three looks before it ends on the fork's own
#: tag. A fall or a limit ends the run either way.
SHELF_NEAR_TURN = 0.35
#: How far each walk to the shelf stands to the left of the pass's middle, m:
#: where the trip's piece -- its row 0.5 m left of the pass's middle plus its
#: place in it (`counter.SHELF_SOURCES`) -- stands where `near` puts it, so
#: `near` steps nothing across (an oblique step went twice across what it
#: asked): the cup 0.25 right, the plate 0.184 left -- but the fork 5 cm
#: short of its 0.20 left, `near` asking that across: stood square on it, its
#: step straight ahead turned the stance 5 deg and one fork of three was laid,
#: where stood 5 cm short six of seven were.
SHELF_S = {"cup": 0.40, "plate": 0.32, "fork": 0.60}
#: Where a thin piece is brought back to before the walk, m ahead -- the
#: plate's grip at its near wall, the fork's at its handle's tag -- and the
#: height its hand is then lowered to, m: the walk's hand-over takes a thin
#: grip's side way, which rose a median 0.21 m and swung 0.06-0.16 m forward
#: before it came down, so from over the board the plate's far rim came down
#: on the board's edge (18 of 58) and the fork struck the board above (46 of
#: 52) and fell out of the jaws 8 times. Brought back clear of the board's
#: face and lowered near the carry pose, its way there is short. The fork is
#: lowered by a `pull` that holds its line and turn: by `move_hand` two forks
#: of eight turned in the jaws (11 to 65 deg) and fell out on the way down.
SHELF_PLATE_BACK, SHELF_FORK_BACK, SHELF_STOW_Z = 0.20, 0.22, 0.92
#: The least the fork's hand stands left of the middle from its pull off the
#: shelf on, m (the pass's plate's own least): nearer the middle, the pull,
#: the move back and the stow took a 0.55-0.95 rad bow and the waist up to 60
#: deg in 10 of 49 trips -- the head on the work board in 7, one fall -- and
#: from 0.23 m or more none of 7.
SHELF_FORK_LEFT = 0.25
#: Where the fork's grip reads nearer than this as its move back begins, m
#: ahead, the stow's lowering asks only this, N: the head's tip, 0.125 m past
#: the grip, then stands within 1 cm of the board's edge or over it (the fork
#: lies 0.07 m in, `counter.SHELF_SOURCES`; the grip's reading tracks the
#: tip's place to 0.6 cm), and asking 20 N the lowering pressed it on the
#: board's top and turned the fork 28-57 deg in the jaws in 14 of 15 trips
#: from under 0.41 m. At 3 N it stops where the tip meets the board, the fork
#: turned 4-8 deg; asked of every stow, 3 N slowed almost every one as it
#: began and flew almost every fork trip afresh (SimNotes, "The place laid
#: from the kitchen's shelf").
SHELF_FORK_EDGE, SHELF_FORK_STOW_N = 0.425, 3
#: How far left of the stance's middle the shelf's fork put-down may be
#: aimed, m -- the pass's line too since the loop of 11-30
#: (`PASS_FORK_LEFT`, one value) -- past which it steps sideways first
#: toward `PASS_FORK_MID` (0.14): on the shelf's trips the put-down aimed
#: 0.17-0.18 m left failed 18
#: of 83, its pull down out of reach or the stance turning under it, where
#: stepped from 0.18-0.19 1 of 42 did. A step goes
#: about half its way, so the card looked at after it is held to the line
#: again, with one more step (`SHELF_FORK_STEP`): from 0.19-0.21 m one step
#: left 26 of 50 aimed past it, and 4 of those lost the fork at the put-down
#: (SimNotes, "The place laid from the kitchen's shelf").
SHELF_FORK_PUT = 0.17
#: The fork put-down's step as `PASS_FORK` writes it (old: one step past
#: `PASS_FORK_LEFT`) and as the shelf's runs take it (new); since the loop of
#: 11-30 the pass's take the same form on their own line (`PASS_FORK_STEP`,
#: `PASS_FORK_LEFT` one value with this): past `SHELF_FORK_PUT`, a step and a look, the card
#: then held to the line again with one more of each; each look after a
#: step taken again once where it misses, as a bare look that misses ends
#: the run with the fork in the hand.
SHELF_FORK_STEP = ('''  if read("spot.y") + %(fork_at_b)s > %(fork_left)g:
    if not step(0, read("spot.y") + %(fork_at_b)s - %(fork_mid)g):
      pass
    spot(93)
''', '''  if read("spot.y") + %(fork_at_b)s > %(shelf_fork_put)g:
    if not step(0, read("spot.y") + %(fork_at_b)s - %(fork_mid)g):
      pass
    if not spot(93):
      spot(93)
    if read("spot.y") + %(fork_at_b)s > %(shelf_fork_put)g:
      if not step(0, read("spot.y") + %(fork_at_b)s - %(fork_mid)g):
        pass
      if not spot(93):
        spot(93)
''')
#: The fork's put-down is aimed by whether the run's last look at the fork, the
#: hand already over it, was followed (#837; SimNotes, "The fork's aim follows
#: its last look"). `PASS_FORK_AT`'s 0.20 m stops the hand 2 cm short of the
#: fork's place on purpose, which cancels only where the hand did not follow it
#: and the fork sits 1.3 cm ahead of the hand in the jaws. Followed, `go` puts the
#: hand on the fork, and it is put down `SHELF_FORK_SEEN_AT` short of the card.
SHELF_FORK_SEEN_AT = 0.18
#: ...and the look is followed only where it reads the fork flat: the tag's
#: normal's level part, squared, under this (18 deg). One read 68 deg tilted
#: stood 3.2 cm off, and the hand went there. ⚠ And only with the hand further
#: from it than a move's arrival (`reach.ARRIVE_M`, 1 cm): a shorter move ends
#: half done, and the fork sits in the jaws as if it had not been followed.
SHELF_FORK_FLAT = 0.1
#: The look, put in where the pass's run takes none: between its reach over the
#: fork and its pull down to it. ⚠ The pair looks for those two lines side by
#: side: with anything between them, such as the look put back into the pass's
#: own run, it finds nothing and the import fails (`_shelf_job`).
SHELF_FORK_LOOK = ('''  reach("left", px, py, gz + 0.06, 0.5 * c, 0.5 * e, -0.866, e, -c, 0)
  pull("left", 0, 0, -1, 12, read("left.z") - gz, give=0)
''', '''  reach("left", px, py, gz + 0.06, 0.5 * c, 0.5 * e, -0.866, e, -c, 0)
  k = %(fork_at_a)s
  if spot(92):
    x = read("spot.x") - read("left.x")
    y = read("spot.y") - read("left.y")
    if x * x + y * y > %(fork_least2)g and read("spot.nx") * read("spot.nx") + read("spot.ny") * read("spot.ny") < %(fork_flat)g:
      go("left", read("spot.x"), read("spot.y"), gz + 0.06, 20, 0)
      k = %(fork_seen_at)s
  pull("left", 0, 0, -1, 12, read("left.z") - gz, give=0)
''')
#: Each shelf run's put-down only while its hand still holds the piece, the
#: run ended otherwise: after the step at the table let the plate go, the
#: put-down's reach from the hanging arm bowed the robot 1.10 rad and it fell.
SHELF_HELD = '''  if read("%s.held") < 0.5:
    return
'''
#: What the shelf's runs change in the pass's, each (old, new) once: the
#: trip's walk, the plate's turn, `near`'s distance, the left pre-pose, the
#: cup's and the fork's looks (the fork's after `near` and after its
#: pre-pose, and `near`'s own where all three miss), the cup's retries and
#: its re-set slid as the pass's is (`PASS_CUP_SLIDE`), each thin piece's
#: stow before the walk, the fork's last look put in and its put-down aimed by
#: it, that put-down held to its line after its step, and each put-down's check
#: that its piece is still held.
SHELF_FROM_PASS = {
  "cup": (("  to_pass(-0.10)\n", "  to_shelf(%(cup_s)g)\n"),
          ("  to_place(%(cup_facing)g)\n", "  to_place(%(cup_facing)g)\n" + SHELF_HELD % "right"),
          ('''  near(91, 0.47, -0.25)
  move("right_shoulder_roll", -0.9)
  move("right_elbow", 1.4)
  open_hand("right")
  spot(91)
  x = read("spot.x")
  y = read("spot.y")
  cz = read("spot.z") - 0.015
''', '''  near(91, %(cup_near)g, -0.25)
  if not spot(91):
    if not step(0, 0, -%(look_turn)g):
      pass
    spot(91)
  x = read("spot.x")
  y = read("spot.y")
  cz = read("spot.z") - 0.015
  move("right_shoulder_roll", -0.9)
  move("right_elbow", 1.4)
  open_hand("right")
  if spot(91):
    x = read("spot.x")
    y = read("spot.y")
    cz = read("spot.z") - 0.015
'''),
          ('''    withdraw("right")
    move("right_shoulder_roll", -0.9)
    move("right_elbow", 1.4)
    open_hand("right")
    spot(91)
    x = read("spot.x")
    y = read("spot.y")
    cz = read("spot.z") - 0.015
''', '''    withdraw("right")
    spot(91)
    x = read("spot.x")
    y = read("spot.y")
    cz = read("spot.z") - 0.015
    move("right_shoulder_roll", -0.9)
    move("right_elbow", 1.4)
    open_hand("right")
    if spot(91):
      x = read("spot.x")
      y = read("spot.y")
      cz = read("spot.z") - 0.015
'''),
          ('''  if not reach("right", x, y, cz + 0.10, 0.707, 0, -0.707, 0, 1, 0):
    withdraw("right")
''', '''  if not reach("right", x, y, cz + 0.10, 0.707, 0, -0.707, 0, 1, 0):
    if not move_hand("right", %(cup_back)g, read("right.y"), read("right.z")):
      pass
    withdraw("right")
'''),
          ('''    if not move_hand("right", x, y, cz + 0.10):
      pass
    withdraw("right")
''', '''    if not move_hand("right", x, y, cz + 0.10):
      pass
    if not move_hand("right", %(cup_back)g, read("right.y"), read("right.z")):
      pass
    withdraw("right")
'''),
          PASS_CUP_SLIDE),
  "plate": (("  to_pass(-0.18)\n  if not step(0, 0, %(plate_turn)g):\n    pass\n",
             "  to_shelf(%(plate_s)g)\n"),
            ("  near(90, 0.50, %(plate_aim)g)\n", "  near(90, %(plate_near)g, %(plate_aim)g)\n"),
            ('  move("left_shoulder_roll", 0.9)\n  move("left_elbow", 1.4)\n',
             '  move("left_shoulder_roll", %(left_roll)g)\n  move("left_elbow", %(left_elbow)g)\n'),
            ("  to_place(%(facing)g)\n", "  to_place(%(facing)g)\n" + SHELF_HELD % "left"),
            ('(read("left.x") + %(plate_back)g) / 2', '(read("left.x") + %(shelf_plate_back)g) / 2'),
            ('  if not move_hand("left", %(plate_back)g, y, read("left.z")):\n    pass\n',
             '  if not move_hand("left", %(shelf_plate_back)g, y, read("left.z")):\n    pass\n'
             '  if not move_hand("left", read("left.x"), read("left.y"), %(stow_z)g):\n    pass\n')),
  "fork": (("  to_pass(0.10)\n", "  to_shelf(%(fork_s)g)\n"),
           ("  near(92, 0.44, 0.20)\n  spot(92)\n",
            "  if not near(92, %(fork_near)g, 0.20):\n"
            "    if not step(0, 0, %(near_turn)g):\n      pass\n"
            "    if spot(92):\n"
            '      x = read("spot.x") - %(fork_near)g\n      y = read("spot.y") - 0.20\n'
            "      if y * y < 0.0009:\n        y = 0\n"
            "      if not step(x, y):\n        pass\n"
            "  if not spot(92):\n    if not step(0, 0, %(look_turn)g):\n      pass\n    spot(92)\n"),
           ("  to_place(%(facing)g)\n", "  to_place(%(facing)g)\n" + SHELF_HELD % "left"),
           SHELF_FORK_STEP, SHELF_FORK_LOOK,
           ('read("spot.x") - %(fork_at_a)s, ', 'read("spot.x") - k, '),
           ('  move("left_shoulder_roll", 0.9)\n  move("left_elbow", 1.4)\n',
            '  move("left_shoulder_roll", %(left_roll)g)\n  move("left_elbow", %(left_elbow)g)\n'),
           ('  if spot(92):\n    px = read("spot.x")\n    py = read("spot.y")\n',
            '  if spot(92):\n    px = read("spot.x")\n    py = read("spot.y")\n'
            '  else:\n'
            '    if not step(0, 0, %(look_turn)g):\n      pass\n'
            '    move("left_shoulder_roll", %(left_roll)g)\n    move("left_elbow", %(left_elbow)g)\n'
            '    open_hand("left")\n'
            '    spot(92)\n'
            '    px = read("spot.x")\n    py = read("spot.y")\n'
            '    gz = read("spot.z") + 0.0264\n'
            '    a = atan2(read("spot.ey"), read("spot.ex"))\n'
            '    while a > 0.79:\n      a = a - 1.571\n'
            '    while a < -0.79:\n      a = a + 1.571\n'),
           ('  go("left", %(fork_back)g, read("left.y"), read("left.z"), 20, 0)\n',
            '  gx = read("left.x")\n'
            '  y = read("left.y")\n  if y < %(shelf_fork_left)g:\n    y = %(shelf_fork_left)g\n'
            '  go("left", %(fork_back)g, y, read("left.z"), 20, 0)\n'
            '  if not move_hand("left", %(shelf_fork_back)g, read("left.y"), read("left.z")):\n    pass\n'
            '  if read("left.z") > %(stow_above)g:\n'
            '    if gx < %(fork_edge)g:\n'
            '      pull("left", 0, 0, -1, %(stow_n)g, read("left.z") - %(stow_z)g, give=0)\n'
            '    else:\n'
            '      pull("left", 0, 0, -1, 20, read("left.z") - %(stow_z)g, give=0)\n')),
}


def _shelf_terms() -> dict:
  """The place laid from the kitchen's shelf's terms: the pass's
  (`_pass_terms`), and the shelf's constants above."""
  from pluggybot.humanoid.reach import ARRIVE_M
  terms = _pass_terms()
  terms.update({"left_roll": SHELF_LEFT_ROLL, "left_elbow": SHELF_LEFT_ELBOW,
                "cup_back": SHELF_CUP_BACK, "look_turn": SHELF_LOOK_TURN, "near_turn": SHELF_NEAR_TURN,
                "cup_s": SHELF_S["cup"], "plate_s": SHELF_S["plate"], "fork_s": SHELF_S["fork"],
                "cup_near": round(0.47 + SHELF_NEAR_BACK, 4),
                "plate_near": round(0.50 + SHELF_NEAR_BACK, 4),
                "fork_near": round(0.44 + SHELF_NEAR_BACK, 4),
                "shelf_plate_back": SHELF_PLATE_BACK, "shelf_fork_back": SHELF_FORK_BACK,
                "shelf_fork_left": SHELF_FORK_LEFT,
                "fork_edge": SHELF_FORK_EDGE, "stow_n": SHELF_FORK_STOW_N,
                "shelf_fork_put": SHELF_FORK_PUT,
                "fork_seen_at": _aim(SHELF_FORK_SEEN_AT), "fork_flat": SHELF_FORK_FLAT,
                "fork_least2": ARRIVE_M ** 2,
                "stow_z": SHELF_STOW_Z, "stow_above": round(SHELF_STOW_Z + 0.01, 4),
                "cup_slide_up": PASS_CUP_SLIDE_UP})
  return terms


#: ...and each run's walk and its `near` made one call, the walk's own.
SHELF_LOOKS = {
  "cup": ("  to_shelf(%(cup_s)g)\n  near(", "  to_shelf(%(cup_s)g, "),
  "plate": ("  to_shelf(%(plate_s)g)\n  near(", "  to_shelf(%(plate_s)g, "),
  "fork": ("  to_shelf(%(fork_s)g)\n  if not near(", "  if not to_shelf(%(fork_s)g, "),
}


def _shelf_job() -> tuple[tuple[str, ...], tuple[str, ...]]:
  """The place laid from the kitchen's shelf's reference: the walk to the
  shelf, the pass's walk to the place, `near`, `go` and `fix`, and the pass's
  three runs changed where `SHELF_FROM_PASS` says, the address its offer
  gives in its finds, the plate read again once laid as the pass's is
  (`PASS_PLATE_CHECK`)."""
  from pluggybot.home import places as addresses
  from pluggybot.home import restaurant
  address = addresses.area(restaurant.TABLE)["address"]
  runs = []
  for piece, source in (("cup", PASS_CUP), ("plate", PASS_PLATE + PASS_PLATE_CHECK), ("fork", PASS_FORK)):
    for old, new in (*SHELF_FROM_PASS[piece], SHELF_LOOKS[piece]):
      assert source.count(old) == 1, (piece, old)
      source = source.replace(old, new)
    runs.append(source)
  # ...each run's terms the pass's, the plate's read again once laid, and the shelf's
  terms = {**_shelf_terms(), **_check_terms()}
  _, place, _, go, fix = PASS_LIBRARY
  return ((SHELF_NEAR, SHELF_TO % {"ax": address["x"], "ay": address["y"], "first": SHELF_FIRST,
                       "last": round(SHELF_ACROSS - SHELF_FIRST, 4)},
           place, go, fix),
          tuple(source % terms for source in runs))


#: ⚠ The shelf's library and runs fill a library to its cap (`text.
#: MAX_PROCEDURES`, 8: five procedures, `fix` among them since round 12, and
#: three runs), as the pass's do: another helper, or a run that keeps an extra
#: def, is refused "library is full" in every flight and test that defines the
#: whole kind in one `Library`.
SHELF_LIBRARY, SHELF = _shelf_job()


#: THE SHOP'S SHELF STOCKED (#736): the walk to the cart, then
#: the shelf check's procedure from the check's start
#: (`evaluation.hands_check.SHELF`, its labels filled from the job's,
#: `job_routine`). The walk finds the shop's left wall tag (70) round the
#: shop's address, walks to `STOCK_OUT` m
#: out of the shelf in front of where the cart stands (off that tag by the
#: store's layout, `home.store`), faces the shelf, steps to 0.62 m from the
#: frame's tag, then in to leave the frame 0.35 m ahead and 0.19 m left
#: (the check's start is 0.32 and 0.21: the looks that follow creep the
#: stance in, nearer than 0.29 the frame's tag no longer reads, and every
#: frame the walk's last look missed stood 0.25 m or more to the left, past
#: the colour camera's side edge). ⚠ AT EACH OF THE TWO IT IS SQUARED OFF THE
#: LINE FROM THE FRAME TO THE CANDLE (`square`), past 3 deg: square, the line
#: lies 4.8 deg off the robot's side, to 2 either way over the set-outs'
#: spread. Walked there and faced by its belief, the robot stood 10-12 deg off
#: square in 5 of 9 flights, and the carried trips then took it out of the
#: labels' view; squared once, the oblique step in turned it 2-4 deg again
#: (SimNotes, "Stocking the shop's shelf"). ⚠ `square`'S LOOKS ARE TESTED: a
#: walk whose look missed failed, and the job's runner stopped there, the
#: check never begun. ⚠ ITS LOOK AT THE FRAME'S CODE MISSED, IT STEPS 8 CM BACK,
#: LOOKS ONCE MORE AND SQUARES OFF THAT (#837; SimNotes, "The shelf's slanted
#: frame"): with the frame 0.35 m ahead of a robot standing turned right its code
#: lies past the picture's left edge, and the squaring that robot needed did
#: nothing (at the far cart 3 of 45 flights, the frame taken 7-12 deg off square
#: and dropped by 2 of the 3; the 42 others 2 in the middle, 9 at most; the
#: second squaring's look missed in 6 of 294 development flights of this job's, 6
#: of 298 of the far's). ⚠ Again only after a miss: a walk whose looks read keeps
#: its verbs.
STOCK_APPROACH = '''def to_shelf():
  budget(steps=30, seconds=900)
  find(70, %(ax)g, %(ay)g, 600)
  drive_to(read("find.x") + %(dx)g, read("find.y") + %(dy)g, 180)
  face(%(facing)g)
  spot(77)
  if not step(read("spot.x") - 0.62, read("spot.y") - 0.21): pass
  square()
  spot(77)
  if not step(read("spot.x") - 0.35, read("spot.y") - 0.19): pass
  square()


def square():
  a = 0
  if not spot(77):
    if not step(-0.08, 0): pass
    if not spot(77): return
  fx = read("spot.x"); fy = read("spot.y")
  if spot(76): a = atan2(read("spot.x") - fx, fy - read("spot.y")) - 0.085
  if a * a > 0.0027:
    if not step(0, 0, a): pass
'''
#: How far out of the shelf's front the walk stops, m: half a metre further
#: out than the check's start, in the aisle (1.68 m wide) clear of the cart.
STOCK_OUT = 1.0
#: ...and its FIRST step in ASKED ONCE MORE where it did not go and its legs
#: counted under 5 cm (#837): with no LIDAR the robot still leaning off its
#: turn had that step refused by its look at the floor (11 of 20 flights by
#: camera, at 0 cm each; the LIDAR's 20 all stepped), and went on from 0.2 m
#: too far out -- refused now only where its memory does not hold the way
#: (`_walk_routine`). ⚠ The ask is tested before the count is read: a step past the
#: 0.5 m one may be asked is refused with no reading, which would end the run.
#: ⚠ This job's alone: the far shelf's walk is made from `STOCK_APPROACH`.
STOCK_AGAIN = ("""  if not step(read("spot.x") - 0.62, read("spot.y") - 0.21): pass
""", """  x = read("spot.x") - 0.62; y = read("spot.y") - 0.21
  if not step(x, y):
    w = 1
    if x * x < 0.25 and y * y < 0.25: w = read("step.dx") * read("step.dx") + read("step.dy") * read("step.dy")
    if w < 0.0025:
      if not step(x, y): pass
""")
#: ...and its candle's code unread as `near` lines up to pick it STEPS 8.5 cm
#: BACK, never 8 cm to the left (#837): the robot stands too near the cart and
#: the code lies under the picture (the far shelf's `FAR_UNREAD_BACK` is the
#: same step). The trade: one standing far to the left is found by neither
#: search. ⚠ The check's text stands at the language's cap: the last three spell
#: the same tests a character shorter to make room.
STOCK_UNREAD = (("d=o;b=0;q=1", "d=o;b=-w*(w<0.4)/4;q=1"),
                ("0.21+0.015*i,0.05*(1-i)+0.08*i)", "0.21+0.015*i,0.05-i/20)"),
                ("    if g==0:\n", "    if g<1:\n"),
                ("      if m==0:g=1\n", "      if m<1:g=1\n"), ("      if m*n==1:", "      if m*n>0:"))


def _stock_job() -> tuple[str, str]:
  """The shelf job's reference: the walk to the cart (`STOCK_APPROACH`)
  from the address its offer gives (its area's, the mall's), then the shelf
  check's procedure (`hands_check.SHELF`, a template its job's labels fill)."""
  from pluggybot.evaluation import hands_check
  from pluggybot.home import areas, store
  from pluggybot.home import places as addresses
  address = addresses.area(store.SHELF)["address"]
  _, tx, ty, _ = next(t for t in areas.area_tags()["shop"] if t[0] == 70)
  x, y = store.to_world(store.CART_AT, STOCK_OUT)
  assert STOCK_APPROACH.count(STOCK_AGAIN[0]) == 1
  shelf = hands_check.SHELF
  for old, new in STOCK_UNREAD:
    assert shelf.count(old) == 1, old
    shelf = shelf.replace(old, new)
  return (STOCK_APPROACH.replace(*STOCK_AGAIN) % {"ax": address["x"], "ay": address["y"], "dx": round(x - tx, 4),
                            "dy": round(y - ty, 4), "facing": round(store.facing_in(), 4) + 0.0},
          shelf)


STOCK = _stock_job()


#: THE SHOP'S SHELF STOCKED FROM THE LOADING ZONE (#761, stage 1; Ben's
#: defaults of 11-30): #736's reference with a walk between its pick and its
#: set-down. Two runs over the procedures they call (`FAR_LIBRARY`): the walk
#: to the cart (`STOCK_APPROACH`, the shop's tag 70 found, the walk to where
#: the store's layout puts the cart's standoff off it, then the rack's 85 found
#: from there and the standoff taken off 85),
#: then both trips -- each #736's own `one` (`hands_check.SHELF`), its
#: sidestep carry a walk off tag 85 to `FAR_OUT` m out of the shelf in front
#: of its label, its trip back cut: the walk back to the cart off 85 and a
#: step in off the candle's tag take its place.
FAR_RUN = '''def stock():
  budget(steps=200, seconds=1500)
  find(85, %(ax)g, %(ay)g, 120)
  bx = read("find.x")
  by = read("find.y")
  one(%%(frame)d, 0, bx, by)
  if not drive_to(bx + %(dx)g, by + %(dy)g, 300): pass
  if not face(%(facing)g): pass
  if spot(76):
    side(read("spot.y") - 0.225)
    if spot(76):
      if not step(read("spot.x") - %(cin)g, read("spot.y") - 0.225): pass
  one(%%(candle)d, 1, bx, by)
'''
#: How far out of the shelf's front the carried walk stops, m: its soles'
#: middle, its label `FAR_LEFT` m to their left; #736's `near` steps it in to
#: 0.5. From 0.9 (#761's stage 0's) an upper label's tag -- which a lower
#: label is read off -- lies 19.3 deg below level, at the colour picture's top
#: edge (19), and twice a label went unread there by every look (R1, round 2).
FAR_OUT, FAR_LEFT = 0.75, 0.23
#: How far ahead the walk back leaves the candle's tag before `one`'s `near`,
#: m: within its three steps of the 0.34 it wants -- brought across first by
#: #736's `side` (steps of at most 0.45 m): the walk back goes to where tag
#: 85's found place puts the cart, which was off 0.25-0.5 m, past one step's
#: 0.5 m, and the candle's pick never began (R1: 4 of 32, and a fall).
FAR_CANDLE_IN = 0.45
#: How far above its middle the frame is gripped for the long carry, m (Ben's
#: call 3 on #761, its first lead): at its middle (#736's) the frame was lost
#: at the walk's lift or past the staff door in 2 of 6 carries begun (round 1).
FAR_FRAME_UP = 0.025
#: How far back a pick steps where #736's `near` cannot read its product's tag,
#: m (#736's steps sideways by its offset): the candle's aim, 0.34 m ahead and
#: 0.225 m left, sits 33.5 deg off the head's facing, at the colour picture's 34
#: deg edge -- a step that went long put it out, `near` stepped across, read it,
#: stepped back and lost it again, and its closing `spot` ended the run (R5, and
#: R1's frames).
FAR_UNREAD_BACK = 0.08
#: The far walk's SECOND step in is asked no longer than a step goes, 0.5 m (#837;
#: the text before, after). Its look at the floor refused the first in 35 of 652
#: flights, all by camera: 24 of those robots stood 0.70-0.82 m from the frame and
#: the second went; 11 stood 0.85-0.86 m out, and asked for all of the way to 0.35
#: m it was refused unread, `near` steps never ahead to a frame, every reach was
#: out of its arm's length and all 11 jobs were lost. Those stop up to 1.4 cm short
#: instead. ⚠ Ahead alone: no walk asked more than 0.21 m to a side (462 flights).
#: ⚠ Inside the 0.5 m the step is the old one to the bit.
FAR_STEP_IN = ("""  if not step(read("spot.x") - 0.35, read("spot.y") - 0.19): pass
""", """  x = read("spot.x") - 0.35
  if x > 0.5: x = 0.5
  if not step(x, read("spot.y") - 0.19): pass
""")
#: How far AHEAD a set-down steps where `near` cannot read its label (its `w`
#: 0.5), m (#837): #736's 0.08 m to the left left it unread, 4 of the 13 far
#: flights that failed by camera with every `face` squared. ⚠ Only until the
#: trip has read it (`near`'s `o` 0): from 0.5 m on, a miss would walk the
#: carried piece at the shelf unread, and steps left as #736's does.
FAR_LABEL_AHEAD = 0.12
#: The piece out over its board, the hand goes to where the label's whole place
#: (`x + q` ahead, `ly` left as last looked at) lies by the way the feet have
#: turned since (`stance.heading`; #837), the first aim's fixed shifts left
#: out: the reach and the carry turn them up to 6 deg, 1 cm along the board a
#: degree. Twice at most, 0.5 cm the least; ⚠ ahead too, from the place ASKED:
#: turned sideways alone, off the hand's read place, 2 frames of 5 flights
#: stood 10.5 cm behind the edge (the line 10). ⚠ No floor at the first reach's
#: 0.19 m left on a lower board: a first reach planned nearer is what was
#: refused, this hand is already over the board, and a floor would leave its
#: piece off its label. No wrap: the job faces its shelf along the map's 0.
#: ⚠ The height ASKED too (`z`): a loaded hand ends 1.2-2.5 cm under it, and
#: from the height it read it sank again each time, the piece on its board or
#: within 0.5 cm of it before the press down in 6 set-downs of 8.
#: ⚠ No force stops it, as none stops any carry: its hand is a spring, 7-11 N
#: across the board and 13-15 down a cm short of the place asked (computed off
#: the robot's model), at most 6.3 cm asked in 30, 10.8 N met in 2 flights.
FAR_TURNED = '''  for j in range(2):
    d=read("stance.heading")-hd
    u=(x+q)*cos(d)+ly*sin(d)-q;v=ly*cos(d)-(x+q)*sin(d)-r
    c=u-read("left.x");s=v-read("left.y")
    if c*c+s*s>0.000025:
      if not move_hand("left",u,v,z):pass
'''
#: The candle in hand, a step back off the cart before the drive with it, m
#: (#837): picked with the left foot straight ahead of the cart's leg 3, the
#: toe 0-4 cm short of it, a turn on the spot there for the drive swept the
#: foot into the leg (5 of 20 LIDAR flights). ⚠ Refused, the drive goes as it
#: did; ⚠ the candle's alone: the frame's moves every flight from its pick on.
FAR_OFF_CART = 0.15
#: How far ahead of its feet the candle's tag stands at its pick, m (#837;
#: #736's 0.34): from there the last step in set the left toe down on the
#: cart's leg 3 (3 of 40 flights). ⚠ Under `near`'s 0.4, or it is looked at as a
#: label is.
FAR_CANDLE_AHEAD = 0.36
#: How far left of `SET_DOWN_AIM`'s first each product is first carried in, m
#: (the frame, the candle; `FAR_TURNED` then takes its hand to the label itself,
#: so these stand only where that move does not go): the drift along the board
#: measured over R2-R5's set-downs, its right positive as one faces the shelf --
#: the frame +1.13 cm (sd 1.77, 184), the candle +0.60 (sd 1.50, 200) -- every
#: set-down that missed its label's 4 cm but one missed to the right.
FAR_ALONG = (0.011, 0.006)
#: Where the carried walk goes first, m west of the staff door's middle: past
#: the door it turned into the aisle round the shelf's north-west corner, the
#: carried hand on the inside of that turn -- the shelf's hardest touch on a
#: carried frame was there in 5 of 22 (34-142 N), and 3 of R1's 6 frames let
#: go on the walk fell at it or within 0.6 m past it; from here the walk goes
#: down the aisle clear of it.
FAR_PAST = 1.2


def _far_terms() -> dict:
  """The far reference's numbers off the store's layout: the mall's address
  (its offer's), each walk's goal off the tag it is walked from -- the cart's
  standoff off the shop's tag 70 (where tag 85 is looked for) and off 85
  itself, and the first label's standoff off 85 (the others 0.25 m right)."""
  from pluggybot.evaluation import counter as ct
  from pluggybot.home import areas, store
  from pluggybot.home import places as addresses
  address = addresses.area(store.SHELF)["address"]
  _, tx, ty, _ = next(t for t in areas.area_tags()["shop"] if t[0] == 70)
  _, bx, by, _ = store.loading_tags()[0]
  # the cart's standoff: as `STOCK_OUT` stands off #736's cart, its pelvis
  cx, cy = store.rack_to_world(store.LOADING_AT, store.LOADING_GAP + STOCK_OUT
                               - store.CART_BACK_GAP)
  # the waypoint past the corner: FAR_PAST west of the staff door's middle
  from pluggybot.home import world as home
  px, py = home.BACK_X - FAR_PAST, sum(home.DOOR_LOADING_Y) / 2
  # the first label's: its soles FAR_OUT out of the shelf, the label FAR_LEFT
  # to their left, facing in; its pelvis `_stance_ahead()` behind them
  import math
  h, ahead = store.facing_in(), ct._stance_ahead()
  right = store.axes()[2]
  lx, ly = store.to_world(store.label_along(79), FAR_OUT)
  lx, ly = lx + FAR_LEFT * float(right[0]), ly + FAR_LEFT * float(right[1])
  lx, ly = lx - ahead * math.cos(h), ly - ahead * math.sin(h)
  return {"ax": address["x"], "ay": address["y"], "gx": round(cx - tx, 4),
          "gy": round(cy - ty, 4), "dx": round(cx - bx, 4), "dy": round(cy - by, 4),
          "lx": round(lx - bx, 4), "ly": round(ly - by, 4),
          "px": round(px - bx, 4), "py": round(py - by, 4),
          "facing": round(store.facing_rack(), 4) + 0.0, "east": round(h, 4) + 0.0,
          "cin": FAR_CANDLE_IN}


def _rep(s: str, old: str, new: str) -> str:
  assert s.count(old) == 1, old
  return s.replace(old, new)


def _far_job() -> tuple[tuple[str, ...], tuple[str, ...]]:
  """The far reference: the procedures its runs call (`near` and `one`,
  #736's own, `one`'s carry a walk; a callee defined before its caller) and
  its two runs (the walk to the cart; both trips), its job's labels left for
  the job to fill."""
  from pluggybot.evaluation import hands_check
  terms = _far_terms()
  shelf = hands_check.SHELF
  one = shelf[shelf.index("def one(lab,i):"):shelf.index("def side(d):")]
  # ...aimed beside the label as it was flown, the hand sent on to it after (`FAR_TURNED`)
  for was, now in hands_check.SET_DOWN_AIM:
    one = _rep(one, now, was)
  one = _rep(one, "def one(lab,i):", "def one(lab,i,bx,by):")
  one = _rep(one, 'gz=read("spot.z")-0.035*i;', f'gz=read("spot.z")-0.035*i+{FAR_FRAME_UP:g}*(1-i);')
  one = _rep(one, "+tz;w=w+(0.19-w)",
             f"+tz+{FAR_ALONG[0]:g}*(1-i)+{FAR_ALONG[1]:g}*i;w=w+(0.19-w)")
  one = _rep(one, "  side(my-0.87+0.36*i-0.25*k+tz)\n",
             "  if not drive_to(bx+%(px)g,by+%(py)g,300):pass\n"
             "  if not drive_to(bx+%(lx)g,by+%(ly)g-0.25*k+tz,300):pass\n"
             "  if not face(%(east)g):pass\n")
  # ...the candle picked from further off the cart (`near` of 0 for the frame)
  one = _rep(one, "near(t,0.34*i,", f"near(t,{FAR_CANDLE_AHEAD:g}*i,")
  # ...the candle carried back off the cart before the drive turns with it
  one = _rep(one, "  tz=0.035*(lab>81)\n",
             f"  if i>0:\n    if not step(-{FAR_OFF_CART:g},0):pass\n  tz=0.035*(lab>81)\n")
  # ...its label not read yet on this trip (`near`'s `o`, `FAR_LABEL_AHEAD`)
  one = _rep(one, "  if not face(%(east)g):pass\n  near(tl,0.5,0.23-tz,0.08)\n",
             "  if not face(%(east)g):pass\n  near(tl,0.5,0.23-tz,0)\n")
  # ...the hand's place on the board made good for the feet's turn (`FAR_TURNED`)
  one = _rep(one, '  if not reach("left",x-0.17-', '  hd=read("stance.heading")\n  if not reach("left",x-0.17-')
  one = _rep(one, '  pull("left",0,0,-1,6,0.1,give=0)\n', FAR_TURNED + '  pull("left",0,0,-1,6,0.1,give=0)\n')
  one = one[:one.index("  if i<1:\n    a=0\n")]
  near = shelf[shelf.index("def near(t,w,yt,o):"):]
  # ...a pick's tag unread steps back, never across; a label's ahead until it is read
  near = _rep(near, "d=o;b=0;q=1", f"d=o*(w>0.4);b={FAR_LABEL_AHEAD:g}*(w>0.4)*(o<0.01)"
              f"-{FAR_UNREAD_BACK:g}*(w<0.4);q=1")
  near = _rep(near, ";q=0\n", ";q=0;o=0.08\n")
  side = shelf[shelf.index("def side(d):"):shelf.index("def near(t,w,yt,o):")] + "\n"
  side = _rep(side, *reversed(hands_check.SIDE_BACK))  # ...flown without the step back
  walk = _rep(STOCK_APPROACH, "def to_shelf():", "def to_cart():")
  # ...its budget #736's and the second find's patience
  walk = _rep(walk, "  budget(steps=30, seconds=900)\n", "  budget(steps=30, seconds=1200)\n")
  # ...the cart's standoff by the layout off the shop's tag, the rack's tag
  # found there round the job's address (in view at once, facing the rack: a
  # find searches round the address its offer gives), the standoff off it
  walk = _rep(walk, '  drive_to(read("find.x") + %(dx)g, read("find.y") + %(dy)g, 180)\n'
                    '  face(%(facing)g)\n',
              '  drive_to(read("find.x") + %(gx)g, read("find.y") + %(gy)g, 180)\n'
              '  face(%(facing)g)\n'
              '  find(85, %(ax)g, %(ay)g, 300)\n'
              '  drive_to(read("find.x") + %(dx)g, read("find.y") + %(dy)g, 180)\n'
              '  face(%(facing)g)\n')
  # ...its second step in is asked no longer than a step goes
  walk = _rep(walk, *FAR_STEP_IN)
  return (near, side, one % terms), (walk % terms, FAR_RUN % terms)


FAR_LIBRARY, FAR = _far_job()

#: A CHECKOUT (#764, stage 1; Ben's ten defaults of 11-30): a sidestep each
#: (#764's call 4) -- each product picked where it waits in front of the left
#: shoulder, `CHECKOUT_AHEAD` m ahead, straight in at its middle, the frame
#: `FRAME_GRIP_UP` over it (#761's grip, from above, was knocked off or out of
#: reach at the counter), and picked again from a fresh look where its reach,
#: its carry in, its close (the shop shelf's, `hands_check.SHELF`) or its lift
#: failed -- one the hand still holds put back down first (`rose`, `under`),
#: the open hand drawn back the way it came in (`CHECKOUT_PRE`); carried a
#: sidestep right to the scanner by the layout, the frame's hand
#: brought `BACK_IN` toward the body first (a look for its tag with the hand
#: still out keeps the reach's bow, and from the frame's stance the tag stands
#: outside the colour picture) -- its code held `CODE_BEFORE` m before the
#: window (the candle's no further left than `CANDLE_WIN_GATE`) until the
#: register's lines rise (`register.lines`, at most 2 s) and taken out of the
#: field once -- or not held there at all where the register counted it on the
#: way in (the carried code passes within about 0.2 m of the window); a reach
#: that stops short with a product in the hand tried once more, and wherever
#: the hand went to the window, it reached back to where it was carried before
#: the sidestep to the mat (a walk lets go of what a stretched arm cannot
#: lift); a sidestep right to the mat, set down there off the mat's tag
#: straight down from over it (#736's pre-pose behind the point bows the head
#: into the counter) -- the tag looked at as `near` looks, but where a look
#: after a step reads nothing, its place reckoned from the last look by the
#: step's own report (`bag`: a step toward it can put it under a corner of the
#: held frame's panel), and where no look has read it yet, looked for again a
#: step back (`CHECKOUT_SPOT_BACK`), as `near`'s last look and a pick's first
#: are where they read nothing -- lowered by the grip's own measure where
#: the press left it high, let go, raised over it and backed out; squared off
#: the counter's right tag and the mat's (a long sidestep from a stance turned
#: off square walks off the counter) and back to the next, each sidestep
#: stepping back the drift toward the counter its legs counted. Each sidestep
#: past the scanner's window, to it and from it to the mat, is begun by a step
#: back (`past`, `CHECKOUT_STAND_BACK`), the one to the mat ended by a step
#: forward (`CHECKOUT_STAND_FORWARD`). The frame's pick turns right no further
#: than 0.12 rad (`item`'s `a<-0.12`; #493's half-turn grip rolled it), and
#: less from `TURN_FROM` m left (`TURN_SLOPE`), and never more than
#: `FRAME_ASKEW` to the right of the frame's own turn: left, where the frame
#: stands turned left past it. What each number here took to find, round by
#: round, is SimNotes', "A checkout at the store".
#: Seven sources: the steps (`side`, `past`, `near`, `square`), the set-down at
#: the mat (`bag`), one product's trip (`item`), and the run.
CHECKOUT_SIDE = '''def side(d):
  e=0
  for j in range(6):
    if d*d>0.0036:
      g=d
      if d*d>0.2:g=0.45*d/sqrt(d*d)
      if not step(0,g):pass
      d=d-read("step.dy");e=e+read("step.dx")
  if e*e>0.0009:
    if e*e<%(least2)g:e=%(least)g*e/sqrt(e*e)
    if not step(-e,0):pass
'''
CHECKOUT_PAST = '''def past(d,u=0):
  if not step(-%(stand_back)g,0):pass
  side(d)
  if u>0:
    if not step(u,0):pass
'''
CHECKOUT_SQUARE = '''def square(p,q,a):
  c=0;x=0;y=0
  if spot(p):x=read("spot.x");y=read("spot.y");c=1
  if c==1:
    c=0
    if spot(q):c=atan2(read("spot.y")-y,read("spot.x")-x)-a
  if c*c>0.0012:
    if not step(0,0,c):pass
'''
CHECKOUT_NEAR = '''def near(t,xt=%(ahead)g,yt=%(pick_left)g,o=0.1,u=0,j=0):
  r=read("register.lines")
  while j<3:
    d=o;b=u*(j<1)
    if spot(t):
      d=read("spot.y")-yt;b=read("spot.x")-xt
      if d*d+b*b<=0.0009:return
    if read("register.lines")>r:return
    s=sqrt(b*b+d*d)
    if s*(s<%(least)g)>0:b=%(least)g*b/s;d=%(least)g*d/s
    if not step(b,d):pass
    j=j+1
  if not spot(t):
    if not step(-%(spot_back)g,0):pass
    if spot(t):
      if not step(read("spot.x")-xt,read("spot.y")-yt):pass
    spot(t)
'''
CHECKOUT_BAG = '''def bag(f,q,r,oz):
  n=read("register.lines");c=0;k=0;tx=0;ty=0;tz=0;yt=%(mat_tag_left)g-f
  for j in range(3):
    if k==0:
      b=-%(spot_back)g;d=0
      if spot(200):c=1;tx=read("spot.x");ty=read("spot.y");tz=read("spot.z")
      if c==1:b=tx-(%(mat_ahead)g+%(frame_back)g*(f<0));d=ty-yt
      if c*(b*b+d*d<=0.0009)+(read("register.lines")>n)>0:k=1
    if k==0:
      s=sqrt(b*b+d*d)
      if s*(s<%(least)g)>0:b=%(least)g*b/s;d=%(least)g*d/s
      if not step(b,d):pass
      u=tx-read("step.dx");v=ty-read("step.dy");a=read("step.turn");tx=u*cos(a)+v*sin(a);ty=v*cos(a)-u*sin(a)
  if k==0:
    if c==1:
      if spot(200):tx=read("spot.x");ty=read("spot.y");tz=read("spot.z")
  if c==0:
    spot(200)
    tx=read("spot.x");ty=read("spot.y");tz=read("spot.z")
  x=tx-%(mat_back)g-q;w=ty+%(mat_left)g+f-r;z=tz+oz+%(clear)g;x=x+(%(sd_ahead)g-x)*(x<%(sd_ahead)g);w=w+(%(sd_left)g-w)*(w<%(sd_left)g)
  if not reach("left",x,w,z,1,0,0,0,1,0):
    if not reach("left",x,w,z,1,0,0,0,1,0):reach("left",x-0.25,w,z+0.03,1,0,0,0,1,0)
  pull("left",0,0,-1,6,%(press)g,give=0)
  h=read("left.z")-z+%(clear)g
  if h>%(high)g:
    if not move_hand("left",read("left.x"),read("left.y"),read("left.z")-h+%(rest_over)g):pass
  open_hand("left");wait(0.3)
  if not move_hand("left",read("left.x"),read("left.y"),read("left.z")+%(let_up)g):pass
  if read("left.x")<%(out_near)g:
    if not move_hand("left",read("left.x")-%(let_out)g,read("left.y"),read("left.z")):pass
  withdraw("left")
'''
CHECKOUT_ITEM = '''def item(t,i):
  j=1-i;g=0;n=0;m=0;z=0;l=0;q=0;r=0;oz=0;f=%(spread)g*(i-j)
  while g+(n>1)==0:
    n=n+1
    if m<4:near(t)
    open_hand("left")
    near(t,j=3)
    a=j*atan2(read("spot.ny"),read("spot.nx"));e=cos(a);s=sin(a)
    mx=read("spot.x")+0.01*e*j;my=read("spot.y")+0.01*s*j
    c=a;b=%(turn_k)g*(my-%(turn_at)g)*(my<%(turn_at)g)
    if j*(a+0.1*(my<%(turn_from)g))>0:c=-0.1*(my<%(turn_from)g)
    if j*(a<-0.12)>0:c=-0.12
    if j*(my>=%(turn_from)g)*(c<b-%(turn_slack)g)>0:c=b
    if a-c>%(askew)g:c=a-%(askew)g
    e=cos(c);s=sin(c)
    gz=read("spot.z")-0.035*i+%(frame_up)g*j;bz=read("spot.z")-0.0575-0.0425*i;h=0.03*j;o=h+%(pre)g
    m=0;w=0
    if not reach("left",mx-o*e,my-o*s,gz,e,s,0,-s,e,0):
      e=1;s=0
      if not reach("left",mx-h-%(pre)g,my,gz,1,0,0,0,1,0):m=3
    if m==0:
      cx=0;cy=0
      if spot(t):b=atan2(read("spot.ny"),read("spot.nx"));cx=read("spot.x")+0.01*j*cos(b)-mx;cy=read("spot.y")+0.01*j*sin(b)-my
      if cx*cx+cy*cy<%(reaim)g:mx=mx+cx;my=my+cy
      w=j*((cy<-%(realign_right)g)+(cy>%(realign_left)g))*(cx*cx+cy*cy<%(reaim)g)
      if i*(n<2)*(my<%(candle_in)g)>0:m=4;d=cy*(cx*cx+cy*cy<%(reaim)g)
    if w>0:
      if not move_hand("left",mx-o*e,my-o*s,gz):pass
      if not move_hand("left",mx-h*e,my-h*s,gz,until="left.x",above=read("left.x")+%(realign_in)g*e):pass
      cx=0;cy=0
      if spot(t):b=atan2(read("spot.ny"),read("spot.nx"));cx=read("spot.x")+0.01*j*cos(b)-mx;cy=read("spot.y")+0.01*j*sin(b)-my
      if cx*cx+cy*cy<%(reaim)g:mx=mx+cx;my=my+cy
    if m==0:
      if not move_hand("left",mx-h*e,my-h*s,gz):m=1
      if not close_hand("left",%(squeeze)g):m=2
    if m==0:
      u=mx-read("left.x");v=my-read("left.y");q=u*e+v*s;r=v*e-u*s;gz=read("left.z");oz=gz-bz;l=read("register.lines")
      pull("left",0,0,1,20,0.04,give=0)
      g=(read("left.z")-gz>%(rose)g)*(read("left.held")>0.5)
    if (g<1)*read("left.held")>0.5:
      if not move_hand("left",read("left.x"),read("left.y"),gz-%(under)g):pass
    if g==0:
      open_hand("left")
      if m<3:pull("left",-e,-s,0,20,%(pre)g,give=0)
      withdraw("left")
    if m==4:
      if spot(t):u=read("spot.y")-my;v=u*(u*u<%(reaim)g);d=d+v;my=my+v
      if not step(0,0,(my+d-%(pick_left)g)/mx):pass
      z=read("step.turn")
  if z*z>0:
    if not step(0,0,-z):pass
  if i==0:
    if not move_hand("left",read("left.x")-%(back_in)g,read("left.y"),read("left.z")):pass
  past(%(scan_c)g*i%(scan_f)+g*j)
  if read("register.lines")<=l:square(89,88,%(win_square)g)
  if read("register.lines")<=l:near(89,%(win_ahead)g,%(win_left)g,0,%(win_in)g)
  p=read("register.lines")<=l;k=0
  if p:wx=read("spot.x")-%(before)g-%(candle_x)g*i-%(frame_x)g*j;wy=read("spot.y");wy=wy-i*(wy>%(win_gate)g)*(wy-%(win_at)g);wz=read("spot.z")+%(window)g%(candle_z)+g*i%(frame_z)+g*j
  ax=read("left.x");ay=read("left.y");az=read("left.z")
  if p:
    if not reach("left",wx,wy,wz,1,0,0,0,1,0,until="register.lines",above=l+0.5):k=1
  if k*(read("register.lines")<=l):
    if reach("left",wx,wy,wz,1,0,0,0,1,0,until="register.lines",above=l+0.5):k=0
  k=20*p
  while k>0:
    k=k-1
    if read("register.lines")>l:k=0
    if k>0:wait(0.1)
  if p:
    if not reach("left",ax,ay,az,1,0,0,0,1,0):pass
  past(%(to_mat)g+f,%(stand_forward)g)
  square(88,200,%(mat_square)g)
  bag(f,q,r,oz)
'''
CHECKOUT_APPROACH = '''def to_checkout():
  budget(steps=40,seconds=%(walk_s)g)
  if not find(70,%(ax)g,%(ay)g,%(find_s)g):find(70,%(ax)g,%(ay)g,%(find_s)g)
  if not drive_to(read("find.x")%(dx)+g,read("find.y")%(dy)+g,180):pass
  face(%(facing)g)
  k=0;n=0;fx=0;fy=0;gx=0;gy=0
  while k+(n>3)==0:
    n=n+1;p=0;q=0;t=0
    if spot(87):p=1;fx=read("spot.x");fy=read("spot.y")
    if spot(88):q=1;gx=read("spot.x");gy=read("spot.y")
    k=p*q
    if p+q==1:
      if step(0,0,atan2(p*(fy-%(pw)g)+q*(gy+%(pw)g),p*fx+q*gx)):t=1
    if t==1:
      a=read("step.turn");c=cos(a);s=sin(a);x=p*fx+q*gx-read("step.dx");y=p*fy+q*gy-read("step.dy");u=c*x+s*y;w=c*y-s*x
    if t*p==1:
      if spot(88):gx=read("spot.x");gy=read("spot.y");fx=u;fy=w;k=1
    if t*q==1:
      if spot(87):fx=read("spot.x");fy=read("spot.y");gx=u;gy=w;k=1
    if p+q==0:
      if not step(0.2,0,0):pass
  if k==0:
    spot(87);fx=read("spot.x");fy=read("spot.y");spot(88);gx=read("spot.x");gy=read("spot.y")
  a=atan2(gx-fx,fy-gy);c=cos(a);s=sin(a);mx=(fx+gx)/2;my=(fy+gy)/2
  if a*a>0.0012:
    if not step(0,0,a):pass
    u=mx*c+my*s;my=my*c-mx*s;mx=u
    if spot(87):
      fx=read("spot.x");fy=read("spot.y")
      if spot(88):mx=(fx+read("spot.x"))/2;my=(fy+read("spot.y"))/2
  x=mx-%(gap)g;y=my+%(stance_left)g
  if not step(x/2,y/2):pass
  if not step(x-read("step.dx"),y-read("step.dy")):pass
'''
CHECKOUT_RUN = '''def check_out():
  budget(steps=200,seconds=900)
  item(201,1)
  if not step(-%(mat_in)g,0):pass
  square(88,200,%(mat_square)g)
  side(%(back)g-%(spread)g)
  item(202,0)
'''
#: Where the walk to the counter stops, m out of its face, in front of its
#: middle: the counter's pair (87, 88) in the colour camera's picture -- whose
#: top edge is 19 deg below level, so the pair's 120 mm tags at 0.815 m are
#: whole in it within 1.16 m ahead of the soles, and 34 deg to either side --
#: the robot squared off the line between them and stepped in by their middle
#: to the candle's stance -- looking for the one missing where the one seen
#: puts it, `2 * PAIR_B` beyond it, turned to it, the one seen carried through
#: the turn by the step's own report (from where `face` leaves it the pair can
#: be wider than the picture), in where none is seen, the middle carried
#: through the square-off's turn; then each station's tag puts it where it
#: works (`near`): the product's, the scanner's (89) and the mat's (200). A
#: single tag's facing is a coin flip square-on (`perception.tags`, #88).
CHECKOUT_OUT = 1.0
#: How long the walk looks for the store's tag, s: a find's most patience
#: (`steps.MAX_PATIENCE_S`), and a second where the first runs out (12 finds of
#: 306 ran out at 600 s; the rest were found at medians of 401-474 s by tour
#: place, the latest at 589 s) -- and the walk's budget, s: both and the rest
#: of the walk, some 150 s, under `lang.MAX_BUDGET_S`.
CHECKOUT_FIND_S, CHECKOUT_WALK_S = 600.0, 1500.0
#: How far in front of its grip a pick's reach first goes, m, before it is
#: carried straight in: from the stance 0.40 m off the counter it is 0.26 m
#: ahead (from 0.30 m off, 0.16 m ahead, a candle's pre-grasp planned through
#: the robot's own trunk, or swung into the counter's face). ⚠ As far, and
#: level, the open hand is drawn back after a pick that failed at the product:
#: a pull first takes the posture its way's END is reached from, and one back
#: and up bowed the trunk with the jaws still round it (SimNotes, "A failed
#: lift put back").
CHECKOUT_PRE = 0.15
#: How far before the scanner's window the code is held, m: the part reads a
#: copy only with every corner of it inside its 22.4 cm, and the copies on the
#: candle's round side were read turned 24-56 deg off the window, their far
#: corners deeper than their middles (held 0.21 m off, 8 candles of 26 lifted
#: were never read) -- and short enough of the arm's reach that the reach gets
#: there and holds, the code read as it comes in and kept in view, so the next
#: sidestep's hand-over takes the hand out of the field once: its lift (2 cm,
#: still in view), back along its line (out of range), home. Every other way
#: out tried read codes again, and a reach aimed 0.12-0.16 m out was blocked
#: short (SimNotes, "A checkout at the store").
CODE_BEFORE = 0.17
#: How far left of the robot's middle its stance at the scanner holds the
#: window, m: 5 cm outward of the left shoulder (`counter.ITEM_LEFT`), whose
#: roll cannot bring the arm inward (`left_shoulder_roll`, 0 to 3.04 rad) --
#: window reaches aimed 0.16-0.19 m left stopped short 43 times of 84, those
#: aimed 0.20-0.21 none of 25.
WIN_LEFT = 0.23
#: ...and how far ahead `near` steps the first time it reads nothing of the
#: scanner's tag, m: its top edge leaves the picture's top 0.89 m ahead of the
#: soles, and a sidestep there with the stance turned off square walks it
#: further off the counter -- 26 of the 56 runs whose first loss was a failed
#: look stood 0.91-1.02 m from it, where `near` stepped nowhere and looked
#: again.
WIN_IN = 0.2
#: ...and its stance at the mat the set-down, m: 2 cm outward of the shoulder,
#: between two bands that fail. Set-downs aimed 0.17 m left or less stopped
#: short 24 times of 80 and tipped what they held past 30 deg 23; aimed 0.23 m
#: or more, 4 and 7 of 21, where the reach may take the grip half a turn round
#: its fingers and turn a held product over (#760); aimed 0.18-0.22 m, 2 and 3
#: of 47.
MAT_LEFT = 0.20
#: The least the set-down's grip is asked ahead of the robot and left of it, m:
#: nearer or further right, the reach's pre-grasp, 8 cm back along the fingers,
#: needs more wrist roll than the wrist has, its plan takes the arm's other
#: branch and the held product rolls a full turn on the way (85 frames of 773).
#: At the floor the withdraw's way home fell 4 times of 366 against the
#: control's 1 of 400 (SimNotes).
CHECKOUT_SETDOWN_AHEAD, CHECKOUT_SETDOWN_LEFT = 0.42, 0.19
#: Where the product's code is from the grip, level, m (ahead, up): the
#: candle's far side's middle, gripped AT its axis 3.5 cm under its top
#: (gripped 2 cm short of it, the pads' tips 2 cm past its widest, it slid out
#: of the jaws held still at the carry pose); the frame's back label, gripped 2
#: cm before its face at its middle (gripped `FRAME_GRIP_UP` higher, as it is,
#: the label is that much nearer) -- held `CODE_FRAME_UP` higher in the field,
#: its bottom then clear of the counter (at the window's height it dragged on
#: it).
CODE_FROM_GRIP = {"candle": (0.035, -0.015), "frame": (0.04, 0.0425)}
CODE_FRAME_UP = 0.04
#: How much higher the candle is held at the window than its code's own height
#: puts it, m: held level with the window, its code came in 2.9-3.3 cm under
#: the window's axis and stood 3.4-4.9 cm under it at the reach's goal, out
#: under the field's lower edge, and the next sidestep's 2.5 cm lift brought it
#: back in -- read again.
CANDLE_WINDOW_UP = 0.03
#: How far left of the robot's middle the candle's window goal may be asked, m,
#: and where it is asked instead: further left, a level grip at the candle's
#: height is past the end of the near branch's wrist roll (+2.01 rad), and the
#: plan bows deep to swing the far arm round, the grip turning about its
#: fingers: held candles asked there tipped past 30 deg in 15 reaches of 37,
#: stopped short in 12, and 4 went to the floor at the window; asked
#: 0.235-0.2475, none of 74. The frame's goal, held 3.3 cm lower, where the
#: near branch reaches 0.26, is never moved.
CANDLE_WIN_GATE, CANDLE_WIN_AT = 0.2475, 0.24
#: How far over its panel's middle the frame is gripped, m: its weight sits 4.4
#: mm behind and 2.3 mm under the middle (15 % of it in the strut), so gripped
#: at the middle it hangs 62 deg off upright, its top toward the robot, and
#: turned over in the jaws as a reach left the carry pose; 1.5 cm over, 14 deg
#: -- its strut's top is 8.3 cm up its back, under the fingertips.
FRAME_GRIP_UP = 0.015
#: How far over the mat the product's bottom is carried before the press, m (5
#: cm, with a pre-pose behind the point, was refused for the head on the
#: counter), and how far the press may go down, m.
CHECKOUT_CLEAR, CHECKOUT_PRESS = 0.10, 0.15
#: How far ahead each product's tag is kept as its trip begins, m: as the
#: set-out stands it from `counter.CHECKOUT_GAP` off the counter -- left to
#: itself the stance crept in 4-9 cm over the steps, and the frame's pre-grasp
#: then swung an arm into the counter's face -- and the scanner's and the mat's
#: tags as the layout puts them from there, each station in front of the left
#: shoulder.
CHECKOUT_AHEAD = 0.44
#: How far the robot steps straight back before each sidestep past the
#: scanner's window, m (`past`): a walk carries the code where #682's carry
#: pose holds it, 21-22.4 cm out of the window from the stances' distance, at
#: the edge of the part's 22.4 cm (`scanner.FAR_M`), and the sidestep's drift
#: toward the counter and the stance's sway took it in and out of the field:
#: out more than 0.5 s and back, read again (20 of the 24 codes read twice were
#: read so). `near` brings the scanner's stance back in; the walk to the mat
#: steps forward again after its sidestep (`CHECKOUT_STAND_FORWARD`). A step
#: asked 8 cm back went 5.2-8.5 cm (10-90 %, 231 steps), one asked 6 cm 2.2-8.0
#: (360): under `STEP_SHORT_M` an ask may take no stride at all.
CHECKOUT_STAND_BACK = 0.08
#: How far the walk to the mat steps forward again, m: asked 6.5-7.0 cm, a
#: straight step forward went a median +8.6 cm (n 54) against the step back's
#: -7.7 to -8.3; asked 8 cm it went +10.2, and the set-down began nearer.
CHECKOUT_STAND_FORWARD = 0.065
#: How much farther back the frame's set-down stance is aimed than the
#: candle's, m: the walk's carry pose holds the frame's bottom only 0.4-1.2 cm
#: over the counter's top, and a frame that began its set-down over the top met
#: it -- the reach stopped short, and its identical retry tipped the frame (at
#: 2 cm those tips went 24 -> 5 of 250 draws). The hand then ends past the
#: let-out's bound, `OUT_NEAR`, more often (SimNotes).
CHECKOUT_FRAME_BACK = 0.02
#: How far the mat's approach (`bag`) steps back after a look that reads
#: nothing where no look in it has read the mat's tag, m, before it looks
#: again: standing still between its looks, 12 frame set-downs of 383 read
#: nothing at all three, a median 8 cm nearer the mat than the rest, and
#: ended the run at the bare look after; stepped back, the look after read it
#: at all 16 set-downs it acted on (SimNotes, "A checkout at the store").
#: `near`'s last look, unread, is taken again as far back, and `item`'s first
#: look is that one (`near(t,j=3)`): it looks, steps in by what it reads and
#: looks once more, since a bare look unread ends the program.
CHECKOUT_SPOT_BACK = 0.1
#: How much nearer the counter the mat's stance is than the others', m: from
#: `counter.CHECKOUT_GAP` off it the mat's middle is 0.50 m ahead, out of the
#: set-down's reach with a product's bottom 10 cm over it (blocked, and a
#: fallback 0.25 m behind let the frame go short of the mat). Stepped back out
#: again before the square-off: from 0.32 m off the counter's right tag's low
#: edge (0.755 m up) lies just under the colour picture's bottom edge, by the
#: camera's geometry (looks there missed).
MAT_IN = 0.08
#: How far left of the robot's middle each product is picked from, m: its
#: pre-grasp in front of it, fingers ahead, is out of the left arm's reach
#: nearer the middle than about 0.175 m, and `near`'s 3 cm put the product
#: either side of 0.18.
PICK_LEFT = 0.21
#: How far the empty hand is backed out after a set-down's let-go before it is
#: withdrawn, m, along its fingers -- and where it gets no further, withdrawn
#: from there, never pulled back: a pull back closes on what the open jaws
#: still touch, and dragged 3 candles of 13 set down off the counter. At 0.22 m
#: the back-out was out of the arm's reach with its fingers ahead 13 times of
#: 25, at 0.15 6 of 17. The withdraw that follows is the served way home
#: (#693's raise).
LET_OUT = 0.15
#: How far the empty hand is raised straight up after a set-down's let-go,
#: before it is backed out, m: its pads' lower edge then clear of the product's
#: top (5 cm under the candle's as it is gripped, 5.75 cm under the frame's).
#: Backed out from where it let go, the back-out's posture -- out of reach from
#: the set-down's bow -- was taken with the open jaws still round the product,
#: and the jaws swung into it (36 candles of 104 on the floor); raised 13 cm,
#: the raise was out of reach 14 times of 56, and where the back-out was then
#: out of reach too it knocked the candle off (SimNotes).
LET_UP = 0.08
#: How near ahead the raised hand must be for it to be backed out, m (where it
#: let go, within 1.3 cm); farther out it goes from its raise straight to its
#: withdraw. From farther out the back-out took another posture, out of reach,
#: its open hand swung aside and down, and jaw b struck the candle 2.4-4.2 s
#: into it (SimNotes).
OUT_NEAR = 0.425
#: How far the hand that holds the frame is brought back toward the body after
#: the pick's lift, before a walk carries it, m: a walk's hand-over lifts a
#: hand that holds something 2 cm (`humanoid.mission.CARRY_LIFT_M`) and lets go
#: of one whose lift does not end on its distance, and from the lift's top,
#: 0.44 m out, it ended "out of reach". Not the candle's (SimNotes). A first
#: value, not measured as a distance.
BACK_IN = 0.05
#: How far a look at a product's tag, taken once the hand is at its pre-grasp,
#: may move its carry in, m: the stance moves under that reach, and aimed off
#: the look before it a jaw came down on the frame's panel's face (the jaws' 9
#: cm opening leaves 0.75 cm either side of its 7.5 cm) and closed across its 2
#: cm edge, and a pad's tip came in on the candle's side (1 cm either side of
#: its 7 cm) and pushed it on ahead of the jaws, which held it at their tips:
#: pushed 2.5 cm or more, it went out of the jaws in a carried step 8 times of
#: 23, else 1 of 52 (SimNotes). A look further off is taken as a misread.
REAIM_M = 0.05
#: How far right, and left, that look may move the frame's carry in, m, before
#: the hand is first brought across at its pre-grasp's depth, carried in
#: `REALIGN_IN_M` and the tag looked at once more: carried in 15 cm at once,
#: the hand lands short across as the waist's turn swings the body, and a jaw's
#: pad tip turns the frame on its corner -- every such pick moved more than 0.7
#: cm right or 2.0 cm left; the left bound keeps a margin (SimNotes, "A
#: checkout at the store").
REALIGN_RIGHT_M, REALIGN_LEFT_M = 0.007, 0.0145
#: How far that hand is carried in before the look, m: the carry in's waist
#: turn is spent by then, and a look from 7 cm in saw no tag past the hand.
REALIGN_IN_M = 0.02
#: Where the frame stands `TURN_FROM` m left or more, its pick turns right no
#: further than `TURN_SLOPE` rad a metre short of `TURN_STRAIGHT` m left, and
#: not at all from there; nearer, `item`'s 0.1 rad floor and 0.12 rad bound
#: hold. Turned further where it stands, the wrist's roll is at its end (2.01
#: rad) at the close, and the lift goes out of reach, the frame rolls in the
#: lift or the hand brought in, or the grip turns half round and the window's
#: reach rolls it over. A turn asked within `TURN_SLACK` rad of the bound is
#: left as asked (SimNotes, "A checkout at the store").
TURN_FROM, TURN_STRAIGHT, TURN_SLOPE, TURN_SLACK = 0.2, 0.2333, 2.25, 0.02
#: How far to the right of the frame's own turn its pick's fingers are asked at
#: most, rad: the panel, 75 x 20 mm, is widest between the jaws 14.9 deg
#: askew, and closed on past that the squeeze turns it further until it leaves
#: the hand, where closed on under it the squeeze squares it. The rules above
#: turn the hand right only, for the wrist's sake, so a frame turned left in
#: the stance was asked up to 21 deg askew. Asked 0.2 rad (11.5 deg), the hand
#: turns left after a frame turned further. A frame turned right past those
#: rules' bound is asked as before, its hand to the left of it: over 11.5 deg
#: once in 428 flights (SimNotes, "A checkout at the store").
FRAME_ASKEW = 0.2
#: Where the look at the candle's tag taken once the hand is at its pre-grasp
#: puts it nearer the robot's middle than this, m, its first pick is not
#: carried in: the hand is withdrawn, the tag looked at again, and the robot
#: turns on the spot until the candle stands `PICK_LEFT` left less the shift it
#: made since the first look (the reach turns the stance under it, and the next
#: reach turns it again), picks it from there without `near` (whose 6 cm steps
#: turned the stance back), and turns back once it is lifted. Nearer the middle
#: than about 0.177 m the carry in, fingers ahead, cannot reach it, stops on it
#: and knocks it over, and from 0.175-0.185 m the walk's 2 cm lift let 19 of 99
#: go (SimNotes, "A checkout at the store").
CANDLE_IN_M = 0.185
#: How hard each product is squeezed, N: at 40 N, 5 products of 16 slid out of
#: the jaws in a carry, the squeeze halved and the gap closing.
SQUEEZE_N = 80.0
#: Where the press (a pull down at 6 N, `CHECKOUT_PRESS` at most) leaves the
#: product's bottom more than `SETDOWN_HIGH` over the mat, m -- its height off
#: the hand's and the grip's offset measured at the pick -- the hand is lowered
#: to `SETDOWN_OVER` over it before the let-go: the 6 N press backed off or
#: never went down in 5 of 15, and those products were let go 5-11 cm up,
#: faster than the grader's 0.5 m/s by the time they met the mat (a fall of
#: 1.27 cm reaches it).
SETDOWN_HIGH, SETDOWN_OVER = 0.008, 0.004
#: How far either side of the mat's middle the products are set down, m: the
#: candle to its left, the frame to its right as one faces it (where its tag
#: is, looked at for the last time before the frame goes down), each spot
#: brought in front of the left shoulder as the middle was. Both set down at
#: the middle, the frame came down on the candle. The grader's room is 0.13 m
#: either side (`challenge.checkout.SPARE_M` in from the mat's edge); the
#: candle's half-width is 3.5 cm and the frame's panel's 3.75
#: (`activity.stock`).
MAT_SPREAD = 0.07


def _checkout_terms() -> dict:
  """The checkout reference's numbers off the checkout's layout
  (`home.checkout`): the scanner's window over its tag, the mat's middle off
  its tag, the sidesteps between the stances -- each product in front of the
  left shoulder (`counter.ITEM_LEFT`), the window and each set-down outward
  of it (`WIN_LEFT`, `MAT_LEFT`)."""
  import math
  from pluggybot.activity import scanner as sc
  from pluggybot.evaluation import counter as ct
  from pluggybot.home import checkout
  from pluggybot.humanoid.body import STEP_SHORT_M
  # ...a pick whose lift did not take the hand up the walk's own lift
  # (`rose`), or left its jaws empty, is tried again (`item`): carried on, a
  # frame whose lift went out of reach was dragged to the counter's edge and
  # went to the floor. One the hand still holds is carried back down first, to
  # `under` the height the hand closed at: a carry has arrived within that of
  # its goal, so the product stands when the hand opens (SimNotes, "A failed
  # lift put back")
  from pluggybot.humanoid.mission import CARRY_LIFT_M
  from pluggybot.humanoid.reach import ARRIVE_M
  from pluggybot.perception.tags import SCANNER_TAG_IDS, TAG_SIZES, plate_half_extent
  window = sc.WINDOW_HALF[1] + plate_half_extent(TAG_SIZES[SCANNER_TAG_IDS[0]]) + 0.002
  ta, tb = checkout.mat_tag()
  # ...the pair's right tag (88), on the counter's face, in C
  pair_a, pair_b = -0.002, -checkout.PAIR_B
  scan_b = checkout.SCANNER_AT[1]
  mat_b = checkout.MAT_AT[1]
  frame_b = ct.CHECKOUT_SOURCES["checkout_frame"][0][1]
  cx, cz = CODE_FROM_GRIP["candle"]
  fx, fz = CODE_FROM_GRIP["frame"]
  # ...the stances at the scanner and at the mat stand this much further
  # right than ones with the window or the set-down before the left
  # shoulder: the sidesteps to them and from them
  out = WIN_LEFT - ct.ITEM_LEFT
  out_mat = MAT_LEFT - ct.ITEM_LEFT
  return {"left": ct.ITEM_LEFT, "window": round(window, 4),
          "before": CODE_BEFORE, "pick_left": PICK_LEFT,
          "mat_in": MAT_IN, "let_out": LET_OUT, "let_up": LET_UP, "out_near": OUT_NEAR, "squeeze": SQUEEZE_N, "back_in": BACK_IN, "reaim": REAIM_M ** 2,
          "realign_right": REALIGN_RIGHT_M, "realign_left": REALIGN_LEFT_M, "realign_in": REALIGN_IN_M,
          "turn_from": TURN_FROM, "turn_at": TURN_STRAIGHT, "turn_k": TURN_SLOPE, "turn_slack": TURN_SLACK,
          "askew": FRAME_ASKEW,
          "candle_in": CANDLE_IN_M,
          "high": SETDOWN_HIGH, "rest_over": SETDOWN_OVER, "spread": MAT_SPREAD, "candle_x": cx, "candle_z": round(-cz + CANDLE_WINDOW_UP, 4),
          "frame_x": fx, "frame_z": round(CODE_FRAME_UP - (fz - FRAME_GRIP_UP), 4),
          "frame_up": FRAME_GRIP_UP,
          "to_mat": round(mat_b - scan_b + out - out_mat, 4), "mat_back": round(ta - checkout.MAT_AT[0], 4),
          "mat_left": round(mat_b - tb, 4), "clear": CHECKOUT_CLEAR, "press": CHECKOUT_PRESS,
          "ahead": CHECKOUT_AHEAD, "stand_back": CHECKOUT_STAND_BACK,
          "stand_forward": CHECKOUT_STAND_FORWARD, "frame_back": CHECKOUT_FRAME_BACK, "spot_back": CHECKOUT_SPOT_BACK, "back": round(frame_b - mat_b, 4), "pre": CHECKOUT_PRE,
          "win_ahead": round(ct.CHECKOUT_GAP + checkout.SCANNER_AT[0] - sc.BOX[0] / 2, 4),
          "mat_ahead": round(ct.CHECKOUT_GAP - MAT_IN + ta, 4),
          "mat_square": round(math.atan2(tb - pair_b, ta - pair_a), 4),
          "win_square": round(math.atan2(pair_b - scan_b, pair_a - (checkout.SCANNER_AT[0] - sc.BOX[0] / 2)), 4),
          "scan_c": round(scan_b - ct.CHECKOUT_SOURCES["checkout_candle"][0][1] - out, 4),
          "scan_f": round(scan_b - frame_b - out, 4), "win_left": WIN_LEFT, "win_in": WIN_IN,
          "win_gate": CANDLE_WIN_GATE, "win_at": CANDLE_WIN_AT,
          "mat_tag_left": round(tb - (mat_b - MAT_LEFT), 4),
          "least": STEP_SHORT_M, "least2": round(STEP_SHORT_M ** 2, 6),
          "sd_ahead": CHECKOUT_SETDOWN_AHEAD, "sd_left": CHECKOUT_SETDOWN_LEFT, "rose": CARRY_LIFT_M, "under": ARRIVE_M}


def _checkout_job() -> tuple[tuple[str, ...], tuple[str, ...]]:
  """The checkout reference: the procedures its run calls (the steps, then
  one product's trip, a callee before its caller) and its two runs: the
  walk to the counter (`CHECKOUT_APPROACH`) from the address its offer
  gives -- the shop's tag 70 found there, as the shelf's walk finds it, the
  counter's middle off it by the store's layout -- then the checkout."""
  from pluggybot.evaluation import counter as ct
  from pluggybot.home import areas, checkout
  from pluggybot.home import places as addresses
  terms = _checkout_terms()
  address = addresses.area(checkout.COUNTER)["address"]
  _, tx, ty, _ = next(t for t in areas.area_tags()["shop"] if t[0] == 70)
  x, y = checkout.to_world(-CHECKOUT_OUT, 0.0)
  walk = CHECKOUT_APPROACH % {"ax": address["x"], "ay": address["y"], "dx": round(x - tx, 4),
                              "dy": round(y - ty, 4), "facing": 3.1415, "gap": ct.CHECKOUT_GAP,
                              "pw": round(2 * checkout.PAIR_B, 4), "find_s": CHECKOUT_FIND_S,
                              "walk_s": CHECKOUT_WALK_S,
                              "stance_left": round(ct.CHECKOUT_SOURCES["checkout_candle"][0][1]
                                                   - ct.ITEM_LEFT, 4)}
  return ((CHECKOUT_SIDE % terms, CHECKOUT_PAST % terms, CHECKOUT_NEAR % terms, CHECKOUT_SQUARE, CHECKOUT_BAG % terms,
           CHECKOUT_ITEM % terms), (walk, CHECKOUT_RUN % terms))


CHECKOUT_LIBRARY, CHECKOUT = _checkout_job()


def _clear_approach() -> str:
  """The table cleared's walk to its place: the table's (`TABLE[0]`), its last
  step ahead taken in two where it is over 0.45 m, as the pass's walk to the
  place takes it (`PASS_TO_PLACE`): a step goes 0.5 m at most, and asked
  0.504-0.525 m (3 of 64 flights over the tour, #757's rounds 1 and 5) one was
  refused, left no reading for the walk's next line, and ended the run before
  the clear began. The served table reference's own walk is left as it is."""
  from pluggybot.activity import dishware as dw
  from pluggybot.evaluation import counter as ct
  from pluggybot.home import places as addresses
  from pluggybot.home import restaurant
  old = "  if not step(x - %(ahead)g + %(nearer)g, 0):\n    pass\n"
  new = ("  x = x - %(ahead)g + %(nearer)g\n  if x > 0.45:\n    if not step(x / 2, 0):\n      pass\n"
         "    h = h + read(\"step.turn\")\n    x = x / 2\n  if not step(x, 0):\n    pass\n")
  assert TABLE_APPROACH.count(old) == 1
  address = addresses.area(restaurant.TABLE)["address"]
  ahead = ct.CARD_IN + ct.TABLE_GAP - dw.CARD[1] - dw.FILM
  return TABLE_APPROACH.replace(old, new) % {
    "ax": address["x"], "ay": address["y"], "ahead": round(ahead, 4), "back": round(ahead + 0.3, 4),
    "wider": WIDER, "nearer": NEARER, "facing": FACING}


#: THE TABLE CLEARED (#757's stage 1): table 0's place after a meal cleared
#: (`counter.clear_set_out`): the trash into the bin by the right hand, each
#: dish into the tray by the left -- the fork, the plates, the second onto the
#: first, and the cup last, which a plate's way to the stack knocked over --
#: each from a stance stepped to it and carried to the tray by a step aside.
#: Every tag read from 0.3 m back, the bin's turned to it; each hand placed
#: at its hover off the piece's own tag where `spot` reads it there, else a
#: dish off the card carried through the reach's reckoning of the stance's
#: move and the trash off the card as read before the reach. ⚠ AN OFFSET
#: READ AGAINST THE CARD IS TURNED BY THE CARD EDGE'S TURN SINCE THAT LOOK,
#: AND EVERY STEP ASIDE FIRST TURNS THE STANCE BACK SQUARE TO THE RUN'S
#: FIRST LOOK (`at`): the stance turns clockwise through the run; unturned,
#: a plate's aim ran 0.3-0.4 cm a degree off, and every fork taken with the
#: stance turned past 15 deg failed, 15 of 15, 4 falling. ⚠ The napkin is
#: aimed 1.1 cm to the robot's left of where it reads: its grip's own bias
#: is 1.6 cm right. ⚠ THE FORK IS TAKEN 2.5 CM BEHIND
#: ITS MIDDLE, along its handle: aimed at its tag, the open left finger came
#: down on the place card beside it, the hand stayed 6 cm high and both closes
#: met nothing (5 of 200, and a fall). 2.0 cm would leave that finger 0.2 cm
#: off the card at the worst set-out, 2.5 leaves 0.7 (`test_solutions`). ⚠ THE
#: HAND STILL LAYS IT WHERE IT DID, the fork 2.5 cm deeper in the tray: the
#: hand sent 2.5 cm nearer for the lay, the camera robot's sidestep back to
#: plate 94 was refused for floor not seen in 27 of 98 clears, not 5 of 97.
#: ⚠ The reckoning's move reads the reach's bow as the feet
#: moving (0.6 cm ahead at the median, #803), yet corrected by its turn alone
#: 22 passed where 25 (A14's round 4). ⚠ THE CUP, ONLY WHERE THE LOOK OVER IT
#: READ NOTHING, IS AIMED 0.6 CM TO THE ROBOT'S RIGHT OF WHERE IT IS RECKONED
#: (#837): between the reach's end and the way down the feet turn left under the
#: robot, and a jaw came down on the lid. It is this take's own, half a metre
#: ahead, never a hand's: a longer look or another reach has another. ⚠ Fitted
#: with the way down carried through the turn (`body._Move`; 1.2 cm before it
#: was, which then left the left jaw 0.15 cm): were the stance ever held still,
#: or once a move is carried any other way, it must be fitted again (SimNotes,
#: "The cup whose look read nothing").
#: ⚠ BEFORE EACH
#: DISH AFTER THE FIRST IT WAITS 36 S (#797): the last
#: carried dish's far half, past the 0.12 m kept clear round a grip, stays in
#: the arms' memory as a face for a minute, and plate 94's reach was refused
#: for its swing against one 25 s old -- the job's minutes carry those 108 s.
#: ⚠ THE SECOND PLATE AND THE CUP ARE TAKEN FROM 9.5 AND 4.5 CM TO THEIR LEFT,
#: a step's `STEP_LOW_M` off the bin at every draw (`test_solutions`): from 5
#: and 0 cm the stands lay 0.16-0.21 m off its wall, and a leg touched it in
#: 9 of 20 flights (SimNotes, "The clear's stands off the bin").
#: ⚠ A CAN'S DESCENT REFUSED IS TAKEN AGAIN FROM A STEP 7 CM RIGHT
#: (`trash`): with the can 0.31-0.35 m right of the stance the arm reached
#: no further down from any posture held, and a retry there failed alike.
#: Stage 1's rounds are SimNotes, "Clearing a table"; never shown to a
#: mind.
CLEAR_AT = '''def at(w, a0):
  spot(93)
  e2 = atan2(read("spot.ey"), read("spot.ex")) - a0
  while e2 > 0.785:
    e2 = e2 - 1.571
  while e2 < -0.785:
    e2 = e2 + 1.571
  if e2 * e2 > 0.0009:
    if not step(0, 0, e2):
      pass
    spot(93)
  d = read("spot.y") - w
  if d * d > 0.0009:
    if not step(0, d):
      pass
'''
CLEAR_CARRY = '''def carry(d):
  if d * d > 0.0009:
    if not step(0, d):
      pass
'''
CLEAR_GO = '''def go(h, x, y, z, f, g):
  dx = x - read(h + ".x")
  dy = y - read(h + ".y")
  dz = z - read(h + ".z")
  d = sqrt(dx * dx + dy * dy + dz * dz)
  if d > 0.01:
    if not pull(h, dx, dy, dz, f, d, give=g):
      pass
  elif d > 0.002:
    if not move_hand(h, x, y, z):
      pass
'''
CLEAR_TRASH = '''def trash(t, x, y, z, bx, by, s, a0):
  spot(93)
  cx = read("spot.x")
  cy = read("spot.y")
  d = atan2(read("spot.ey"), read("spot.ex")) - a0
  while d > 0.785:
    d = d - 1.571
  while d < -0.785:
    d = d + 1.571
  r = x * cos(d) - y * sin(d)
  y = cy + x * sin(d) + y * cos(d)
  x = cx + r
  r = bx * cos(d) - by * sin(d)
  by = bx * sin(d) + by * cos(d)
  bx = r
  f = t > 0
  if f > 0:
    if spot(t):
      x = read("spot.x")
      y = read("spot.y")
      z = read("spot.z") - 0.015
  move("right_shoulder_roll", -0.9)
  move("right_elbow", 1.4)
  open_hand("right")
  c = 0.707 * f
  e = -1 + 0.293 * f
  hz = z + 0.10 - 0.04 * f
  ok = 0
  w = 0
  if reach("right", x, y, hz, c, 0, e, 0, 1, 0):
    ok = 1
  gx = cx + bx
  gy = cy + by
  if ok * f > 0:
    if spot(t):
      x = read("spot.x")
      y = read("spot.y")
  if ok > 0:
    go("right", x, y, hz, 20, 0)
    if not move_hand("right", x, y, z):
      w = f
  if w > 0:
    withdraw("right")
    if step(0, -0.07):
      x = x - read("step.dx")
      y = y - read("step.dy")
      gx = gx - read("step.dx")
      gy = gy - read("step.dy")
    if spot(t):
      x = read("spot.x")
      y = read("spot.y")
      z = read("spot.z") - 0.015
      hz = z + 0.06
    move("right_shoulder_roll", -0.9)
    move("right_elbow", 1.4)
    open_hand("right")
    ok = 0
    if reach("right", x, y, hz, c, 0, e, 0, 1, 0):
      ok = 1
      if not move_hand("right", x, y, z):
        pass
  if ok > 0:
    if not close_hand("right", 20 + 5 * f):
      open_hand("right")
      j = 0.025 * (f < 0.5)
      if not move_hand("right", x + j, y, z + 0.03 * (f < 0.5)):
        pass
      if not move_hand("right", x + j, y, z):
        pass
      if not close_hand("right", 15 + 10 * f):
        pass
  if read("right.held") > 0.5:
    ox = x - read("right.x")
    oy = y - read("right.y")
    gx = gx - ox
    gy = gy - oy
    if not pull("right", 0, 0, 1, 20, 0.10, give=0):
      pass
    wait(0.5)
    h = read("right.z")
    if s * s > 0.0009:
      if not step(0, s):
        pass
      if spot(93):
        gx = read("spot.x") + bx - ox
        gy = read("spot.y") + by - oy
      if not reach("right", gx, gy, h, c, 0, e, 0, 1, 0):
        pass
    else:
      go("right", gx, gy, h, 20, 0)
    open_hand("right")
    wait(1)
    if not pull("right", 0, 0, 1, 20, 0.06, give=0):
      pass
  withdraw("right")
'''
CLEAR_TAKE = '''def take(g, x, y, z, a0):
  spot(93)
  d = atan2(read("spot.ey"), read("spot.ex")) - a0
  while d > 0.785:
    d = d - 1.571
  while d < -0.785:
    d = d + 1.571
  r = x * cos(d) - y * sin(d)
  y = read("spot.y") + x * sin(d) + y * cos(d)
  x = read("spot.x") + r
  gz = read("spot.z") - 0.0118
  c = 1
  e = 0
  if g == 2:
    gz = z
    if spot(91):
      x = read("spot.x")
      y = read("spot.y")
      gz = read("spot.z") - 0.015
  if g == 1:
    gz = gz + 0.0043
    if spot(92):
      x = read("spot.x")
      y = read("spot.y")
      gz = read("spot.z") + 0.0264
      a = atan2(read("spot.ey"), read("spot.ex"))
      while a > 0.79:
        a = a - 1.571
      while a < -0.79:
        a = a + 1.571
      c = cos(a)
      e = sin(a)
  s = 0.025 * (g == 1)
  x = x - s * c
  y = y - s * e
  move("left_shoulder_roll", 0.9)
  move("left_elbow", 1.4)
  open_hand("left")
  k1 = 0.5 + 0.207 * (g == 2)
  k2 = -0.866 + 0.159 * (g == 2)
  y = y + 0.066 * (g == 0)
  hz = gz + 0.06 + 0.04 * (g == 2) - 0.04 * (g == 0)
  ok = 0
  if reach("left", x, y, hz, k1 * c, k1 * e, k2, e, -c, 0):
    ok = 1
  w = ok
  if ok * (g > 0) > 0:
    if spot(93 - g):
      x = read("spot.x") - s * c
      y = read("spot.y") - s * e
      w = 0
  if w > 0:
    t = read("reach.turn")
    a = x - read("reach.dx")
    b = y - read("reach.dy")
    x = a * cos(t) + b * sin(t)
    y = b * cos(t) - a * sin(t) - 0.006 * (g == 2)
  if ok > 0:
    go("left", x, y, hz, 20, 0)
    if g == 1:
      if not pull("left", 0, 0, -1, 12, read("left.z") - gz, give=0):
        pass
    elif not move_hand("left", x, y, gz):
      pass
  f = 80 - 55 * (g > 0)
  r = 0
  if ok > 0:
    if not close_hand("left", f):
      r = 1
  if ok * r > 0:
    open_hand("left")
    if g == 0:
      if not move_hand("left", x, y - 0.012, gz + 0.02):
        pass
      if not move_hand("left", x, y - 0.012, gz):
        pass
    if not close_hand("left", f):
      pass
  if ok > 0:
    if not pull("left", 0, 0, 1, 20, 0.05, give=0):
      pass
    if g == 1:
      go("left", 0.33, read("left.y"), read("left.z"), 20, 0)
'''
CLEAR_PUT = '''def put(g, u, v, tx, ty, a0):
  spot(93)
  d = atan2(read("spot.ey"), read("spot.ex")) - a0
  while d > 0.785:
    d = d - 1.571
  while d < -0.785:
    d = d + 1.571
  x = read("spot.x") + tx * cos(d) - ty * sin(d) + u
  y = read("spot.y") + tx * sin(d) + ty * cos(d) + v
  z = read("spot.z") - 0.049
  if g == 3:
    if spot(90):
      dx = read("spot.x") - x
      dy = read("spot.y") - y
      if dx * dx + dy * dy < 0.0036:
        x = read("spot.x")
        y = read("spot.y")
        z = read("spot.z") + 0.0226
  elif spot(98):
    x = read("spot.x") + u
    y = read("spot.y") + v
    z = read("spot.z")
  a = 0.5 + 0.207 * (g == 2)
  b = -0.866 + 0.159 * (g == 2)
  h = 0.10 + 0.075 * (g == 2)
  ox = 0.01 * (g != 2)
  oy = 0.084 * ((g == 0) + (g == 3))
  if not reach("left", x - ox, y + oy, z + h, a, 0, b, 0, -1, 0):
    pass
  n = 0.11 + 0.04 * (g == 2)
  d = 0
  if pull("left", 0, 0, -1, 6, n, give=0):
    d = read("pull.held")
  if d < 0.5:
    if read("left.held") > 0.5:
      if pull("left", 0, 0, -1, 6, 0.05, give=0):
        d = read("pull.held")
  if d > 0.5:
    if g != 2:
      if not close_hand("left", 5):
        pass
      wait(0.5)
    open_hand("left")
    wait(0.4)
    if not pull("left", 0, 0, 1, 20, 0.09, give=0):
      pass
    withdraw("left")
'''
CLEAR_RUN = '''def clear_table():
  budget(steps=200, seconds=1500)
  if not step(-0.30, 0):
    pass
  spot(93)
  k = read("spot.x")
  m = read("spot.y")
  f = atan2(read("spot.ey"), read("spot.ex"))
  spot(91)
  ux = read("spot.x") - k
  uy = read("spot.y") - m
  uz = read("spot.z")
  spot(95)
  ay = read("spot.y") - m
  spot(96)
  nx = read("spot.x") - k
  ny = read("spot.y") - m
  nz = read("spot.z")
  spot(92)
  fx = read("spot.x") - k
  fy = read("spot.y") - m
  spot(90)
  px = read("spot.x") - k
  py = read("spot.y") - m
  spot(98)
  tx = read("spot.x") - k
  ty = read("spot.y") - m
  if not step(0, 0, -0.5):
    pass
  r = read("step.turn")
  spot(99)
  u = read("spot.x") + 0.15 * read("spot.nx")
  v = read("spot.y") + 0.15 * read("spot.ny")
  bx = u * cos(r) - v * sin(r) - k
  by = u * sin(r) + v * cos(r) - m
  if not step(0, 0, -r):
    pass
  spot(93)
  if not step(read("spot.x") - 0.50, 0):
    pass
  at(-0.13 - ny, f)
  trash(0, nx, ny + 0.011, nz + 0.026, bx, by, 0, f)
  at(-0.32 - ay, f)
  trash(95, 0, 0, 0, bx, by, -0.12, f)
  at(0, f)
  if not step(-0.30, 0):
    pass
  spot(93)
  k = read("spot.x")
  m = read("spot.y")
  f2 = atan2(read("spot.ey"), read("spot.ex"))
  q = 0
  if spot(94):
    qx = read("spot.x") - k
    qy = read("spot.y") - m
    q = 1
  if not step(k - 0.50, 0):
    pass
  at(-fy, f)
  take(1, fx, fy, 0, f)
  if read("left.held") > 0.5:
    carry(-fy - 0.08 + ty)
    put(1, 0.0, 0.095, tx, ty, f)
  else:
    withdraw("left")
  if read("left.held") < 0.5:
    at(-0.05 - py, f)
    wait(36)
    take(0, px, py, 0, f)
    if read("left.held") > 0.5:
      carry(-0.05 - py - 0.08 + ty)
      put(0, 0.03, -0.03, tx, ty, f)
    else:
      withdraw("left")
  if q * (read("left.held") < 0.5) > 0:
    at(-0.095 - qy, f)
    wait(36)
    take(0, qx, qy, 0, f2)
    if read("left.held") > 0.5:
      carry(-0.095 - qy - 0.08 + ty)
      put(3, 0.03, -0.03, tx, ty, f)
    else:
      withdraw("left")
  if read("left.held") < 0.5:
    at(-0.045 - uy, f)
    wait(36)
    take(2, ux, uy, uz - 0.015, f)
    if read("left.held") > 0.5:
      carry(-0.045 - uy - 0.08 + ty)
      put(2, -0.10, 0.075, tx, ty, f)
    else:
      withdraw("left")
'''
CLEAR_LIBRARY = (CLEAR_AT, CLEAR_CARRY, CLEAR_GO, CLEAR_TRASH, CLEAR_TAKE, CLEAR_PUT)
CLEAR = (_clear_approach(), CLEAR_RUN)


#: The procedures that discharge each job, by kind: each run in turn, a run
#: that does not end ok the last.
PROCEDURES = {"open_drawer": DRAWER, "open_door": DOOR, "place_cube": CUBE,
              "open_chest": CHEST, "set_table": TABLE, "set_table_pass": PASS,
              "set_table_shelf": SHELF, "stock_shelf": STOCK, "stock_shelf_far": FAR,
              "clear_table": CLEAR, "check_out": CHECKOUT}
#: ...and the procedures they call, by kind: put in the library first, run
#: only by a call (#560's defs that call defs).
LIBRARY: dict = {"set_table_pass": PASS_LIBRARY, "set_table_shelf": SHELF_LIBRARY,
                 "stock_shelf_far": FAR_LIBRARY, "clear_table": CLEAR_LIBRARY,
                 "check_out": CHECKOUT_LIBRARY}


#: The jobs by their place: the counter's props and the restaurant's table
#: (`world_config`'s `jobs`) -- the place laid from the pass, and from the
#: kitchen's shelf, and the place cleared, are the table's.
TARGETS = {"open_drawer": "drawer", "open_door": "door", "place_cube": "cube",
           "open_chest": "chest", "set_table": "dining_table_0",
           "set_table_pass": "dining_table_0", "set_table_shelf": "dining_table_0",
           "stock_shelf": "shop_shelf", "stock_shelf_far": "shop_shelf",
           "clear_table": "dining_table_0", "check_out": "shop_checkout"}


def _words(kind: str, k: int) -> dict:
  """What a job's offer at draw `k` names of what it sets out, the words its
  sentence and our procedures for it are written with: the shelf's labels
  (`{candle}`, `{frame}`, #736; stocked from the loading zone too, #761),
  none for any other kind."""
  if kind in ("stock_shelf", "stock_shelf_far"):
    from pluggybot.home import store
    return store.labels(k)
  return {}


def _def_name(source: str) -> str:
  """A source's first def's name: the procedure it is defined under -- one
  with none refused here, never a StopIteration inside `job_routine`."""
  import ast
  name = next((n.name for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)), None)
  if name is None:
    raise ValueError(f"a reference source with no def: {source[:60]!r}")
  return name


def job_routine(life, kind: str, world: str):
  """A job as the robot does it: offered as the cadence offers it
  (`TaskProducer._build`: the area's terms, the prop's hidden dynamics
  drawn and set out as the offer lands), claimed, the hand-written solution
  defined in a library of its own and run as the errand a mind's
  `procedure:<name>` runs, `done`, and the grade on the seam -- the job's
  own predicate through `scoring.evaluate`. What `scripts/solve.py` flies
  and `scripts/energy_spike.py` prices."""
  from pluggybot.lifecycle import errand_from, task_producer, world_facts
  from pluggybot.mind import overseer as ov
  from pluggybot.procedure import library as lib
  maker = task_producer(life.tasks, world, procedures=True)
  params, secret = maker._build(kind, TARGETS[kind])
  # ...the words its draw's offer says (the shelf's labels, filled by the
  # producer), which our procedures are written with too
  words = _words(kind, int(secret.get("draw", 0)))
  task = life.tasks.offer(kind, TARGETS[kind], params=params, secret=secret, ttl=3000.0,
                          t=float(life.data.time))
  assert task is not None and life._claim_task(task.id), "the claim was refused"
  facts = world_facts(world)
  library = lib.Library(facts)
  # ...the procedures the runs call, defined first and never run themselves
  for source in LIBRARY.get(kind, ()):
    library.define(_def_name(source), source)
  sources = PROCEDURES[kind] if isinstance(PROCEDURES[kind], tuple) else (PROCEDURES[kind],)
  if words:
    sources = tuple(s % words if "%(" in s else s for s in sources)
  runs = []
  for source in sources:
    name = _def_name(source)
    library.define(name, source)
    errand = errand_from(ov.Decision(action=f"procedure:{name}"), library=library)
    result = yield from life.run_errand_routine(errand)
    run = result.get("procedure") or {}
    runs.append(run)
    if not run.get("ok"):
      break
  life._done(ov.Decision(action="idle", reason="", done=task.id))
  yield from life._grade_routine()
  done = life.tasks.get(task.id)
  verdict = dict(done.verdict or {}) if done is not None else {}
  return {"errand": result, "procedure": {k: run.get(k) for k in ("ok", "failedAt", "seconds")},
          "steps": [(st.get("verb"), st.get("ok"), st.get("why"), st.get("reason"))
                    for r in runs for st in r.get("steps", [])],
          # ...and where each ran: the def its line is in ("" for the run's
          # own), its line, the run it is in
          "where": [(st.get("in", ""), st.get("line"), i) for i, r in enumerate(runs)
                    for st in r.get("steps", [])],
          "locals": run.get("locals"), "secret": dict(secret),
          "grade": {"ok": bool(verdict.get("ok")), "reason": verdict.get("reason", ""),
                    "points": verdict.get("points", 0), "metrics": verdict.get("metrics")}}
