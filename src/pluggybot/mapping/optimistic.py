"""Walking into the unknown (issue #381): a route over the floor the robot
has mapped AND the floor it has not seen yet.

`astar` over `traversable_mask` plans through known-free cells only, and
answers a goal off them with a stand-in: the reachable cell nearest it in a
straight line. From inside a house that cell is against the wall between
the robot and the goal, and the robot stood there. Here a cell nobody has
seen is floor at a price (`UNKNOWN_COST`), a known wall grown by the body's
inflation is not floor at all, and the plan runs as straight as the map
allows. The LIDAR sees the walls it crossed as the robot walks, the next
plan goes round them, and a doorway is found by finding the walls either
side of it. No route at all is then a fact about the map: the walls the
robot has seen enclose the goal, or the robot.

The search is scipy's compiled Dijkstra over an 8-connected lattice of
`BLOCK` x `BLOCK` map cells, built once per grid shape; a plan only writes
its weights (`Lattice`). SimNotes, "Walking into the unknown", has what it
replaced and what it costs.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import distance_transform_cdt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from pluggybot.mapping.astar import HALO_CELLS, nearest_traversable
from pluggybot.mapping.frontier import FREE_THRESH, OCC_THRESH

#: What a metre through space the robot has not seen costs, against a metre
#: of floor it has mapped: a known detour is taken while it is under twice
#: the unknown shortcut. A CHOICE, not a fit: swept 1.25 / 2 / 4 over six
#: fresh walks (`scripts/unknown_spike.py --unknown-cost` at `quadruped-final`) it moved four not
#: at all and two by 3 s -- a fresh map offers no known detour to weigh.
UNKNOWN_COST = 2.0
#: The lattice's cell, in map cells: 10 cm at the map's 5 cm. A lattice cell
#: passes only if every map cell in it does, so a gap keeps a lattice path
#: while it is 3 map cells wide -- a 1 m door, less 0.35 m of inflation a
#: side, is 6. MEASURED at 5 cm on the home grid, the same search cost ~5x
#: as much (~260 ms against ~60 ms a plan, busy box).
BLOCK = 2
#: The halo escape, in lattice cells: the map's (`nearest_traversable`).
ESCAPE_CELLS = HALO_CELLS // BLOCK
#: A goal on the floor is searched for first within the straight line to it
#: at the dearest cost and this much more, m (`route`).
LIMIT_SLACK_M = 2.0
#: The lattice's eight steps, (dx, dy).
STEPS = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
#: What a doubting plan (`doubted_costs`) adds to a metre through an OLD
#: wall's own cell, and through its keep-off: crossing one 10 cm lattice
#: cell of old wall costs 20 m of floor, a door an old copy of its jamb
#: pinches a few, so the way goes through the door. CHOSEN, not fitted.
OLD_WALL_COST, OLD_NEAR_COST = 200.0, 4.0
#: What a metre nobody has seen costs the plain plan, and the second
#: beside it, while a mark stands on the map (`Navigator._marks_price`;
#: `UNKNOWN_COST` with none): at 2, the walls it forgot priced, the cheap
#: way home from the park was the ground west of the house it had never
#: seen, right round it. CHOSEN on paper walks over 30 flown chains' maps:
#: 4 takes 4.1 % off `doubt`'s metres, 3 takes 3.2, 6 only 0.7 (it sends
#: walks to the park the long way), and 4 with no mark too only 0.9 (the
#: first walk to the shop goes long in 19 chains, not 12).
UNKNOWN_MARKED_COST = 4.0
#: What a wall's line costs more to cross past its SEEN END (`end_tolls`), in
#: metres of mapped floor, and how far past it, m (#837; SimNotes, "A wall goes
#: on past its seen end"). COUNTED on paper, 180 first walks to the storeroom:
#: 149 went round the building with no toll, 3 with this one; the gate is dearer
#: than the way past the fence's end by 1.5 in the median, and a toll of 3 turned
#: no more at 1 m or 1.5. ⚠ The reach stands between two harms: at 1 m the way steps
#: past the priced cells (6 of 180 went round), and a longer one makes any door
#: already seen beat the next along its wall: into the lab, a dead end, before
#: the storeroom, 21 to 24 s: 13 of 180 here, 35 at 1.5 m, every one at 4.
END_TOLL_M, END_REACH_M = 2.0, 1.2
#: ...for a wall seen straight this far, m; two such walls no further apart than
#: a doorway have an opening between them, never an end (⚠ a post seen for less
#: is no such wall, and its opening keeps the price until its floor is seen); and
#: a gap no body passes (a 1 m door, less the inflation, is 0.3 m) ends no wall.
END_WALL_M, END_DOORWAY_M, END_HOLE_M = 0.8, 1.6, 0.6


def map_costs(logodds: np.ndarray, inflation_cells: int,
              unknown_cost: float = UNKNOWN_COST) -> np.ndarray:
  """Per map cell, what a metre through it costs: 1 over known-free floor,
  `unknown_cost` where nothing has been seen, and inf in a wall or within
  `inflation_cells` of one (`traversable_mask`'s taxicab inflation, grown
  into unknown space too: the far side of a wall is not floor)."""
  occupied = logodds > OCC_THRESH
  cost = np.where(logodds < FREE_THRESH, 1.0, float(unknown_cost))
  if occupied.any():
    cost[distance_transform_cdt(~occupied, metric="taxicab") <= inflation_cells] = np.inf
  return cost


def keep_off(old: np.ndarray, inflation_cells: int) -> np.ndarray:
  """The cells `old` marks and those within `inflation_cells` of one (the
  taxicab keep-off `map_costs` grows a wall by): where `doubted_costs`
  prices more; none where it marks none."""
  if not old.any():
    return np.zeros(old.shape, dtype=bool)     # ...cdt reads -1 everywhere with no mark
  return distance_transform_cdt(~old, metric="taxicab") <= inflation_cells


def doubt_layer(old: np.ndarray, inflation_cells: int) -> np.ndarray:
  """What `doubted_costs` adds to a metre through each cell for the walls
  `old` marks: `OLD_WALL_COST` on each, `OLD_NEAR_COST` on its keep-off
  (`keep_off`), 0 elsewhere -- over a map that holds no wall in any of
  them, all it adds to `map_costs`."""
  return OLD_NEAR_COST * keep_off(old, inflation_cells) + OLD_WALL_COST * old


def doubted_costs(logodds: np.ndarray, old: np.ndarray, inflation_cells: int,
                  unknown_cost: float = UNKNOWN_COST) -> np.ndarray:
  """`map_costs` with the walls `old` marks taken as evidence, not law: each
  is ground nobody has seen at `OLD_WALL_COST` more, and its keep-off floor
  at `OLD_NEAR_COST` more (`doubt_layer`); every other wall stays law."""
  cost = map_costs(np.where(old, 0.0, logodds), inflation_cells, unknown_cost)
  cost += doubt_layer(old, inflation_cells)
  return cost


def second_costs(logodds: np.ndarray, lone: np.ndarray, inflation_cells: int,
                 unknown_cost: float = UNKNOWN_COST) -> np.ndarray:
  """`map_costs` for the plan made beside today's (`Navigator._second_way`):
  the walls `lone` marks are evidence, priced as `doubted_costs` prices an
  old one, and every other's keep-off is a cell less, that cell
  `OLD_NEAR_COST` more: a way keeps the whole keep-off where there is room. ⚠
  Counted in taxicab steps, as `map_costs` counts it, so shorter past a corner:
  a way ran 0.31 m from a jamb's face in a doorway, a body 0.27 m to a side."""
  occupied = (logodds > OCC_THRESH) & ~lone
  cost = np.where(logodds < FREE_THRESH, 1.0, float(unknown_cost))
  if occupied.any():
    off = distance_transform_cdt(~occupied, metric="taxicab")
    cost[off == inflation_cells] += OLD_NEAR_COST
    cost[off < inflation_cells] = np.inf
  if lone.any():                        # with none, the transform reads -1 everywhere
    cost[distance_transform_cdt(~lone, metric="taxicab") <= inflation_cells] += OLD_NEAR_COST
    cost[lone] += OLD_WALL_COST
  return cost


_FAR = np.int16(9999)   # no such column: past any lattice's last


def _last(mask: np.ndarray, at: np.ndarray) -> np.ndarray:
  """Per cell, the nearest column of `mask` at or before it along its row."""
  return np.maximum.accumulate(np.where(mask, at, -_FAR), axis=1)


def _next(mask: np.ndarray, at: np.ndarray) -> np.ndarray:
  """...and at or after it."""
  return np.minimum.accumulate(np.where(mask, at, _FAR)[:, ::-1], axis=1)[:, ::-1]


def _askew(mask: np.ndarray) -> np.ndarray:
  """`mask` and the row to either side: a wall that lies a little askew."""
  out = mask.copy()
  out[1:] |= mask[:-1]
  out[:-1] |= mask[1:]
  return out


def _past_ends(wall: np.ndarray, seen: np.ndarray, reach: int, run: int, door: int,
               hole: int) -> np.ndarray:
  """`end_tolls`' cells for the walls along the rows, its lengths in cells."""
  at = np.arange(wall.shape[1], dtype=np.int16)
  line = _askew(wall)
  line |= _next(line, at) - _last(line, at) - 1 <= hole
  walls = wall & (_next(~line, at) - _last(~line, at) - 1 >= run)
  before, after = _last(walls, at), _next(walls, at)
  off = np.minimum(np.where(before == _last(seen, at), at - before, _FAR),
                   np.where(after == _next(seen, at), after - at, _FAR))   # nothing seen since the wall
  beside = _askew(walls)
  off[seen | (off > reach) | (_next(beside, at) - _last(beside, at) - 1 <= door)] = _FAR
  past = off < _FAR
  # One cell across, for a wall up to three thick, in the row it was seen furthest
  # in: laid in the first of its rows, a diagonal step slips by where that one ends.
  for rows in (1, 2):
    past[rows:] &= off[rows:] < off[:-rows]
    past[:-rows] &= off[:-rows] <= off[rows:]
  return past


def end_tolls(logodds: np.ndarray, cell_m: float) -> np.ndarray | None:
  """What a metre through each lattice cell (`cell_m` a side) costs MORE for
  lying where a wall the robot has seen may go on, or None where none does.

  A wall not yet seen is floor at `UNKNOWN_COST`, so the way past a wall's
  seen end looks open, and the end moves on ahead of a robot that follows it.
  Here each unseen cell on the line of a straight wall (`END_WALL_M`, along
  the map's rows or its columns), up to `END_REACH_M` past the last cell seen
  of it, costs `END_TOLL_M` of mapped floor more to cross straight: one cell
  across for a wall up to 0.3 m thick. ⚠ For EACH line crossed: a way round a
  corner nothing was seen past crosses two. None where what was seen last on
  that line is floor -- the wall has ended -- and none between two such walls,
  each seen for `END_WALL_M`, no further apart than a doorway, whatever was
  seen between them. A price and never a wall: it shuts no way. Read off the
  map alone, afresh for each plan."""
  wall = coarsen(logodds > OCC_THRESH) > 0
  ys, xs = np.nonzero(wall.any(axis=1))[0], np.nonzero(wall.any(axis=0))[0]
  if not len(ys):
    return None
  reach, *lengths = (int(round(m / cell_m)) for m in
                     (END_REACH_M, END_WALL_M, END_DOORWAY_M, END_HOLE_M))
  box = tuple(slice(max(int(i[0]) - reach - 1, 0), int(i[-1]) + reach + 2) for i in (ys, xs))
  walls = wall[box]
  seen = walls | (coarsen(logodds < FREE_THRESH) > 0)[box]
  tolled = (_past_ends(walls, seen, reach, *lengths).astype(float)
            + _past_ends(walls.T, seen.T, reach, *lengths).T)
  if not tolled.any():
    return None
  tolls = np.zeros(wall.shape)
  tolls[box] = END_TOLL_M / cell_m * tolled
  return tolls


def dearest_of(cost: np.ndarray, dear: np.ndarray | None = None) -> float:
  """The dearest metre a passing cell of the lattice `cost` has, those in
  `dear` left out -- the cells a body's marks price (`doubted_costs`) or its
  second plan opens (`second_costs`), some 200 a metre each -- unless nothing
  else passes. ⚠ Read before `end_tolls` is laid on (20 a metre more)."""
  passes = np.isfinite(cost)
  bound = passes if dear is None else passes & ~dear
  return float(cost[bound if bound.any() else passes].max(initial=1.0))


def way_cost(cost: np.ndarray, cells: list[tuple[int, int]], cell_m: float) -> float:
  """What `route`'s way over the lattice `cost` costs, as its search reads it
  (`Lattice.weigh`): each step the mean of its two cells over its length."""
  c = np.asarray(cells)
  at = cost[c[:, 1], c[:, 0]]
  return float((0.5 * cell_m * np.hypot(*np.diff(c, axis=0).T) * (at[1:] + at[:-1])).sum())


def coarsen(cost: np.ndarray, block: int = BLOCK) -> np.ndarray:
  """The lattice's cells: each `block` x `block` map cells, passing only if
  every one of them does, at the dearest of their costs. A grid whose sides
  are not a multiple of `block` is padded with wall."""
  rows, cols = cost.shape
  r, c = -(-rows // block), -(-cols // block)
  if (r * block, c * block) != (rows, cols):
    padded = np.full((r * block, c * block), np.inf)
    padded[:rows, :cols] = cost
    cost = padded
  # strided maxima, not a max over a 4-d view: ~8x cheaper on home's grid
  out = cost[0::block, 0::block].copy()
  for dy in range(block):
    for dx in range(block):
      if dy or dx:
        np.maximum(out, cost[dy::block, dx::block], out=out)
  return out


class Lattice:
  """The 8-connected graph of a `rows` x `cols` lattice as one CSR matrix,
  built once: a plan writes its weights and runs Dijkstra. Every node has
  eight slots, one a step (`STEPS`), and a slot off the lattice's edge is a
  loop that stays inf. A diagonal step may not cut a corner -- both cells
  it squeezes between must pass -- so the lattice's components are its
  4-connected ones."""

  def __init__(self, rows: int, cols: int, cell_m: float) -> None:
    self.shape, self.cell_m = (rows, cols), float(cell_m)
    n, k = rows * cols, len(STEPS)
    idx = np.arange(n, dtype=np.int32).reshape(rows, cols)
    to = np.repeat(idx[:, :, None], k, axis=2)
    for i, (dx, dy) in enumerate(STEPS):
      ys = slice(max(0, -dy), rows - max(0, dy))
      xs = slice(max(0, -dx), cols - max(0, dx))
      to[ys, xs, i] = idx[ys.start + dy:ys.stop + dy, xs.start + dx:xs.stop + dx]
    self.graph = csr_matrix((np.full(n * k, np.inf), to.ravel(),
                             np.arange(0, n * k + 1, k, dtype=np.int32)),
                            shape=(n, n))
    self._slots = self.graph.data.reshape(rows, cols, k)
    # a step's weight is the mean of its two cells' costs over its length
    self._half = [0.5 * self.cell_m * math.hypot(dx, dy) for dx, dy in STEPS]
    # the costs with a wall round them, and each step's weights, contiguous:
    # written a step at a time and interleaved into the slots in one copy --
    # MEASURED, writing each step straight into its stride-8 slots cost
    # 2.3x as much (15.2 ms against 6.5 on home's lattice)
    self._pad = np.full((rows + 2, cols + 2), np.inf)
    self._steps = np.empty((k, rows, cols))

  def weigh(self, cost: np.ndarray) -> None:
    """Write every step's weight off the lattice's per-cell costs: inf
    wherever either end -- or, for a diagonal, either cell beside it --
    does not pass (scipy's Dijkstra takes an inf edge as none)."""
    rows, cols = self.shape
    pad = self._pad
    pad[1:-1, 1:-1] = cost
    blocked = np.where(np.isfinite(pad), 0.0, np.inf)
    here = pad[1:-1, 1:-1]
    for i, (dx, dy) in enumerate(STEPS):
      w = self._steps[i]
      np.add(here, pad[1 + dy:rows + 1 + dy, 1 + dx:cols + 1 + dx], out=w)
      w *= self._half[i]
      if dx and dy:
        w += blocked[1:-1, 1 + dx:cols + 1 + dx]
        w += blocked[1 + dy:rows + 1 + dy, 1:-1]
    np.copyto(self._slots, np.moveaxis(self._steps, 0, -1))

  def search(self, source: int, limit: float = np.inf) -> tuple[np.ndarray, np.ndarray]:
    """Dijkstra over the weights last written (`weigh`) from one lattice
    index, no further than `limit`: (the cost to every cell, inf where none
    reaches within it; each cell's predecessor, negative at the source and
    where none reaches)."""
    return dijkstra(self.graph, directed=True, indices=source,
                    return_predecessors=True, limit=limit)


_LATTICES: dict = {}


def lattice_for(shape: tuple[int, int], cell_m: float) -> Lattice:
  """The lattice of a shape, built once a process (under 10 ms at home's
  230 x 510, under 30 at four times its cells; #558): every robot planning
  over a grid of that shape shares it."""
  key = (int(shape[0]), int(shape[1]), round(float(cell_m), 9))
  if key not in _LATTICES:
    _LATTICES[key] = Lattice(*key)
  return _LATTICES[key]


def route(lattice: Lattice, cost: np.ndarray, start: tuple[int, int],
          goal: tuple[int, int], escape: int = ESCAPE_CELLS,
          dearest: float | None = None) -> tuple[list[tuple[int, int]] | None, bool]:
  """The cheapest lattice path from `start` to `goal`, cells as (ix, iy)
  from the first cell it stands on to the last, and whether that last is a
  STAND-IN; or (None, False).

  `start` off the lattice's floor escapes to the nearest cell that is on it
  within `escape` (the halo escape, `nearest_traversable`), and none there
  is no route: the robot is lost, not parked by a wall. A goal on the floor
  and reachable is the end; on the floor and NOT reachable is no route
  (another robot's disc, or walls, between); OFF the floor -- in a wall or
  its inflation -- the end is its stand-in, the reachable cell nearest it
  in a straight line (the cheaper of two equally near).

  A goal on the floor is searched for no further than the straight line to
  it through the unknown and `LIMIT_SLACK_M` (the search is exact within
  its limit, so the path is the same), and past that without one: most
  walks are a few metres, and a search stopped there costs a fraction of
  one across the whole lattice. ⚠ `dearest`, the dearest metre its limit
  counts (`dearest_of`), for a lattice `end_tolls` was laid on or a body
  marked: read off either the limit bounds nothing, and a plan 3 m long
  took 65 ms for 25."""
  rows, cols = cost.shape
  passes = np.isfinite(cost)
  here = nearest_traversable(passes, start, radius=escape)
  if here is None:
    return None, False
  source = here[1] * cols + here[0]
  lattice.weigh(cost)
  gx = min(max(int(goal[0]), 0), cols - 1)
  gy = min(max(int(goal[1]), 0), rows - 1)
  end = gy * cols + gx
  stand_in = not passes[gy, gx]
  if stand_in:
    dist, pred = lattice.search(source)
    reached = np.flatnonzero(np.isfinite(dist))
    ry, rx = np.divmod(reached, cols)
    near = (rx - gx) ** 2 + (ry - gy) ** 2
    nearest = reached[near == near.min()]
    end = int(nearest[np.argmin(dist[nearest])])
  else:
    straight = math.hypot(gx - here[0], gy - here[1]) * lattice.cell_m
    if dearest is None:
      dearest = float(cost[passes].max())
    dist, pred = lattice.search(source, limit=dearest * straight + LIMIT_SLACK_M)
    if not np.isfinite(dist[end]):
      dist, pred = lattice.search(source)
    if not np.isfinite(dist[end]):
      return None, False
  cells = []
  while end != source:
    cells.append((end % cols, end // cols))
    end = int(pred[end])
  cells.append(here)
  return cells[::-1], stand_in
