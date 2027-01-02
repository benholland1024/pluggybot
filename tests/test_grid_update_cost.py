"""A scan's evidence is added to the map and clipped over the run of cells it
touched alone, bit for bit as over the whole grid (#755; SimNotes, "The map's
size limit"): the update's old tail, over every cell, is kept here as the
oracle."""

import math
from pathlib import Path

import numpy as np
import pytest

from pluggybot.mapping import occupancy_grid as om
from pluggybot.mapping.occupancy_grid import GRAZE_M, L_FREE, L_OCC, OccupancyGrid


def _dense(grid, cells, weights, lo, hi):
  """The update's old tail: an array the grid's size, added whole, clipped whole."""
  rows, cols = grid.shape
  grid += np.bincount(cells, weights=weights, minlength=rows * cols).reshape(rows, cols)
  np.clip(grid, lo, hi, out=grid)


def _bits(a):
  return a.view(np.uint64)


def test_add_evidence_is_the_whole_grids_add_and_clip_bit_for_bit():
  """`add_evidence` over the touched cells alone is the dense tail bit for bit:
  repeats summed in the same order, both clip edges crossed, cells left at
  exactly +-5 and 0, and none touched at all."""
  rng = np.random.default_rng(755)
  for case in range(40):
    g = rng.uniform(-5.0, 5.0, (60, 80))
    g.flat[rng.integers(0, g.size, 50)] = rng.choice([-5.0, 5.0, 0.0, 4.9, -4.9], 50)
    n = case if case < 2 else int(rng.integers(0, 400))     # none at all, one alone, then many
    cells = rng.integers(0, g.size, n)
    cells = np.concatenate([cells, cells[: n // 3]])         # a cell many rays cross
    weights = rng.choice([L_FREE, L_OCC, L_FREE * 0.03, L_FREE * 0.5], cells.size)
    a, b = g.copy(), g.copy()
    om.add_evidence(a, cells, weights, -5.0, 5.0)
    _dense(b, cells, weights, -5.0, 5.0)
    assert np.array_equal(_bits(a), _bits(b)), case


def test_add_evidence_works_over_the_run_it_touched_alone():
  """#755's saving: the cells outside the run from the lowest named to the
  highest are never written (out of range here, they stand as they were)."""
  g = np.full((20, 30), 7.0)
  om.add_evidence(g, np.array([431, 207]), np.array([0.0, 0.0]), -5.0, 5.0)
  assert (g.flat[207:432] == 5.0).all()
  assert (g.flat[:207] == 7.0).all() and (g.flat[432:] == 7.0).all()


def _scans():
  """(pose, angles, ranges, max_range, origin, rules): the recorded scans as
  they were taken, and drawn ones under the rules the served map is laid by
  (`free_from`, `graze_m`), some rays meeting nothing, some leaving the grid."""
  f = np.load(Path(__file__).parent / "fixtures" / "lidar_scans.npz")
  for i in range(int(f["n_scans"])):
    yield (tuple(f[f"pose_{i}"]), f[f"angles_{i}"], f[f"ranges_{i}"], float(f["max_range"]),
           tuple(f["origin"]), {})
  rng = np.random.default_rng(109)
  angles = np.radians(np.arange(0.0, 360.0))
  for _ in range(12):
    x, y = rng.uniform(-2.9, 6.9, 2)
    off = np.maximum(np.abs(np.cos(angles - rng.uniform(0.0, 2 * math.pi))), 0.02)
    ranges = np.minimum(rng.uniform(0.3, 4.0) / off, 8.0)     # two long walls, met at every slant
    ranges[rng.random(360) < 0.1] = 8.0
    yield ((x, y, rng.uniform(-math.pi, math.pi)), angles, ranges, 8.0, (0.08, 0.0),
           {"free_from": ranges * 0.3, "graze_m": GRAZE_M})


def test_update_is_the_dense_update_bit_for_bit(monkeypatch):
  """`update`'s wiring: every scan laid into a fresh grid and into one already
  holding evidence up to its edges gives the same grid bit for bit as with the
  dense tail."""
  rng = np.random.default_rng(7)
  full = OccupancyGrid(-3, -3, 7, 7)
  full.grid[...] = rng.uniform(-5.0, 5.0, full.grid.shape)
  full.grid[rng.random(full.grid.shape) < 0.2] = 5.0
  sparse_tail = om.add_evidence
  for start in (OccupancyGrid(-3, -3, 7, 7), full):
    sparse, dense = OccupancyGrid(-3, -3, 7, 7), OccupancyGrid(-3, -3, 7, 7)
    sparse.grid[...] = dense.grid[...] = start.grid
    for i, (pose, angles, ranges, far, origin, rules) in enumerate(_scans()):
      before = sparse.grid.copy()
      for grid, tail in ((sparse, sparse_tail), (dense, _dense)):
        monkeypatch.setattr(om, "add_evidence", tail)
        grid.update(pose, angles, ranges, far, origin=origin, **rules)
      assert np.array_equal(_bits(sparse.grid), _bits(dense.grid)), i
      assert not np.array_equal(sparse.grid, before), i
    assert i == 23


def test_a_grid_with_no_flat_view_is_refused_never_written_into_a_copy():
  """#755: `add_evidence` writes through a flat view, which `reshape` makes only where the strides
  allow; of every other row (or a transposed grid) it makes a COPY, and a scan's evidence was lost
  without a word. (Of every other column it views: refused all the same, C-contiguous or nothing.)"""
  grid = np.zeros((80, 60))[::2]
  with pytest.raises(ValueError, match="C-contiguous"):
    om.add_evidence(grid, np.array([3, 4, 31]), np.array([L_OCC, L_OCC, L_FREE]), -5.0, 5.0)
