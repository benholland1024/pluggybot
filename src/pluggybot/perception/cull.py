"""What a ray cast leaves out: what it cannot reach (issues #560 and #775),
and nothing it can (issue #657).

Every geom in the model costs every ray of an `mj_multiRay`, whether a ray
could reach it or not -- 27 us a LIDAR frame each in the house -- and its
cutoff leaves them in (`perception.lidar`'s cast found one saved nothing).
The grown world's 115 more geoms, nearly all of them past any one sensor's
reach, cost the served pair a sixth of its speed. A geom whose every point
lies past what a sensor can read could only come back as what that sensor
already counts as nothing, so a cast without it is the same reading -- each
sensor states why at its own call, and what it keeps whatever the distance.
Welded to the world or not (#775): a body with no bounding-volume tree (the
place's dishware, compiled put away) costs every ray in full wherever it
stands, and set out it cost the casts a tenth. Nor does a cast meet what
stands outside the picture it is cast for (`Cull.outside`), and what is left
out costs every ray its BODY's test still, until the body is skipped too
(`Cull.multi_ray`; SimNotes, "What no ray can meet").

`static_inertials` is the other half: what keeps MuJoCo's own culling of a
whole body from leaving out a body a ray does meet (SimNotes, "A ray through
a body MuJoCo's cull left out").
"""

import mujoco
import numpy as np

#: A geom group no world puts anything in: a cast leaves out what is moved
#: there for the call, and casts every other group.
CULL_GROUP = 5
#: ...and where what is PUT AWAY waits (#560: the restaurant's dishware
#: between its jobs, `activity.dishware.park`): no cast reads it, as no
#: camera draws it (MuJoCo draws groups 0-2). Before it, only the chest's
#: hidden lump was here, which a ray never meets (its alpha is 0).
PARKED_GROUP = 3
CAST_GROUPS = np.array([group not in (CULL_GROUP, PARKED_GROUP) for group in range(6)],
                       dtype=np.uint8)
#: A cast with the cull off: everything but what is put away.
UNCULLED_GROUPS = np.array([group != PARKED_GROUP for group in range(6)], dtype=np.uint8)
#: How far off its body a cull sphere may stand and be left alone, m: rounding.
SPHERE_OFF_M = 1e-6
#: A box's corners, each half-size's sign.
_CORNERS = np.array([[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)])
#: The shapes with no far side, which no cast leaves out.
_SIDELESS = (mujoco.mjtGeom.mjGEOM_PLANE, mujoco.mjtGeom.mjGEOM_HFIELD)
#: How far past a side of the picture a geom's box must lie, whole, to be left
#: out for it, m: a picture's outermost rays run IN its sides, so what reaches
#: a hair over one is met. Far over the rounding of a place (1e-12 m) and of a
#: mesh's vertices (single precision, 1e-7).
SIDE_M = 1e-3


def static_inertials(model) -> dict[str, tuple[np.ndarray, float, np.ndarray]]:
  """The bodies welded to the world whose cull sphere `mj_multiRay` would
  misplace, each with the inertial frame it needs: `{name: (pos, mass,
  inertia)}`, the frame unturned in the body's, `pos` the middle of its box,
  its mass and inertia as compiled.

  ⚠ MuJoCo 3.10 leaves a body out of an `mj_multiRay` ray that misses its
  bounding sphere, and centres that sphere at `xipos` plus the box's offset
  UNTURNED (`mju_singleRay`; `mj_ray` tests the box itself). The compiler
  turns a body's inertial frame to its principal axes, and 6 % of the depth
  camera's rays on a dining table's top went on through it to the floor
  (#657). Welded to the world a body's inertia moves nothing and its frame
  may stand anywhere, so it stands where there is no offset to misplace.
  Unturned alone does not do: a body turned in the world turns the offset
  itself. A body that moves keeps its true inertia, and this bug."""
  data = mujoco.MjData(model)
  mujoco.mj_kinematics(model, data)
  out = {}
  for b in range(1, model.nbody):
    adr = model.body_bvhadr[b]
    if adr < 0 or model.body_weldid[b] or model.body_mocapid[b] >= 0:
      continue
    offset = model.bvh_aabb[adr, :3]
    if np.linalg.norm(data.ximat[b].reshape(3, 3) @ offset - offset) < SPHERE_OFF_M:
      continue
    corners = []
    for g in range(model.body_geomadr[b], model.body_geomadr[b] + model.body_geomnum[b]):
      mat = np.empty(9)
      mujoco.mju_quat2Mat(mat, model.geom_quat[g])
      corners.append(model.geom_pos[g] + (model.geom_aabb[g, :3] + _CORNERS * model.geom_aabb[g, 3:])
                     @ mat.reshape(3, 3).T)
    points = np.concatenate(corners)
    out[model.body(b).name] = ((points.min(axis=0) + points.max(axis=0)) / 2,
                               float(model.body_mass[b]), model.body_inertia[b].copy())
  return out


def fix_static_inertials(spec) -> None:
  """`static_inertials` set on a world's `spec`, for what a world puts in at
  load: the chest, the drawers, the stations, the signs. (The house's own
  are written into its file, `home.world`.)"""
  for name, (pos, mass, inertia) in static_inertials(spec.compile()).items():
    body = spec.body(name)
    body.explicitinertial = True
    body.ipos, body.iquat, body.mass, body.inertia = pos, [1.0, 0.0, 0.0, 0.0], mass, inertia


class _Boxes:
  """Geoms' boxes, each in its own frame as a cast meets it: a primitive's
  off its size (`geom_size`, which an activity may change), a mesh's its
  compiled box (nothing resizes one)."""

  def __init__(self, model, geoms: np.ndarray) -> None:
    self.model, self.geoms = model, geoms
    t = model.geom_type[geoms]
    self._sphere = t == mujoco.mjtGeom.mjGEOM_SPHERE
    self._capsule = t == mujoco.mjtGeom.mjGEOM_CAPSULE
    self._cylinder = t == mujoco.mjtGeom.mjGEOM_CYLINDER
    self._mesh = ~np.isin(t, (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                              mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE,
                              mujoco.mjtGeom.mjGEOM_CYLINDER))

  def now(self) -> tuple[np.ndarray, np.ndarray]:
    """(centre, half-extents) of each box in its geom's frame."""
    m, g = self.model, self.geoms
    size = m.geom_size[g]
    half, centre = size.copy(), np.zeros((len(g), 3))
    half[self._sphere] = size[self._sphere, :1]
    cap, cyl = self._capsule, self._cylinder
    half[cap] = np.column_stack((size[cap, 0], size[cap, 0], size[cap, 0] + size[cap, 1]))
    half[cyl] = np.column_stack((size[cyl, 0], size[cyl, 0], size[cyl, 1]))
    centre[self._mesh], half[self._mesh] = m.geom_aabb[g[self._mesh], :3], m.geom_aabb[g[self._mesh], 3:]
    return centre, half


class Cull:
  """What a cast may leave out: every geom but a plane or a height field (no
  far side) and those its sensor keeps whatever the distance (`keep`: its
  own robot's), welded to the world or not (#775), each judged afresh at
  every cast -- an activity moves and resizes its geoms, a body and a mocap
  body move -- against where it is and how big as the cast is about to meet
  it (`geom_xpos`, `geom_xmat`). Of a picture, what stands outside it too,
  `keep`'s with the rest (`outside`); and every body none of whose geoms is
  left (`idle`). Off where some geom is in `CULL_GROUP` already."""

  def __init__(self, model, keep=()) -> None:
    self.model = m = model
    kept = np.zeros(m.ngeom, dtype=bool)
    kept[np.fromiter(keep, dtype=int)] = True
    sided = ~np.isin(m.geom_type, _SIDELESS)
    self.geoms = np.flatnonzero(sided & ~kept)
    self._boxes = _Boxes(m, self.geoms)
    #: ...which of them a body welded to the world carries: all #560's cull
    #: left out.
    self.welded = m.body_weldid[m.geom_bodyid[self.geoms]] == 0
    #: What it keeps, judged for where a ray may last meet it (`farthest`).
    self.kept = np.flatnonzero(sided & kept)
    self._kept_boxes = _Boxes(m, self.kept)
    self._sided = np.flatnonzero(sided)
    self._sided_boxes = _Boxes(m, self._sided)
    #: Off, only what is welded to the world, as before #775: the measure of
    #: the rest's leaving every reading as it was (`test_cull.py`).
    self.moving = True
    #: Off, neither what stands outside the picture is left out nor a body
    #: with nothing left skipped: the measure of those two, likewise.
    self.tight = True
    self.on = not np.any(m.geom_group == CULL_GROUP)

  def far(self, data, pos, reach: float, moving_reach: float | None = None) -> np.ndarray:
    """The geoms every point of which lies past `reach` from `pos` -- one a
    body not welded to the world carries past `moving_reach`, where told --
    each one's box in its own frame (`_Boxes`)."""
    g = self.geoms
    centre, half = self._boxes.now()
    xmat = data.geom_xmat[g].reshape(-1, 3, 3)
    local = np.einsum("nji,nj->ni", xmat, pos - data.geom_xpos[g]) - centre
    gap = np.linalg.norm(np.maximum(np.abs(local) - half, 0.0), axis=1)
    if not self.moving:
      return g[self.welded & (gap > reach)]
    if moving_reach is None:
      return g[gap > reach]
    return g[gap > np.where(self.welded, reach, moving_reach)]

  def outside(self, data, pos, sides: np.ndarray) -> np.ndarray:
    """The geoms no ray of a picture can meet, `keep`'s among them: each one's
    box (`_Boxes`) lies whole past one of the picture's `sides`, by `SIDE_M`
    and more. `sides` (k, 3) are the unit normals, world frame, pointing in,
    of planes through the eye `pos` that no ray of the cast crosses: a ray
    from the eye stays on their inner side all its way."""
    g = self._sided
    centre, half = self._sided_boxes.now()
    xmat = data.geom_xmat[g].reshape(-1, 3, 3)
    middle = data.geom_xpos[g] + np.einsum("nij,nj->ni", xmat, centre) - pos
    innermost = middle @ sides.T + np.einsum("nki,ni->nk", np.abs(np.einsum("nji,kj->nki", xmat, sides)), half)
    return g[(innermost < -SIDE_M).any(axis=1)]

  def idle(self, left_out: np.ndarray) -> np.ndarray:
    """The bodies with nothing to cast: every geom of theirs is in `left_out`
    or in a group no cast reads, as `mj_multiRay` reads a group (clamped)."""
    m = self.model
    cast = CAST_GROUPS[np.clip(m.geom_group, 0, len(CAST_GROUPS) - 1)] != 0
    cast[left_out] = False
    return np.flatnonzero(np.bincount(m.geom_bodyid[cast], minlength=m.nbody) == 0)

  def farthest(self, data, pos, axis, half_angle: float) -> float:
    """How far from `pos`, m, the farthest point lies of any geom it keeps
    whose bounding sphere meets the cone `half_angle` round `axis` (a unit
    vector): as far as a ray within it may meet what its sensor keeps. 0
    where none does."""
    g = self.kept
    if not len(g):
      return 0.0
    centre, half = self._kept_boxes.now()
    xmat = data.geom_xmat[g].reshape(-1, 3, 3)
    middle = data.geom_xpos[g] + np.einsum("nij,nj->ni", xmat, centre)
    to = middle - pos
    d = np.linalg.norm(to, axis=1)
    r = np.linalg.norm(half, axis=1)
    off = np.arccos(np.clip(to @ axis / np.maximum(d, 1e-12), -1.0, 1.0))
    seen = (d <= r) | (off - np.arcsin(np.clip(r / np.maximum(d, 1e-12), 0.0, 1.0)) <= half_angle)
    if not seen.any():
      return 0.0
    corners = middle[seen][:, None, :] + np.einsum("nij,nkj->nki", xmat[seen],
                                                   _CORNERS[None] * half[seen][:, None, :])
    return float(np.linalg.norm(corners - pos, axis=2).max())

  def multi_ray(self, data, pos, dirs, bodyexclude: int, geomid, dist, n: int,
                cutoff: float, reach: float, moving_reach: float | None = None,
                sides: np.ndarray | None = None) -> None:
    """`mj_multiRay` from `pos` with every geom `far` names left out, those
    `outside` the picture's `sides` where it has any, and every body then
    `idle` skipped; the model as it was after.

    ⚠ A BODY SKIPPED CAN CHANGE NO ANSWER. MuJoCo 3.10 (`engine_ray.c`) rules
    each geom out by its group, over the whole model, before it reads a body
    (`mju_multiRayPrepare`). Then it reads two things of a body: in
    `body_bvhadr`, whether it has a bounding sphere, which every ray is tested
    against; in `body_geomnum`, how many geoms every ray then walks, passing
    those ruled out (`mju_singleRay`). With every geom of a body ruled out no
    ray comes back off it whatever the two say, and -1 and 0 save each ray the
    test and the walk. A body with one geom left is never touched: the sphere
    decides what a ray meets of it (`static_inertials`).

    ⚠ For the call the geoms left out are in `CULL_GROUP`, the place's
    dishware among them, whose group says whether it is put away
    (`dishware.parked`), and a skipped body says it has no geoms: nothing
    reads either but on the physics thread, between casts."""
    m, tight = self.model, self.on and self.tight
    left_out = self.far(data, pos, reach, moving_reach) if self.on else self.geoms[:0]
    if tight and sides is not None:
      left_out = np.union1d(left_out, self.outside(data, pos, sides))
    idle = self.idle(left_out) if tight else self.geoms[:0]
    groups, counts, trees = m.geom_group[left_out], m.body_geomnum[idle], m.body_bvhadr[idle]
    try:
      m.geom_group[left_out] = CULL_GROUP
      m.body_geomnum[idle] = 0
      m.body_bvhadr[idle] = -1
      mujoco.mj_multiRay(m, data, pos, dirs, CAST_GROUPS if self.on else UNCULLED_GROUPS, 1,
                         bodyexclude, geomid, dist, None, n, cutoff)
    finally:
      m.geom_group[left_out] = groups
      m.body_geomnum[idle] = counts
      m.body_bvhadr[idle] = trees
