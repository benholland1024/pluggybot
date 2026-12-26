"""One robot's names in a world that may hold two (issue #167, M12).

Every body, joint, actuator, site, camera and sensor of the robot lives under
bare names -- `pluggybot`, `left_hip_pitch`, `nav_eye` -- and the FIRST robot
keeps them. A second robot is the same model ATTACHED with a prefix
(`MjSpec.attach`), so its names are `r2_pluggybot`, `r2_left_hip_pitch`; a
`RobotHandle` is that prefix, and every class that resolves a robot element
does so through `handle.el(name)` rather than the bare string. What is NOT
per robot: the charging station, the counter and the house's fixtures --
they are the world's, shared, and contended for by the minds rather than
namespaced (the issue's rule).
"""

from dataclasses import dataclass

import mujoco

from pluggybot.telemetry.protocol import ROBOT_ROOT

#: The second robot's prefix. Numbered rather than named: the NAME is per
#: instance and rides the header (#39); the prefix is structure.
SECOND_PREFIX = "r2_"


@dataclass(frozen=True)
class RobotHandle:
  """The prefix one robot's elements carry. `""` is the first robot."""

  prefix: str = ""

  def el(self, name: str) -> str:
    """The world's name for this robot's `name`."""
    return f"{self.prefix}{name}"

  @property
  def root(self) -> str:
    """This robot's root body: `pluggybot`, or `r2_pluggybot`."""
    return self.el(ROBOT_ROOT)

  def qpos_adr(self, model) -> int:
    """Where this robot's free joint starts in `qpos` (7 numbers: xyz, wxyz).
    Read by name: a world's robots are attached after its house."""
    root = model.body(self.root).id
    return int(model.jnt_qposadr[model.body_jntadr[root]])

  def dof_adr(self, model) -> int:
    root = model.body(self.root).id
    return int(model.jnt_dofadr[model.body_jntadr[root]])


FIRST = RobotHandle("")
SECOND = RobotHandle(SECOND_PREFIX)


#: The first robot's paint: every geom carrying exactly this colour is the
#: robot's LIVERY, and a second robot is repainted there and nowhere else
#: (the tags and the hardware greys stay).
CHASSIS_RGBA = (0.2, 0.4, 0.8, 1.0)
#: ...and the second robot's: purple, so two robots in one room are told
#: apart at a glance -- on the site, which keeps the producer's colour per
#: geom, and in the other robot's cameras, which render rgba. Paint, not a
#: hint (telemetry/CLAUDE.md: hints never ride as colours): a real second
#: robot would be painted too.
SECOND_CHASSIS_RGBA = (0.55, 0.3, 0.8, 1.0)


def paint(spec: mujoco.MjSpec, rgba, was=CHASSIS_RGBA) -> int:
  """Repaint every geom of `spec` carrying `was` to `rgba`; the count."""
  n = 0
  for geom in spec.geoms:
    if all(abs(float(a) - b) < 1e-6 for a, b in zip(geom.rgba, was)):
      geom.rgba = list(rgba)
      n += 1
  return n


PAIR_SUFFIX = "_pair"


def pair_model_name(model_name: str) -> str:
  """The wire's name for a world with the second robot attached (protocol
  0.20.0): `home_humanoid` -> `home_humanoid_pair`. A replayer picks its scene off the
  header's `model`, and the second robot's bodies are in no single-robot
  scene, so the pair world is a world of its own to a consumer -- one scene
  fixture and one recording under this name, like any other."""
  return f"{model_name}{PAIR_SUFFIX}"


#: The body a world's robots have (`world_config`'s `body`, `serve.py
#: --body`): the humanoid (#507), served in the house since #559. The
#: quadruped before it was retired in #559's stage 5; the tag
#: `quadruped-final` is the last commit that serves it.
BODIES = ("humanoid",)


def world_spec(path: str, second_at=None, prefix: str = SECOND_PREFIX,
               chassis_rgba=SECOND_CHASSIS_RGBA, head: str = "lidar") -> mujoco.MjSpec:
  """A world's SPEC with its humanoid put in (`humanoid.world.home_spec`),
  and optionally a second at `second_at` in its own livery, both wearing
  `head` (`humanoid.model.HEADS`, #837): the world builder, compiled by its
  callers."""
  from pluggybot.humanoid.world import home_spec
  return home_spec(second_at=second_at, second_prefix=prefix,
                   second_rgba=chassis_rgba, path=path, head=head)
