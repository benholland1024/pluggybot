"""Reaching (issue #507, stage 2): a hand sent to a pose in the stance frame
while the standing policy balances (`policy.StandDriver`), as a
manipulator's reach is made -- the posture and the arm's last joints
PLANNED on the robot's model of itself (`plan`), the arm MOVED there in
joint space to a pre-grasp pose short of the target, then the hand
APPROACHING it along a straight line, its joints solved again every
command as the trunk sways (`arms.SelfModel`), and HOLDING there. A
retreat goes back out along that line, then home in joint space by a way
judged on the same model (`way_home`). The grippers are driven and read
beside it (`arms.Gripper`). Everything it reads is the robot's own senses.

⚠ From a hanging arm a big move solved in one jump falls into the wrong
basin (the shoulder thrown back, the elbow over): a hanging arm is nearly
singular for a hand moving up. So the plan's solve starts from several
arms (`SEEDS`) and the motion's from wherever the arm last was.

A hand that is OUT moves on CARRIED (#493): along a straight line to a
point, or through a path's points in turn (`carry`), from where the hand
IS, no faster than `HOLD_SPEED`, in the least-bent posture that reaches
(`posture_for`) or follows the path (`path_for`), stopping where the
arm's own solve misses rather than command the miss. Its turn is the one
it is asked to keep -- a path may turn it point by point -- and never
yields to what twists it: a drop handle in a hand that pivoted, or whose
turn followed a twist past 4 or 10 deg, swung round its pin under the
first push and buckled (SimNotes, "The humanoid opens the chest").

`Reach.step()` runs once a physics step, after the standing policy's and
before `mj_step`; the arms take new commands every `EVERY_S`.
"""

from collections import ChainMap
from dataclasses import dataclass, replace
import itertools
import math

import mujoco
import numpy as np
from scipy.optimize import least_squares

from pluggybot.humanoid import friction
from pluggybot.humanoid import model as hm
from pluggybot.humanoid.arms import (RANGE_MARGIN, REACH_POS_TOL, REACH_ROT_TOL, Arm, Gripper,
                                     Motion, HandGoal, SelfModel, Waist, _rot_error,
                                     kept_value, value_back)
from pluggybot.humanoid.policy import (HEIGHT_RANGE, HEIGHT_RATE, PITCH_RANGE, PITCH_RATE, SETTLED,
                                       StandDriver)


#: The arms' commands are refreshed this often, s: 100 Hz, inside the RS
#: MIT mode's 1 kHz, and a trunk's sway between two is under a millimetre
#: at the hand.
EVERY_S = 0.01
#: A hand's fastest along its line, m/s, and its grip's fastest turn, rad/s
#: (a person's careful reach is 0.2-0.5 m/s).
HAND_SPEED, HAND_TURN = 0.2, 1.0
#: An arm moving in joint space does so no faster than this at its fastest
#: joint, rad/s, every joint arriving together.
JOINT_RATE = 1.0
#: The pre-grasp: this far short of the target, m, back along the way the
#: fingers point.
APPROACH_M = 0.08
#: A plan's slack: the arm must also reach this much further out, m, away
#: from its shoulder -- a goal planned at full stretch was 2.8 cm out of
#: reach of the posture the policy held, 2 cm under the one asked. It is
#: slack over the robot as it stands (`Lean`), never the lean itself: kept
#: over a statue balanced at the soles' middle, the live trunk stood 1.6-6.6
#: cm behind it and the hand arrived short (#627).
REACH_MARGIN_M = 0.015
#: A hand whose reach's posture, read as the robot stands with its arm out
#: at its pre-grasp, does not put the goal in reach takes another this many
#: times at most before it goes in (`Reach._look`, #627): the lean an arm
#: brings is the standing policy's own and no table predicts it -- over
#: random arms the CoM moved -2 to +5 cm, a fit to the arm's angles still
#: off 0.7-1.7 cm rms -- but the robot reads it, out, to 0.1-0.2 cm.
LOOKS = 2
#: A hand's force (`force`) is the WHOLE BODY's reading while the hand is at
#: work in one of these phases and the standing policy has the legs
#: (`standing`; `arms.SelfModel.felt`, #547), else its arm's alone
#: (`SelfModel.hand_force`). ⚠ ALONG A STRAIGHT ARM THE ARM IS BLIND: 20 N
#: at the grip read 5 pushing away and 2 away and down, where the whole
#: body read 19.7-20.2 every way of 14. ⚠ WALKING, A SOLE IS IN THE AIR,
#: which the balance has planted: a swinging leg's own torques read up to
#: 400 N (`humanoid.odometry`).
FELT_PHASES = ("approach", "hold", "pull", "blocked", "carry", "retreat")
#: WHAT THE ROBOT READS of a hand's force (`sensed_force`: `Body.hand_force`,
#: a procedure's `read`, its stop conditions, a verb's report) takes the
#: body's own motion in (`arms.Motion`, #631) while the hand goes its own way
#: -- swung out or home, on its line in or out -- never in these phases,
#: where it holds or is held and is read as still: pressing slowly on what it
#: holds, its motion is smaller than its estimate's noise. ⚠ THE BODY'S OWN
#: LOOPS NEVER READ IT (`force`: the reach's stop on a push, the ease, the
#: force move's loop): taken into `force` everywhere, the hands checks lost
#: 18 set-outs of 480 for 5 won on one pod (the cube 46 of 96 where 53, a
#: pull's give following the estimate's noise); kept out of these phases,
#: still 7 for 1, its approaches stopped on a push at other moments, and 3
#: drawers fell.
HELD_PHASES = ("hold", "pull", "blocked", "carry")
#: A hand on its way in STOPS where it is (`blocked`) once its own solve
#: misses its command by this, m -- the goal out of reach from the posture
#: the policy truly holds -- or once the force it reads at the hand
#: (`force`) passes this, N, pushing on something it was not sent to. ⚠
#: Unstopped, a crouch that sat further back than the plan's statue left a
#: chest's knob 10.7 cm out of reach, and the arm drove the gripper into
#: the counter's edge until it pushed the robot over backwards.
BLOCKED_M, BLOCKED_N = 0.03, 30.0
#: ...for this long, s: the force read off the drivers assumes the body is
#: still, and a deep bow's folding read 81.5 N at the hand for an instant
#: as its approach began. A push lasts; a transient does not.
BLOCKED_S = 0.15
#: A PROCEDURE'S REACH WHOSE COMMAND ARRIVES WITH ITS HAND, BY ITS OWN READING,
#: OVER `FAR_M` FROM THE PLACE IS NOT THERE YET: given `FAR_S` to come in, it
#: is stopped as by a push (`BLOCKED_N`'s words) if still that far and read a
#: load (`_pressed`, 20 N, the whole body's balance closed: the arm's own
#: estimate reads high as the body moves) for at least half of it, as out of
#: reach if its solve missed the place for as long, and holds, as before, if
#: neither. Measured: jaws on a cabinet's top 9.1-9.2 cm off, over
#: `BLOCKED_N` for 0.03 s only and at 26-36 N once the reach read ok; hands touching nothing read 11 N at most. ⚠ Never tighter: good
#: grips end 2.5-3 cm short and hands still come in from 5.6 cm (SimNotes, "A
#: reach that ended far from its place").
FAR_M, FAR_S = 0.07, 0.3
#: A hand on its WAY OUT to its pre-grasp (`move`, in joint space) stops
#: once what its arm reads would TIP THE BODY TOWARD IT past this, N m --
#: its pull toward the body at the hand's height, less its press down at
#: the hand's reach (`_tipping`) -- held where its drivers read its joints,
#: never where they were commanded (`_struck`; SimNotes, "A hand on its way
#: out that meets something"). ⚠ Unstopped, a jaw caught on a chest's
#: bracket was driven on until the robot went over its toes (#708): such
#: catches pass this 0.09-0.20 s after the touch, 10 N m at most before it.
#: ⚠ NEVER ON A PUSH OR A PRESS: our door's way out drags a jaw over the
#: door's top pressing down on it, and stopped on the whole reading or on
#: its pull alone the door passed fewer.
OUT_TIP_NM = 20.0
#: ...past it this long running, s, while the body still takes the posture
#: it was asked (`POSTURE_TOL`); in it, the tick it passes (`_tipped`). ⚠ A
#: TRANSIENT IS NO CATCH: the reading assumes the body still, and as the
#: standing policy stopped a deep bow within 0.01 s (the cube check's
#: set-out 38, its waist 0.05 rad short of its posture), the arm's drivers
#: caught the arm up and read 44 N at a hand that touched nothing, past the
#: line for two of the arm's ticks (0.02 s). ⚠ NO HOLD IN THE POSTURE:
#: there #708's catches pass the line, and held 0.02 s past it at the
#: chest's draws 321-336, 3 of 16 fell where 1 did, the hand pressing the
#: bracket at 41-104 N by the stop.
OUT_TIP_S = 0.03
#: A hand held whose force pushes on along its fingers past this, N, is
#: eased before its jaws shut (`ease`, #560): pressed on a cube's board at
#: 40-120 N, the jaws dragged across it and the feet swivelled 4-6 deg
#: (SimNotes, "Setting a table").
EASE_N = 10.0
#: ...and as a reach ARRIVES pushing on so, past this, N (`_update`; SimNotes, "A
#: hand that arrives pressing"): its jaw come down on a place card, the hand
#: pressed on through the look and the pull after it, and the robot went over
#: backward. The middle of a gap: nine such falls arrived at 37-41 N, the 24
#: arrivals at a table that end in none at 14-28 -- from 10 N on, as a close has
#: it, the rule changed 16 of 56 copies with nothing wrong in them. Infinity
#: switches it off alone, and a close eases as before.
ARRIVED_EASE_N = 33.0
#: The posture's own loop: the pelvis's height and the trunk's pitch as the
#: robot's model of itself has them (its legs' encoders, its IMU) held to
#: the plan's by trimming what the policy is asked -- this much of the
#: miss a second, at most this far, m and rad. Unheld, the policy stood 2
#: cm under the height it was asked.
TRIM_RATE, TRIM_MAX = 1.0, (0.05, 0.15)
#: A hand's approach starts once the posture the robot measures is this
#: near the plan's -- the pelvis's height, m, the trunk's pitch and the
#: waist's yaw, rad -- and its trunk is still -- its gyro under
#: `TRUNK_STILL_RATE`, rad/s -- or this long after its command arrived, s: a
#: full-stretch reach begun before the body had folded into a deep bow
#: stopped short. ⚠ The force read off the drivers assumes the body still
#: (`BLOCKED_N`): the floor's approach begun as its bow stopped turning
#: (0.59 rad/s) read 492 N at the hand for 0.2 s and stopped 6 cm short of
#: it; begun under 0.05, 62 N for an instant, and it held there (#520).
POSTURE_TOL, TRUNK_STILL_RATE, POSTURE_WAIT_S = (0.025, 0.06, 0.02), 0.05, 4.0
#: The waist turns to its posture's angle no faster than this, rad/s: the
#: trunk's pitch's ramp (`policy.PITCH_RATE`) -- and is set going and stopped
#: at this, rad/s^2 (`turned`), as training's scripted waist turns it
#: (`training/humanoid_train/stand.py`): the stand is served the turns it
#: trained on. (Set going at once, the stand that knew no waist turned its
#: soles no more, 60 deg with both arms out: 1.85 deg to 1.81.)
WAIST_RATE, WAIST_ACCEL = 0.6, 1.5
#: A BODY THAT TAKES A POSTURE WITH ITS HAND CLOSED ON WHAT IT PULLS TAKES IT
#: NO FASTER THAN ITS BALANCE ALLOWS (#763; SimNotes, "A posture taken with
#: the hand closed on a lid"): its height's, its pitch's and its waist's
#: ramps go at (what is left of its room - `ROOM_LOW_M`) / `ROOM_SPAN_M` of
#: their rates, between none of it and all, its speed read over
#: `ROOM_OVER_S`. ⚠ Ramped whole, the body moved off what its closed hand held
#: it to, the arm dragged it on, and it went over its own toes, its pelvis on
#: the counter only after its centre of mass had left its soles. ⚠ IT SLOWS
#: AND NEVER REFUSES, turns no posture back and never lets the hand give: a
#: body held up by its hand on the lid went over as the hand gave.
ROOM_LOW_M, ROOM_SPAN_M, ROOM_OVER_S = 0.03, 0.04, 0.1
#: ...and a body that STANDS nearer its soles' edge than that, still and its
#: hand bearing nothing, goes at `ROOM_REST_M` / `ROOM_SPAN_M`, a quarter: the
#: line is this much under its own room where that is lower. ⚠ Held by
#: `ROOM_LOW_M` alone it stood bowed and turned at 2-3 cm for as long as its
#: hand stayed closed, and the posture held was the one that brought it in.
ROOM_REST_M = 0.01
#: ...the least weight its soles are taken to carry there, N.
ROOM_LEAST_N = 100.0
#: A BODY COMING UP WAITS FOR A TRUNK SOMETHING HOLDS DOWN (SimNotes, "A stand
#: asked with the head under a shelf board"): while its trunk's pitch, by its
#: IMU, is over `TRUNK_HELD_RAD` deeper than the pitch it is held at, its
#: height's, its pitch's and its waist's ramps stand still (`Reach.trunk_held`).
#: Ramped on, the pitch held left the trunk behind by 35 deg and the robot fell.
#: The trunk's own lag never reached 0.10 rad in a passing flight; 0.12, 0.15
#: and 0.20 each stopped that fall. ⚠ It waits, it does not free: the head
#: presses on what holds it. ⚠ `TRUNK_HELD_S` s of it in one rise at most, then
#: the ramps run until they are in. ⚠ A clock sized on the ramps' own time
#: stands still while it does (a withdraw's and a look's wait, both of the
#: walk's hand-over's, a moved hand's `POSTURE_WAIT_S`): ended on a trunk still
#: held, the next verb began on it. So it acts only where it alone stops the
#: ramps, never where the balance (`ROOM_LOW_M`) already has them at 0: no such
#: clock stands still longer than `TRUNK_HELD_S` in one rise.
TRUNK_HELD_RAD, TRUNK_HELD_S = 0.15, 10.0
#: A PROCEDURE'S MOVE OF AN EMPTY HAND ENDS WHERE THE BODY STANDS ON ITS TOES
#: -- near any edge of its soles the hand is out past, the toes' being the one
#: it met -- (SimNotes, "An empty hand far out, over the toes"): its own room to
#: the nearest such edge (`Reach._own_room`) under this, m, for `MEAN_S` running,
#: unless the hand is on its way back in. ⚠ Never an edge the hand is not past: a
#: hand pressing ahead leans the body back over its heels, and is not too far
#: out. An arm over the top stands the body 6-9 cm ahead of
#: its soles' middle, their front edge 11 cm ahead, and from 4.3-4.5 cm of room
#: the next posture tipped it over. ⚠ A pull as well as a carry: ended on
#: carries alone, the job's answer to a short `move_hand` was a pull further
#: out, and it fell.
#: ⚠ And one straight up, a put-down's raise too: what tipped the body over was
#: its trunk rising with the hand far out, which a way up asks.
TOES_ROOM_M = 0.045
#: ...on its way back in, decided once as a leg of the move begins: a carry
#: whose end is this much nearer the body than the hand was as it was asked, m,
#: on a leg that takes it no further out (by as much, off the nearest a leg of it
#: has begun); a pull whose way goes in along the hand's bearing by this share,
#: while the hand is no further out than it began (by as much): a straight way
#: partly in passes its nearest point and goes out again.
INWARD_M, INWARD_SHARE = 0.01, 0.3
#: ...AND A BODY COMING UP UNDER SUCH A MOVE STOPS WHERE THAT ROOM RUNS SHORT
#: (SimNotes, "A rise that stops short of the toes"): once it has read under this,
#: m, for `MEAN_S` running, the rise is given up where it has got to, the move
#: takes no other posture and the hand goes on, back in as well as out: with the
#: hand held 0.6 m out the rise carried the weight past the toes in 2 s.
#: It reads 6.8-7.8 cm as it acts and the body goes on by up to 2.1 cm, 5.2 cm of
#: room the least left: over `TOES_ROOM_M`. ⚠ At 7 cm one flight of 207 fell; at
#: 9 cm it acts half as often again and 5 takes of 18 were lost.
RISE_ROOM_M = 0.08
#: A hand that is out moves no faster than this when carried,
#: m/s: at the reach's own 0.2 a lid's pull outran the posture, which
#: comes a second or two behind its command, and the arm's solve missed
#: its command by 2-5 cm all the way up (#493).
HOLD_SPEED = 0.06
#: A path's slack (`path_for`): each of its points further from the
#: shoulder than its first is also reached this much further AHEAD, m: the
#: lean its load still brings. Lifting, the live trunk stood 1.5-2 cm behind
#: a statue balanced at the soles' middle all the way up a lid's arc and 2 cm
#: more at its top, where a path planned with no slack stopped at 57 deg
#: (#493); the statue stands as the robot reads itself standing now
#: (`Lean`, #627), and only this last 2 cm is to come.
LIVE_MARGIN_M = 0.02
#: ...and each is followed within this, m: a solve trades position for the
#: turn it holds (`arms.IK_ROT_WEIGHT`), and down a lid's arc, the wrist near
#: its stop, left points 1.1-1.2 cm off that the live hand passed -- which
#: stops only past `BLOCKED_M`.
PATH_POS_TOL = 0.02
#: A carried hand whose solve misses its command by this, m, or
#: its turn by this, rad, takes a posture that reaches it, planned at most
#: once this often, s (`posture_for` is a fraction of a second of the
#: processor's). ⚠ THE TURN TOO: a pull up a lid's arc standing held its
#: place to a millimetre and missed its turn by 0.19-0.2 rad, its wrist at
#: its stop pushing the hand 2 cm sideways, until it stopped (#493).
REPLAN_M, REPLAN_ROT, REPLAN_S = 0.015, 0.12, 1.0
#: A carried hand's grip may turn this far off its plan, rad: a held drop
#: handle swings on its own pin, so 10 deg of it moves the knob under a
#: centimetre, which the arm's give takes up -- held to a reach's 0.1, a
#: lid's arc reached within a millimetre failed on the wrist's last 7-14
#: deg (#493).
HOLD_ROT_TOL = 0.2
#: A pull's arm joint its driver reads within this of an end of its range,
#: or past it, rad, is AT ITS END (`_on_stops`, #744's `pull.joint_end`). X5's
#: chest flights flown again with the truth beside the reading: all 640 joints
#: pressing their limit as 1,096 pulls ended (MuJoCo's limit is soft: pressed,
#: up to 47 mrad past it) read at most 2 mrad inside their end; at
#: `arms.STOP_RAD`'s 20 mrad, 476 joints pressing nothing read as at their end
#: too, a shoulder's yaw up to 21 mrad short among them, and at this, 118, each
#: within 7 mrad of it (SimNotes, "What a pull and a reach read of the body").
JOINT_END_RAD = 0.005
#: A carried hand has arrived once within this of its goal, m; one whose
#: command arrived and which is still short of it this long after, s, is
#: held back by something (`carry`'s report says how far short).
ARRIVE_M, HELD_BACK_S = 0.01, 1.0
#: ...and a procedure's carry asked a turn once its command's turn is there
#: too (within the second, rad, of the goal's: `_line` copies it there) and
#: the hand's within the first of it, rad, the solve's own, as `ARRIVE_M` is
#: its place's -- beyond the turn its solve misses it by and the hand's own
#: off the turn it kept as the carry began (#767). ⚠ Judged on the place
#: alone, a turn on the spot of 7.5 deg read "arrived" in 0.03-0.11 s, its
#: fingers 0.1-4.8 deg into it and its command still turning, and the next
#: move kept that command's. ⚠ No tighter: holding the table's plate the
#: hand sat 0.03-0.04 rad off its turn at rest, and the solve stops refining
#: a turn under `arms.IK_ROT_TOL`. ⚠ And never against the goal's turn
#: alone: a carry goes on with its solve up to `HOLD_ROT_TOL` off (#493's
#: lid arc at the wrist's end), and a move that restates its turn under a
#: load sags as it did, neither of which a hand still turning is.
ARRIVE_ROT, TURN_THERE_RAD = REACH_ROT_TOL, 1e-9
#: A carried hand's solve that misses its command by this, m, has
#: diverged and is never commanded; and a move is given this long, s, to
#: begin before a miss can end it.
WILD_M, SETTLE_S = 0.06, 0.3
#: A PULL (`pull`, #525): a force move. The hardest it pushed and whether it
#: is held fast are read off the hand's reading along its way over this
#: long, s; a hand that has gone no further than this, m, in this long, s,
#: while it pushes with this share of its force -- or that is not going
#: (below) with its command as far ahead as it may go -- is held fast...
MEAN_S, FAST_M, FAST_S, FAST_SHARE = 0.1, 0.004, 0.6, 0.8
#: A CARRY BEGINS WITH A LIFT, AND WHAT DOES NOT COME AWAY IS LET GO (#682;
#: `HumanoidMission.to_walk_routine`): a hand that holds is first pulled this
#: far straight up,
#: m, with at most this much, N -- the most the standing body holds at a hand
#: (`procedure.steps.PULL_MOST_N`) -- holding its line and turn; only one whose
#: lift went its distance is carried (or one a pull had raised before it, that
#: nothing held back: `raised`, `pushed`), and one held fast (a drawer's handle, a
#: door's lever, flown) or whose grip was lost is let go and comes home,
#: #669's way. ⚠ Pulled on unasked, a drawer's handle held came out 19 cm with
#: the arm; and an arm stopped on its way by the force it read and let go
#: there fell with the drawer's spring.
CARRY_LIFT_M, CARRY_LIFT_N = 0.02, 20.0
#: ...and the body takes no posture for it that stands lower, bows deeper or
#: turns further from square than the one it was asked as the lift began
#: (`pull`'s `near_to`) by more than this: the pelvis's height, m, the trunk's
#: pitch and the waist's yaw, rad, each beyond its own tolerance (`_too_far`).
#: ⚠ FREE TO TAKE ANY, a held fork's last 7 mm at the pass asked 14 cm lower,
#: bowed 46 deg and the waist 120 deg round: the full hand came down on the
#: counter and the body went over backward. The postures lifts took elsewhere
#: (5 of 308, none with a fall) are all allowed. ⚠ NEVER BOUNDED THE OTHER WAY:
#: a body that may not stand up from a deep bow lets go what it would carry.
LIFT_NEAR = (0.16, 0.15, math.radians(15))
#: ...and a pull is straight up where its way's upward share is this at least:
#: within 8 deg of it.
UP_SHARE = 0.99
#: ...the force it is CLOSED on is that reading over this long, s, carried
#: this far ahead, s, at the rate it rises, read over this long, s: the move
#: slows before the force reaches its ask, not once it has. ⚠ Closed on
#: `MEAN_S`'s reading as it stood, it built over 100 N/s on a locked bar and
#: put 1.7 times its ask on it before it read the ask -- closed even on the
#: bar's true force (#547)...
ADMIT_SMOOTH_S, AHEAD_S, RISE_SMOOTH_S = 0.03, 0.1, 0.08
#: ...and it backs off past its force up to this many times its speed: no
#: faster than it walked in, the bar took 1.3 times a 10 N ask while a body
#: leaning on the held hand kept the force up, and 1.2 at twice (#547).
BACK_SPEED = 2.0
#: ...a hand GOES while it gets this far along its way, m, in this long, s
#: (and at that pace over `FAST_S`, or it is not held fast pinned). One that
#: does not -- HELD -- whose command is out of the arm's reach takes no other
#: posture where the arm reaches the hand itself: its command stays where
#: the arm last reached -- but backs off toward the hand past its force, its
#: arm's joints toward those that reach it (held still, a pull on a locked
#: bar stood at 21-24 N for 20 while its body leaned on it), and pinned
#: there pushing under `FAST_SHARE` of its force, it is out of reach, not
#: held fast (in free air, a pull past the arm's reach was "held fast" after
#: 1.1 cm, #547). ⚠ AGAINST A HAND HELD, THE COMMAND'S LEAD IS THE
#: SOLVE'S MISS: postures taken for it bowed, crouched and stood the body up
#: with the hand on a locked bar, 30-100 N on the bar for a pull asked
#: 10-20, and 7 ways in 14 never ended (#547). ⚠ BUT A HAND ITS ARM CANNOT
#: HOLD WHERE IT IS TAKES ONE: a lid's knob gripped 15-18 mm past the arm's
#: reach opened only from another posture, before the lid had moved; and
#: no lead tells the two apart -- moving lids took theirs with the command
#: up to 17 mm ahead, and on the bar a push took six with it under 15.
#: ⚠ ALONG ITS WAY, AND FASTER THAN A GRIP SLIDES: held on the bar, the
#: hand's sensed place moved 4 mm in a tenth of a second, and its grip slid
#: 3-7 mm a second, 10-12 as a push leaned the body in; but held fast at its
#: force off its way alone, a door swung by its hinge across the hand's way
#: was let go of...
GO_ON_M, GO_S = 0.015, 1.0
#: ...its command leads it by at most this along its way, m, whatever the
#: force asks, and moves no faster than this times its speed along its way
#: and across it: what runs away with the hand -- a lid falling toward the
#: robot across a way down -- the arm's spring holds back...
LEAD_MAX_M, ACROSS_SPEED = 0.08, 2.0
#: ...A HAND THAT HOLDS NOTHING TAKES A POSTURE ONLY WHILE IT READS LIGHT
#: (#699; SimNotes, "A pull's posture and the hand it rests on"): at its
#: start or on its way, only while it reads no more than this many times the
#: pull's ask, whichever way -- as it reads as the pull begins, over `MEAN_S`
#: on its way -- an ask of at least this, N: the most a procedure's `pull`
#: asks (`steps.PULL_MOST_N`), what the standing body holds at a hand
#: (#544), so 40 N for every pull a robot writes -- and one that is coming
#: is GIVEN UP where the hand reads past it: the body BACKS OFF toward the
#: posture the pull began in until the hand reads no more than the ask
#: again (of this at least: 20 N), is held there, and that pull takes no
#: other. ⚠ A posture bows, crouches or turns the body over a hand that
#: rests on something, and where the arm's solve can no longer follow, its
#: joints stand and the body bears on the hand: 45-150 N down on a cupboard
#: door's top for a 15-20 N pull. ⚠ NOT AT THE ASK ALONE: a hand reading
#: little as its posture is asked is loaded as the body moves. ⚠ A FORCE,
#: NOT A SHARE OF A SMALL ASK: at twice the ask (20 N for a 10 N press) more
#: of what passes was refused. ⚠ BACK ONLY AS FAR AS UNLOADS IT: held where
#: it had got to, a body 1 cm into its posture stayed leant on what it held
#: at 80-92 N for 10 s; sent all the way back, the waist swung a low arm
#: into the counter (935 N). ⚠ A HAND THAT GRIPS WHAT IT PULLS TAKES ITS
#: POSTURES AS IT DID (the grip it began with, `gripped`): two of our door's
#: 72 held-out passes opened only by the body leaning on its lever (45-155 N
#: read), though a gripped fork or knob falls the same way (SimNotes).
PRESSED_SHARE, PRESSED_ASK_N = 2.0, 20.0
#: ...AND A PROCEDURE'S CARRY (`move_hand`) OF A HAND THAT HOLDS NOTHING,
#: WHICH ASKS NO FORCE, READS A LOAD PAST THIS SHARE OF `PRESSED_ASK_N` --
#: 20 N -- at its start and on its way alike, and gives a posture up so too,
#: backing off until it reads no more (#699 on a carry; SimNotes, "A pull's
#: posture and the hand it rests on"): an open hand at a cube's board read
#: 25-35 N while a carry took four postures, and at Rowan's live draw the
#: body went down from a crouch of 0.16-0.22 m (2 of 24 flown); at the
#: pull's 40 N none was refused. Never the loop's own (a charge's). ⚠ ITS
#: LOAD IS READ OFF THE WHOLE BODY'S BALANCE ALONE, WHERE IT CLOSES
#: (`Reach.closed`), AND A POSTURE IS GIVEN UP ONLY FOR ONE READ PAST IT FOR
#: `MEAN_S` RUNNING: carried on purpose in free air from the stand into a
#: crouch, a bow and a turn at once, nothing touching the robot but its soles,
#: the arm's own estimate -- which stands where the balance does not close --
#: read 430 N (its mean past the line for 0.21 s, and the posture was given
#: up); where it closed, at most 60 N, its mean 15 N, bowed to 0.95 rad.
CARRY_PRESSED_SHARE = 1.0
#: ...giving, its turn gives to what it holds this share a command (100 a
#: second: a tenth of a second's lag) -- held, a wrist twisted by a drop
#: handle's swing put 20-30 N across the pull at the grip and turned the
#: robot 22 deg on its feet...
GIVE_RATE = 0.1
#: ...the way it reports at its end is the hand's over this much of its last
#: travel, m, its sensed place read each time the hand has gone this far, m
#: (at 6 cm/s a hand goes 0.6 mm a command, about what its sensed place
#: scatters)...
TRAIL_M, STEP_M = 0.02, 0.006
#: ...and its arm holds at this share of its gains: the force is closed on
#: the hand's reading, whatever the stiffness.
PULL_STIFFNESS = 0.6
#: THE WAY HOME (`way_home`, #539; SimNotes, "The way home"): straight to
#: the rest in joint space -- unless that takes some part of the arm ahead
#: of the robot's front (`front`), where whatever the hand worked over is,
#: more than this much lower, m, than the lowest of it there now -- else
#: the SIDE WAY, where that dips less: rolled out to its side to at least
#: this much, rad, its other joints home with it held there, then lowered
#: at its side. ⚠ Straight, an arm came down onto a 0.72 m counter's edge
#: 0.28 m ahead from 25 of 30 places a hand works over it, and onto a 0.90
#: m one from 23 of 26; this way onto neither: held out this far its elbow
#: stays near its shoulder's height, and lowered at its side the arm
#: reaches 9 cm ahead.
HOME_DIP_M, HOME_ROLL = 0.01, 1.3
#: ...in place of `HOME_DIP_M` where the trunk comes up beside the arm as it goes
#: (`Reach._picked_turning`; SimNotes, "A way home judged on the posture going
#: home beside it"), m: how far straight may dip, the whole way, before the side
#: way is taken. ⚠ FITTED TO WHAT WAS RECORDED, AND IT STANDS IN A GAP: over 125
#: ways home begun off the stand straight dips at most 6.7 cm at the store's shelf
#: (17 of them, all sent by the side: the trunk coming up wedged the arm under a
#: cart's top, and 15 fell), 3.3 and 7.8 cm in two others, and else nothing (43) or
#: 18.6 cm and more (63). At 1 cm 9 of the store's 17 still went by the side. All of
#: them began as low or as bowed as a plan's least posture (`LEAST_POSTURE`): only
#: from there is it this.
HOME_RISE_DIP_M = 0.07
#: ...its roll in -- lowered at its side -- with its shoulder pitched this
#: much back, rad, then forward to its rest (#560). ⚠ Lowered in the hanging
#: arm's line, it dragged a jaw over a counter the robot stood turned to for
#: 10 s; on its model this far back clears one at the toes turned 10 deg.
HOME_BACK = 0.2
#: ...sampled every this much of its furthest joint's walk, rad.
HOME_SAMPLE_RAD = 0.05
#: A CARRIED ARM'S WAY TO ITS CARRY POSE IS JUDGED BY ITS HAND'S DESCENT
#: WHILE FURTHER OUT THAN BOTH WHERE THE WAY BEGAN AND WHERE THE CARRY POSE
#: HOLDS IT (#682's round 2; SimNotes, "The place laid from the pass"): what
#: it holds hangs under the hand and reaches ahead of it, into what is under
#: where it was held, so its way never comes down further out than this past
#: the further of the two, m, where it can -- the side way where going
#: straight comes down more there (`carry_descent`). ⚠ Judged as the way home
#: is, by the arm alone, a plate held over the top was walked straight from
#: the pass: its hand swung 0.1 m further out and came down while 0.25-0.3 m
#: ahead, and the plate met the counter it was lifted from in 30 of 32
#: hand-overs, the fork in 19 of 31, every fork that turned past 10 deg in
#: the jaws turning after such a touch. ⚠ Judged past the carry pose's grip
#: alone, a plate held level out in front came home the side way, which rolls
#: the arm out and tipped it 62-80 deg: carried round the house, 7 of 32
#: dropped where straight 3 (`carry_spike.py --served --house`) -- such a
#: hand's straight way never passes where it began. ⚠ Past where it began
#: alone, the descent into a carry pose 3 cm further out than that counted for
#: every way alike, and the pass's plate went straight.
CARRY_AHEAD_M = 0.02
#: ...but only a hand whose jaws read under this apart, m: a thin thing is
#: held by an edge or a handle, and the rest of it reaches out of the hand --
#: the plate's 8 mm wall, the fork's 2.4 cm handle -- where a thick one is held
#: across its body: the cup, 70 mm, carried straight from the pass, met the
#: counter in none of 30 hand-overs, and taken the side way its trip parted
#: from there for nothing (3 of 7 cups set down off their spot, where 0).
CARRY_THIN_M = 0.03
#: ...and home is the rest commanded and its drivers reading every joint
#: within this of it, rad (they read to 0.0026).
HOME_RAD = 0.05
#: A WAY HOME SOMETHING HOLDS (#693's live family; SimNotes, "A way home
#: something holds"): its command at its rest and its drivers reading the
#: arm more than `HOME_RAD` off it this long, s, it is held -- on a
#: counter's top, or on its own thigh in a crouch -- and its command is set
#: where its drivers read it (phase "held"), pressing on nothing. ⚠ Pressed
#: on toward its rest, a jaw read 39-69 N on a counter's top for as long as
#: nothing else moved the arm: 12 s into a withdraw's wait the robot went
#: over backward, and a walk's hand-over walked it with the jaw on the top.
HELD_S = 0.5
#: ...first lifted this far straight up, m, and sent home again from there,
#: at most this many times a way home -- never with another robot by
#: (`keep_out`): a way judged from the top would take the way that comes
#: least near it rather than be refused, as a verb's must (#678) -- nor held
#: with the trunk rolled past `TIP_ROLL_RAD` (#693's leftover (a), round 2:
#: raised there, the next way home dragged the jaw over the same counter, and
#: the robots' own door procedure fell where the base came home) -- and a
#: raise its arm did not follow, `BLOCKED_M` short of it for `BLOCKED_S`
#: after its command arrived, is left held (`_raise_short`). ⚠ TWICE, every
#: way home held: held mid-way by a stall (`STALL_S`), a door's withdraw
#: raised once stalled on the door's top again and was left by it, the
#: door's grade lost 5 times in 32; raised twice, 4 of those passed -- but a
#: hand-over's shove hold raised again pushed its door 55 -> 49 deg (SimNotes,
#: "A way home whose arm stalls").
LIFT_M, LIFTS = 0.05, 2
#: ...and straight up whatever its turn, whatever held it (`_straight_up`):
#: past this far off the raise's line by the solver's own miss, m, its turn is
#: let go for the rest of that raise (#818, #825; SimNotes, "A withdraw's way
#: home that shoves the body over"). Kept, the shoulder or the wrist at its
#: stop and the trunk still swaying, the solver gave up some of both: a hand
#: went 4-7 cm aside for 4 up, the jaw standing in the plate it had laid
#: knocked it 1.8-4.1 cm by its rim (let go, 0.0-0.1), and the arm, short of
#: its raise, was left held -- a door's check so stopped at 20 deg (let go,
#: 87). Just over the 2 mm the solver calls there (`arms.IK_POS_TOL`): of 22
#: raises a push began, read tick by tick, 12 missed by 2.0 at most and 10 by
#: 22-130; of 216 a stall, a lean or a rest began, 208 by 2.0 at most and 8 by
#: 9-83; none between.
RAISE_OFF_M = 0.003
#: ...no joint of it told to turn faster than this from there, rad/s. Let go
#: on the way up it needs 2.3 at most (five raises, three flights' plates and a
#: lid); an arm a door held past its stops would be told its wrist 0.31 rad
#: round in one tick. ⚠ A raise that keeps its turn is told as it always was.
RAISE_RATE = 5.0
#: ...and any way home, a withdraw's too (#818), is held so at once, on its
#: way, where what its arm reads tips the body away from the hand (minus
#: `_tipping`) or back over its heels past this, N m, this long running, s
#: (`_shoved`, `_tipping_off`; SimNotes, "A way home that shoves the body
#: back"): the falls' shoves held 15-34 N m for 0.2 s 1.0-2.1 s before the
#: fall. ⚠ BOTH READ: ten of #818's falls pass on the first alone, one on the
#: second. ⚠ NEVER A TIP FORWARD: a jaw dragged off a door pulls the body
#: ahead 14-34 N m on ways home that pass. ⚠ HELD, NEVER AT ONCE: a push on a
#: prop that gives passes 20 N m for under 0.2 s; held 0.2 s, a way home that
#: touches nothing read 9 at most away from the hand (#693). Over 5,827 ways
#: home (3,584 flights) the heels' reading stood past the line so long in 12.
#: ...and A PROCEDURE'S CARRY OF A HAND THAT HOLDS NOTHING, READING A LOAD
#: (`CARRY_PRESSED_SHARE`), IS ENDED SO -- out of reach, its arm held where
#: its drivers read it -- where that reading, on commands whose balance
#: closes, passes the same line as long (#782; `_carry_shoved`; SimNotes,
#: "An open hand pressed down onto a top"): carried down onto a cube's board,
#: its arm walking on below the top, the hand pressed for up to 15 s (48-77 N
#: at its hardest where the robot fell, 21-110 N over every carry), the press
#: shoved the pelvis back 6-16 cm in its last 1.5 s, and the robot went over
#: backward as the carry ended. ⚠ ANY WAY IT TIPS THE BODY AWAY: a push away
#: at the hand's height tips it as a press down ahead does. ⚠ NOT OFF THE
#: TRUNK'S TIP BACK (`_leaning_back`'s line): it read 2 deg 0.19 s before the
#: carry ended itself, and the robot fell all the same.
HOME_TIP_NM, HOME_TIP_S = 15.0, 0.2
#: ...and the way OUT of a hand that HOLDS something is stopped where its
#: drivers read it once its reading passes the same line this long running, s
#: (`_full_out`, #837; SimNotes, "A full hand's way out that presses on what it
#: meets"). ⚠ NOT `HOME_TIP_S` WITH THE DRIVERS' LAG (`_dragged`): so held, the
#: flight it was found on stopped 0.5 s later and fell in its next pull. ⚠ NEVER
#: AN EMPTY HAND: a door's way out drags an open jaw over the door's top (#708).
FULL_TIP_S = 0.1
#: ...and any way home is held so where its drivers read the arm more than
#: this off its command, rad, this long running, s (`_stalled`; SimNotes,
#: "A way home whose arm stalls"): something holds it while its command walks
#: on. ⚠ Walked on, a jaw on a top's edge wound the arm up 0.7 rad over 1.3 s,
#: pressing 16-57 N and shoving the robot 13 cm back, and slipped off at the
#: rest: the arm snapped home and the robot went over backward. ⚠ HELD, NEVER
#: AT ONCE: the door check's first ways home catch a jaw on the door's top up
#: to 0.97 rad behind, and slip free inside 0.45 s.
STALL_RAD, STALL_S = 0.5, 0.3
#: ...and any way home, a withdraw's and the loop's own too, is held so where
#: the trunk, as its IMU reads it, tips back past this off the posture its legs
#: hold, rad, while its drivers read the arm more than this off its command,
#: rad -- something holds it -- this long running, s (`_leaning_back`,
#: `trunk_back`; SimNotes, "A way home that tips the body back"): a jaw dragged
#: over a counter's top shoved the body back while its arm neither stalled past
#: `STALL_RAD` -- its count reset by a slip, or cut off as its command reached
#: the rest -- nor read the shove, the counter pushing the hand up so that its
#: reading tipped the body TOWARD it; the trunk went 2 deg back 0.4-1.3 s before
#: each fall, the arm 0.30-0.95 rad behind. ⚠ NEVER A WAY HOME NOTHING HOLDS:
#: held for a lean an earlier drag left, a free way home after a raise was held
#: again and again and the arm left out, and the robot fell where the base's came
#: home and the body stood; and the hands checks' free ways home lean back past
#: 2 deg too. ⚠ OFF THE POSTURE THE LEGS HOLD (`held_pitch`: the pitch the
#: standing policy is shown, less its trim), NEVER UPRIGHT: out of a bow the
#: stand walks down ahead of the trunk, which mostly reads forward of it (of
#: 900 such ways home on the base's flights, three tipped back past 2 deg). ⚠
#: The tip is the whole body's: an arm held back past the line is held whichever
#: hand's work tipped the trunk -- eased and raised, as any hold.
TIP_BACK_RAD, TIP_BACK_LAG_RAD, TIP_BACK_S = math.radians(2.0), 0.2, 0.1
#: ...and so is one whose trunk, as its IMU reads it, ROLLS past this either
#: way off level, rad, its drivers held back past `TIP_BACK_LAG_RAD`, for
#: `TIP_BACK_S` running (`trunk_roll`; #693's leftover (a); SimNotes, "A way
#: home that rolls the body"): crouched with the stand kept, a withdraw's way
#: home dragged its jaw over a door's edge and a counter's top, and the trunk
#: rolled first, 2 -> 8.6 deg over a second with its pitch within 1.5 deg, then
#: went over backward in 0.3 s -- the back line read it 0.2 s before the fall.
#: ⚠ OFF LEVEL: no posture the legs hold rolls. ⚠ NOT LOWER: the door check's
#: first way home begins with the trunk rolled 4-6 deg by its reach's push,
#: and comes home on its own (a 4 deg line held 10 of Ben's bar's, 5 one). ⚠
#: NOT HIGHER: at 6 deg a hold with another robot by came 0.13 s later, and
#: the stand's rise it asks tipped the robot over backward. ⚠ A WAY HOME HELD
#: WITH THE TRUNK ROLLED PAST IT, WHICHEVER RULE HELD IT, IS LEFT HELD AT ONCE,
#: NEVER RAISED (`_held_home`): raised, it dragged the jaw again.
TIP_ROLL_RAD = math.radians(5.0)
#: A HAND HANGING AT REST THAT READS A PUSH IS DRAWN IN (#798's option (b);
#: `_pushed_at_rest`, `_draw_in`; SimNotes, "A hanging hand drawn in"): its
#: arm at its rest, its way home over, its arm's own reading (`arm_force`)
#: past this, N, every command for this long running, s, once a run. ⚠ HELD,
#: NEVER AT ONCE: touching nothing a hanging arm read up to 22 N in single
#: commands. ⚠ NEVER A WAY HOME'S END (`HELD_S`'s): the right arm read
#: 108-121 N there for 0.3-0.5 s. ⚠ NOR BEFORE ITS DRIVERS HAVE READ THE ARM
#: AT ITS REST SINCE IT CAME THERE (`rested`): a stand-up's fresh reach drives
#: the arms home, and the drive reads as a push. ⚠ Blind along a hanging arm:
#: pressed at 20-50 N it read 4.5 N at the median.
PRESS_REST_N, PRESS_REST_S = 20.0, 0.2
#: ...and never while the trunk, by its IMU, is past this off the posture its
#: legs hold, rad, either way (`trunk_back`, `trunk_roll`): a body toppling
#: is no hand at rest (the map's own line, `HumanoidMission.MAP_TIP_RAD`).
PRESS_TIP_RAD = math.radians(12.0)
#: ...nor where its model of itself, posed off its senses (both arms as their
#: drivers read them), puts that arm's parts (`model.ARM_GEOMS`) within this,
#: m, of the robot's own that it meets (`_on_itself`, `_own_pairs`): its arm's
#: reading cannot tell its own body from the world, and on Ben's bar 8 of (b)'s
#: 12 draw-ins were a right forearm on its own thigh, standing (the cube's
#: crouch; contact runs of 55-163 N), the world holding nothing.
PRESS_OWN_M = 0.01
#: ...drawn in so: its shoulder pitched this much back from its rest, rad
#: (`rest_of`; at the stand the hand 10 cm back and 1.3 cm lower, behind the
#: toes), held there while the arm stays at rest, walks and steps too, until it
#: next goes out. ⚠ ONLY WHERE THAT WAY, FROM ITS COMMAND AND FROM ITS READING,
#: KEEPS EVERY PART OF THE ARM THIS FAR, m, FROM THE ROBOT'S OWN PARTS IT MEETS
#: (`_own_clear`), OR BEGUN NEARER NO NEARER -- a crouch turned 45 deg or more
#: away from its side lays the hand at its own thigh, 1-2 cm deeper drawn in --
#: and then off another robot ONE look sees (`_others_clear`, `others_look`;
#: alone, no look); else nothing moves until the push is read again. ⚠ NEVER
#: THE WORLD: watched by its drivers alone, `HELD_S` after its command arrived
#: left where they read it (`_drawn_there`) -- its way is 0.2 rad, under what
#: #693's stall and tip-back holds read -- and a hand moving until then
#: (`drawing`). ⚠ The walker sees it, and walks as with its arms at rest.
DRAWN_BACK, DRAWN_CLEAR_M = 0.2, 0.02
#: A POSTURE ENDS WHERE THE BODY HAS GOT TO ONCE THE TRUNK CARRIES AN ARM INTO
#: SOMETHING (`_press_stops`; SimNotes, "The trunk stops for a pressed arm"): an
#: arm in one of these phases -- at rest, on its way home, left held -- whose
#: drivers read its hand pushing this much THE WAY THE TRUNK GOES, N, up as it
#: comes up (`_coming_up`) and down else, for this long running, s. #798's
#: numbers under names of their own: infinity switches this rule off alone. ⚠
#: The way, never the size alone: by its size it would have ended the crouch
#: in 6 of the 12 flights the hall's table left standing. ⚠ Ended, never waited
#: out as `TRUNK_HELD_RAD` does: with its ramps stood still for the press the
#: robot went over 3 times of 3. ⚠ BLIND ALONG A HANGING ARM, as #798's: its hand
#: must really be pushed up with 52-118 N, as by a top it comes down on, before
#: it reads 20 (86 upright, 118 bowed 17 deg, 52 at 46), and pushed down, as by a
#: board over it, it read 1 N of 320 upright. So one that comes straight down on
#: a flat top is mostly not caught: of 64 such crouches 32 fell without this
#: rule and 30 with it.
TRUNK_PRESS_N, TRUNK_PRESS_S = PRESS_REST_N, PRESS_REST_S
TRUNK_PRESS_PHASES = ("rest", "home", "held")
#: The phases of an arm that keeps no hand at work: at its rest, carried at
#: the side a walk carries it at (#682), or left where its way home was held
#: (`HELD_S`) -- what the stand's return waits on (`_go_home`), and what a
#: walk's hand-over and a restart's save let be.
AT_EASE = ("rest", "carried", "held")
#: ...and of an arm that is no hand out, for the walk's hand-over's let-go
#: and for rest (`HumanoidWay._hand_out`): an arm left held is one -- an
#: aside takes no arm home first.
NOT_OUT = ("rest", "carried")
#: Each hand's other, by side (`keep`).
OTHER_SIDE = {"left": "right", "right": "left"}
#: The way OUT is judged so from its other end (`way_out`, #560): straight, a
#: hanging hand at a table 13 cm out was driven into its top at 353-359 N.

#: THE CARRY POSE (#682; Ben, 2026-11-12: `close`, one piece in one hand):
#: what a walk's hand-over walks an arm to whose gripper says it holds
#: something, in joint space, its way judged as the way home is
#: (`way_home`), and holds it at through the walk -- the LEFT arm's shoulder
#: pitch, roll and yaw and its elbow, rad (the right mirrors roll and yaw):
#: the forearm folded up, the hand at the hips 0.19-0.23 m ahead. Its wrist
#: keeps the hand turned as it was against the floor (`carry_pose`). ⚠ NEVER
#: WHERE THE REACH LEFT IT: over the table's top, the shoulder rolled
#: 2.5-2.9 rad, walk2 fell in 16 of 37 walks; at this pose, holding the
#: plate or the cup, in none of 56, and its own sensors kept off the plate
#: (SimNotes, "Carrying while walking, measured").
CARRY_POSE = (0.15, 0.25, 0.0, 2.00)
#: ...its wrist found on a grid this many ways in pitch and in roll, then
#: once more this fine round the best.
CARRY_GRID, CARRY_FINE = (33, 41), 0.1

#: The postures a reach may take, in the order they are tried -- the least
#: bent first: the pelvis's height off the stand's, m, and the trunk's
#: pitch, rad, inside what the standing policy trained on
#: (`policy.HEIGHT_RANGE`, `PITCH_RANGE`).
POSTURES = ((0.0, 0.0), (-0.08, 0.0), (-0.16, 0.0), (-0.16, 0.3), (-0.2, 0.55),
            (-0.22, 0.8), (-0.25, 0.95), (-0.25, 1.1))
#: The arms a plan's solve starts from, the LEFT side's (shoulder pitch,
#: roll, yaw, elbow, wrist pitch, wrist roll; the right mirrors roll and
#: yaw): hanging, held out level, out and down, up, down to the floor, and
#: hanging plumb from a trunk bowed forward.
SEEDS = ((0.0, 0.1, 0.0, 0.3, 0.0, 0.0), (-1.4, 0.1, 0.0, 0.3, 0.0, 0.0),
         (-0.9, 0.1, 0.0, 0.6, 0.6, 0.0), (-2.4, 0.1, 0.0, 0.3, 0.0, 0.0),
         (-0.5, 0.1, 0.0, 0.2, -0.3, 0.0), (0.8, 0.1, 0.0, 0.3, 0.3, 0.0),
         (1.1, 0.1, 0.0, 0.1, 0.0, 0.0))
_MIRRORED = (1, 2, 5)
#: ...and the postures a hand that is out may take while it is carried
#: (`carry`, `path_for`): a reach's, with a bow at full
#: height beside the stand (#493). Bowed 0.15-0.3 rad its shoulder comes
#: ~6 cm forward, and a lid's arc out of reach from the stand -- the knob
#: 0.5 m ahead and over the shoulder's height by 60 deg -- was in it.
HOLD_POSTURES = ((0.0, 0.0), (0.0, 0.15), (0.0, 0.3), (-0.08, 0.0), (-0.08, 0.15),
                 (-0.16, 0.0), (-0.16, 0.3), (-0.2, 0.55), (-0.22, 0.8), (-0.25, 0.95),
                 (-0.25, 1.1))
#: A procedure's plain move of an empty hand whose posture would stand the body UP
#: out of the one it holds (`Reach._led`): the arm followed on the robot's model of
#: itself every `LED_S`, s, of the body's way there, then every `LED_M`, m, of the
#: hand's line; the first that ends within `LED_END_M` of it, half what a move arrives
#: within (`ARRIVE_M`), its arm sagging by the rest, else the nearest of those as near
#: as a plan reaches (`REACH_POS_TOL`); and at most `LED_TRIES` postures, the one found
#: among them, and `LED_STEPS` steps an ask: at the worst 1.6 s of the one physics
#: thread in a new process, which works each posture's statue out once (20 postures
#: passed 2 s).
LED_S, LED_M, LED_END_M, LED_TRIES, LED_STEPS = 0.1, 0.01, 0.005, 18, 200
#: How fast a posture's height, pitch and turn are walked, m/s and rad/s.
RAMPS = np.array([HEIGHT_RATE, PITCH_RATE, WAIST_RATE])
#: The waist's yaw a posture may take, rad, in the order tried at each of
#: the legs' (#560's stage (c3), as #620 measured them, `waist_spike.py`):
#: none, then either way in steps of 15 deg to its range's 60 -- and how bent
#: a turned one is: this much of a turn as bent as the legs' next posture
#: (#620's `bent`).
WAIST_YAWS = tuple(math.radians(a) for a in (0, 15, -15, 30, -30, 45, -45, 60, -60))
WAIST_BENT_RAD = math.radians(20)


def with_waist(legs, yaws=WAIST_YAWS) -> tuple[tuple[float, float, float], ...]:
  """Every posture of `legs` (height, pitch) at each of the waist's `yaws`,
  (height, pitch, yaw): every one with the waist square first, in `legs`'
  order, then the turned ones the least bent first -- a legs' posture's
  place in `legs` and its yaw over `WAIST_BENT_RAD`, ties in `legs`' order,
  then `yaws'`. ⚠ #620'S COST ALONE TURNED THE WAIST BEFORE IT BOWED
  DEEPER, and the served door and chest passed 23 and 14 of 32 draws from
  the tour where square first they passed 28 and 25 (today's body 31 and
  20; the stand that knew no waist, one pod): the waist reaches where no
  square posture does."""
  rows = [(w != 0, i + abs(w) / WAIST_BENT_RAD, i, k, (float(h), float(p), float(w)))
          for i, (h, p) in enumerate(legs) for k, w in enumerate(yaws)]
  return tuple(r[4] for r in sorted(rows, key=lambda r: r[:4]))


#: ...a reach's postures, and a carried hand's (`posture_for`, `path_for`).
REACH_POSTURES = with_waist(POSTURES)
CARRY_POSTURES = with_waist(HOLD_POSTURES)
#: The least crouch, m, and the least bow, rad, any of them has: a trunk nearer the
#: stand comes up by next to nothing (`HOME_RISE_DIP_M`'s bar opens past them).
LEAST_POSTURE = tuple(min(abs(p[k]) for p in (*POSTURES, *HOLD_POSTURES) if p[k]) for k in (0, 1))
#: However the robot reads itself standing, its shoulder stands within this
#: of the statue balanced over the soles' middle with its arms hanging, m: a
#: goal further out than that of its reach is skipped on that statue, kept,
#: before one is balanced as it stands (`Lean`; it stood them up to 6.6 cm
#: back and, an arm over the top, 4.4 cm of weight forward, #627).
LEAN_MOST_M = 0.10
#: A posture whose trunk above the waist comes this far into a thigh or a
#: shank stands nowhere, m: the robot's own drawing meets its own parts only
#: in the pairs it names, and none is the trunk's against a leg -- at the
#: hips' deepest bow a yaw of 15-30 deg put the torso's corner 1-2.5 cm into
#: a thigh (#620).
TRUNK_INTO_M = 0.01


def _off(a, b, p) -> float:
  """How far left of the line a to b `p` is, times a to b's length."""
  return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _edges(points) -> list[tuple]:
  """The convex hull of `points`, (x, y) in floats: its edges counterclockwise,
  each (from, to, length)."""
  def half(ps) -> list:                      # one side of the hull, counterclockwise
    h = []
    for p in ps:
      while len(h) > 1 and _off(h[-2], h[-1], p) <= 0.0:
        h.pop()
      h.append(p)
    return h[:-1]
  ps = sorted(points)
  hull = half(ps) + half(ps[::-1])
  return [(a, b, math.dist(a, b)) for a, b in zip(hull, hull[1:] + hull[:1])]


def inside(points, *ats) -> list[float]:
  """How far inside the convex hull of `points` each of `ats` is, m, (x, y)
  in floats: to the nearest edge's line, negative past one. (Every tick of a
  pull's: in plain floats, a quarter of numpy's time.)"""
  edges = _edges(points)
  return [min(_off(a, b, p) / n for a, b, n in edges) for p in ats]


def toward(points, at, out) -> float:
  """How far inside the convex hull of `points` `at` is, m, to the nearest of
  the edges `out` lies past: inf where it lies past none, over the hull. ⚠ Not
  the one edge the way to `out` crosses: feet a little staggered make the soles'
  front two edges at an angle, and a body over its toes was nearest the one the
  hand's way did not cross."""
  return min((_off(a, b, at) / n for a, b, n in _edges(points) if _off(a, b, out) < 0.0),
             default=math.inf)


def turned(at: np.ndarray, speed: np.ndarray, goal: np.ndarray, dt: float,
           pace: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
  """A command walked toward `goal` one step of `dt`: no faster than
  `pace` of `WAIST_RATE`, its speed changed by no more than `WAIST_ACCEL` a second,
  slowing in time to stop there. (command, speed). A command on its goal
  and still is there, as the walk below finds it, without walking it: the
  waist's at rest, every tick (SimNotes, "The arm loop's cost, cut bit for
  bit")."""
  if (dt > 0.0 and 0.0 < WAIST_ACCEL * dt * dt < math.inf and at.shape == speed.shape == goal.shape
      and np.logical_and.reduce(np.isfinite(at), axis=None)
      and np.logical_and.reduce(at == goal, axis=None)
      and not np.logical_or.reduce(speed != 0.0, axis=None)):
    # ...a step's whole walk from rest on its goal, every term 0: dt neither 0, nor below it, nor so small its
    # square vanishes (0/0 below), nor infinite, and the command finite (inf - inf below)
    return np.array(goal, dtype=float), np.zeros(goal.shape)
  to_go = goal - at
  # the fastest that can still stop there, a step's travel counted in
  brake = WAIST_ACCEL * dt * (np.sqrt(0.25 + 2.0 * np.abs(to_go) / (WAIST_ACCEL * dt * dt)) - 0.5)
  want = np.sign(to_go) * np.minimum(brake, WAIST_RATE * pace)
  speed = speed + np.clip(want - speed, -WAIST_ACCEL * dt, WAIST_ACCEL * dt)
  step = speed * dt
  # ...there once a step toward it reaches it, or it is there and all but stopped
  # (never on a step away: a goal moved just behind a turning command would
  # stop it dead)
  there = (((np.sign(step) == np.sign(to_go)) & (np.abs(step) >= np.abs(to_go)))
           | ((np.abs(to_go) < 1e-9) & (np.abs(speed) <= WAIST_ACCEL * dt)))
  return np.where(there, goal, at + step), np.where(there, 0.0, speed)


def seed(side: str, s) -> np.ndarray:
  q = np.array(s, dtype=float)
  if side == "right":
    q[list(_MIRRORED)] *= -1
  return q


def _balance(sm: SelfModel, height: float, pitch: float, arms: dict | None, waist: float,
             com: float):
  """What a statue's legs zero (`static_legs`): of (the pelvis's place
  ahead, the hip's, the knee's and the ankle's pitch), the sole's bottom on
  the floor, the sole flat, and the centre of mass `com` ahead of it -- the
  pelvis `height` off the stand's, pitched `pitch`, its arms and waist so."""
  m, d = sm.m, sm.d
  root, sole = sm.root, sm.soles[0]
  adr = {n: sm.qadr[k] for k, n in enumerate(hm.JOINT_NAMES)}
  h = hm.stand_height() + height
  quat = np.zeros(4)
  mujoco.mju_euler2Quat(quat, np.array([0.0, pitch, 0.0]), "XYZ")
  stand = {**hm.stand_qpos(), **{j: float(waist) for j in hm.WAIST}, **(arms or {})}

  def resid(v):
    x, hip, knee, ankle = v
    d.qpos[:] = 0.0
    d.qpos[0], d.qpos[2] = x, h
    d.qpos[3:7] = quat
    for n, val in stand.items():
      d.qpos[adr[n]] = val
    for s in hm.SIDES:
      d.qpos[adr[f"{s}_hip_pitch"]] = hip
      d.qpos[adr[f"{s}_knee"]] = knee
      d.qpos[adr[f"{s}_ankle_pitch"]] = ankle
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    r = d.geom_xmat[sole].reshape(3, 3)
    bottom = d.geom_xpos[sole][2] - m.geom_size[sole][2]
    return [10 * bottom, 3 * r[0, 2], 10 * (d.subtree_com[root][0] - d.geom_xpos[sole][0] - com)]
  return resid


def static_legs(height: float, pitch: float, model: SelfModel | None = None,
                arms: dict | None = None, waist: float = 0.0, com: float = 0.0) -> dict:
  """The legs' sagittal joints holding the pelvis `height` off the stand's
  and the trunk pitched `pitch`, both soles flat and the centre of mass
  `com` ahead of their middle, m (over it, by default): a statue's answer
  -- with the arms where `arms` puts them (joint name -> angle), else
  hanging, and the waist turned `waist`. ⚠ An arm held out moves the centre
  of mass, and the policy moves its pelvis back for it: balanced with its
  arms hanging, the statue stood 3 cm in front of the robot reaching a lid's
  knob and 7 cm in front of it at the lid's top, where the plan's reach was
  out of the robot's (#493). ⚠ AND THE POLICY HOLDS ITS WEIGHT WHERE IT
  HOLDS IT: 1.2 cm behind the soles' middle at the stand, 2.9 with an arm
  out after a step (#627; `Lean`). Joint name -> angle; with its arms
  hanging, the model's own answer kept (`SelfModel.statues`)."""
  sm = model or SelfModel()
  # ...the one over the soles' middle kept: one at a lean read is that read's
  kept = arms is None and not com
  key = (float(height), float(pitch), float(waist))
  if kept and key in sm.statues:
    return dict(sm.statues[key][0])
  resid = _balance(sm, height, pitch, arms, waist, com)
  best = None
  guesses = ([0.0, -0.2 - pitch, 0.4, -0.2], [0.0, -0.8 - pitch, 1.6, -0.8])
  if not kept and key in sm.statues:
    # ...one weighed otherwise starts from the statue's own legs: a fit, not two
    legs = sm.statues[key][0]
    guesses = ([0.0, legs["left_hip_pitch"], legs["left_knee"], legs["left_ankle_pitch"]],)
  for guess in guesses:
    fit = least_squares(resid, guess, bounds=([-1.0, -3.0, 0.0, -0.9], [1.0, 2.2, 2.6, 0.6]))
    if best is None or fit.cost < best.cost:
      best = fit
  _, hip, knee, ankle = best.x
  legs = {f"{s}_{k}": v for s in hm.SIDES
          for k, v in (("hip_pitch", hip), ("knee", knee), ("ankle_pitch", ankle))}
  if kept:
    sm.statues[key] = (dict(legs), None)
  return legs


def _posed(sm: SelfModel, height: float, pitch: float, q0: np.ndarray,
           arms: dict | None = None, waist: float = 0.0, com: float = 0.0,
           roll: float = 0.0) -> None:
  q = q0.copy()
  q[sm.waist] = waist
  for n, v in (arms or {}).items():
    q[hm.JOINT_NAMES.index(n)] = v
  for n, v in static_legs(height, pitch, sm, arms, waist, com).items():
    q[hm.JOINT_NAMES.index(n)] = v
  # gravity in the trunk's frame for a roll, then a pitch (`SelfModel.pose`)
  sm.pose(q, np.array([math.sin(pitch), -math.cos(pitch) * math.sin(roll),
                       -math.cos(pitch) * math.cos(roll)]))


@dataclass(frozen=True)
class Lean:
  """Where the robot reads itself standing (#627), off its model of itself
  posed off its senses (`Lean.read`): its centre of mass `com` ahead of its
  soles' middle, m, and its pelvis shifted `dx`, `dy`, m, and turned `turn`,
  rad, off the statue balanced there -- the stance frame's -- and its trunk
  rolled `roll`, rad, as its IMU reads it. A statue posed so (`statue`)
  stands where the live trunk stands. ⚠ THE STANDING POLICY
  HOLDS ITS WEIGHT WHERE IT HOLDS IT, AND NO TABLE PREDICTS IT: 1.2 cm behind
  the soles' middle at the stand and none in a deep bow, and an arm out
  moves it -2 to +5 cm by how the arm is bent, not by its weight alone (a
  natural arm and an arm over the top, the same weight, -0.8 and +4.4) --
  so a plan reads it, and reads it again with the arm out (`Reach._look`).
  The robot's own model read it to 0.05-0.2 cm of the truth at every
  posture, step and arm measured. The posture it was read in (`at`, as
  asked) is posed as the robot holds it (`held`): asked the deepest bow,
  the standing policy held 0.05-0.07 rad less of it, and the statue as
  asked stood a shoulder 1.1 cm ahead of the truth."""
  com: float = 0.0
  dx: float = 0.0
  dy: float = 0.0
  turn: float = 0.0
  roll: float = 0.0
  at: tuple | None = None
  held: tuple | None = None

  @staticmethod
  def read(live: SelfModel, posture, planner: SelfModel) -> "Lean":
    """The lean of `live`, posed off the robot's senses, asked `posture`
    (height, pitch, yaw): its centre of mass, the posture it holds as it
    measures it (its pelvis's height and pitch, its waist), and its pelvis
    off the statue of that posture balanced there with its arms as `live`
    has them (posed on `planner`)."""
    com = float(live.d.subtree_com[live.root][0])
    arms = {n: float(live.q[hm.JOINT_NAMES.index(n)])
            for s in hm.SIDES for n in (f"{s}_{j}" for j in hm.ARM)}
    q0 = np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES])
    r = live.d.xmat[live.root].reshape(3, 3)
    held = (float(live.d.qpos[2]) - hm.stand_height(),
            math.asin(max(-1.0, min(1.0, -float(r[2, 0])))), float(live.q[live.waist][0]))
    roll = math.atan2(float(r[2, 1]), float(r[2, 2]))
    _posed(planner, *held[:2], q0, arms, held[2], com, roll)
    (x0, y0), t0 = _pelvis(planner)
    (x1, y1), t1 = _pelvis(live)
    turn = math.remainder(t1 - t0, 2 * math.pi)
    c, s = math.cos(turn), math.sin(turn)
    return Lean(com, x1 - (c * x0 - s * y0), y1 - (s * x0 + c * y0), turn, roll,
                tuple(float(v) for v in posture), held)


def _pelvis(sm: SelfModel) -> tuple[tuple[float, float], float]:
  """The pelvis's place on the floor, stance frame, and its heading."""
  r = sm.d.xmat[sm.root].reshape(3, 3)
  return ((float(sm.d.xpos[sm.root][0]), float(sm.d.xpos[sm.root][1])),
          math.atan2(r[1, 0], r[0, 0]))


#: A statue balanced at a lean sooner (`statue(fast=True)`): its legs the
#: kept statue's moved by their own change as its weight's place moves,
#: worked out across this much of it, m, either way, and kept -- then this
#: many Newton steps on its balance from there.
SLOPE_M, FAST_STEPS = 0.02, 2


def _slope(sm: SelfModel, height: float, pitch: float, waist: float) -> np.ndarray:
  """How the statue's legs (hip, knee, ankle pitch) move as its centre of
  mass is balanced further ahead of the soles' middle, rad a metre; kept."""
  key = ("slope", height, pitch, waist)
  if key not in sm.statues:
    ends = [static_legs(height, pitch, sm, None, waist, c) for c in (SLOPE_M, -SLOPE_M)]
    sm.statues[key] = np.array([(ends[0][f"left_{j}"] - ends[1][f"left_{j}"]) / (2 * SLOPE_M)
                                for j in ("hip_pitch", "knee", "ankle_pitch")])
  return sm.statues[key]


def _posed_fast(sm: SelfModel, height: float, pitch: float, q0: np.ndarray,
                arms: dict | None, waist: float, com: float, roll: float) -> None:
  """`_posed`, its balance solved by Newton's method (`FAST_STEPS`) from the
  kept statue's legs moved by the lean, less what the arms' weight moves it
  ahead (`_slope`): the same balance, without a least squares' cost a
  posture -- a plan weighs dozens."""
  legs = static_legs(height, pitch, sm, None, waist)
  resid = _balance(sm, height, pitch, arms, waist, com)
  v = np.array([0.0, *(legs[f"left_{j}"] for j in ("hip_pitch", "knee", "ankle_pitch"))])
  # ...as far as the weight stands off `com` there, the arms set (the
  # residual's third row is ten times it)
  v[1:] -= resid(v)[2] / 10 * _slope(sm, height, pitch, waist)
  for _ in range(FAST_STEPS):
    r0 = np.array(resid(v))
    jac = np.empty((3, 3))
    for k in range(3):
      e = np.zeros(4)
      e[k + 1] = 1e-6
      jac[:, k] = (np.array(resid(v + e)) - r0) / 1e-6
    v[1:] -= np.linalg.solve(jac, r0)
  q = q0.copy()
  q[sm.waist] = waist
  for n, val in (arms or {}).items():
    q[hm.JOINT_NAMES.index(n)] = val
  for s in hm.SIDES:
    for k, j in enumerate(("hip_pitch", "knee", "ankle_pitch")):
      q[hm.JOINT_NAMES.index(f"{s}_{j}")] = v[k + 1]
  sm.pose(q, np.array([math.sin(pitch), -math.cos(pitch) * math.sin(roll),
                       -math.cos(pitch) * math.cos(roll)]))


def statue(sm: SelfModel, posture, q0: np.ndarray, arms: dict | None = None,
           lean: Lean | None = None, fast: bool = False) -> None:
  """`sm` posed as the robot would stand in `posture` (height, pitch, yaw):
  a statue's legs (`static_legs`), its arms where `arms` puts them (joint
  name -> angle; else hanging), balanced with its centre of mass where
  `lean` reads it and its pelvis shifted and turned as `lean` says (#627),
  the posture it was read in as it held it; with no lean, over the soles'
  middle. `fast`: its balance solved from the kept statue's (`_posed_fast`):
  within 0.01 mm of the least squares over random arms and leans of -3.5 to
  +5 cm at every carry posture, at 0.3 ms where it takes 12."""
  lean = lean or Lean()
  if lean.at is not None and np.allclose(posture, lean.at, atol=1e-9):
    # ...as it holds it, balanced afresh: a held posture's statue is a read's own
    posture, fast = lean.held, False
  height, pitch, waist = (float(v) for v in posture)
  if fast:
    _posed_fast(sm, height, pitch, q0, arms, waist, lean.com, lean.roll)
  else:
    _posed(sm, height, pitch, q0, arms or None, waist, lean.com, lean.roll)
  if lean.dx or lean.dy or lean.turn:
    d = sm.d
    c, s = math.cos(lean.turn), math.sin(lean.turn)
    x, y = float(d.qpos[0]), float(d.qpos[1])
    d.qpos[0], d.qpos[1] = c * x - s * y + lean.dx, s * x + c * y + lean.dy
    turn, out = np.zeros(4), np.zeros(4)
    mujoco.mju_axisAngle2Quat(turn, np.array([0.0, 0.0, 1.0]), lean.turn)
    mujoco.mju_mulQuat(out, turn, d.qpos[3:7].copy())
    d.qpos[3:7] = out
    mujoco.mj_kinematics(sm.m, d)
    mujoco.mj_comPos(sm.m, d)


def stands(sm: SelfModel, posture, q0: np.ndarray) -> bool:
  """Whether a posture (height, pitch, yaw) stands, its statue posed, its
  arms hanging (`_posed`): its trunk clear of its legs (`TRUNK_INTO_M`),
  kept with its statue (`SelfModel.statues`)."""
  height, pitch, waist = posture
  _posed(sm, height, pitch, q0, waist=waist)
  key = (float(height), float(pitch), float(waist))
  legs, ok = sm.statues[key]
  if ok is None:
    ok = trunk_clear(sm) > -TRUNK_INTO_M
    sm.statues[key] = (legs, ok)
  return bool(ok)


#: The trunk's parts above the waist, and the legs' they may fold into.
UPPER_GEOMS = ("torso",) + hm.HEAD_GEOMS
LEG_PARTS = tuple(f"{s}_{g}" for s in hm.SIDES for g in ("thigh", "shank"))


def trunk_clear(sm: SelfModel) -> float:
  """How far the trunk above the waist is from the thighs and the shanks as
  posed, m (negative: through them; `mj_geomDistance`, as #620 measured)."""
  m, d = sm.m, sm.d
  return min(float(mujoco.mj_geomDistance(m, d, m.geom(a).id, m.geom(b).id, 0.1, None))
             for a in sm.upper for b in LEG_PARTS)


def arm_reach(sm: SelfModel, side: str) -> float:
  """The furthest the grip gets from its shoulder's roll axis, m: every
  link of the arm hangs on the one line below it, so it is the arm hanging
  straight -- a bound no solve can beat, kept (`SelfModel.statues`), and
  measured on a pose of its own: ⚠ measured on the model as posed, the first
  in a process left it with straight legs, and the plan solved its first
  posture on that."""
  key = ("reach", side)
  if key not in sm.statues:
    d = mujoco.MjData(sm.m)
    mujoco.mj_kinematics(sm.m, d)
    shoulder = d.xpos[sm.m.body(f"{side}_shoulder_roll_link").id]
    sm.statues[key] = float(np.linalg.norm(d.site_xpos[sm.grip[side]] - shoulder))
  return sm.statues[key]


def out_of_reach(sm: SelfModel, side: str, pos, further: float = 0.0) -> bool:
  """Whether `pos` is further from `side`'s shoulder than any solve could
  bring the grip within the reach's tolerance (`REACH_POS_TOL`), `further`
  on top, the model as posed: a plan skips the posture there, nothing lost."""
  shoulder = sm.d.xpos[sm.m.body(f"{side}_shoulder_roll_link").id]
  return float(np.linalg.norm(np.asarray(pos) - shoulder)) + further >= (
    arm_reach(sm, side) + REACH_POS_TOL)


def _arm(side: str, q_arm) -> dict:
  """One arm's joints by name, for a statue to balance."""
  return {f"{side}_{j}": float(v) for j, v in zip(hm.ARM, q_arm)}


def _ranked(sm: SelfModel, side: str, pos, rot, start: np.ndarray | None = None
            ) -> list[tuple[bool, np.ndarray, float, float]]:
  """`SelfModel.solve` from `start` and each of `SEEDS`, every one, ranked:
  within tolerance and nearest `start` -- or, with none, nearest the arm
  hanging -- first, then the rest by how far off, ties in their seeds' order;
  (within tolerance, q, ep, er) each."""
  tries = [seed(side, s) for s in SEEDS]
  if start is not None:
    tries.insert(0, np.asarray(start, dtype=float))
  near = tries[0]
  got = []
  for k, q0 in enumerate(tries):
    sm.q[sm.arm[side]] = q0
    q, ep, er = sm.solve(side, pos, rot, iters=80)
    ok = ep < REACH_POS_TOL and er < REACH_ROT_TOL
    got.append(((not ok, float(np.abs(q - near).max()) if ok else ep + 0.1 * er), k, (ok, q, ep, er)))
  return [g[2] for g in sorted(got, key=lambda g: g[:2])]


def solve_seeded(sm: SelfModel, side: str, pos, rot, start: np.ndarray | None = None
                 ) -> tuple[np.ndarray, float, float]:
  """`SelfModel.solve` from each of `SEEDS` (and `start`), the best kept:
  within tolerance and nearest `start` -- or, with none, nearest the arm
  hanging -- else the least off (`_ranked`'s first). ⚠ NEAREST, NEVER THE
  FIRST TO REACH: kept in its seeds' order, the hanging arm's own solve took
  the shoulder thrown back and the arm over the top where five other seeds
  reached the same point with the arm in front -- and an arm so bent leant
  the standing policy 4.4 cm forward where the other leant it 0.8 back
  (#627)."""
  return _ranked(sm, side, pos, rot, start)[0][1:]


def _solutions(sm: SelfModel, side: str, pos, rot, start: np.ndarray | None = None
               ) -> list[np.ndarray]:
  """Every arm `solve_seeded` solves that puts the grip at `pos` (turned to
  `rot`) within the reach's tolerance as `sm` is posed, in the order it
  ranks them: its own pick first (#726)."""
  return [q for ok, q, _, _ in _ranked(sm, side, pos, rot, start) if ok]


def _reaching(sm: SelfModel, side: str, pos, rot, start=None, seeded: bool = True):
  """The arm that puts the grip at `pos` (turned to `rot`) as `sm` is
  posed, within the reach's tolerance, nearest `start` (`solve_seeded`) --
  from `start` alone first where `seeded` is False -- or None."""
  if not seeded and start is not None:
    sm.q[sm.arm[side]] = np.asarray(start, dtype=float)
    q, ep, er = sm.solve(side, pos, rot, iters=80)
    if ep < REACH_POS_TOL and er < REACH_ROT_TOL:
      return q
  q, ep, er = solve_seeded(sm, side, pos, rot, start)
  return q if ep < REACH_POS_TOL and er < REACH_ROT_TOL else None


def _solve_key(sm: SelfModel, side: str, goal: HandGoal, start, seeded: bool) -> tuple:
  """The goal's own solve's whole input, bit for bit: the side, the model as
  posed (its `qpos`: every other part of it is posed from that), the goal's
  place and turn, the start and the seeding."""
  return (side, sm.d.qpos.tobytes(), np.asarray(goal.pos, dtype=float).tobytes(),
          None if goal.rot is None else np.asarray(goal.rot, dtype=float).tobytes(),
          None if start is None else np.asarray(start, dtype=float).tobytes(), bool(seeded))


def _goal_arm(sm: SelfModel, side: str, goal: HandGoal, slack: bool, start=None,
              seeded: bool = True, memo: dict | None = None):
  """The arm that puts the grip at `goal` as `sm` is posed -- and, with
  `slack`, at `REACH_MARGIN_M` further from its shoulder too -- nearest
  `start`; or None. ⚠ EACH POINT IS ALSO SOLVED FROM THE OTHER'S ARM: from
  the seeds alone, the two missed by 0.4-0.5 rad of turn at points 5 mm
  from points that reached, none of seven seeds converging, and the plan
  took a deeper bow there -- with no tag in view (#627, the table's cup).
  ⚠ `memo`, one `plan`'s own (#788): the goal's own solves that came back
  None with `slack`, each by its whole input (`_solve_key`) with the arm it
  left the model posed at. Made again, such a solve is the same call, and a
  solve is a function of its input (#769), so it is not made again: None,
  the model posed as that solve left it."""
  key = None if memo is None else _solve_key(sm, side, goal, start, seeded)
  if key is not None and key in memo:
    sm._set_arm(side, memo[key])
    q_goal = None
  else:
    q_goal = _reaching(sm, side, goal.pos, goal.rot, start, seeded)
    if key is not None and slack and q_goal is None:
      memo[key] = sm.q[sm.arm[side]].copy()
  if not slack:
    return q_goal
  shoulder = sm.d.xpos[sm.m.body(f"{side}_shoulder_roll_link").id]
  out = np.asarray(goal.pos, dtype=float) - shoulder
  far = np.asarray(goal.pos, dtype=float) + REACH_MARGIN_M * out / np.linalg.norm(out)
  q_far = _reaching(sm, side, far, goal.rot, start if q_goal is None else q_goal,
                    seeded and q_goal is None)
  if q_far is not None and q_goal is None:
    q_goal = _reaching(sm, side, goal.pos, goal.rot, q_far, seeded=False)
  return q_goal if q_far is not None else None


def _reached_from(sm: SelfModel, side: str, posture, q0: np.ndarray, goal: HandGoal,
                  pre: HandGoal, slack: bool, lean: "Lean | None", arms: dict | None, start,
                  seeded: bool = True, memo: dict | None = None):
  """(the arm at the pre-grasp, the arm at the goal) where `posture` puts
  `goal` in `side`'s reach -- with its slack -- on the robot as it would
  stand there (`statue`): with this arm where `arms` puts it (else hanging),
  then balanced with it where that solve put it and solved again from
  there, as an arm held out moves the trunk; or None. The goal's first
  solve nearest `start` (`solve_seeded`), or -- not `seeded` -- from `start`
  alone first; its goal solves through `memo` (`_goal_arm`)."""
  others = dict(arms or {})
  statue(sm, posture, q0, others, lean, fast=True)
  if out_of_reach(sm, side, goal.pos, REACH_MARGIN_M if slack else 0.0):
    return None
  q = _goal_arm(sm, side, goal, slack, start, seeded, memo=memo)
  if q is None:
    return None
  statue(sm, posture, q0, {**others, **_arm(side, q)}, lean, fast=True)
  q = _goal_arm(sm, side, goal, slack, q, seeded=False, memo=memo)
  if q is None:
    return None
  q_pre = _reaching(sm, side, pre.pos, pre.rot, q, seeded=False)
  return None if q_pre is None else (q_pre, q)


#: Two of the goal's solves are one arm within this of each other, rad,
#: every joint: from seeds that end in one branch the solve lands on one
#: arm to well under this.
SAME_ARM_RAD = 0.01


def _reached(sm: SelfModel, side: str, posture, q0: np.ndarray, goal: HandGoal,
             pre: HandGoal, slack: bool, lean: "Lean | None", arms: dict | None, start,
             clear: bool = False, memo: dict | None = None):
  """`_reached_from`'s (the arm at the pre-grasp, the arm at the goal), or
  None. ⚠ `clear` (#726): A REACH'S PLAN KEEPS ITS ARM OFF THE ROBOT'S OWN
  TRUNK, at the pre-grasp and at the goal (`in_trunk`) -- today's, else the
  goal's other solves in turn as `solve_seeded` ranks them (`_solutions`),
  each planned on from there, the first that keeps off it: (q_pre, q,
  None); with none, today's and how near it comes ((q_pre, q, {part, m})).
  Every goal solve through `memo` (`_goal_arm`)."""
  got = _reached_from(sm, side, posture, q0, goal, pre, slack, lean, arms, start, memo=memo)
  if not clear or got is None:
    return got
  near = in_trunk(side, *got, head=sm.spec.head)
  if near is None:
    return (*got, None)
  # ...the goal's other solves, as the first was solved: on the statue with
  # this arm hanging
  statue(sm, posture, q0, dict(arms or {}), lean, fast=True)
  solves = _solutions(sm, side, goal.pos, goal.rot, start)
  # ...the first is `solve_seeded`'s pick, today's plan's own start: planned
  # on from there it is today's again
  tried = solves[:1]
  for q in solves[1:]:
    if any(float(np.abs(q - t).max()) <= SAME_ARM_RAD for t in tried):
      continue
    tried.append(q)
    other = _reached_from(sm, side, posture, q0, goal, pre, slack, lean, arms, q, seeded=False,
                          memo=memo)
    if other is not None and in_trunk(side, *other, head=sm.spec.head) is None:
      return (*other, None)
  return (*got, near)


def plan(side: str, goal: HandGoal, model: SelfModel | None = None,
         postures=REACH_POSTURES, approach: float = APPROACH_M, lean: "Lean | None" = None,
         arms: dict | None = None, start=None, own: dict | None = None,
         swing: dict | None = None):
  """The least-bent posture from which `side`'s hand reaches `goal` -- and
  its pre-grasp, `approach` short of it -- WITH `REACH_MARGIN_M` to spare,
  else the least bent that reaches it at full stretch; and the arm's
  joints at both, nearest `start` (the arm as it is; else hanging). Tried
  on the robot's model of itself as it would stand in each posture
  (`statue`): a statue's legs and waist (`stands`), balanced where `lean`
  reads it (#627; with none, over the soles' middle), the other arm where
  `arms` puts it and this one where its solve does (`_reached`). Returns
  ((height, pitch, yaw), arm at the pre-grasp, arm at the goal, whether it
  has slack), or None if no posture reaches it. With `own`, a dict (#726):
  the arm at both kept off the robot's own trunk (`_reached`'s `clear`) --
  where every posture that reaches puts it in the trunk, None, and `own`
  says how near the first of them came (`part`, `m`) and holds its plan,
  the one planned without the trunk (`plan`). With `swing`, a dict (#747):
  each plan that keeps off its trunk judged as it would swing
  (`swing["judge"]`, a function of the plan: None where it keeps clear,
  else what it would meet) -- where every one would meet something, None,
  and `swing` says what the first would have met (`met`) and holds its plan
  (`plan`), `own` then left as it was. ⚠ A GOAL SOLVE THE SLACK PASS SAW
  COME BACK NONE IS NOT MADE AGAIN WITHOUT SLACK (`_goal_arm`'s `memo`,
  this plan's alone, #788; SimNotes, "A plan's no-slack pass,
  remembered")."""
  sm = model or SelfModel()
  q0 = np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES])
  pre = pregrasp(goal, approach)
  first = None
  memo: dict = {}
  for slack in (True, False):
    for posture in postures:
      if not stands(sm, posture, q0) or out_of_reach(sm, side, goal.pos, -LEAN_MOST_M):
        continue
      got = _reached(sm, side, posture, q0, goal, pre, slack, lean, arms, start,
                     clear=own is not None, memo=memo)
      if got is None:
        continue
      found = (tuple(posture), got[0], got[1], slack)
      if own is None or got[2] is None:
        met = None if swing is None else swing["judge"](found)
        if met is None:
          return found
        if "met" not in swing:
          swing.update(met=met, plan=found)
        continue
      if first is None:
        first = (found, got[2])
  if first is not None and not (swing is not None and "met" in swing):
    own.update(first[1], plan=first[0])
  return None


def pregrasp(goal: HandGoal, approach: float = APPROACH_M) -> HandGoal:
  """`approach` short of `goal`, back along the way its fingers point (the
  grip's -z); without an orientation, straight back toward the body."""
  if goal.rot is None:
    back = np.array([-1.0, 0.0, 0.0])
  else:
    back = np.asarray(goal.rot)[:, 2]
  return HandGoal(np.asarray(goal.pos) + approach * back, goal.rot, goal.stiffness)


#: An arm's solid parts, as a way home keeps them clear (`way_home`).
ARM_PARTS = hm.ARM_GEOMS + tuple(f"{j}_pad" for j in hm.JAWS)


def toes(sm: SelfModel) -> float:
  """How far ahead of the soles' middle its toes are, m: the soles' front as
  the robot's model of itself stands."""
  d, m = sm.d, sm.m
  return max(float(d.geom_xpos[g][0] + np.abs(d.geom_xmat[g].reshape(3, 3)[0]) @ m.geom_size[g])
             for g in sm.soles)


def outline(sm: SelfModel, side: str) -> np.ndarray:
  """The arm's solid parts as (how far ahead, how high), m, stance frame: a
  box's corners, a capsule's two ends with its radius ahead of them and
  under them."""
  m, d = sm.m, sm.d
  out = []
  for part in ARM_PARTS:
    g = m.geom(f"{side}_{part}").id
    pos, rot, size = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
      out += [(e[0] + size[0], e[2] - size[0])
              for e in (pos + size[1] * rot[:, 2], pos - size[1] * rot[:, 2])]
    else:
      corners = np.array(list(itertools.product((-1.0, 1.0), repeat=3))) * size
      out += [(p[0], p[2]) for p in pos + corners @ rot.T]
  return np.array(out)


def front(sm: SelfModel, side: str, rest, toe: float | None = None) -> float:
  """How far ahead the robot's own front is, m: its toes (`toe`, where they were
  read before the body was walked), or its arm
  hanging at `rest` where that reaches further -- where every way home
  ends, so never a dip. ⚠ Posed as a reach's statue, the hanging grip is
  0.8 cm past the toes: judged from the toes alone, straight home tied the
  side way there and took it down onto the counter. Leaves the arm at
  rest."""
  sm._set_arm(side, rest)
  return max(toes(sm) if toe is None else toe, float(outline(sm, side)[:, 0].max()))


def dip(sm: SelfModel, side: str, q0, ways, low: float, ahead: float) -> float:
  """How far under `low` any part of the arm goes further ahead than
  `ahead`, m, as it walks from `q0` through `ways` in joint space, every
  joint arriving together (`Reach._joints`)."""
  worst, prev = 0.0, np.asarray(q0, dtype=float)
  for w in ways:
    n = max(1, math.ceil(float(np.abs(w - prev).max()) / HOME_SAMPLE_RAD))
    for k in range(1, n + 1):
      sm._set_arm(side, prev + (w - prev) * (k / n))
      p = outline(sm, side)
      p = p[p[:, 0] > ahead]
      if len(p):
        worst = max(worst, low - float(p[:, 1].min()))
    prev = w
  return worst


def carry_descent(sm: SelfModel, side: str, q0, ways) -> float:
  """How far the hand comes down from where it begins, m, while its grip is
  further out than `CARRY_AHEAD_M` past both where it began and where the
  way ends (the carry pose), as the arm walks from `q0` through `ways` in
  joint space, every joint arriving together (`Reach._joints`): a carried
  way's judge (`CARRY_AHEAD_M`)."""
  sm._set_arm(side, np.asarray(ways[-1], dtype=float))
  end = float(sm.grip_pose(side)[0][0])
  sm._set_arm(side, np.asarray(q0, dtype=float))
  start = sm.grip_pose(side)[0]
  beyond, top = max(float(start[0]), end) + CARRY_AHEAD_M, float(start[2])
  worst, prev = 0.0, np.asarray(q0, dtype=float)
  for w in ways:
    w = np.asarray(w, dtype=float)
    n = max(1, math.ceil(float(np.abs(w - prev).max()) / HOME_SAMPLE_RAD))
    for k in range(1, n + 1):
      sm._set_arm(side, prev + (w - prev) * (k / n))
      pos = sm.grip_pose(side)[0]
      if float(pos[0]) > beyond:
        worst = max(worst, top - float(pos[2]))
    prev = w
  return worst


def _side_way(side: str, q_out, q_home) -> list[np.ndarray]:
  """The side way from an arm at `q_out` to `q_home` in joint space: rolled
  out to its side (`HOME_ROLL`, or further where it is already), its other
  joints to `q_home`'s with its shoulder pitched `HOME_BACK` back, its roll
  then in, and its pitch forward -- the targets in turn."""
  k, p = hm.ARM.index("shoulder_roll"), hm.ARM.index("shoulder_pitch")
  out = seed(side, (0.0, HOME_ROLL, 0.0, 0.0, 0.0, 0.0))[k]
  raised, lowered, back = (np.asarray(q, dtype=float).copy() for q in (q_out, q_home, q_home))
  raised[k] = lowered[k] = raised[k] if abs(raised[k]) > HOME_ROLL else out
  lowered[p] = back[p] = back[p] + HOME_BACK
  return [raised, lowered, back, np.asarray(q_home, dtype=float).copy()]


#: ANOTHER ROBOT'S BODY, AS A HAND'S WAY KEEPS OFF IT (#678; SimNotes, "The
#: arms keep off the other robot"): a cylinder standing round the middle of
#: its soles where this robot's LIDAR sees it (`HumanoidMission.keep_out`),
#: this wide, m -- the standing body, its arms hanging, its grippers 0.28 m
#: out, on the drawing -- and this tall, its head's top. ⚠ ITS SIGHTED
#: PLACE, NEVER ITS HEADING: a robot standing square to the counter beside
#: this one is narrower that way than round, so a refusal can come where
#: its arm would have passed it (#678's stage 1: 15 of 40 at 0.71-0.95 m)...
OTHER_BODY_M, OTHER_TOP_M = 0.28, 1.55
#: ...with this much room between it and every part of the arm, m.
OTHER_CLEAR_M = 0.05
#: The way drawn in: the arm's elbow bent this far, rad, before its shoulder
#: moves (its range ends at 2.10).
TUCK_ELBOW = 1.9


def arm_points(sm: SelfModel, side: str) -> tuple[np.ndarray, np.ndarray]:
  """The arm's solid parts as points (x, y, z), stance frame, each with the
  radius round it: a capsule's axis at five points, a box's corners and its
  middle."""
  m, d = sm.m, sm.d
  pts, rad = [], []
  for part in ARM_PARTS:
    g = m.geom(f"{side}_{part}").id
    pos, rot, size = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
      pts += [pos + f * size[1] * rot[:, 2] for f in (-1.0, -0.5, 0.0, 0.5, 1.0)]
      rad += [size[0]] * 5
    else:
      corners = np.array(list(itertools.product((-1.0, 1.0), repeat=3))) * size
      pts += list(pos + corners @ rot.T) + [pos.copy()]
      rad += [0.0] * 9
  return np.array(pts), np.array(rad)


def room(sm: SelfModel, side: str, q0, ways, keep_out) -> float:
  """The least room, m, between any part of the arm and any robot of
  `keep_out` ((x, y) of its soles' middle, stance frame: `OTHER_BODY_M`
  round, `OTHER_TOP_M` tall) as the arm walks from `q0` through `ways` in
  joint space (as `dip` walks it), its start included; inf with none."""
  if not len(keep_out):
    return math.inf
  centres = np.asarray(keep_out, dtype=float).reshape(-1, 2)
  worst, prev = math.inf, np.asarray(q0, dtype=float)
  for w in [prev] + list(ways):
    w = np.asarray(w, dtype=float)
    n = max(1, math.ceil(float(np.abs(w - prev).max()) / HOME_SAMPLE_RAD))
    for k in range(1, n + 1):
      sm._set_arm(side, prev + (w - prev) * (k / n))
      p, r = arm_points(sm, side)
      under = p[:, 2] - r < OTHER_TOP_M
      if under.any():
        gap = np.hypot(p[under, 0, None] - centres[:, 0], p[under, 1, None] - centres[:, 1])
        worst = min(worst, float((gap - r[under, None]).min()) - OTHER_BODY_M)
    prev = w
  return worst


#: A WAY OUT FROM A HAND ALREADY OUT KEEPS OFF THE ROBOT'S OWN TRUNK (#722;
#: SimNotes, "A way out from a hand already out"): the arm's parts that meet
#: the trunk (`model.ARM_GEOMS`' pairs) keep this much room, m, from the trunk
#: above the waist (`UPPER_GEOMS`) all the way, on the robot's model of itself
#: -- or, begun nearer, go no nearer. ⚠ Unjudged, a gripper was driven into
#: the torso at 165 N and the head at 75 N; over the 11-15 wake's 53 runs
#: flown on ac2538e8, the 7 such ways that met the trunk (36-56 N) were judged
#: 0.9-3.3 cm through it, or 2 mm deeper than a gripper begun on it, and the 9
#: judged 0.28-2 cm clear met nothing.
OWN_CLEAR_M = 0.0
#: ...sampled every this much of its furthest joint's walk, rad: about 3 mm
#: at the grip, so a way may cut no more than half that between two samples.
OWN_SAMPLE_RAD = 0.005
#: ...and read no further off than this, m (`mj_geomDistance`'s `distmax`).
OWN_READ_M = 0.2
#: ...two readings of one depth may part by this, m: MuJoCo's box against a
#: box and `_box_box`'s agree to 0.07 mm over 596 poses through each other.
OWN_SLACK_M = 1e-4


def _box_box(m, d, a: int, b: int) -> float:
  """The signed distance between box geoms `a` and `b` as posed, m: apart,
  the least of each one's corners against the other box and of their edges
  against each other's; overlapping, minus their least overlap over the
  fifteen separating axes."""
  ca, cb = d.geom_xpos[a], d.geom_xpos[b]
  ra, rb = d.geom_xmat[a].reshape(3, 3), d.geom_xmat[b].reshape(3, 3)
  sa, sb = m.geom_size[a], m.geom_size[b]
  axes = [ra[:, i] for i in range(3)] + [rb[:, i] for i in range(3)]
  axes += [np.cross(ra[:, i], rb[:, j]) for i in range(3) for j in range(3)]
  overlap = math.inf
  for ax in axes:
    n = float(np.linalg.norm(ax))
    if n < 1e-9:
      continue
    ax = ax / n
    o = (float(np.abs(ra.T @ ax) @ sa) + float(np.abs(rb.T @ ax) @ sb)
         - abs(float((cb - ca) @ ax)))
    overlap = min(overlap, o)
  if overlap > 0.0:
    return -overlap
  signs = np.array(list(itertools.product((-1.0, 1.0), repeat=3)))

  def corners(c, r, s):
    return c + (signs * s) @ r.T

  def outside(p, c, r, s):
    return np.linalg.norm(np.maximum(np.abs((p - c) @ r) - s, 0.0), axis=1)

  pa, pb = corners(ca, ra, sa), corners(cb, rb, sb)
  best = min(float(outside(pa, cb, rb, sb).min()), float(outside(pb, ca, ra, sa).min()))
  # ...and every edge against every edge: corners one axis apart
  edges = [(i, j) for i in range(8) for j in range(8) if i < j and (signs[i] != signs[j]).sum() == 1]
  p0, p1 = pa[[i for i, _ in edges]], pa[[j for _, j in edges]]
  q0, q1 = pb[[i for i, _ in edges]], pb[[j for _, j in edges]]
  u, v = (p1 - p0)[:, None, :], (q1 - q0)[None, :, :]
  w = p0[:, None, :] - q0[None, :, :]
  aa, bb, cc = (u * u).sum(-1), (u * v).sum(-1), (v * v).sum(-1)
  dd, ee = (u * w).sum(-1), (v * w).sum(-1)
  den = aa * cc - bb * bb
  s = np.clip(np.where(den > 1e-12, (bb * ee - cc * dd) / np.where(den > 1e-12, den, 1.0), 0.0),
              0.0, 1.0)
  t = np.clip((bb * s + ee) / cc, 0.0, 1.0)
  s = np.clip((bb * t - dd) / aa, 0.0, 1.0)
  gap = np.linalg.norm(w + s[..., None] * u - t[..., None] * v, axis=-1)
  return min(best, float(gap.min()))


def apart(m, d, a: int, b: int) -> float:
  """How far apart geoms `a` and `b` are as posed, m, negative through each
  other (`mj_geomDistance`, read no further than `OWN_READ_M`). ⚠ MUJOCO
  3.10 READS TWO BOXES APART AS 0.0 AT SOME POSES (the gripper against the
  torso at 1.4 % of an arm's random poses, its from-to then a segment
  centimetres long): a box against a box that reads 0.0 is read again
  (`_box_box`). Over 4,000 random arm poses only a box against a box read
  so: the capsules', cylinders' and the sphere's readings each match their
  own from-to."""
  got = mujoco.mj_geomDistance(m, d, a, b, OWN_READ_M, None)
  box = mujoco.mjtGeom.mjGEOM_BOX
  if got == 0.0 and m.geom_type[a] == box and m.geom_type[b] == box:
    return min(OWN_READ_M, _box_box(m, d, a, b))
  return got


def own_rooms(sm: SelfModel, side: str, q0, ways) -> np.ndarray:
  """The least room, m, between each of the arm's parts that meet the trunk
  (`model.ARM_GEOMS`) and each of the trunk's above the waist (`sm.upper`:
  the torso and the head it wears, fixed to the shoulders, so a
  function of the arm's joints alone) -- a pair each, the arm's part by the
  trunk's -- as the arm walks from `q0` through `ways` in joint space, every
  joint arriving together (`Reach._joints`), its start included; negative
  through it."""
  m, d = sm.m, sm.d
  pairs = [(m.geom(f"{side}_{p}").id, m.geom(g).id) for p in hm.ARM_GEOMS for g in sm.upper]
  worst, prev = np.full(len(pairs), math.inf), np.asarray(q0, dtype=float)
  for w in [prev] + list(ways):
    w = np.asarray(w, dtype=float)
    n = max(1, math.ceil(float(np.abs(w - prev).max()) / OWN_SAMPLE_RAD))
    for k in range(1, n + 1):
      sm._set_arm(side, prev + (w - prev) * (k / n))
      worst = np.minimum(worst, [apart(m, d, a, b) for a, b in pairs])
    prev = w
  return worst


def own_room(sm: SelfModel, side: str, q0, ways) -> tuple[float, str]:
  """The least of `own_rooms`, m, and the trunk's part it comes nearest."""
  rooms = own_rooms(sm, side, q0, ways)
  i = int(np.argmin(rooms))
  return float(rooms[i]), sm.upper[i % len(sm.upper)]


#: The one model of itself a way is judged against its own trunk on
#: (`own_model`), a head's: posed by an arm's joints alone, so shared.
_OWN: dict[str, SelfModel] = {}


def own_model(head: str = "lidar") -> SelfModel:
  """The model of itself an arm is judged against its own trunk on
  (`own_rooms`): posed by that arm's joints alone, apart from the
  planner's, whose pose a judgment's callers go on reading -- one for every
  robot with `head` (`_OWN`)."""
  if head not in _OWN:
    _OWN[head] = SelfModel(hm.spec_for(head))
  return _OWN[head]


#: The one model of itself a hanging arm's draw-in is judged on (`draw_model`),
#: a head's.
_DRAW: dict[str, SelfModel] = {}


def draw_model(head: str = "lidar") -> SelfModel:
  """The model of itself a hanging arm's draw-in is judged on
  (`Reach._draw_clear`, #798): posed whole as the robot stands at each
  judgment, apart from the planner's and `own_model`'s, whose poses their
  callers go on reading -- one for every robot with `head` (`_DRAW`)."""
  if head not in _DRAW:
    _DRAW[head] = SelfModel(hm.spec_for(head))
  return _DRAW[head]


def in_trunk(side: str, *arms, head: str = "lidar") -> dict | None:
  """Where some arm of `arms` (each its six joints) lies within the
  robot's own trunk on its model of itself (#726; `own_rooms`, each pair of
  parts closer than `OWN_CLEAR_M`, less the `OWN_SLACK_M` two readings may
  part by): the deepest's part of the trunk ("torso", or "head" for the
  head and the LIDAR in it) and its room, m, negative through it, as #722's
  `own` says them; else None."""
  sm = own_model(head)
  worst = None
  for q in arms:
    rooms = own_rooms(sm, side, np.asarray(q, dtype=float), [])
    i = int(np.argmin(rooms))
    if rooms[i] < OWN_CLEAR_M - OWN_SLACK_M and (worst is None or rooms[i] < worst[1]):
      worst = (sm.upper[i % len(sm.upper)], float(rooms[i]))
  return None if worst is None else {"part": "torso" if worst[0] == "torso" else "head",
                                     "m": round(worst[1], 3)}


def _same_way(a, b) -> bool:
  return len(a) == len(b) and all(np.allclose(x, y) for x, y in zip(a, b))


def _tucked_way(side: str, q0, q1) -> list[np.ndarray]:
  """The way drawn in from `q0` to `q1` in joint space: its elbow bent to
  `TUCK_ELBOW` where it stands, its shoulder and wrist then to `q1`'s, the
  elbow held, then its elbow to `q1`'s."""
  e = hm.ARM.index("elbow")
  a, b = (np.asarray(q, dtype=float).copy() for q in (q0, q1))
  a[e] = b[e] = max(float(a[e]), TUCK_ELBOW)
  return [a, b, np.asarray(q1, dtype=float).copy()]


def _elbow_way(side: str, q0, q1) -> list[np.ndarray]:
  """The way home, from `q0` to `q1` in joint space, of a hand that let go of
  what it pulled (`Reach.gave`): its elbow bent to `TUCK_ELBOW` where the arm
  stands (bent further already, as it is), which draws the hand back toward its
  shoulder, then the side way (`_side_way`) from there."""
  e = hm.ARM.index("elbow")
  a = np.asarray(q0, dtype=float).copy()
  a[e] = max(float(a[e]), TUCK_ELBOW)
  return [a, *_side_way(side, a, q1)]


def _aside(side: str, q0, q1, out: bool) -> list[np.ndarray]:
  """The side way from `q0` to `q1`: home's (`_side_way`), or going `out`
  that walked back."""
  return _side_way(side, q1, q0)[::-1][1:] + [q1] if out else _side_way(side, q0, q1)


def _dips(sm: SelfModel, side: str, q0, at, ahead: float):
  """How far a way from `q0` dips under the lowest of the arm ahead of the
  robot's front (`ahead`) as it stands at `at`, over the work (`dip`): a
  function of the way, m. ⚠ None of it ahead works over nothing there, and
  every way dips 0: judged as if all under it were solid, a drawer pulled
  close took the side way, which swept a jaw into its face and pushed it 4
  cm back in."""
  sm._set_arm(side, at)
  p = outline(sm, side)
  there = p[p[:, 0] > ahead]
  if not len(there):
    return lambda w: 0.0
  low = float(there[:, 1].min())
  return lambda w: dip(sm, side, q0, w, low, ahead)


#: A PROCEDURE'S REACH JUDGES ITS POSTURE'S SWING (#747; `Reach._swing`,
#: `plan`'s `swing`; SimNotes, "A reach's posture swung into the counter"):
#: the body walked from where it reads itself to the plan's posture while its
#: arm walks out its way to the pre-grasp, on the commands' own clocks
#: (`swing_clock`), sampled this often, s...
SWING_DT = 0.05
#: ...no part of either arm passing further than this, m, into what its depth
#: camera saw at a face where its arms swing (`mission.ArmsMemory`, a voxel's
#: middle), negative: through it -- walked in, the camera places a counter's
#: face 4-7 mm nearer than it stands -- or, begun further in, no further than
#: it began less this, m (#722's form). MEASURED over 800 reaches walked in to
#: the storeroom's counter (#747's census): the 26 left-hand plans that fell
#: carried a part 1.6-3.4 cm into the face as the robot's model of itself has
#: it; of the 393 right-hand ones that pressed nothing, 7 came 0.05-0.46 cm
#: in -- their whole search took a 0.8 rad bow with the waist turned 60 deg
#: -- and kept 1 cm off, 99 would have been passed over.
SWING_CLEAR_M = -0.005
SWING_SLACK_M = 0.005
#: ...but what lies within this of its goal across, m, and from this under it
#: up: what it reaches for and what that stands on -- a cube on its board
#: 2.4 cm under the robots' own goals, met by every hand that came to it.
SWING_WORK_M, SWING_WORK_UNDER_M = 0.15, 0.10
#: ...for no longer than this, s -- a posture and a way out are done in a
#: few -- and one whose commands have not arrived by then is judged where
#: they end, as well.
SWING_MOST_S = 10.0
#: The arm's command is judged this far behind the waist's and the posture's,
#: s: walking out it lags its command (Y6: 0.41 rad out where its command was
#: 0.64 at 0.64 s), the waist's drive its own by a few hundredths -- judged
#: on time, two waist turns the model kept clear pressed the face.
SWING_ARM_LAG_S = 0.2


def swing_clock(shown, posture, waist, waist_speed, q0, ways, tick: float,
                every: float = SWING_DT, lag: float = 0.0) -> list[tuple]:
  """A reach's commands as its arm sets off (#747), every `every` s until each
  has arrived (or `SWING_MOST_S`, and then where they end), its own loop's
  `tick` apart: the posture the standing policy
  is shown walked from `shown` (height, pitch) to `posture`'s at
  `HEIGHT_RATE` and `PITCH_RATE` (`StandDriver.step`), the waist's command
  from `waist` at `waist_speed` on `turned`, and the arm's from `q0` through
  `ways` at `JOINT_RATE` (`Reach._joints`: a tick each target it reaches),
  `lag` s behind the others. [(t, height, pitch, waist, arm)]."""
  from pluggybot.humanoid.policy import HEIGHT_RATE, PITCH_RATE
  h, p = (float(v) for v in shown)
  h1, p1, w1 = (float(v) for v in posture)
  w, ws = float(waist), float(waist_speed)
  q = np.asarray(q0, dtype=float).copy()
  todo = [np.asarray(x, dtype=float) for x in ways]
  out = [(0.0, h, p, w, q.copy())]
  per = max(1, round(every / tick))
  for k in range(1, int(SWING_MOST_S / tick) + 1):
    h = h1 if abs(h1 - h) <= HEIGHT_RATE * tick else h + math.copysign(HEIGHT_RATE * tick, h1 - h)
    p = p1 if abs(p1 - p) <= PITCH_RATE * tick else p + math.copysign(PITCH_RATE * tick, p1 - p)
    w, ws = _turned1(w, ws, w1, tick)
    if todo and k * tick > lag + 1e-9:
      gap = todo[0] - q
      worst = float(np.abs(gap).max())
      if worst <= JOINT_RATE * tick:
        q = todo.pop(0).copy()
      else:
        q = q + gap * (JOINT_RATE * tick / worst)
    arrived = h == h1 and p == p1 and w == w1 and not ws and not todo
    if k % per == 0 or arrived:
      out.append((k * tick, h, p, w, q.copy()))
    if arrived:
      return out
  # ...not arrived by the bound: where its commands end, judged too
  out.append((SWING_MOST_S, h1, p1, w1, (todo[-1] if todo else q).copy()))
  return out


def _turned1(at: float, speed: float, goal: float, dt: float) -> tuple[float, float]:
  """`turned` for one joint, in floats: the same arithmetic, a swing's
  hundreds of ticks without an array's cost each."""
  to_go = goal - at
  brake = WAIST_ACCEL * dt * (math.sqrt(0.25 + 2.0 * abs(to_go) / (WAIST_ACCEL * dt * dt)) - 0.5)
  want = math.copysign(min(brake, WAIST_RATE), to_go) if to_go else 0.0
  speed = speed + min(max(want - speed, -WAIST_ACCEL * dt), WAIST_ACCEL * dt)
  step = speed * dt
  there = ((step != 0.0 and to_go != 0.0 and (step > 0.0) == (to_go > 0.0)
            and abs(step) >= abs(to_go)) or (abs(to_go) < 1e-9 and abs(speed) <= WAIST_ACCEL * dt))
  return (goal, 0.0) if there else (at + step, speed)


#: The one model of itself a swing is posed on (`swing_model`), a head's.
_SWING: dict[str, SelfModel] = {}


def swing_model(head: str = "lidar") -> SelfModel:
  """The model of itself a reach's swing is posed on, sample by sample
  (`Reach._swing`): apart from the planner's, whose statues a plan goes on
  reading -- one for every robot with `head` (`_SWING`)."""
  if head not in _SWING:
    _SWING[head] = SelfModel(hm.spec_for(head))
  return _SWING[head]


def _slerp(a: np.ndarray, b: np.ndarray, f: float) -> np.ndarray:
  dot = float(a @ b)
  if dot < 0.0:
    b, dot = -b, -dot
  if dot > 0.9999:
    q = a + (b - a) * f
    return q / np.linalg.norm(q)
  th = math.acos(dot)
  return (math.sin((1.0 - f) * th) * a + math.sin(f * th) * b) / math.sin(th)


def _progress(x: float, x0: float, x1: float) -> float | None:
  return None if abs(x1 - x0) < 1e-9 else min(max((x - x0) / (x1 - x0), 0.0), 1.0)


def swing_parts(sm: SelfModel, sides) -> list[tuple]:
  """Each arm's solid parts as posed (`ARM_PARTS`): (side, part, capsule,
  centre, its frame, half-sizes)."""
  m, d = sm.m, sm.d
  ids = getattr(sm, "swing_ids", None)
  if ids is None:
    ids = sm.swing_ids = {s: [(p, m.geom(f"{s}_{p}").id) for p in ARM_PARTS] for s in hm.SIDES}
  out = []
  for side in sides:
    for part, g in ids[side]:
      out.append((side, part, m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE,
                  d.geom_xpos[g].copy(), d.geom_xmat[g].reshape(3, 3).copy(),
                  m.geom_size[g].copy()))
  return out


def part_reach(part: tuple) -> float:
  """How far from its centre a part of `swing_parts` reaches, m: a capsule
  its half-length and its radius (its `geom_size` is [radius, half-length],
  so their norm leaves 2.7 cm of a forearm's rounded ends unread), a box its
  corner."""
  _, _, capsule, _, _, size = part
  return float(size[0] + size[1]) if capsule else float(np.linalg.norm(size))


def part_gap(points: np.ndarray, part: tuple) -> np.ndarray:
  """How far each of `points` (n, 3) is outside a part of `swing_parts`, m:
  from a capsule's axis less its radius, from a box's faces; negative
  inside."""
  _, _, capsule, c, rot, size = part
  rel = points - c
  if capsule:
    u = rot[:, 2]
    t = np.clip(rel @ u, -size[1], size[1])
    return np.linalg.norm(rel - t[:, None] * u, axis=1) - size[0]
  # ...a box's signed: inside, how far in from its nearest face
  q = np.abs(rel @ rot) - size
  return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0)


#: A PROCEDURE'S POSTURE JUDGES ITS TRUNK (#763, #736's call 6; `Reach._trunk`;
#: SimNotes, "A reach's bow under a shelf's board"): the trunk above the waist
#: (`UPPER_GEOMS`: the torso, the head's parts and the LIDAR) walked on the
#: commands' clocks into the posture and back up from it to the stand, no part
#: nearer than this, m, to what its depth camera saw since its feet last moved,
#: tops kept (`HumanoidMission.trunk_seen`) -- or, begun nearer as the body
#: stands, no nearer than it began less `SWING_SLACK_M`. A shelf's deepest
#: bows put the head under the board above the hands, and the next change of
#: posture jammed it there: 5 of the shop shelf's 7 falls traced, the head on
#: the board at 65-514 N. MEASURED in a shadow census (the shop shelf's 384
#: dev flights, 312 upper set-downs): at 0 every one of the five falls'
#: entries is passed over; at #747's -0.005 the fallback reach into the
#: deepest bow in A10's k228 (its walk up 3 mm in) is taken, and the rise out
#: of it jams.
#: ⚠ The live trunk goes deeper than the statue's walk: a press's bow whose
#: walk up kept 0.6 mm off the board pressed the head on it at 457 N.
TRUNK_CLEAR_M = 0.0
#: The trunk's parts as posed (`trunk_parts`): (name, kind, centre, frame,
#: half-sizes); a kind's own signed distance (`trunk_gap`).
_KINDS = {mujoco.mjtGeom.mjGEOM_BOX: "box", mujoco.mjtGeom.mjGEOM_CYLINDER: "cylinder",
          mujoco.mjtGeom.mjGEOM_SPHERE: "sphere", mujoco.mjtGeom.mjGEOM_CAPSULE: "capsule"}


def trunk_parts(sm: SelfModel) -> list[tuple]:
  """The trunk above the waist as posed (`UPPER_GEOMS`): (name, kind, centre,
  frame, half-sizes)."""
  m, d = sm.m, sm.d
  ids = getattr(sm, "trunk_ids", None)
  if ids is None:
    ids = sm.trunk_ids = [(n, m.geom(n).id) for n in sm.upper]
  return [(n, _KINDS[int(m.geom_type[g])], d.geom_xpos[g].copy(),
           d.geom_xmat[g].reshape(3, 3).copy(), m.geom_size[g].copy()) for n, g in ids]


def trunk_reach(part: tuple) -> float:
  """How far from its centre a trunk part reaches, m: a box its corner, a
  cylinder its rim's edge, a sphere its radius, a capsule its tip."""
  _, kind, _, _, size = part
  if kind == "box":
    return float(np.linalg.norm(size))
  if kind == "cylinder":
    return float(math.hypot(size[0], size[1]))
  if kind == "sphere":
    return float(size[0])
  return float(size[0] + size[1])


def trunk_gap(points: np.ndarray, part: tuple) -> np.ndarray:
  """How far each of `points` (n, 3) is outside a trunk part, m, negative
  inside: a box's faces, a cylinder's side and ends (radius `size[0]`, half
  its height `size[1]`, along its frame's z), a sphere's surface, a capsule's
  axis less its radius."""
  _, kind, c, rot, size = part
  rel = (points - c) @ rot
  if kind == "box":
    q = np.abs(rel) - size
    return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0)
  if kind == "sphere":
    return np.linalg.norm(rel, axis=1) - size[0]
  if kind == "capsule":
    t = np.clip(rel[:, 2], -size[1], size[1])
    return np.linalg.norm(rel - t[:, None] * np.array([0.0, 0.0, 1.0]), axis=1) - size[0]
  side = np.hypot(rel[:, 0], rel[:, 1]) - size[0]
  end = np.abs(rel[:, 2]) - size[1]
  return np.hypot(np.maximum(side, 0.0), np.maximum(end, 0.0)) + np.minimum(np.maximum(side, end), 0.0)


#: The one model of itself a trunk's walk is posed on (`trunk_model`), a head's.
_TRUNK: dict[str, SelfModel] = {}


def trunk_model(head: str = "lidar") -> SelfModel:
  """The model of itself a posture's trunk is walked on (`Reach._trunk`):
  its own, with statues of its own -- never the planner's, whose kept
  statues and pose a later plan reads, nor `swing_model`'s -- one for every
  robot with `head` (`_TRUNK`)."""
  if head not in _TRUNK:
    _TRUNK[head] = SelfModel(hm.spec_for(head))
  return _TRUNK[head]


def _past_bound(posture, deepest: tuple | None) -> bool:
  """Whether a posture search bounded at `deepest` (a pull's, #795: the pitch
  and the turn of the posture asked, rad, as asked) passes over `posture`:
  bowed deeper than that pitch AND turned other than toward square from that
  turn -- further round, or past square to the other side -- each beyond its
  own tolerance (`POSTURE_TOL`)."""
  if deepest is None or float(posture[1]) <= float(deepest[0]) + POSTURE_TOL[1] + 1e-9:
    return False
  turn, asked, tol = float(posture[2]), float(deepest[1]), POSTURE_TOL[2] + 1e-9
  return not min(0.0, asked) - tol <= turn <= max(0.0, asked) + tol


def _too_far(posture, near_to: tuple | None) -> bool:
  """Whether a walk's lift leaves `posture` out: one that stands lower than
  `near_to`, the posture asked as the lift began, bows deeper, or turns further
  from square -- further round, or past square to the other side -- by more
  than `LIFT_NEAR`, each beyond its own tolerance (`POSTURE_TOL`). Standing
  higher, straighter or squarer never leaves one out, however far; with none
  given, none is."""
  if near_to is None:
    return False
  lower, deeper, further = (most + tol + 1e-9 for most, tol in zip(LIFT_NEAR, POSTURE_TOL))
  (height, pitch, turn), (height0, pitch0, turn0) = ([float(v) for v in p] for p in (posture, near_to))
  return (height0 - height > lower or pitch - pitch0 > deeper
          or not min(0.0, turn0) - further <= turn <= max(0.0, turn0) + further)


#: A two-jaw grip turned half a turn round its fingers, the same grip (#493).
HALF_TURN = np.diag([-1.0, -1.0, 1.0])
#: What `Reach.halves` counts of it (#837), a procedure's moves alone: an empty
#: hand's reach that took it; a holding hand's reach that kept it; one that
#: turned back to the grip asked where the kept one did not go (a `move_hand`'s
#: too); a `move_hand` that kept it; and a holding hand's reach that swapped its
#: own grip for it. ⚠ `fellBack` and `swapped` turn what it holds over: no arm
#: does either any more, both read 0, and the refusals are counted apart -- a
#: swap where the other grip alone had a plan, and a kept turn that did not go
#: (`reach`'s and `move_hand`'s). And every answer of a holding hand's that
#: leaves its other grip out: a refused reach whose reason would have been that
#: grip's (`reasonKept`), and a question what a reach would do, `clear_way` or
#: `plans` (`askedKept`). ⚠ With all four at 0 no answer was changed, a path's
#: reach apart: a hand's that keeps a half turn goes half round, counted `kept`
#: alone (no verb asks one). The other way round, a count can stand for no
#: change: `turnBackRefused` and `askedKept` for a hand that keeps a half turn,
#: asked a way that grip does not go, whose grip asked would not have gone
#: either (looked at, it would cost another posture search); and any where the
#: robot's own trunk stopped the grip asked and the other's way out too. With
#: `refuse` off, `reasonKept` can count a move refused that went without the rule.
HALVES = ("picked", "kept", "fellBack", "moved", "swapped", "swapRefused", "turnBackRefused",
          "reasonKept", "askedKept")
#: At most this many of the ways home the posture going home picked otherwise are kept
#: (`Reach.homes_turned`), the newest; past it, only counted.
TURNED_KEPT = 100


def _half_round(goal: HandGoal) -> HandGoal:
  return HandGoal(np.asarray(goal.pos, dtype=float),
                  np.asarray(goal.rot, dtype=float) @ HALF_TURN, goal.stiffness)


class Reach:
  """The arms and grippers of one body beside its standing policy (module
  docstring). A hand's PHASE: `rest` (hanging), `move` (joint space to the
  pre-grasp, the posture walking to its plan), `approach` (a straight line
  in), `hold`, `pull` (the goal moved while holding), `blocked` (stopped on
  its way, `BLOCKED_M`), `carry` (a hand that is out carried on, `carry`),
  `joints` (an arm walked joint by joint, `set_joints`), `retreat` (a
  straight line out), `home` (joint space home, its own way: `way_home`) --
  or, a hand a walk carries (`carry_q`), to its carry pose -- and `carried`
  (held there, #682)."""

  #: Which head it was built with (#837; `model.head_of`), its models of
  #: itself that head's: the LIDAR head's unless its world says otherwise.
  head_kind = "lidar"

  def __init__(self, model, data, stand: StandDriver, prefix: str = "",
               key: str = "humanoid"):
    self.m, self.d, self.stand = model, data, stand
    self.head_kind = hm.head_of(model, prefix)
    self.self_model = SelfModel(hm.spec_for(self.head_kind))
    self.arms = {s: Arm(model, data, s, prefix) for s in hm.SIDES}
    self.grippers = {s: Gripper(model, data, s, prefix, key) for s in hm.SIDES}
    #: The waist, turned to the posture's angle (`posture`'s last), its
    #: command ramped there (`WAIST_RATE`).
    self.waist = Waist(model, data, prefix)
    self.waist_cmd = np.zeros(len(hm.WAIST))
    self.waist_speed = np.zeros(len(hm.WAIST))
    #: Whether each hand is closed on what a procedure's pull pulled, that
    #: pull on or over and the hand held where it left it (`_take_pace`);
    #: the share of their rates the body's ramps go at (`ROOM_LOW_M`); and
    #: where its centre of mass stood over the last `ROOM_OVER_S`.
    self.tied = {s: False for s in hm.SIDES}
    self.pace = 1.0
    self._com_was: list[np.ndarray] = []
    #: Whether the ramps stand still for a trunk something holds down
    #: (`TRUNK_HELD_RAD`), and for how long they have in this rise, s; who is
    #: told of each time, else None, and that time's record (`_tell_held`):
    #: evidence, read by nothing that steers.
    self.trunk_held = False
    self._held_down = 0.0
    self.on_trunk_held = None
    self._held_told: dict | None = None
    #: Who is told of each empty hand's move ended at the toes
    #: (`TOES_ROOM_M`), else None: evidence, read by nothing that steers.
    self.on_toe_stop = None
    #: ...and of each rise given up under one for want of that room
    #: (`RISE_ROOM_M`, `_stop_rise`), else None: evidence alike.
    self.on_rise_stop = None
    #: ...and of each posture a move's look found and did not take, above the one
    #: asked for its end (`_back_up`), else None: evidence alike.
    self.on_replan_refused = None
    #: ...and of each posture a move's ask found and did not take, the arm unable to
    #: follow the body there (`_led`), else None: evidence alike.
    self.on_posture_led = None
    #: Who is told of each run of ticks an arm that is out was solved again in
    #: (`_follow`), else None, and each hand's last: evidence, read by nothing
    #: that steers.
    self.on_solve_again = None
    self._again: dict[str, dict | None] = {s: None for s in hm.SIDES}
    #: By side, how long an arm that keeps no hand at work has pushed the way
    #: the trunk goes, running, s (`TRUNK_PRESS_N`); the posture asked, where a
    #: press ended it, or its own toes under a hand's move (`_stay_short`), and
    #: the body is held where it had got to, else None; and whether no press may
    #: end the one asked: a walk's stand, set beside the ask
    #: (`HumanoidMission._walk_stand`). Any other posture asked clears both.
    self._trunk_push = {s: 0.0 for s in hm.SIDES}
    self.press_ended: tuple | None = None
    self.posture_must = False
    #: ...and who is told of each posture ended so, else None: evidence, read
    #: by nothing that steers.
    self.on_press_stop = None
    #: ...and of each hand eased as its reach arrived (`ARRIVED_EASE_N`).
    self.on_arrival_eased = None
    stand_q = hm.stand_qpos()
    self.rest = {s: np.array([stand_q.get(f"{s}_{j}", 0.0) for j in hm.ARM])
                 for s in hm.SIDES}
    self.phase = {s: "rest" for s in hm.SIDES}
    #: Each hand's goal, the pose its command is at on its line, the joint
    #: target its arm walks to in joint space, and what it last commanded.
    self.goal: dict[str, HandGoal | None] = {s: None for s in hm.SIDES}
    self.cmd: dict[str, HandGoal | None] = {s: None for s in hm.SIDES}
    self.q_to = {s: self.rest[s].copy() for s in hm.SIDES}
    self.q_cmd = {s: self.rest[s].copy() for s in hm.SIDES}
    #: Each arm's way home still to walk after `q_to` (`way_home`), and its
    #: way out (`way_out`); and every joint as its driver last read it
    #: (`home`), unread at first.
    self.homes: dict[str, list] = {s: [] for s in hm.SIDES}
    self.outs: dict[str, list] = {s: [] for s in hm.SIDES}
    self.sensed = np.full(len(hm.JOINT_NAMES), np.nan)
    #: How far the last solve left the model's grip off its command, m, and
    #: whether the reach's plan had slack (`plan`).
    self.miss = {s: 0.0 for s in hm.SIDES}
    self.slack = {s: True for s in hm.SIDES}
    #: How long each hand has been out of reach or pushing (`BLOCKED_S`).
    self._off = {s: 0.0 for s in hm.SIDES}
    #: ...and what stopped each hand's last reach on its way (`blocked`), by
    #: the rule that did (#743): `by` "pushed" (on its way in, its force past
    #: `BLOCKED_N`; `n` the hardest it read, N), "reach" (on its way in, its own
    #: solve past `BLOCKED_M` off its command), "caught" (on its way out,
    #: `_struck`) or "pressed" (on its way out, `_dragged`, `_full_out`); None where none
    #: stopped it so. Words alone read it.
    self.stopped: dict[str, dict | None] = {s: None for s in hm.SIDES}
    #: ...and whether each hand is held where a push stopped it (`stopped`
    #: "pushed") -- a refused call and a shut's `ease` leave it so, every call
    #: that sends the arm takes it (`_sent`), and a way out from such a hand
    #: stopped on its way (`halt`: caught, "pressed", a stop condition) gives
    #: it back -- and whether the way out or back-out under way began from one
    #: (#821, `_dragged`); and how long that move has dragged on what the
    #: hand pushed, running (`HOME_TIP_S`).
    self.push_stopped = {s: False for s in hm.SIDES}
    self.from_push = {s: False for s in hm.SIDES}
    #: ...and whether a TOUCH ended each hand's last move: a reach that a push
    #: stopped on its way in, or that caught or pressed on its way out
    #: (`stopped`), a procedure's carry that read a load and got no further
    #: (`_end`), or a way home that something held (`_held_home`). Every call that
    #: sends the arm on takes it (`_sent`) but its way home (`retreat`), which reads
    #: it (`_turning_home`) and, over, ends it. ⚠ Never a pull's end: it is asked to
    #: press.
    self.touched = {s: False for s in hm.SIDES}
    self._drag = {s: 0.0 for s in hm.SIDES}
    #: ...and how long a full hand's way out has read past the same line,
    #: running (`FULL_TIP_S`, `_full_out`).
    self._full = {s: 0.0 for s in hm.SIDES}
    #: ...and whether each hand is out with no line in behind it: an empty hand
    #: a `reach` sent out from rest, until its line in begins (`approach`).
    #: Stopped on its way (`halt`), it goes home from where its joints are
    #: (`retreat`, `_home_from`): it never came in along its fingers. A second
    #: reach from there, a refused call and a shut's `ease` leave it so; every
    #: other call that sends the arm takes it (`_sent`), and so does its
    #: gripper once it holds something (`_update`).
    self.lineless = {s: False for s in hm.SIDES}
    #: ...and whether each hand's last move was a procedure's pull, begun with
    #: its gripper closed on something, in which the hand gave across its way
    #: (`pull`'s `give`: how a lid, a door or a drawer is moved). Let go of that,
    #: it goes home elbow first (`_judged`, `_elbow_way`). Set as the pull is
    #: sent; taken by every call that sends the arm elsewhere (`_sent`) -- its
    #: line out on its way home leaves it (`retreat`) -- and as that way home is
    #: chosen (`_go_home`).
    self.gave = {s: False for s in hm.SIDES}
    #: How long each hand's command has been at its place with the hand far
    #: off it (`FAR_M`), s; None where no procedure's reach is on its way in.
    self.far_for: dict[str, float | None] = {s: None for s in hm.SIDES}
    #: ...and of that time's ticks, how many read a load, on how many the
    #: arm's solve missed the place, how many in all, and the hardest load, N.
    self._far_run = {s: (0, 0, 0, 0.0) for s in hm.SIDES}
    #: ...and of the run of ticks behind a stop on its way in (`_off`), how
    #: many pushed, how many in all, and the hardest push read, N: the push
    #: is said where it held at least half the run (#743's review: judged on
    #: the stop's tick alone, a push's last dip or a lone spike named the
    #: other cause).
    self._pushes = {s: (0, 0, 0.0) for s in hm.SIDES}
    #: ...and how long its way out's reading has tipped the body past the
    #: line, running (`OUT_TIP_S`).
    self._tip = {s: 0.0 for s in hm.SIDES}
    #: ...and how long its way home's reading has tipped the body away from
    #: the hand, or back, past its line, running (`HOME_TIP_S`).
    self._shove = {s: 0.0 for s in hm.SIDES}
    #: ...and how long its way home's drivers have read the arm past
    #: `STALL_RAD` behind its command, running (`STALL_S`).
    self._stall = {s: 0.0 for s in hm.SIDES}
    #: ...and how long the trunk has tipped back past `TIP_BACK_RAD` off the
    #: posture its legs hold while its way home runs, running (`TIP_BACK_S`).
    self._back = {s: 0.0 for s in hm.SIDES}
    self.every = max(1, round(EVERY_S / model.opt.timestep))
    self.steps = 0
    #: The posture the plan wants -- the pelvis's height off the stand's,
    #: the trunk's pitch, the waist's yaw -- and the trim on what the
    #: standing policy is asked (`TRIM_RATE`), its height and pitch.
    self.posture = np.zeros(2 + len(hm.WAIST))
    self.trim = np.zeros(2)
    self.tau = np.zeros(len(hm.JOINT_NAMES))
    self.qd = np.zeros(len(hm.JOINT_NAMES))
    #: The body's own motion as its senses have it, taken into its hands'
    #: force (`arms.Motion`, #631).
    self.motion = Motion(self.every, model.opt.timestep)
    #: The arm joints' and the waist's friction as calibrated and stored (`friction.FILE`),
    #: taken off the drivers' torques where a joint turns; and what every
    #: joint's may hold still (`friction.still`), which the whole body's
    #: reading weighs it by.
    self.friction = friction.load()
    sm = self.self_model
    self.still = friction.still(self.friction, sm.m.dof_frictionloss[sm.vadr])
    #: Whether the standing policy has the legs, both soles down: the body's
    #: owner says, every step (`HumanoidMission`); the whole body's reading
    #: assumes it, so until it is said the arm's alone is read.
    self.standing = False
    #: ...and whether the walking policy has them for a procedure's `step`
    #: (the body's owner says, every step: `HumanoidMission.stepping`), the
    #: one walk a push at rest is read in (`_pushed_at_rest`, #798's (b')):
    #: walked across a room a hanging hand brushes what it passes (the tours'
    #: walk to the restaurant's table 0 brushed dining table 3 at 43-77 N, and
    #: drawn in there 2 of 3 served lays were lost); a step at the work is
    #: where #798's drag began (C2's three falls, each inside `step`).
    self.stepping = False
    #: The force each hand pushes with, N, stance frame: the whole body's
    #: reading for a hand at work, standing, else its arm's (`FELT_PHASES`)
    #: -- and its arm's alone, whichever is read.
    self.force = {s: np.zeros(3) for s in hm.SIDES}
    self.arm_force = {s: np.zeros(3) for s in hm.SIDES}
    #: ...whether each hand's `force` this command is the whole body's balance,
    #: closed: where it is not, the arm's alone, which takes the body as still,
    #: stands -- and a carry's rule reads no load there (#699; `carry`, `_held`).
    #: Not kept: read afresh each command before anything reads it, and no hand
    #: that holds nothing is out across a save (`Body.working`).
    self.closed = {s: False for s in hm.SIDES}
    #: ...and what the robot reads of it (`HELD_PHASES`, #631).
    self.sensed_force = {s: np.zeros(3) for s in hm.SIDES}
    #: Where each grip was by its senses at the last command, stance frame
    #: (`_update`): what a stop condition reads (#554), so that reading it
    #: draws nothing more on the drivers' noise; None before the first.
    self.sensed_grip: dict[str, np.ndarray | None] = {s: None for s in hm.SIDES}
    #: What came away in each hand (`HumanoidMission._came_away`): the height
    #: its gripper shut at, m, by its senses, stance frame; and whether a
    #: procedure's own pull has raised it since (`_told_raised`). Both gone the
    #: moment its gripper no longer reads held (`_grips_held`).
    self.shut_at: dict[str, float | None] = {s: None for s in hm.SIDES}
    self.raised = {s: False for s in hm.SIDES}
    #: ...and the size of the force on it as it is pulled, N, each command of
    #: its last `MEAN_S`, None on one whose balance did not close (`closed`).
    #: Not kept: a restart ends the walk whose lift reads it.
    self._pull_sizes: dict[str, list] = {s: [] for s in hm.SIDES}
    #: How fast each hand's command goes along its line, m/s; a carry's
    #: state; and how its last carry ended (`report`).
    self.speed = {s: HAND_SPEED for s in hm.SIDES}
    self.pulls: dict[str, dict | None] = {s: None for s in hm.SIDES}
    self.report: dict[str, dict | None] = {s: None for s in hm.SIDES}
    #: Each reach's looks (`_look`, #627): the postures it may take, those it
    #: has left, how often it has looked, and whether its hand waits at its
    #: pre-grasp while its body takes the posture a look chose.
    self.allowed: dict[str, list] = {s: [] for s in hm.SIDES}
    self.left: dict[str, list] = {s: [] for s in hm.SIDES}
    self.looks = {s: 0 for s in hm.SIDES}
    self.looking = {s: False for s in hm.SIDES}
    self._planner: SelfModel | None = None
    #: The other robots' bodies a hand's way keeps off (#678): each one's
    #: soles' middle (x, y), stance frame, as the body's look placed them
    #: as it began a reach, a withdraw or a walk's hand-over, and none once
    #: it is over (`HumanoidMission.keep_out`); and, by side, how the last
    #: way judged against them was refused (`_kept_off`), else None.
    self.keep_out: list = []
    self.kept: dict[str, dict | None] = {s: None for s in hm.SIDES}
    #: ...and, by side, how near the robot's own trunk the last way out
    #: judged against it came where none kept clear (`_own_kept`, #722): of
    #: the ways tried, the least near's part of the trunk (`part`, torso or
    #: head) and its least room, m (`m`); else None.
    self.own: dict[str, dict | None] = {s: None for s in hm.SIDES}
    #: What its depth camera saw where its arms swing, its stance frame
    #: (`HumanoidMission.arms_seen`): set by the body as a procedure's reach
    #: is planned, else None -- and, by side, what the last such reach's
    #: posture would have swung an arm into where every plan would (#747,
    #: `_swing`), else None.
    self.seen: np.ndarray | None = None
    self.swung: dict[str, dict | None] = {s: None for s in hm.SIDES}
    #: What its depth camera saw since its feet last moved, tops kept, its
    #: stance frame (`HumanoidMission.trunk_seen`), a callable the body sets
    #: -- read as a procedure's posture is judged for its trunk (#763,
    #: `_trunk`); None where no body set one. And, by side, what the last such
    #: move's trunk would have met where every posture that reaches would
    #: (`_trunk`'s answer), else None.
    self.trunk_view = None
    self.trunked: dict[str, dict | None] = {s: None for s in hm.SIDES}
    #: By side, the posture a walk's lift's last search would have taken were
    #: it not too far (`near_to`, `_too_far`), else None; and who is told of each
    #: lift's first (`_far_said`), else None: evidence, read by nothing that
    #: steers.
    self.too_far: dict[str, tuple | None] = {s: None for s in hm.SIDES}
    self.on_too_far = None
    #: ...and the statues its trunk's walks are posed with (`_trunk`): this
    #: robot's own, set on the one shared model as `_swing` sets the planner's
    #: -- never the planner's, whose kept statues a later plan's fit starts from.
    self._trunk_statues: dict = {}
    #: ...and, by side, what a procedure's reach under way was planned
    #: against, which its look judges a posture's swing against too (`_look`);
    #: None for the loop's own.
    self.seen_at: dict[str, np.ndarray | None] = {s: None for s in hm.SIDES}
    #: ...and what a swing is judged against, kept for the set it was built
    #: on and the goal (`_seen_tree`): the set itself, held, never its id.
    self._tree_seen, self._tree_key, self._tree = None, None, (None, None)
    #: ...and, by side, the way home the last judgment found clear and the
    #: arm it began from (`home_clear`): the way `_go_home` then takes -- with
    #: whether the posture was judged to go home beside it (`_posture_goes_too`)
    #: and what the judgment tells (`turned`).
    self.judged_home: dict[str, tuple | None] = {s: None for s in hm.SIDES}
    #: By side, the carry pose a walk's hand-over takes that arm to and
    #: holds it at (#682, `carry_pose`) -- where its way home ends -- else
    #: None: home is its rest. A new reach, a joint moved by hand and a
    #: let-go end it (`drop_carry`).
    self.carry_q: dict[str, np.ndarray | None] = {s: None for s in hm.SIDES}
    #: By side, the other hand whose grip kept the body in its posture as
    #: this hand's last reach, carry or pull was asked (#719's option 2), else
    #: None (`Body.posture_kept_by`).
    self.kept_by: dict[str, str | None] = {s: None for s in hm.SIDES}
    #: By side, whether its hand took its grip half a turn round from the one a
    #: procedure's reach asked (`_planned`, #493), its turn still that reach's
    #: (`reach`, `carry`): what it holds is then held half a turn round too.
    self.half = {s: False for s in hm.SIDES}
    #: ...and how often that came up, a record that decides nothing (`HALVES`).
    self.halves = dict.fromkeys(HALVES, 0)
    #: ...and of the ways out of a hand that held something, a record too
    #: (`Body.full_outs`): how many, the most one that was not stopped read, N m
    #: (`now`: by side, what the last one has read, folded in as the arm is next
    #: sent), and each stop.
    self.full_outs: dict = {"ways": 0, "mostNm": 0.0, "stops": [],
                            "now": {s: None for s in hm.SIDES}}
    #: The ways home an arm went (`_go_home`) that were judged with the posture
    #: going home (`_turning_home`), a record that decides nothing: how many
    #: (`read`), how many of them went another way than judged on the body
    #: held still (`changed`), and each the body going home picked otherwise,
    #: taken or not, the newest `TURNED_KEPT` (`_mark_turned`).
    self.homes_turned: dict = {"read": 0, "changed": 0, "ways": []}
    #: ...and, by side, what the last way home judged so tells, else None.
    self.turned: dict[str, dict | None] = {s: None for s in hm.SIDES}
    #: ...and whether the way that arm is on was that judgment's, for a body
    #: coming up beside it: judged again where that rise is ended (`_home_again`).
    self.rise_home = {s: False for s in hm.SIDES}
    #: Whether the stand waits for an arm on its way home (`_go_home`, #693):
    #: asked once every arm is home or carried (`_update`).
    self.stand_home = False
    #: By side, whether its way home is still to be read home by its drivers
    #: (`_go_home`), how long they have read it held at its rest, s, and how
    #: often it has been lifted since its way home began (`HELD_S`, `LIFTS`).
    self.homing = {s: False for s in hm.SIDES}
    self.held_for = {s: 0.0 for s in hm.SIDES}
    self.lifted = {s: 0 for s in hm.SIDES}
    #: By side, the rest a hanging arm that read a push was drawn in to (#798,
    #: `_draw_in`), else None: its rest while it stays there (`rest_of`), left
    #: as the arm next goes out. And how long its reading has passed
    #: `PRESS_REST_N` at rest, running, s; and how long its drivers have not
    #: read it drawn in since its command arrived, s (`_drawn_there`), -1 once
    #: they have or it was left where they read it.
    self.drawn: dict[str, np.ndarray | None] = {s: None for s in hm.SIDES}
    self._rest_push = {s: 0.0 for s in hm.SIDES}
    self._draw_wait = {s: -1.0 for s in hm.SIDES}
    #: ...and, by side, whether its drivers have read the arm at its rest
    #: since it came to rest (`home`): a push is read only then -- a fresh
    #: reach after a stand-up drives the arms home from where the get-up left
    #: them, and that drive reads as a hand's force (`_pushed_at_rest`).
    self.rested = {s: False for s in hm.SIDES}
    #: What a draw-in's way keeps off (#678): a callable the body sets that
    #: looks and places another robot as `keep_out` does, else None
    #: (`HumanoidMission.keep_out`, `look_round`: alone, no look at all); and
    #: who is told each draw-in (`_told`), else None.
    self.others_look = None
    self.on_draw = None
    #: Where a rule of the body's spared what a hand had met or holds, by kind,
    #: for a flight's row (`Body.hand_eased`): `home`, each way home a hand
    #: caught on its way out went from where it was (`retreat`), and `elbow`,
    #: each that a hand that let go of what it pulled went elbow first
    #: (`_go_home`), as [sim s, side]. Evidence, read by nothing that steers.
    self.hand_eased: dict[str, list] = {}

  # ---- what a caller asks ----

  def reach(self, side: str, goal: HandGoal, approach: float = APPROACH_M,
            postures=REACH_POSTURES, flip: bool = True, refuse: bool = True,
            verb: bool = False) -> bool:
    """A hand to `goal`: planned, then moved, approached and held. False
    (nothing moves) if no posture the policy holds puts it in reach. ⚠ A
    TWO-JAW GRIP IS THE SAME GRIP HALF A TURN ROUND ITS FINGERS (#493): where
    the one asked plans no reach, the other is planned -- the left hand
    reached a chest's knob with its jaws closing to its right in twice the
    places it did with them closing to its left, its wrist's roll at the
    end of its range. `postures` are the ones it may take, `flip` whether
    it may take the other grip. Where another robot stands by (`keep_out`,
    #678), its way out and its way home from there keep off it: none that
    does, and nothing moves (`kept` says how) -- or, not `refuse`, the way
    out that comes least near it is taken (`_kept_off`). From a hand already
    out, its way out keeps off its own trunk too (#722, `_own_kept`): none
    that does, and a `verb`'s moves nothing (`own` says how); the loop's own
    (a charge's: no wait frees it) takes the way that comes least near it.
    And its PLAN keeps the arm off its own trunk at the pre-grasp and at the
    goal (#726, `plan`'s `own`): where every plan that reaches puts it in
    the trunk, a `verb`'s moves nothing (`own` says how near the first came),
    and the loop's own takes that one. ⚠ A `verb`'S POSTURE KEEPS ITS ARMS
    OFF WHAT ITS DEPTH CAMERA SAW AS THE ARM SETS OFF (#747, `_swing`): a plan
    whose swing would bring a part of either arm past `SWING_CLEAR_M` into it
    is passed over -- and the one taken then is the one its hand goes in
    from, its look taking none -- and where every one would, nothing moves
    (`swung` says what the first would have met). ⚠ AND ITS TRUNK OFF WHAT IT
    SAW SINCE ITS FEET MOVED, INTO THE POSTURE AND BACK UP TO THE STAND (#763,
    `_trunk`): passed over likewise, a met marked `trunk`. ⚠ NO OTHER POSTURE
    WHILE THE OTHER HAND HOLDS SOMETHING AT ITS WORK (#719's option 2,
    `keep`): only the one it is in -- a `verb`'s reach, never the loop's own
    (a charge's). ⚠ A HAND THAT TOOK ITS GRIP HALF A TURN ROUND KEEPS IT SO
    (#837, `half`; SimNotes, "The half turn a hand keeps"): while it holds, a
    `verb`'s reach goes half a turn round, a path's too, or not at all -- the
    grip asked would turn what it holds over -- and one that holds as asked
    never takes the other grip (`_planned`)."""
    held, turned = self.grippers[side].held(), goal.rot is not None
    if verb and self._keeps_half(side, goal):
      went = self._reach_as(side, _half_round(goal), approach, postures, False, refuse, verb)
      self.halves["kept" if went else "turnBackRefused"] += 1
      return went
    if not self._reach_as(side, goal, approach, postures, flip, refuse, verb):
      return False
    took = turned and self.goal[side].rot is not None and float(
      np.asarray(self.goal[side].rot)[:, 0] @ np.asarray(goal.rot, dtype=float)[:, 0]) < 0
    if verb and took:
      self.halves["swapped" if held else "picked"] += 1
    self.half[side] = bool(verb and took and not held)
    return True

  def _keeps_half(self, side: str, goal: HandGoal) -> bool:
    """Whether a procedure's move to `goal`, a turn asked, goes half a turn
    round from it and no other way: `side`'s hand holds a thing so (`half`)."""
    return bool(goal.rot is not None and self.half[side] and self.grippers[side].held())

  def _reach_as(self, side, goal, approach, postures, flip, refuse, verb) -> bool:
    """`reach`, the grip asked first."""
    self.stopped[side] = None
    kept = self.keep(side, verb)
    if kept is not None:
      postures = (kept,)
    passed: list = []
    left_out: list = []
    plan_, goal, own, swung = self._planned(side, goal, approach, postures, flip, swing=verb,
                                            passed=passed, left_out=left_out)
    for what in left_out:
      self.halves["swapRefused" if what == "plan" else "reasonKept"] += 1
    self.kept[side] = self.judged_home[side] = self.own[side] = None
    self.swung[side] = None
    if swung is not None:
      # every plan that keeps off its own trunk would swing an arm into what
      # its depth camera saw (#747): a verb's moves nothing
      self.swung[side] = swung
      return False
    if own is not None:
      # every plan that reaches puts the arm in its own trunk (#726): a
      # verb's moves nothing; the loop's own -- no wait frees it -- takes it.
      # ⚠ Nor does a holding hand whose other grip was left out (#837): what
      # was refused never goes another way
      self.own[side] = {"part": own["part"], "m": own["m"]}
      if verb and (refuse or left_out):
        return False
      plan_, goal = own["plan"], own["goal"]
    if plan_ is None:
      return False
    posture, q_pre, _, slack = plan_
    outs = self.way_out(side, q_pre, posture, refuse=refuse, own=refuse and verb)
    if outs is None:
      # every way out meets another robot's body (#678), or its own (#722):
      # nothing moves, a hand carried still carried
      return False
    if refuse and not self._returns(side, q_pre, posture):
      # ...nor goes where every way home from would: stranded there, its
      # withdraw and every walk the verbs ask are refused (#678)
      self.kept[side]["back"] = True
      return False
    # ...a hand reached out again carries no longer (#682): its way home is
    # its rest once more
    self.carry_q[side] = None
    self.slack[side], self.outs[side] = slack, outs
    self.hold_posture(*posture)
    self._off[side] = self._tip[side] = 0.0
    # ...out from rest, or on from where such a hand was stopped: no line in yet
    lineless = self.phase[side] == "rest" or self.lineless[side]
    self._sent(side, watched=True)
    self.lineless[side] = lineless
    self.speed[side] = HAND_SPEED
    self.goal[side] = goal
    self.q_to[side] = self.outs[side].pop(0)
    self.allowed[side] = [tuple(float(v) for v in p_) for p_ in postures]
    # ...a plan that passed over a posture for its swing (#747) is the one its
    # hand goes in from: its look takes none
    self.left[side], self.looks[side], self.looking[side] = [], LOOKS if passed else 0, False
    self.seen_at[side] = self.seen if verb else None
    self.far_for[side] = 0.0 if verb else None
    self.phase[side] = "move"
    # ...a way home it cut short is over: no later rest reads it held
    self.homing[side] = False
    return True

  def clear_way(self, side: str, goal: HandGoal, approach: float = APPROACH_M,
                postures=REACH_POSTURES, flip: bool = True) -> bool | str | None:
    """Whether `reach` would plan `goal` for `side` and take a way out that
    keeps off every other robot's body (#678) -- None where it plans none,
    "own" where every plan, or every way out, would put the arm in its own
    trunk (#726, #722), "swing" where every plan would swing an arm into what
    its depth camera saw (#747), "head" where the first would bring its trunk
    into what it saw (#763); nothing moved, `kept` and `own` as they were."""
    halved = self._keeps_half(side, goal)
    if halved:
      # ...the grip its hand keeps, as `reach` goes (#837)
      goal, flip = _half_round(goal), False
    left_out: list = []
    plan_, _, in_own, swung = self._planned(side, goal, approach, postures, flip, swing=True,
                                            left_out=left_out)
    self.halves["askedKept"] += bool(left_out) or (halved and plan_ is None)
    if plan_ is None:
      return ("own" if in_own is not None
              else ("head" if swung.get("trunk") else "swing") if swung is not None else None)
    kept, own = self.kept[side], self.own[side]
    self.own[side] = None
    out = self.way_out(side, plan_[1], plan_[0])
    clear = ("own" if out is None and self.own[side] is not None
             else out is not None and self._returns(side, plan_[1], plan_[0]))
    self.kept[side], self.own[side] = kept, own
    self.halves["askedKept"] += halved and clear is not True
    return clear

  def _returns(self, side: str, q_pre, posture) -> bool:
    """Whether some way home from the pre-grasp `q_pre` keeps off every
    other robot's body (#678), in `posture` and stood up; True with none
    by. False sets `kept`. ⚠ On the waist as it stands (`beside`): a plan's
    waist is its posture's, not the one a way home would begin to turn."""
    return not len(self.keep_out) or self._judged(
      side, np.asarray(q_pre, dtype=float).copy(), self.rest[side].copy(), out=False,
      poses=(posture, (0.0, 0.0, 0.0)), refuse=True, beside=False) is not None

  def plans(self, side: str, goal: HandGoal, approach: float = APPROACH_M,
            postures=REACH_POSTURES, flip: bool = True) -> bool:
    """Whether a procedure's `reach` would plan `goal` for `side`: its arm
    kept off its own trunk (#726), its swing off what it saw (#747), its
    trunk off what it saw since its feet moved (#763), a grip its hand keeps
    kept (#837) -- nothing moved."""
    halved = self._keeps_half(side, goal)
    if halved:
      goal, flip = _half_round(goal), False
    left_out: list = []
    went = self._planned(side, goal, approach, postures, flip, swing=True,
                         left_out=left_out)[0] is not None
    self.halves["askedKept"] += "plan" in left_out or (halved and not went)
    return went

  def _planned(self, side, goal, approach, postures, flip, swing: bool = False,
               passed: list | None = None, left_out: list | None = None):
    """(the plan, its goal -- half a turn round where that grip was tried --
    None, None), its arm kept off its own trunk (#726, `plan`'s `own`) and,
    `swing` -- a procedure's -- its swing off what its depth camera saw
    (#747, `seen`, `_swing`) and its trunk off what it saw since its feet
    moved (#763, `_trunk`: a met marked `trunk`); or, where every plan that
    keeps off the trunk would swing into it, (None, the goal, None, what the
    first would have met); or, where every plan that reaches puts it in the
    trunk, (None, the goal, `own`: how near the first came, its `plan` and its
    `goal`, None). `passed`: a list each posture a plan's swing or trunk
    passed over is added to. ⚠ A HAND THAT HOLDS TAKES NO OTHER GRIP, a
    `swing`'s (#837; SimNotes, "The half turn a hand keeps"): the half turn
    turns what it holds over, so there is no plan but the grip asked's, and
    what kept that one from it is all that is said. `left_out` is given what
    of the other grip's would have been the answer: "plan", or "reason"."""
    # ...on the robot as it reads itself standing, the other arm where it is
    # and this one's answer nearest it as it is (#627)
    sm = self._planner_model()
    lean = self._lean()
    kw = {"lean": lean, "arms": self._arms(but=side), "start": self.q_cmd[side]}
    arms_judged = swing and self.seen is not None and len(self.seen) > 0
    # ...and its trunk, for a procedure's query alone (`seen` set by the body,
    # as #747's swing is): the words' own queries never judge it
    view = self._trunk_view() if swing and self.seen is not None else (None, None)
    judged = arms_judged or view[0] is not None
    # ...never the posture the body holds or has got to (the one #719 keeps it
    # in): no posture changes, nothing of its trunk walks
    held = ({tuple(float(v) for v in self.posture), self._in_or_got_to()}
            if view[0] is not None else set())

    def judged_by(g: HandGoal, found) -> dict | None:
      met = self._swing(side, found, g, lean) if arms_judged else None
      if met is None and view[0] is not None and tuple(float(v) for v in found[0]) not in held:
        # ...and its trunk walked into the posture and back up (#763)
        met = self._trunk(found[0], {**kw["arms"], **_arm(side, found[2])}, lean, view)
        met = None if met is None else dict(met, trunk=True)
      if met is not None and passed is not None and tuple(found[0]) not in passed:
        passed.append(tuple(float(v) for v in found[0]))
      return met

    def judge(g: HandGoal) -> dict | None:
      return {"judge": lambda found: judged_by(g, found)} if judged else None
    own: dict = {}
    swung = judge(goal)
    plan_ = plan(side, goal, sm, approach=approach, postures=postures, own=own, swing=swung, **kw)
    if own:
      own["goal"] = goal
    if plan_ is None and goal.rot is not None and flip:
      asked, goal = goal, _half_round(goal)
      # ...where the grip asked reaches only through the trunk too: the same
      # grip half a turn round may keep off it (#493)
      also: dict = {}
      too = judge(goal)
      plan_ = plan(side, goal, sm, approach=approach, postures=postures, own=also, swing=too, **kw)
      if swing and self.grippers[side].held():
        if left_out is not None and plan_ is not None:
          left_out.append("plan")
        elif left_out is not None and not (swung and "met" in swung) and (
            (too and "met" in too) or (also and not own)):
          left_out.append("reason")
        return None, asked, None if swung and "met" in swung else own or None, (
          dict(swung["met"]) if swung and "met" in swung else None)
      if also and not own:
        own = dict(also, goal=goal)
      if too and "met" in too and not (swung and "met" in swung):
        swung = too
    if plan_ is not None:
      return plan_, goal, None, None
    if swung and "met" in swung:
      return None, goal, None, dict(swung["met"])
    return None, goal, own or None, None

  def _swing(self, side: str, found, goal: HandGoal, lean: "Lean | None", seen=None,
             hold: HandGoal | None = None) -> dict | None:
    """What a plan's swing would meet (#747; `SWING_*`): its posture walked
    from where the body reads itself to the plan's while `side`'s arm walks
    out its way to the pre-grasp, on the commands' clocks (`swing_clock`) --
    the trunk between the body as it reads itself (its arms where they are
    commanded) and the plan's statue, balanced as the plan balanced it, the
    waist and the arms where their commands are -- and each part of either
    arm against what its depth camera saw where its arms swing (`seen`),
    less the work round its goal (`_seen_tree`). None where every part
    keeps `SWING_CLEAR_M` off all of it, else the nearest: the arm (`arm`:
    this one's side, or the other's), its part, how near, m, where it was
    seen, its stance frame, and how long after the arm set off, s. `seen`:
    another than `seen`'s; `hold`: a pre-grasp its arm holds its grip at,
    solved there sample by sample, as the body takes the posture a look
    chose (`_look`), no way out walked."""
    seen = self.seen if seen is None else seen
    if seen is None or not len(seen):
      return None
    tree, pts = self._seen_tree(goal, seen)
    if tree is None:
      return None
    posture, q_pre = found[0], np.asarray(found[1], dtype=float)
    other = OTHER_SIDE[side]
    sm = swing_model(self.head_kind)
    # ...its statues the planner's: one robot's drawing, balanced alike
    sm.statues = self._planner_model().statues

    def as_it_stands() -> None:
      sm.q = self.self_model.q.copy()
      sm.d.qpos[:] = self.self_model.d.qpos
      mujoco.mj_kinematics(sm.m, sm.d)
    # ...the way out the reach would take (`way_out`'s)
    as_it_stands()
    ways = [] if hold is not None else self._way_flown(sm, side, q_pre, posture)
    as_it_stands()
    a = sm.d.qpos.copy()
    q0 = np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES])
    statue(sm, posture, q0, {**self._arms(but=side), **_arm(side, found[2])}, lean, fast=True)
    b = sm.d.qpos.copy()
    shown = self.stand.posture - self.trim
    w0 = float(self.waist_cmd[0])
    clock = swing_clock(shown, posture, w0, float(self.waist_speed[0]), self.q_cmd[side], ways,
                        self.every * self.m.opt.timestep,
                        lag=SWING_ARM_LAG_S if hold is None else 0.0)
    waist = sm.qadr[sm.waist]
    arm = {s: sm.qadr[sm.arm[s]] for s in hm.SIDES}
    parts, held = [], None
    for t, h, p, w, q in clock:
      fh, fp = _progress(h, shown[0], posture[0]), _progress(p, shown[1], posture[1])
      fw = _progress(w, w0, posture[2])
      f = fp if fp is not None else fh if fh is not None else fw if fw is not None else 1.0
      d = sm.d
      d.qpos[:] = b
      d.qpos[0:2] = a[0:2] + (b[0:2] - a[0:2]) * f
      d.qpos[2] = a[2] + (b[2] - a[2]) * (fh if fh is not None else f)
      d.qpos[3:7] = _slerp(a[3:7], b[3:7], f)
      d.qpos[waist] = w
      d.qpos[arm[side]] = q
      d.qpos[arm[other]] = self.q_cmd[other]
      mujoco.mj_kinematics(sm.m, d)
      if hold is not None:
        # ...its grip held where it waits, solved from where the last sample left it
        sm.q[sm.arm[side]] = held if parts else self.q_cmd[side]
        held, _, _ = sm.solve(side, hold.pos, hold.rot)
      parts.append((t, swing_parts(sm, (side, other))))
    # ...each part against what lies within its own reach as it swings: its
    # gap as the swing begins, and its least (when, and to what)
    flat = [(t, part) for t, ps in parts for part in ps]
    centres = np.array([part[3] for _, part in flat])
    radii = np.array([part_reach(part) + SWING_CLEAR_M for _, part in flat])
    began: dict = {}
    least: dict = {}
    for (t, part), idx in zip(flat, tree.query_ball_point(centres, radii)):
      key = (part[0], part[1])
      g, at = math.inf, None
      if idx:
        cand = pts[idx]
        gap = part_gap(cand, part)
        k = int(np.argmin(gap))
        g, at = float(gap[k]), cand[k]
      if t == 0.0:
        began[key] = g
      if key not in least or g < least[key][0]:
        least[key] = (g, t, at)
    # ...the part that comes nearest past what it may: `SWING_CLEAR_M`, or,
    # begun nearer, where it began less `SWING_SLACK_M`
    worst = None
    for key, (g, t, at) in least.items():
      b0 = began.get(key, math.inf)
      need = SWING_CLEAR_M if b0 >= SWING_CLEAR_M else b0 - SWING_SLACK_M
      if g < need and (worst is None or need - g > worst[0]):
        worst = (need - g, key, g, t, at, b0)
    if worst is None:
      return None
    _, (s, name), m, t, at, b0 = worst
    return {"arm": "this" if s == side else "other", "side": s, "part": name, "m": round(m, 3),
            "began": None if b0 == math.inf else round(b0, 3),
            "at": [round(float(v), 3) for v in at], "t": round(t, 2)}

  def _way_flown(self, sm, side: str, q1, posture) -> list:
    """The way out `way_out` would walk to the pre-grasp `q1`, posed on `sm`
    (#747's review: judged on today's alone, the swing was not the way
    flown): today's with nobody by (`_picked`), from a hand already out kept
    off its own trunk (`_own_kept`), and off another robot's body in
    `posture` too (`_kept_off`) -- where none keeps clear, the one that comes
    least near, the way a reach that goes takes; nothing either judgment
    says of the trunk or of that robot kept."""
    q0 = self.q_cmd[side].copy()
    said = self.kept[side], self.own[side], self.judged_home[side]
    try:
      pick, dips = self._picked(sm, side, q0, q1, True)
      clear = None
      if dips is None:
        pick, clear = self._own_kept(sm, side, q0, q1, pick, False)
      if len(self.keep_out):
        pick = self._kept_off(sm, side, q0, q1, True, pick, dips, (None, posture), False, clear)
      return pick
    finally:
      self.kept[side], self.own[side], self.judged_home[side] = said

  def _seen_tree(self, goal: HandGoal, seen=None):
    """What it saw where its arms swing (`seen`) less the work round `goal`
    (`SWING_WORK_M` across, from `SWING_WORK_UNDER_M` under it up), and a k-d
    tree over it -- kept while `seen` and the goal's place are those it was
    built for; (None, None) for none."""
    from scipy.spatial import cKDTree
    seen = self.seen if seen is None else seen
    # ...the very set it was built on, held: an id freed could be another's
    key = tuple(np.asarray(goal.pos, dtype=float).round(6))
    if self._tree_seen is not seen or self._tree_key != key:
      self._tree_seen = seen
      g = np.asarray(goal.pos, dtype=float)
      work = ((np.hypot(seen[:, 0] - g[0], seen[:, 1] - g[1]) <= SWING_WORK_M)
              & (seen[:, 2] >= g[2] - SWING_WORK_UNDER_M))
      pts = seen[~work]
      self._tree_key, self._tree = key, ((cKDTree(pts), pts) if len(pts) else (None, None))
    return self._tree

  def _trunk_view(self) -> tuple:
    """What a procedure's posture judges its trunk against now (#763): what
    its depth camera saw since its feet last moved, tops kept (`trunk_view`,
    the body's), and a k-d tree over it; (None, None) for none -- no body set
    one, or nothing seen since the feet moved, where nothing is judged."""
    from scipy.spatial import cKDTree
    pts = None if self.trunk_view is None else self.trunk_view()
    if pts is None or not len(pts):
      return None, None
    return cKDTree(pts), pts

  def _trunk(self, posture, arms: dict, lean: "Lean | None", view: tuple) -> dict | None:
    """What a posture would bring its trunk into (#763; `TRUNK_CLEAR_M`): the
    trunk above the waist (`trunk_parts`) walked on the commands' clocks
    (`swing_clock`, the arms left out: the trunk's path is the posture's
    alone) from where the body reads itself into `posture`'s statue --
    balanced as a plan balances it, the arms where `arms` puts them (joint
    name -> angle), at `lean` -- and back up from that statue to the stand's,
    the way every withdraw ends; each part against `view` (`_trunk_view`).
    None where every part keeps `TRUNK_CLEAR_M` off all of it (or, begun
    nearer as the body stands now, no nearer than it began less
    `SWING_SLACK_M`), else the nearest: its part, how near, m, where, its
    stance frame, which walk ("in" or "up") and how long into it, s. Posed on
    its own model of itself (`trunk_model`): nothing a plan reads is posed or
    kept."""
    tree, pts = view
    if tree is None:
      return None
    posture = tuple(float(v) for v in posture)
    sm = trunk_model(self.head_kind)
    sm.statues = self._trunk_statues
    sm.q = self.self_model.q.copy()
    sm.d.qpos[:] = self.self_model.d.qpos
    mujoco.mj_kinematics(sm.m, sm.d)
    a = sm.d.qpos.copy()
    q0 = np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES])
    statue(sm, posture, q0, arms, lean, fast=True)
    b = sm.d.qpos.copy()
    # ...the stand at the same lean, as every stand a way home is judged in
    # (`_pose_planner`)
    statue(sm, (0.0, 0.0, 0.0), q0, arms, lean, fast=True)
    c = sm.d.qpos.copy()
    shown = self.stand.posture - self.trim
    tick = self.every * self.m.opt.timestep
    walks = (("in", a, b, (float(shown[0]), float(shown[1])), posture,
              float(self.waist_cmd[0]), float(self.waist_speed[0])),
             ("up", b, c, posture[:2], (0.0, 0.0, 0.0), posture[2], 0.0))
    waist = sm.qadr[sm.waist]
    flat = []
    for way, a_, b_, from_, to, w0, ws in walks:
      for t, h, p, w, _ in swing_clock(from_, to, w0, ws, np.zeros(len(hm.ARM)), [], tick):
        fh, fp = _progress(h, from_[0], to[0]), _progress(p, from_[1], to[1])
        fw = _progress(w, w0, to[2])
        f = fp if fp is not None else fh if fh is not None else fw if fw is not None else 1.0
        if t == 0.0:
          # ...each walk begun where it begins: the body as it reads itself,
          # whatever its commands' clocks already read (`began` is read here)
          fh = f = 0.0
        d = sm.d
        d.qpos[:] = b_
        d.qpos[0:2] = a_[0:2] + (b_[0:2] - a_[0:2]) * f
        d.qpos[2] = a_[2] + (b_[2] - a_[2]) * (fh if fh is not None else f)
        d.qpos[3:7] = _slerp(a_[3:7], b_[3:7], f)
        # ...the waist where its command has it -- at the walk's start where it
        # reads itself
        d.qpos[waist] = a_[waist] if t == 0.0 else w
        mujoco.mj_kinematics(sm.m, d)
        flat += [(way, t, part) for part in trunk_parts(sm)]
    # ...each part against what lies within its own reach: its gap as the body
    # stands now, and its least on either walk (when, and to what)
    centres = np.array([part[2] for _, _, part in flat])
    radii = np.array([trunk_reach(part) + TRUNK_CLEAR_M for _, _, part in flat])
    began: dict = {}
    least: dict = {}
    for (way, t, part), idx in zip(flat, tree.query_ball_point(centres, radii)):
      g, at = math.inf, None
      if idx:
        cand = pts[idx]
        gap = trunk_gap(cand, part)
        k = int(np.argmin(gap))
        g, at = float(gap[k]), cand[k]
      if way == "in" and t == 0.0:
        began[part[0]] = g
      if part[0] not in least or g < least[part[0]][0]:
        least[part[0]] = (g, way, t, at)
    worst = None
    for name, (g, way, t, at) in least.items():
      b0 = began.get(name, math.inf)
      need = TRUNK_CLEAR_M if b0 >= TRUNK_CLEAR_M else b0 - SWING_SLACK_M
      if g < need and (worst is None or need - g > worst[0]):
        worst = (need - g, name, g, way, t, at, b0)
    if worst is None:
      return None
    _, name, g, way, t, at, b0 = worst
    return {"part": name, "m": round(g, 3), "began": None if b0 == math.inf else round(b0, 3),
            "at": [round(float(v), 3) for v in at], "way": way, "t": round(t, 2)}

  def _lean(self) -> Lean | None:
    """How the robot reads itself standing now (`Lean.read`): its model of
    itself as its arms' loop last posed it -- never its joints read again,
    which would draw on their noise -- in the posture it was asked; None
    before its first reading."""
    if np.isnan(self.sensed).any():
      return None
    return Lean.read(self.self_model, self.posture, self._planner_model())

  def _arms(self, but: str | None = None) -> dict:
    """The arms where they are commanded, by joint name -- all but `but`'s."""
    return {k: v for s in hm.SIDES if s != but for k, v in _arm(s, self.q_cmd[s]).items()}

  def stop(self, side: str, why: str) -> None:
    """A carry ended from outside (its caller's patience), held where the
    hand IS, as its own stops are."""
    if self.phase[side] == "carry":
      self._end(side, why, *self.grip_now(side))

  def halt(self, side: str, why: str) -> bool:
    """A hand's move stopped now, held where it is (#554: a procedure's stop
    condition): a carry or a pull where the hand IS, as its own stops hold
    it (`stop`, its report saying `why`); a hand on its way in, or holding
    with its goal moved (`move_goal`), where its command is, as one stopped
    on its way is (`blocked`) -- ⚠ and, its hand waiting there while the
    body takes the posture its look chose (`looking`), the body in the
    posture it has got to: left asked, it went on and carried the held arm
    8 cm; an arm on its way out to its pre-grasp where
    its joints are commanded, and the body in the posture it has got to --
    out there, its goal and its command the grip they put it at, so it may
    be carried on as any hand that is out, and one sent out from rest goes
    home from there (`lineless`) -- ⚠ with no touch noted (`touched`), not even
    where the condition read its hand's own force: its way home may go straight
    from against what it met. ⚠ THE POSTURE TOO:
    held at its joints alone, an arm stopped 0.15 s into a reach rode the
    crouch its plan was still taking 17 cm down, and the next verb, starting
    from a command the body had left, stepped a joint 1.4 rad in one
    command. True where a move was under way; False, nothing changed, where
    none was."""
    phase = self.phase[side]
    if phase == "carry":
      self.stop(side, why)
      return True
    if phase in ("approach", "pull"):
      if self.looking[side]:
        self.hold_posture(*self.posture_now())
      self.phase[side], self.looking[side] = "blocked", False
      return True
    if phase != "move":
      return False
    self.hold_posture(*self.posture_now())
    # the grip its commanded joints put it at, the body as last posed
    sm = self._planner_model()
    sm.q = self.self_model.q.copy()
    sm.d.qpos[:] = self.self_model.d.qpos
    sm._set_arm(side, self.q_cmd[side])
    pos, rot = sm.grip_pose(side)
    k = self.goal[side].stiffness
    # ...a hand that holds was half a turn round before it set off (#837)
    self.half[side] = self.half[side] and (self.grippers[side].held()
                                           or self._came_round(side, sm))
    self.goal[side], self.cmd[side] = HandGoal(pos.copy(), rot.copy(), k), HandGoal(pos, rot, k)
    self.q_to[side] = self.q_cmd[side].copy()
    self.outs[side] = []
    # ...a way out from a hand a push stopped, stopped on its way -- caught,
    # pressed, or by a stop condition -- leaves the hand marked as it began
    # (#821's review 2: halted at once, the hand was left where it pressed,
    # and the withdraw after backed out unwatched)
    self.push_stopped[side] = self.from_push[side]
    self.phase[side] = "blocked"
    return True

  def _came_round(self, side: str, sm) -> bool:
    """Whether an empty hand stopped on its way out is, by its joints as its
    drivers read them (as commanded before a first reading), nearer the turn
    its reach was going to than half a turn round from it (#837): short of
    that, `half` would name a turn the hand never took. `sm`: the model `halt`
    posed."""
    q = self.sensed[self.self_model.arm[side]]
    sm._set_arm(side, self.q_cmd[side] if np.isnan(q).any() else q)
    now, goal = sm.grip_pose(side)[1], np.asarray(self.goal[side].rot, dtype=float)
    return bool(np.sum(now * goal) > np.sum(now * (goal @ HALF_TURN)))

  def _take_pace(self, dt: float) -> None:
    """`pace` for this tick: none while something holds down the trunk of a
    body coming up (`TRUNK_HELD_RAD`), else what its balance allows
    (`_balance_pace`) -- which, none already, spends none of the wait."""
    self._balance_pace(dt)
    if not self.standing or self.stand.settled:
      self._held_down = 0.0                      # ...the rise is over
    self.trunk_held = bool(
      self.pace > 0.0 and self.standing and self._coming_up()
      and self._held_down < TRUNK_HELD_S - 1e-9
      and self.posture_now()[1] - self.held_pitch() > TRUNK_HELD_RAD)
    if self.trunk_held:
      self.pace = 0.0
      self._held_down += dt
      self._tell_held(dt)
    else:
      self._held_told = None

  def _posture_clock(self, st: dict, dt: float) -> None:
    """A moved hand's time for its posture to come stands still this tick
    where the ramps do for a held trunk: `stood`, the ask it is of
    (`postured`) and for how long, s."""
    if self.trunk_held and st.get("postured") is not None:
      st["stood"] = [st["postured"], self._stood(st) + dt]

  @staticmethod
  def _stood(st: dict) -> float:
    at, stood = st.get("stood", (None, 0.0))
    return stood if at == st["postured"] else 0.0

  def _posture_due(self, st: dict) -> bool:
    """Whether a moved hand's body still has time to take the posture last
    asked for it (`POSTURE_WAIT_S`, `_posture_clock`)."""
    return (st.get("postured") is not None
            and st["t"] - st["postured"] - self._stood(st) < POSTURE_WAIT_S)

  def _coming_up(self) -> bool:
    """Whether the posture the legs are shown is on its way up to the one
    asked: its pitch rising, or its height with its pitch not going deeper. ⚠
    Where the two go opposite ways the hand may go the other way for a while:
    crouching and unbowing at once reads as coming up with the hand sinking,
    rising and bowing at once as going down with it rising -- for 0.2 s or more
    in 24 of the 110 ordered pairs of postures, half a second and 5 cm at the
    worst -- and a press counts that much later."""
    height, pitch = self.stand.goal - self.stand.posture
    return bool(pitch < -SETTLED[1] or (height > SETTLED[0] and pitch <= SETTLED[1]))

  def _stands_up(self, posture) -> bool:
    """Whether `posture` stands the body up out of the one asked: higher or less
    bowed, and neither lower nor more bowed."""
    height, pitch = (float(v) for v in np.asarray(posture, dtype=float)[:2] - self.posture[:2])
    return height >= 0.0 and pitch <= 0.0 and not height == pitch == 0.0

  def _led(self, side: str, posture: tuple, h, r, end) -> tuple:
    """The posture a procedure's plain move of an empty hand takes, where the one
    found for its END (`posture_for`) would stand the body up out of the one it
    holds: that one only where the arm follows the body there from where it is,
    and then its line (`_follows`); else the posture soonest got to from which it
    does, the one held first, told (`on_posture_led`); else, or past `LED_TRIES` of
    them, the one found, as if never asked. ⚠ One that ends within `LED_END_M` is
    taken at once, else the nearest to its end of those as near as a plan reaches:
    kept to the first alone, the one posture a frame's let-go had, 5.3 mm off its
    end, was passed over, and the body stood up into it as before. ⚠ THAT
    SEARCH TRIES FRESH ARMS (`SEEDS`), AND THE HAND MAY BE ROUND A THING: from the
    let-go of a frame on a shelf the body stood up 16 to 22 cm with the open jaws
    still about it, the arm could not get from where it was to the arm found, and
    the frame was pushed 1.5 and 1.6 cm; 0.1 and 0.0 with this (SimNotes, "The arm
    comes in before the body comes up")."""
    now, lean, left = np.array(self._in_or_got_to()), self._led_lean(), [LED_STEPS]
    found, held = tuple(posture), tuple(float(v) for v in self.posture)
    others = [tuple(float(v) for v in p) for p in CARRY_POSTURES]
    others = sorted((p for p in others if p not in (held, found)),
                    key=lambda p: float((np.abs(np.array(p) - now) / RAMPS).max()))
    took, off = found, REACH_POS_TOL
    for p in [found, held, *others][:LED_TRIES]:
      if left[0] <= 0 or off <= LED_END_M:
        break
      ends = self._follows(side, p, h, r, end, lean, left, judge=p not in (found, held))
      if ends is not None and ends < off:
        took, off = p, ends
    if took != found and self.on_posture_led is not None:
      self.on_posture_led({"t": round(float(self.d.time), 3), "side": side, "held": took == held,
                           "found": [round(float(v), 3) for v in found],
                           "took": [round(v, 3) for v in took]})
    return took

  def _led_lean(self) -> "Lean | None":
    """`_lean`, posed on the trunk's own model (`trunk_model`), as `_follows` is."""
    sm = self._led_model()
    return None if np.isnan(self.sensed).any() else Lean.read(self.self_model, self.posture, sm)

  def _led_model(self) -> SelfModel:
    """The trunk's own model of itself (`trunk_model`), for `_follows`: a statue the
    planner has kept read, never one written among them."""
    sm = trunk_model(self.head_kind)
    sm.statues = ChainMap(self._trunk_statues, self._planner_model().statues)
    return sm

  def _follows(self, side: str, posture: tuple, h, r, end, lean: "Lean | None", left: list,
               judge: bool = False) -> float | None:
    """How far off `end` `side`'s arm ends, m, where from where it is commanded it
    keeps its grip within a look's bar (`REPLAN_M`, `REPLAN_ROT`) of `h`, turned `r`,
    while the body goes from where it reads itself into `posture` on the ramps'
    clocks, and then of the line from there to `end`, turned there as a plan has it:
    solved step by step as its loop solves it (`SelfModel.follow`), each step one off
    `left`'s count. None where it does not, or none is left; or, `judge`, where the
    trunk would meet what it saw (#763, `_trunk`). Posed on the trunk's model of
    itself (`trunk_model`): nothing a plan reads is posed or kept."""
    sm = self._led_model()
    d = sm.d
    q0 = np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES])
    arms, q = self._arms(), self.q_cmd[side].copy()
    at, to = np.array(self._in_or_got_to()), np.array(posture, dtype=float)
    stays, waist = bool(np.abs(to - at).max() < 1e-9), sm.qadr[sm.waist]
    a = b = self.self_model.d.qpos.copy()
    if not stays:
      if not stands(sm, posture, q0):
        return None
      statue(sm, posture, q0, arms, lean, fast=True)
      b = d.qpos.copy()
    went = np.abs(to - at) / RAMPS                    # ...each ramp's own time, s
    n, m = math.ceil(went.max() / LED_S - 1e-9), math.ceil(float(np.linalg.norm(end - h)) / LED_M)
    for k in range(1, n + max(m, 1) + 1):
      if left[0] <= 0:
        return None
      left[0] -= 1
      if k <= n:
        # the body on its way, its pelvis walked as `_trunk` walks it
        fh, fp, fw = np.minimum(1.0, k * LED_S / np.maximum(went, 1e-9))
        f = fp if went[1] > 0.0 else fh if went[0] > 0.0 else fw
        d.qpos[:] = b
        d.qpos[0:2] = a[0:2] + (b[0:2] - a[0:2]) * f
        d.qpos[2] = a[2] + (b[2] - a[2]) * (fh if went[0] > 0.0 else f)
        d.qpos[3:7] = _slerp(a[3:7], b[3:7], f)
        d.qpos[waist] = a[waist] + (b[waist] - a[waist]) * fw
        pos = h
      else:
        # ...there, balanced with its arm where it is; the one held as it stands
        if stays:
          d.qpos[:] = a
        else:
          statue(sm, posture, q0, {**arms, **_arm(side, q)}, lean, fast=True)
        pos = h + (end - h) * (k - n) / max(m, 1)
      sm._set_arm(side, q)
      q, ep, er, _ = sm.follow(side, pos, r, RAISE_RATE * LED_S)
      if ep > REPLAN_M or er > REPLAN_ROT:
        return None
    if er >= REACH_ROT_TOL:
      return None
    view = self._trunk_view() if judge else (None, None)
    met = view[0] is not None and self._trunk(posture, {**arms, **_arm(side, q)}, lean, view)
    return None if met else float(ep)

  def _back_up(self, side: str, st: dict, posture) -> bool:
    """Whether `posture`, found on a program's plain move for where its command
    IS, would stand the body up out of the one asked for the move's END, in the
    time that one is given to come (`_posture_due`): higher or less bowed, and
    neither lower nor more bowed. It is not taken, and told
    (`on_replan_refused`). ⚠ THAT ASK TOOK THE LEAST BENT THAT REACHES THE END,
    SO THIS ONE DOES NOT: it reaches the start, where the command waits for the
    body, and is as a rule the posture the body has just left -- back up in it
    with the hand held out, the move ended on its toes. Of 7 moves so called
    back 1 arrived, 7 with this, and 5 where it held only while the body was
    still coming (SimNotes, "A body sent down is not called back up"). ⚠
    Nothing of a look's own ask, made for where the command was, nor of a body
    held where it stood (`held_here`): there the end may be reached from
    higher."""
    if (posture is None or not st.get("verb") or st.get("held_here")
        or st.get("postured") != 0.0 or not self._posture_due(st)):
      return False
    if not self._stands_up(posture):
      return False
    if self.on_replan_refused is not None:
      self.on_replan_refused({"t": round(float(self.d.time), 3), "side": side,
                              "to": [round(float(v), 3) for v in self.posture],
                              "not": [round(float(v), 3) for v in posture]})
    return True

  def _tell_held(self, dt: float) -> None:
    """The ramps stood still this tick for a held trunk, told
    (`on_trunk_held`): one record a time, the sim time it began, how long it
    has lasted, s, and `rise`, the whole rise's, s."""
    if self._held_told is None:
      self._held_told = {"t": round(float(self.d.time), 3), "s": 0.0, "rise": 0.0}
      if self.on_trunk_held is not None:
        self.on_trunk_held(self._held_told)
    told = self._held_told
    told["s"], told["rise"] = round(told["s"] + dt, 3), round(self._held_down, 3)

  def _balance_pace(self, dt: float) -> None:
    """The `pace` the body's balance allows (`ROOM_LOW_M`)
    from a procedure's pull of a hand closed on something until that hand
    lets go or is moved otherwise -- over, the pull leaves it as fast to what
    it holds -- else whole. ⚠ The loop's own pulls, a charge's and a walk's
    lift, go whole, none flown paced: a lift that bowed deep fell
    (`LIFT_NEAR`)."""
    for s in hm.SIDES:
      st = self.pulls[s] or {}
      on = (bool(st.get("verb") and (st.get("pull") or {}).get("gripped"))
            if self.phase[s] == "carry" else self.tied[s] and self.phase[s] in ("hold", "blocked"))
      self.tied[s] = on and self.grippers[s].held()
    held = [s for s in hm.SIDES if self.tied[s]]
    if not held or not self.standing:
      self.pace, self._com_was = 1.0, []
      return
    own, left = self._room(held, dt)
    low = min(ROOM_LOW_M, own - ROOM_REST_M)
    self.pace = min(1.0, max(0.0, (left - low) / ROOM_SPAN_M))
    for s in held:
      if self.pace < 1.0 and self.pulls[s]:
        self.pulls[s]["slowed"] = True             # (`_end`)

  def _room(self, held: list[str], dt: float) -> tuple[float, float]:
    """How far inside its soles' edge the body stands, m (negative: past
    it), by its own reckoning, the model posed off its senses: its centre of
    mass over the floor -- and what is left of that once its speed has
    carried the point on (its own over sqrt(9.81 / its height)) and the
    forces of the hands `held` have moved what its soles must push at (their
    moment over the weight left on its soles)."""
    com, soles = self.self_model.balance()
    floor, over = float(soles[:, 2].min()), com[:2]
    self._com_was = [*self._com_was, over][-1 - round(ROOM_OVER_S / dt):]
    n = len(self._com_was) - 1
    speed = (over - self._com_was[0]) / (n * dt) if n else np.zeros(2)
    tips, down = np.zeros(2), 0.0
    for s in held:
      f, at = self.force[s], self.sensed_grip[s]
      tips += f[2] * (at[:2] - over) - f[:2] * (at[2] - floor)
      down += float(f[2])
    on_soles = max(self.self_model.weight + down, ROOM_LEAST_N)
    on_for = math.sqrt(max(float(com[2]) - floor, 0.2) / 9.81)
    own, left = inside(soles[:, :2].tolist(), over.tolist(),
                       (over + speed * on_for + tips / on_soles).tolist())
    return own, left

  def _own_room(self, side: str) -> float:
    """How far inside its soles' edges the body stands, m, to the nearest of
    those this hand is out past, by its senses (`toward`); `_room`'s memory of
    the body's speed is left as it was. ⚠ Of the model as last posed: off the
    senses, never with the arms where they are commanded (`_update` poses it so
    for its solves)."""
    com, soles = self.self_model.balance()
    return toward(soles[:, :2].tolist(), com[:2].tolist(), self.sensed_grip[side][:2].tolist())

  def _inward(self, side: str, st: dict) -> bool:
    """Whether a moved hand is on its way back in (`INWARD_M`): decided ONCE a
    leg of its move, as that leg begins, off where its senses put the hand,
    and kept in the move's record (`inward`), which a save carries; a pull's
    holds only while the hand reads no further out than it began. ⚠ Never
    off what is left of the way: its last centimetre then read as no way in,
    and the hand was ended short of its goal."""
    if "inward" not in st:
      at = np.asarray(self.sensed_grip[side], dtype=float)[:2]
      far = float(np.linalg.norm(at))
      if st.get("pull") is not None:
        st["inward"] = float(st["pull"]["way"][:2] @ at) < -INWARD_SHARE * far
      else:
        # ...a path by its END, on a leg that goes no further out: on its present
        # point alone, one up and then in was ended on the way up
        end = st["ways"][-1][0] if st.get("ways") else self.goal[side].pos
        near = st["near"] = min(st.get("near", far), far)
        st["inward"] = (math.hypot(*end[:2]) < math.hypot(*st["start"][:2]) - INWARD_M
                        and math.hypot(*self.goal[side].pos[:2]) <= near + INWARD_M)
    if st.get("pull") is not None and st["inward"]:
      return math.hypot(*self.sensed_grip[side][:2]) <= math.hypot(*st["start"][:2]) + INWARD_M
    return st["inward"]

  def _press_stops(self, dt: float) -> None:
    """The posture the body is taking ended where it has got to (`_stay`) once
    an arm that keeps no hand at work has pushed the way the trunk goes for
    `TRUNK_PRESS_S` (`TRUNK_PRESS_N`), not on the robot's own body
    (`_on_itself`, judged as the run reaches the hold: on it, the run begins
    again). Only while the legs' ramps are on their way on the standing policy
    -- a waist turning alone is none -- and never the stand a walk asks
    (`posture_must`). What was under way goes on without that posture: a hand
    at its pre-grasp looks for another (`left`), a carry or a pull takes none
    (`given`), and the stand of an arm on its way home is asked again as every
    arm is at ease (`stand_home`), and as one held on its way sets off again from
    its raise (`_held_home`): a press may end each. ⚠ Not barred to a hand still
    on its way out (`move`): its look may choose the same one again, `LOOKS` times
    at most. No arm is moved and no hand opened. Told (`on_press_stop`)."""
    going = self.standing and not self.stand.settled and not self.posture_must
    up = going and self._coming_up()
    hit = []
    for s in hm.SIDES:
      push = float(self.force[s][2]) * (1.0 if up else -1.0)
      over = going and self.phase[s] in TRUNK_PRESS_PHASES and push >= TRUNK_PRESS_N
      before = self._trunk_push[s]
      self._trunk_push[s] = before + dt if over else 0.0
      if before < TRUNK_PRESS_S - 1e-9 <= self._trunk_push[s]:
        if self._on_itself(s):
          self._trunk_push[s] = 0.0
        else:
          hit.append((s, push))
    if not hit:
      return
    # ...a posture asked next, the push never let go, has a run of its own,
    # whether or not this one is ended
    self._trunk_push = {s: 0.0 for s in hm.SIDES}
    posture = tuple(float(v) for v in self.posture)
    if self._in_or_got_to() == posture:
      return                                     # ...in it already: nothing left to end
    asked = self.press_ended or posture
    for s in hm.SIDES:
      if self.phase[s] == "approach":
        self.left[s].append(asked)
      elif self.phase[s] == "carry" and self.pulls[s] is not None:
        self.pulls[s]["given"] = True
    self._stay()
    self.press_ended = asked
    # ...an arm being raised for another try (`_held_home`) is on its way home too
    self.stand_home = any(p == "home" or (p == "retreat" and self.lifted[s] > 0)
                          for s, p in self.phase.items())
    if self.on_press_stop is not None:
      for s, push in hit:
        self.on_press_stop({"t": round(float(self.d.time), 3), "side": s,
                            "way": "up" if up else "down", "n": round(push, 1),
                            "phase": self.phase[s]})

  def _pressed_on(self) -> bool:
    """Whether the posture held is one a press or the body's toes ended
    (`press_ended`) and an arm that keeps no hand at work still pushes
    `TRUNK_PRESS_N` or more, up or down: the body stands where it was ended, its
    trim too (`_trim`). Over by itself the tick that arm reads less, or as another
    posture is asked."""
    return self.press_ended is not None and any(
      self.phase[s] in TRUNK_PRESS_PHASES and abs(float(self.force[s][2])) >= TRUNK_PRESS_N
      for s in hm.SIDES)

  def _on_toes(self, dt: float) -> None:
    """Each procedure's move of an empty hand: for how long running the body
    has stood nearer an edge of its soles that hand is out past than
    `TOES_ROOM_M`, s, and its room to it now, m, in the move's own record
    (`toes`), which a save carries; and for how long it has come up nearer
    than `RISE_ROOM_M` (`rising`), a hand on its way back in too -- ⚠ but backing
    off a load (`backing`, #699): stopped there, 31-43 N stayed on the hand."""
    for s in hm.SIDES:
      st = self.pulls[s]
      if self.phase[s] != "carry" or not st or not st.get("verb"):
        continue
      out = rise = False
      # ...the way first, whoever has the legs: it is decided as the leg begins
      if not self.grippers[s].held():
        out = not self._inward(s, st) and self.standing
        rise = self.standing and self._coming_up() and not st.get("backing")
      room = self._own_room(s) if out or rise else math.inf
      for key, asked, least in (("toes", out, TOES_ROOM_M), ("rising", rise, RISE_ROOM_M)):
        if asked and room < least:
          st[key] = [st.get(key, (0.0, 0.0))[0] + dt, room]
        else:
          st.pop(key, None)

  def _toes_ended(self, side: str, h: np.ndarray, r: np.ndarray) -> bool:
    """A move whose body has stood on its toes for `MEAN_S` (`_on_toes`)
    ended there, out of reach, the body kept in the posture it has got to:
    whether it was. Told (`on_toe_stop`), and its report says so (`toes`): no
    load, trunk or other hand the move met on its way ended it, so none is in
    its words."""
    st = self.pulls[side]
    ran, room = st.get("toes", (0.0, 0.0))
    if ran < MEAN_S - 1e-9:
      self._stop_rise(side)
      return False
    if self.on_toe_stop is not None:
      self.on_toe_stop({"t": round(float(self.d.time), 3), "side": side,
                        "move": "carry" if st.get("pull") is None else "pull",
                        "room": round(room, 4), "out": round(math.hypot(*h[:2]), 4)})
    st.pop("loaded", None)
    st.pop("trunk", None)
    self._stay_short()
    self._end(side, "out of reach", h, r)
    self.report[side]["toes"] = True
    return True

  def _stop_rise(self, side: str) -> None:
    """A body that has come up for `MEAN_S` with less than `RISE_ROOM_M` to its
    toes under a procedure's move of an empty hand (`_on_toes`): held where it
    has got to, and that move takes no other posture (`given`), nor one its ask
    withheld (`recheck`); the hand goes on. One that has got to the posture asked
    is left to it. Told (`on_rise_stop`), and nothing the move reports says so."""
    st = self.pulls[side]
    ran, room = st.get("rising", (0.0, 0.0))
    if ran < MEAN_S - 1e-9:
      return
    del st["rising"]
    if self._in_or_got_to() == tuple(float(v) for v in self.posture):
      return                                     # ...in it already: nothing left to stop
    st.pop("recheck", None)
    self._stay_short()
    st["given"] = True
    if self.on_rise_stop is not None:
      self.on_rise_stop({"t": round(float(self.d.time), 3), "side": side,
                         "move": "carry" if st.get("pull") is None else "pull",
                         "inward": bool(st.get("inward")), "room": round(room, 4),
                         "at": [round(float(v), 3) for v in self.posture]})

  def _tipping(self, side: str) -> float:
    """How hard what a hand's arm reads would tip the body toward the hand,
    N m (`OUT_TIP_NM`, #708): its pull toward the body at the hand's height,
    less its press down at the hand's reach -- off the force its arm reads it
    push with (`force`) and where its senses put it, stance frame."""
    at = self.sensed_grip[side]
    if at is None:
      return 0.0
    reach_m = math.hypot(float(at[0]), float(at[1]))
    if reach_m < 1e-6:
      return 0.0
    f = self.force[side]
    pull = -(float(f[0]) * float(at[0]) + float(f[1]) * float(at[1])) / reach_m
    return float(at[2]) * pull + reach_m * float(f[2])

  def _tipping_off(self, side: str) -> float:
    """How hard what a hand's arm reads would tip the body off its feet as a
    way home does (`HOME_TIP_NM`), N m: away from the hand (minus `_tipping`,
    along the hand's bearing) or back over its heels, the harder -- back: its
    push ahead at the hand's height, and its press down ahead of the stance's
    middle. A hand by the body's side that pushes ahead reads the second and
    not the first (#818)."""
    at, f = self.sensed_grip[side], self.force[side]
    back = 0.0 if at is None else float(at[2]) * float(f[0]) - float(at[0]) * float(f[2])
    return max(back, -self._tipping(side))

  def _tipped(self, side: str, dt: float) -> bool:
    """Whether what a hand's arm reads has tipped the body toward the hand
    past `OUT_TIP_NM` (#708): the tick it does with the body in the posture
    it was asked (`POSTURE_TOL`), else once it has for `OUT_TIP_S` running;
    `dt` its tick."""
    self._tip[side] = self._tip[side] + dt if self._tipping(side) > OUT_TIP_NM else 0.0
    if not self._tip[side]:
      return False
    there = (np.abs(self.posture_now() - self.posture) <= POSTURE_TOL).all()
    return bool(there) or self._tip[side] >= OUT_TIP_S - 1e-9

  def _struck(self, side: str, by: str = "caught") -> None:
    """A hand on its way out caught on something (`OUT_TIP_NM`, #708), or
    dragging on what a push stopped it on (`_dragged`, #821; `by`
    "pressed"), or pressing on what it met with something in it (`_full_out`,
    #837; "pressed" too): stopped as `halt` stops an arm on its way out --
    the body in the posture it has got to, the hand's goal and command the
    grip its arm then puts it at, `blocked` -- but its arm held where its
    drivers read its joints, so that it no longer drives on into what it met."""
    self.q_cmd[side] = self.sensed[self.self_model.arm[side]].copy()
    self.halt(side, "blocked")
    self.stopped[side], self.touched[side] = {"by": by}, True

  def _sent(self, side: str, watched: bool = False, home: bool = False) -> None:
    """A hand's arm sent somewhere (#821): held no longer where a push
    stopped it (`push_stopped`) -- and the move `watched` for dragging on it
    (`_dragged`: a way out, a back-out) begun from such a hand, or over a
    way out or a back-out from one still under way (#821's review 3: its
    routine's patience out, the arm still going, the hand maybe not off what
    it pushed), or not (`from_push`), its count from nothing. Whether a touch
    ended its last move (`touched`), and whether that was a pull whose hand
    gave (`gave`), are let go too, but on its way `home`."""
    going = self.from_push[side] and self.phase[side] in ("move", "retreat")
    self.from_push[side] = watched and (self.push_stopped[side] or going)
    self.push_stopped[side], self._drag[side] = False, 0.0
    self.lineless[side] = False
    self._full[side] = 0.0
    self.touched[side] = home and self.touched[side]
    self.gave[side] = home and self.gave[side]
    outs = self.full_outs
    outs["mostNm"] = max(outs["mostNm"], outs["now"][side] or 0.0)
    outs["now"][side] = None

  def _dragged(self, side: str, dt: float) -> bool:
    """Whether an arm on its way out (`move`), or backing out along its line
    before any raise (`retreat`), from a hand held where a push stopped it
    (`from_push`), drags on what it pushed (#821; SimNotes, "A hand a push
    stopped, dragged on its next move"): its reading tips the body away from
    the hand, or back over its heels, past `HOME_TIP_NM` (`_tipping_off`) --
    on its way out, with its drivers more than `TIP_BACK_LAG_RAD` behind its
    command, any joint, whether or not the body has its posture yet -- for
    `HOME_TIP_S` running; `dt` its tick."""
    phase = self.phase[side]
    over = self.from_push[side] and self._tipping_off(side) > HOME_TIP_NM and (
      (phase == "retreat" and not self.lifted[side])
      or (phase == "move" and float(np.abs(self.sensed[self.self_model.arm[side]]
                                           - self.q_cmd[side]).max()) > TIP_BACK_LAG_RAD))
    self._drag[side] = self._drag[side] + dt if over else 0.0
    return self._drag[side] >= HOME_TIP_S - 1e-9

  def _full_out(self, side: str, dt: float) -> bool:
    """Whether an arm on its way out (`move`) whose hand HOLDS something, by
    its gripper's own reading, presses on what it met: its reading tips the
    body away from the hand, or back over its heels, past `HOME_TIP_NM`
    (`_tipping_off`) for `FULL_TIP_S` running, `dt` its tick; a reading back
    under the line, or a hand that holds nothing, begins the count again.
    It holds for a full hand that a push stopped before (`from_push`) too,
    sooner than `_dragged` and without its lag. Marks the way out
    (`full_outs`) off what the loop has read this tick."""
    if not self.grippers[side].held():
      self._full[side] = 0.0
      return False
    tip, outs = self._tipping_off(side), self.full_outs
    outs["ways"] += outs["now"][side] is None
    outs["now"][side] = max(outs["now"][side] or 0.0, tip)
    self._full[side] = self._full[side] + dt if tip > HOME_TIP_NM else 0.0
    if self._full[side] < FULL_TIP_S - 1e-9:
      return False
    outs["now"][side] = 0.0                # ...counted, and stopped: no cost of its own
    # the loop's own model stands at the commands by now: posed as read, aside
    sm = self._planner_model()
    sm.pose(self.sensed, self.stand.trunk.gravity())
    com, soles = sm.balance()
    outs["stops"].append({
      "t": round(float(self.d.time), 3), "hand": side, "tipNm": round(tip, 1),
      "roomM": round(inside(soles[:, :2].tolist(), com[:2].tolist())[0], 3)})
    return True

  def _eased_stop(self, side: str, pos, held: HandGoal) -> tuple[np.ndarray, float]:
    """A hand stopped on its way in by a push (`BLOCKED_N`) held where it IS
    (#750), as a carry stopped short is (`_end`): its command the place its
    senses put the grip at as this command began (`pos`), at the turn the
    command had (`held`'s, which a carry after keeps: `carry`), its arm solved
    there from where its drivers read it, so its spring presses it on nothing
    it met; its goal that place at the reach's own turn (none where it was
    asked none), so a withdraw comes out along the way it went in. Returns
    the arm's joints and how far they leave the grip, m: its command and its
    miss. ⚠ Where that solve misses (`REPLAN_M`, `REPLAN_ROT`: the turn out
    of the arm's reach there) it eases nothing: held at the command it drove
    on to, solved from the model as it stood, as before #750 -- held as read
    there, a jaw pushed onto the cube's board stayed on it where the base's
    slid off, the withdraw's way home dragged it over the counter's top, and
    the robot went over backward (SimNotes). ⚠ The command steps in one
    tick to the place the arm stands, at the turn it was commanded all
    along, letting the press go, as `_struck` lets a caught way out go."""
    sm = self.self_model
    stood = sm.q[sm.arm[side]].copy()
    read = self.sensed[sm.arm[side]].copy()
    sm._set_arm(side, read)
    q, ep, er = self._follow(side, pos, held.rot)
    if ep > REPLAN_M or er > REPLAN_ROT:
      sm._set_arm(side, stood)
      q, ep, _ = self._follow(side, held.pos, held.rot)
      return q, ep
    turn = None if held.rot is None else np.array(held.rot, dtype=float)
    asked = self.goal[side].rot
    self.cmd[side] = HandGoal(np.array(pos, dtype=float), turn, held.stiffness)
    self.goal[side] = HandGoal(np.array(pos, dtype=float),
                               None if asked is None else np.array(asked, dtype=float),
                               held.stiffness)
    self.q_to[side] = q.copy()
    return q, ep

  def ease(self, side: str, least: float = EASE_N) -> bool:
    """A hand held where it is -- holding (`hold`) or stopped on its way
    (`blocked`, pressed hardest) -- whose force pushes on along its fingers
    past `least`: held where its senses put it, its turn kept, its command
    walked there along its line at `HAND_SPEED` (a setpoint is ramped), its
    arm's spring no longer pressing it on what it met. True where it was."""
    c, at = self.cmd[side], self.sensed_grip[side]
    if self.phase[side] not in ("hold", "blocked") or c is None or at is None:
      return False
    push, rot = self._push_on(side)
    if push <= least:
      return False
    self.goal[side] = HandGoal(at.copy(), None if c.rot is None else rot.copy(), c.stiffness)
    self.speed[side], self.phase[side] = HAND_SPEED, "hold"
    return True

  def _push_on(self, side: str) -> tuple[float, np.ndarray]:
    """How hard a hand at its command pushes on along its fingers, N, and the
    turn it is held at -- its fingers' way as its loop last posed it where its
    command has none: a fresh read of its joints would draw on their noise."""
    c = self.cmd[side]
    rot = self.self_model.grip_pose(side)[1] if c.rot is None else np.asarray(c.rot, dtype=float)
    return float(self.force[side] @ -rot[:, 2]), rot

  def _arrived(self, side: str) -> None:
    """A reach's hand, its command just arrived and it holding: one that
    pushes on along its fingers is eased, as before its jaws shut (`ease`,
    `ARRIVED_EASE_N`) -- it has arrived all the same. Told
    (`on_arrival_eased`)."""
    push = self._push_on(side)[0]
    if self.ease(side, ARRIVED_EASE_N) and self.on_arrival_eased is not None:
      self.on_arrival_eased({"t": round(float(self.d.time), 3), "side": side, "n": round(push, 1)})

  def out(self, side: str) -> bool:
    """Whether a hand is out at a pose of its own: holding it, moving on
    from it or stopped on its way (what `carry` moves on)."""
    return self.goal[side] is not None and self.phase[side] in (
      "hold", "pull", "blocked", "carry")

  def _planner_model(self) -> SelfModel:
    if self._planner is None:
      self._planner = SelfModel(hm.spec_for(self.head_kind))
    return self._planner

  def posture_for(self, side: str, pos, rot=None, onward: bool = False,
                  past=(), postures=None, judge: bool = False,
                  deepest: tuple | None = None, near_to: tuple | None = None) -> tuple | None:
    """The least-bent posture (`CARRY_POSTURES`: the legs' and the waist's)
    from which `side`'s grip reaches `pos` -- turned to `rot`, or at any
    turn -- on the robot's model of itself as it would stand in each, its
    arms where they are (`statue`, as it reads itself standing: `Lean`), the
    arm starting where it is and from `SEEDS`; or None if none reaches it.
    `onward`: a held hand going on, whose arm missed `pos` in the posture it
    holds -- another posture, from the arm as it is alone, and none of
    `past`; `postures`, those alone (`keep`). ⚠ AS IT STANDS, NEVER A STATUE
    BALANCED AT ITS SOLES' MIDDLE: a carry re-planned on one took the
    posture it held again, and ended out of reach (#626, #627). `judge`: a
    procedure's, each posture it would change to passed over where its trunk
    would meet what it saw (#763, `_trunk`) -- the first such, `trunked`.
    `deepest`: a posture asked's pitch and turn, rad: none bowed deeper than
    it AND turned other than toward square from it, each beyond its own
    tolerance (a pull's, `pull`, #795: `_past_bound`). `near_to`: none too far
    from this one (a walk's lift's, `_too_far`): ⚠ EACH TRIED IN ITS PLACE AS
    IT ALWAYS WAS, the first too far that reaches noted (`too_far`), and only
    past it the others too far left untried -- so with none noted the search,
    and the model it leaves behind, are the unbounded one's to the bit."""
    sm = self._planner_model()
    q0 = np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES])
    lean, arms = self._lean(), self._arms()
    starts = [self.q_cmd[side]] + ([] if onward else [seed(side, s_) for s_ in SEEDS])
    here = tuple(float(v) for v in self.posture)
    # the posture it holds first, where it still reaches: a change of
    # posture mid-move is a change of the arm's whole branch -- ⚠ and going
    # on, never the posture it holds, from a fresh seed: up a lid's arc the
    # arm stood at its elbow's stop 2 cm short of its way for 9 s, while
    # another branch of the same posture "reached" (#525)
    if postures is not None:
      order = list(postures)
    else:
      gone = {here} | {tuple(float(v) for v in p_) for p_ in past}
      order = ([p_ for p_ in CARRY_POSTURES if tuple(p_) not in gone] if onward
               else [here] + [p_ for p_ in CARRY_POSTURES if tuple(p_) != here])
    view = self._trunk_view() if judge else (None, None)
    # ...never the posture the body holds or has got to (the one #719 keeps
    # it in): it changes nothing, nothing of its trunk walks
    held = {here, self._in_or_got_to()} if view[0] is not None else set()
    if judge:
      self.trunked[side] = None
    if near_to is not None:
      self.too_far[side] = None
    for posture in order:
      far = _too_far(posture, near_to)
      if _past_bound(posture, deepest) or (far and self.too_far[side] is not None):
        continue
      if not stands(sm, posture, q0) or out_of_reach(sm, side, pos, -LEAN_MOST_M):
        continue
      statue(sm, posture, q0, arms, lean, fast=True)
      if out_of_reach(sm, side, pos):
        continue
      for start in starts:
        sm._set_arm(side, start)
        q, ep, er = sm.solve(side, pos, rot, iters=80)
        if ep < REACH_POS_TOL and er < REACH_ROT_TOL:
          # ...and a procedure's, its trunk walked into it and back up (#763)
          met = (None if view[0] is None or tuple(float(v) for v in posture) in held
                 else self._trunk(posture, {**arms, **_arm(side, q)}, lean, view))
          if met is None and not far:
            return tuple(posture)
          if met is None:
            self.too_far[side] = tuple(posture)
          self.trunked[side] = self.trunked[side] or met
          break
    return None

  def path_for(self, side: str, poses, rot=None, postures=None,
               judge: bool = False, deepest: tuple | None = None,
               near_to: tuple | None = None) -> tuple | None:
    """A posture (`CARRY_POSTURES`, the least bent first) from which `side`'s grip
    FOLLOWS `poses` (stance frame) in turn at the turn `rot` -- or at each
    pose its own, where `rot` is a list -- the first
    solved from the seeds, each next ON from the last, as a moving arm must
    -- or None: on the robot as it stands in the posture it holds (below),
    else as it would stand in another (`statue`, as it reads itself
    standing: `Lean`), its arms where they are and this one, point by point,
    where the last point put it. Each point further from its shoulder than
    the first is reached `LIVE_MARGIN_M` further ahead too: the lean its
    load still brings. ⚠ A point
    reached from a fresh seed is not a path: the arm went up a lid's arc in
    one branch, and where only another reached on, it swung between them
    and jerked the lid shut at 3.3 rad/s (#493). `postures`: those alone
    (`keep`). `judge`: a procedure's, each posture it would change to passed
    over where its trunk would meet what it saw (#763, `_trunk`) -- the
    first such, `trunked`. `deepest`: a posture asked's pitch and turn, rad:
    none bowed deeper than it AND turned other than toward square from it,
    each beyond its own tolerance (a pull's, `pull`, #795: `_past_bound`).
    `near_to`: none too far from this one, noted as `posture_for` notes it."""
    sm = self._planner_model()
    q0 = np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES])
    poses = [np.asarray(p, dtype=float) for p in poses]
    rots = list(rot) if isinstance(rot, (list, tuple)) else [rot] * len(poses)
    ahead = np.array([LIVE_MARGIN_M, 0.0, 0.0])
    shoulder_id = sm.m.body(f"{side}_shoulder_roll_link").id
    # a hand that is out goes on from the arm as it IS, its posture first:
    # the branch its grip left it in is the branch its path must follow --
    # where the path starts at the hand (a reach planned while a hand is
    # out, stopped short, starts elsewhere)
    out = (self.out(side)
           and float(np.linalg.norm(poses[0] - self.grip_now(side)[0])) < PATH_POS_TOL)
    here = tuple(float(v) for v in self.posture)
    order = ([here] + [p_ for p_ in CARRY_POSTURES if tuple(p_) != here]) if out \
      else CARRY_POSTURES
    if postures is not None:
      order = [tuple(float(v) for v in p_) for p_ in postures]
    lean, arms = self._lean(), self._arms()
    view = self._trunk_view() if judge else (None, None)
    # ...never the posture the body holds or has got to (the one #719 keeps
    # it in): it changes nothing, nothing of its trunk walks
    held = {here, self._in_or_got_to()} if view[0] is not None else set()
    if judge:
      self.trunked[side] = None
    if near_to is not None:
      self.too_far[side] = None
    for posture in order:
      far = _too_far(posture, near_to)
      if _past_bound(posture, deepest) or (far and self.too_far[side] is not None):
        continue
      # ⚠ ...AND THE ROBOT AS IT STANDS, its model posed off its senses, in
      # the posture it holds: up a lid's arc it stood 4 cm behind the
      # statue of that posture, which could not reach where its hand WAS
      live = out and tuple(posture) == here
      if live:
        # ...its arm as its encoders read it, the branch its grip is in,
        # never as commanded: a lid's weight held the hand 3.5 cm off its
        # command at the arc's top, from which the path down solved short
        sm.q = self.self_model.q.copy()
        sm.d.qpos[:] = self.self_model.d.qpos
        mujoco.mj_kinematics(sm.m, sm.d)
        q, ep, er = sm.q[sm.arm[side]].copy(), 0.0, 0.0
      else:
        # another posture than the one it holds: where it is held there,
        # from the arm as it is or any other way (the live solve carries the
        # arm there as the body moves)
        if not stands(sm, posture, q0) or out_of_reach(sm, side, poses[0], -LEAN_MOST_M):
          continue
        statue(sm, posture, q0, arms, lean, fast=True)
        if out_of_reach(sm, side, poses[0]):
          continue
        q, ep, er = solve_seeded(sm, side, poses[0], rots[0],
                                 self.q_cmd[side] if out else None)
      if ep >= PATH_POS_TOL or er >= HOLD_ROT_TOL:
        continue
      reach0 = float(np.linalg.norm(poses[0] - sm.d.xpos[shoulder_id]))
      for p, r_ in zip(poses[1:], rots[1:]):
        if not live:
          # ...balanced with its arm out where it is going (`static_legs`)
          statue(sm, posture, q0, {**arms, **_arm(side, q)}, lean, fast=True)
        further = float(np.linalg.norm(p - sm.d.xpos[shoulder_id])) > reach0
        target = p + ahead if further else p
        sm._set_arm(side, q)
        q, ep, er = sm.solve(side, target, r_, iters=80)
        if ep >= PATH_POS_TOL or er >= HOLD_ROT_TOL:
          break
      else:
        # ...and a procedure's, its trunk walked into it and back up (#763)
        met = (None if view[0] is None or live or tuple(float(v) for v in posture) in held
               else self._trunk(posture, {**arms, **_arm(side, q)}, lean, view))
        if met is None and not far:
          return tuple(posture)
        if met is None:
          self.too_far[side] = tuple(posture)
        self.trunked[side] = self.trunked[side] or met
    return None

  def carry(self, side: str, pos, stiffness: float | None = None,
            speed: float = HOLD_SPEED, path=None, turns=None, verb: bool = False) -> bool:
    """A hand that is out (`out`) carried from where it IS along a straight
    line to `pos`, stance frame, at `speed`, its turn kept, at `stiffness`
    (or its goal's), the posture the least bent that reaches the end --
    through `path`'s points first, from one posture that follows them all
    (`path_for`), turning to `turns`' at each (one a point of `path` and
    one at `pos`, None keeping the one before), where given. False (nothing moves) for a hand that is
    not out, or an end no posture reaches. A procedure's carry (`verb`) of a
    hand that holds nothing takes no other posture while the hand reads a
    load (`CARRY_PRESSED_SHARE`, #699): as it is asked, the one the body is
    in (or where it has got to); on its way, none until it reads light; and
    one coming is given up where it reads a load, the body backing off until
    it reads none; and one that reads a load whose arm's reading tips the
    body away from the hand ends out of reach, its arm held where its
    drivers read it (`_carry_shoved`, #782). How it ends is its `report` -- a
    `verb`'s that began on a held grip ends "let go" where that grip is lost
    (`_held`), and a `verb`'s given `turns` arrives only once its hand is
    turned too (`ARRIVE_ROT`). ⚠ A `verb`'s `turns` are taken half a turn
    round, or not at all, where the hand keeps such a grip on what it holds
    (`half`, #837), as `reach`'s."""
    kept = self.keep(side, verb)
    if not self.out(side):
      return False
    h, r = self.grip_now(side)
    seen = r
    # ⚠ THE TURN IT WAS ASKED TO KEEP, never the one it sagged to: planned
    # from a hand stretched up a lid's arc, the wrist's 0.1-0.15 rad of give
    # put the path back down out of every posture's reach (#493)
    if self.cmd[side] is not None and self.cmd[side].rot is not None:
      r = np.asarray(self.cmd[side].rot, dtype=float)
    end = np.asarray(pos, dtype=float)
    ways = [np.asarray(p, dtype=float) for p in (path or ())]

    def turned(asked) -> list:
      rots, last = [], r
      for t in asked:
        # a point with no turn keeps the one before: the hand's own, first
        last = last if t is None else np.asarray(t, dtype=float)
        rots.append(last)
      return rots
    asks = turned(turns if turns is not None else [None] * (len(ways) + 1))
    if len(asks) != len(ways) + 1:
      raise ValueError(f"a turn for each of the path's {len(ways)} points and its end, "
                       f"not {len(asks)}")
    turns_it = turns is not None and any(t is not None for t in turns)
    # ...none but the one it is in while the other hand holds something, a
    # `verb`'s carry (#719)
    only = {} if kept is None else {"postures": (kept,)}
    # ...a `verb`'s, a posture its trunk would meet what it saw in passed over
    # (#763): none, and it does not move
    judged = {"judge": True} if verb else {}
    if ways or turns is not None:
      # a PATH: one posture that follows it all, its points walked in turn
      halved = turns_it and verb and self.half[side] and self.grippers[side].held()
      # ...in the grip its hand keeps, or not at all (`half`)
      rots = turned([None if t is None else np.asarray(t, dtype=float) @ HALF_TURN
                     for t in turns]) if halved else asks
      posture = self.path_for(side, [h] + ways + [end], rot=[r] + rots, **judged, **only)
      if halved:
        self.halves["turnBackRefused" if posture is None else "moved"] += 1
      elif posture is not None and turns_it:
        self.half[side] = False
    else:
      rots = asks
      posture = self.posture_for(side, end, rot=r, **judged, **only)
    if posture is None:
      self.report[side] = {"why": "out of reach", "shortM": float(np.linalg.norm(end - h)),
                           "moved": 0.0, "seconds": 0.0,
                           **({"trunk": dict(self.trunked[side])}
                              if verb and self.trunked[side] is not None else {})}
      return False
    # ...nor -- a `verb`'s hand that holds nothing -- another while it reads
    # a load (`CARRY_PRESSED_SHARE`, #699): it goes as far as its arm reaches
    # from where the body is, held there where a posture still comes
    open_ = verb and not self.grippers[side].held()
    fixed, loaded = bool(ways) or turns is not None, False
    if open_ and self.closed[side] and self._pressed(self.force[side], 0.0, CARRY_PRESSED_SHARE):
      here = self._in_or_got_to()
      loaded, posture = tuple(posture) != here, here
    elif open_ and not fixed and kept is None and self._stands_up(posture):
      # ...nor one that stands the body up out of the one it holds where its arm
      # cannot follow it there (`_led`)
      posture = self._led(side, posture, h, r, end)
    k = self.goal[side].stiffness if stiffness is None else float(stiffness)
    moved_posture = tuple(posture) != tuple(float(v) for v in self.posture)
    began = self._standing_in() if moved_posture and open_ else None
    self.hold_posture(*posture)
    self.cmd[side] = HandGoal(h.copy(), r.copy(), k)
    self.goal[side] = HandGoal(ways[0] if ways else end, rots[0].copy(), k)
    self.speed[side], self._off[side] = float(speed), 0.0
    self.pulls[side] = {"start": h.copy(), "t": 0.0,
                        "ways": list(zip(ways[1:] + [end], rots[1:])) if ways else [],
                        "fixed": fixed,
                        "open": open_, **({"loaded": True} if loaded else {}),
                        # ...withheld: a path's posture planned again once it reads light (`_held`)
                        **({"recheck": True} if loaded and fixed else {}),
                        # ...a `verb`'s, a grip it began with: lost, it ends there (`_held`)
                        **({"gripped": True} if verb and not open_ else {}),
                        # ...a `verb`'s asked a turn: it arrives once turned too (`_held`, #767),
                        # the hand's turn off the one it keeps as it begins carried in
                        **({"turned": True, "sag": float(np.linalg.norm(_rot_error(r, seen)))}
                           if verb and turns is not None else {}),
                        # ...a `verb`'s, its replans on its way judge its trunk (#763)
                        **({"verb": True} if verb else {})}
    if moved_posture:
      # the hand holds still while the body takes the posture (`_held`) --
      # withheld, the one it is held in where it has got to: none to give up
      self.pulls[side]["postured"] = 0.0
      if loaded:
        self.pulls[side]["held_here"] = True
    if began is not None:
      self.pulls[side]["began"] = began
    if loaded:
      # ...its reading the mean it holds: read light on a command whose
      # balance did not close, a replan took the posture withheld (`_held`)
      self.pulls[side]["fm"] = np.asarray(self.force[side], dtype=float).copy()
    self._sent(side)
    self.report[side] = None
    self.phase[side] = "carry"
    return True

  def pull(self, side: str, way, force: float, distance_m: float,
           speed: float = HOLD_SPEED, give: bool = True, verb: bool = False,
           near_to: tuple | None = None) -> bool:
    """A hand that is out PULLED along `way` (stance frame) -- or pushed: a
    FORCE MOVE (#525) -- with at most `force`, N, as the hand reads it,
    and at most `speed`, m/s. Across its way, GIVING, the hand yields to
    what pushes it, no faster than `ACROSS_SPEED` times its speed, and its
    turn gives to what it holds (`GIVE_RATE`) but about the jaws' own line;
    not giving, it holds its line and its turn -- hybrid force and
    position, the robot arm's old division. Until it has gone `distance_m` along its way ("distance"), it
    is held fast, a grip it began with is lost ("let go"), or it can reach
    no further. The posture is the one from which the hand reaches its
    way's end, taken first; a hand held takes no other (`GO_ON_M`); a hand
    that holds nothing takes none while it reads a load, and one that comes
    is given up where it reads a load meanwhile, the body backing off until
    it reads none (`PRESSED_SHARE`, #699). `near_to` (a walk's lift's alone): the
    posture asked as the lift began, from which it takes none too far
    (`_too_far`), at its start or on its way -- ⚠ never measured from one it
    took since: two small steps would make a far one. Where none it may take
    reaches, the hand goes as far as its arm does from where the body stands.
    False (nothing moves) for a hand that is not out. How it ends is its
    `report`."""
    if force <= 0.0:
      raise ValueError(f"a pull pushes with some force, not {force} N")
    kept = self.keep(side, verb)
    if not self.out(side):
      return False
    h, r = self.grip_now(side)
    if self.cmd[side] is not None and self.cmd[side].rot is not None:
      r = np.asarray(self.cmd[side].rot, dtype=float)
    w = np.asarray(way, dtype=float)
    w = w / max(float(np.linalg.norm(w)), 1e-9)
    # the posture its way's end is reached from, the hand held still while
    # it comes: a posture changed partway jerks what the hand holds -- and
    # none while a hand that holds nothing reads a load (`PRESSED_SHARE`)
    gripped = self.grippers[side].held()
    # ...kept (#719), the one the body stands in: one still coming held where it got to
    # -- and a `verb`'s, none its trunk would meet what it saw in (#763): held
    # where it is, it goes as far as its arm reaches from there
    if verb:
      self.trunked[side] = None
    # ...and a `verb`'s whose hand holds nothing, none both bowed deeper and
    # turned other than toward square from the posture the body was asked
    # before it -- further round, or past square (#795), here or on its way:
    # an empty hand left in a shelf as the body rose from a bow 0.8 rad turned
    # 60 deg drew the pelvis 0.38 m past its statue, and the head rose into the
    # board above at 822 N -- over backward; and a fork's pull asked turned 60
    # deg one way took a deeper bow turned 30 the other. A deeper bow square it
    # takes: bounded at the pitch alone, the table's cup's pull down turned the
    # waist instead, and its open hand tipped the cup. ⚠ THE POSTURE ASKED -- or
    # where a stop held the body as it read itself (`halt`, a back-off) --
    # WITHIN ITS OWN TOLERANCES (`POSTURE_TOL`: under the 0.15 rad between two
    # carry postures' pitches and the 15 deg between two turns), NEVER AS
    # SENSED: off the IMU a settling stand read -0.002 rad and ruled out every
    # posture level with it. (One kept, #719, takes no other posture.)
    deepest = ((float(self.posture[1]), float(self.posture[2]))
               if verb and not gripped and kept is None else None)
    bound = {} if deepest is None else {"deepest": deepest}
    if near_to is not None:
      bound["near_to"], self.too_far[side] = tuple(float(v) for v in near_to), None
    posture = (None if not gripped and self._pressed(self.force[side], force)
               else kept if kept is not None
               else self.path_for(side, [h, h + float(distance_m) * w], rot=r,
                                  **({"judge": True} if verb else {}), **bound))
    moved = posture is not None and tuple(posture) != tuple(float(v) for v in self.posture)
    began = self._standing_in() if moved else None
    if moved:
      self.hold_posture(*posture)
    self.cmd[side] = HandGoal(h.copy(), r.copy(), PULL_STIFFNESS)
    self.goal[side] = HandGoal(h.copy(), r.copy(), PULL_STIFFNESS)
    self.speed[side], self._off[side] = float(speed), 0.0
    self.pulls[side] = {"start": h.copy(), "t": 0.0, "ways": [], "fixed": True, "peak": 0.0,
                        **({"postured": 0.0, "began": began} if moved else {}),
                        **({"verb": True} if verb else {}), **bound,
                        **({"trunk": dict(self.trunked[side])}
                           if verb and posture is None and self.trunked[side] is not None else {}),
                        "pull": {"way": w, "force": float(force), "distance": float(distance_m),
                                 "give": bool(give), "gripped": gripped,
                                 "last": h.copy(), "went": 0.0, "trail": [h.copy()],
                                 "still": 0.0, "anchor": h.copy(), "pinned": 0.0,
                                 "past": [(0.0, 0.0)],
                                 **({"up": True} if verb and w[2] >= UP_SHARE
                                    and force <= CARRY_LIFT_N else {})}}
    self._far_said(side, "start", posture)
    self._pull_sizes[side] = []
    self._sent(side)
    self.gave[side] = bool(verb and gripped and give)
    self.report[side] = None
    self.phase[side] = "carry"
    return True

  @staticmethod
  def _pressed(read, ask: float, share: float = PRESSED_SHARE) -> bool:
    """Whether a pull's hand reads a load (`PRESSED_SHARE`): `read`, N, any
    way, past `share` times its `ask`, of `PRESSED_ASK_N` at least."""
    return float(np.linalg.norm(read)) > share * max(float(ask), PRESSED_ASK_N)

  def keep(self, side: str, verb: bool = False) -> tuple | None:
    """As a hand's reach, carry or pull is asked (#719's option 2): the
    posture it is kept in (`keeps`), else None; which hand held, by side,
    in `kept_by`, which the move's posture changes on its way read, and
    every way into them is a move that sets it here."""
    kept = self.keeps(side, verb)
    self.kept_by[side] = None if kept is None else OTHER_SIDE[side]
    return kept

  def keeps(self, side: str, verb: bool = False) -> tuple | None:
    """The posture a hand's reach, carry or pull asked now would be kept in
    (`keep`), nothing recorded: the posture the body is in, where the other
    hand is out at its work (`out`) and its gripper reads it holds something
    -- a verb's move, never the loop's own (`verb`: a charge's, a walk's
    lift) -- else None. A piece carried at the side (#682) holds the body in
    nothing. The posture kept is the one it holds where the body is within
    `POSTURE_TOL` of it, else where it has got to: never a sensed reading
    in place of the plan for a trunk that only sways."""
    other = OTHER_SIDE[side]
    held = verb and self.out(other) and self.grippers[other].held()
    if not held:
      return None
    return self._in_or_got_to()

  def _in_or_got_to(self) -> tuple:
    """The posture the body is in, as a move is asked that may take no other
    (`keeps`, a loaded carry's): the one it holds where the body is within
    `POSTURE_TOL` of it, else where it has got to -- never a sensed reading
    in place of the plan for a trunk that only sways."""
    now = self.posture_now()
    there = (np.abs(now - self.posture) <= POSTURE_TOL).all()
    return tuple(float(v) for v in (self.posture if there else now))

  def _stay(self) -> None:
    """The body held in the posture it is in, or -- one still coming -- where
    it has got to (`_in_or_got_to`)."""
    here = self._in_or_got_to()
    if here != tuple(float(v) for v in self.posture):
      self.hold_posture(*here)

  def _stay_short(self) -> None:
    """`_stay`, the body's own toes having ended its posture (`_stop_rise`,
    `_toes_ended`): kept short of it, its trim stands still too while an arm that
    keeps no hand at work presses on (`press_ended`, `_pressed_on`). ⚠ They act in
    0.1 s, a press in 0.2: left to that rule, which then found the body in its
    posture, the trim lifted the trunk on into the arm."""
    asked = self.press_ended or tuple(float(v) for v in self.posture)
    self._stay()
    if tuple(float(v) for v in self.posture) != asked:
      self.press_ended = asked

  def _standing_in(self) -> tuple:
    """The posture the body stands in as another is asked of it: the one it
    holds, or -- one still coming -- where it has got to, as a move stopped
    is held (`halt`)."""
    return tuple(float(v) for v in (self.posture if self._posture_held() else self.posture_now()))

  def _look(self, side: str) -> bool:
    """Whether a hand at its pre-grasp goes in from the posture it holds
    (#627): as the robot reads itself standing now, its arm out (`Lean`),
    the least bent of the postures its reach may take that puts its goal in
    reach -- with its slack, else at full stretch, as `plan` chooses -- is
    the one it holds, or none is, or it has looked `LOOKS` times. Else that
    posture is taken, never one it has left this reach, and it looks again
    once there; its hand waits at its pre-grasp meanwhile (`looking`). ⚠
    EITHER WAY: the table's cup is reached by an arm over the top, which leant
    the policy 1.5 cm forward where a natural arm leans it 1.1 back, so its
    plan bows deeper than it need -- out of its tags' view. ⚠ A POSTURE
    WHOSE PLAN FROM THE ARM AS IT IS PUTS IT IN ITS OWN TRUNK IS PASSED OVER
    (#726, `in_trunk`): at the goal it goes in to, and -- another posture --
    at the pre-grasp its arm holds the hand at while the body takes it; in
    the one it holds the hand is at its pre-grasp already (judged there too,
    a look crouched over a plan 0.3 mm into the torso). Never for another
    seed's arm: the hand goes in from where it is. With none that keeps off
    it, the least bent that reaches is taken all the same. ⚠ A PROCEDURE'S
    LOOK PASSES OVER A POSTURE WHOSE SWING, THE HAND HELD AT ITS PRE-GRASP,
    WOULD BRING AN ARM INTO WHAT ITS DEPTH CAMERA SAW (#747, `_swing`'s
    `hold`): never taken, not even so -- with none, the one it holds -- nor
    one whose trunk would meet what it saw since its feet moved (#763,
    `_trunk`). ⚠ AND ONE WHOSE PLAN PASSED OVER A POSTURE FOR ITS SWING OR ITS
    TRUNK TAKES NONE (`reach`): taking back what the plan passed over, or
    going on to the deepest bows, whose trunk and head no swing judged then,
    a look fell 3-5 times in 128 such reaches where the base fell twice
    (#747's census)."""
    if self.looks[side] >= LOOKS or self.kept_by[side]:
      return True
    self.looks[side] += 1
    sm = self._planner_model()
    q0 = np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES])
    goal = self.goal[side]
    pre = pregrasp(goal)
    lean, arms = self._lean(), self._arms()
    here = tuple(float(v) for v in self.posture)
    gone = {tuple(float(v) for v in p_) for p_ in self.left[side]}
    seen = self.seen_at[side]
    # ...a procedure's look judges its trunk too (#763): what it saw since its
    # feet moved
    view = self._trunk_view() if seen is not None else (None, None)
    chosen = first = None
    for slack in (True, False):
      for posture in (tuple(float(v) for v in p_) for p_ in self.allowed[side]):
        if (posture in gone or not stands(sm, posture, q0)
            or out_of_reach(sm, side, goal.pos, -LEAN_MOST_M)):
          continue
        got = _reached(sm, side, posture, q0, goal, pre, slack, lean, arms, self.q_cmd[side])
        if got is None:
          continue
        q_pre, q = got[:2]
        if (seen is not None and posture != here
            and self._swing(side, (posture, q_pre, q, slack), goal, lean, seen=seen,
                            hold=self.cmd[side]) is not None):
          continue
        if (view[0] is not None and posture != here
            and self._trunk(posture, {**arms, **_arm(side, q_pre)}, lean, view) is not None):
          continue
        first = first or posture
        if (in_trunk(side, q, head=self.head_kind) if posture == here
            else in_trunk(side, q_pre, q, head=self.head_kind)) is None:
          chosen = posture
          break
      if chosen is not None:
        break
    chosen = chosen or first
    if chosen is None or chosen == here:
      return True
    self.left[side].append(here)
    self.hold_posture(*chosen)
    return False

  def _follow(self, side: str, pos, rot=None) -> tuple[np.ndarray, float, float]:
    """EVERY SOLVE THE ARMS' LOOP MAKES IN A TICK, and none a plan makes: the
    joints an arm that is out is sent to next, and how far off they leave its
    grip, m and rad (`SelfModel.follow`: solved again, no joint turns faster
    than `RAISE_RATE`, but back to its range's margin). What it did beside the
    solver is told
    (`on_solve_again`), a record a run of it, over once `BLOCKED_S` passes
    without: {t, to: when it began and its last, sim s, side, phase: the
    hand's, n: how many solves, kept: in how many the arm was left as it was}."""
    q, ep, er, again = self.self_model.follow(side, pos, rot, RAISE_RATE * EVERY_S)
    if again is not None:
      t, run = round(float(self.d.time), 3), self._again[side]
      if run is None or run["phase"] != self.phase[side] or t - run["to"] > BLOCKED_S:
        run = self._again[side] = {"t": t, "to": t, "side": side, "phase": self.phase[side],
                                   "n": 0, "kept": 0}
        if self.on_solve_again is not None:
          self.on_solve_again(run)
      run["to"], run["n"], run["kept"] = t, run["n"] + 1, run["kept"] + (again == "kept")
    return q, ep, er

  def _reaching(self, side: str, pos: np.ndarray, rot) -> np.ndarray | None:
    """The arm's joints that put the grip at `pos` and `rot` in the posture
    held -- on the robot's model of itself -- or None where none does."""
    q, ep, er = self._follow(side, pos, rot)
    return q if ep <= REPLAN_M and er <= REPLAN_ROT else None

  def hold_posture(self, height: float, pitch: float, waist: float = 0.0) -> None:
    """The posture to stand in, its legs' held by their own loop
    (`TRIM_RATE`), the waist turned to `waist`, rad, to the left positive --
    in place of a stand an arm's way home was keeping (`stand_home`), and one a
    press may end (`_press_stops`). The posture held asked again, as another
    hand's next move asks it first (`posture_for`), is no other: one a press or
    the body's toes ended stays so, its trim still while the arm presses on
    (`_pressed_on`)."""
    self.stand_home, self.posture_must = False, False
    if tuple(self.posture) != (height, pitch, waist):
      self.press_ended = None
    self.posture = np.array([height, pitch, waist], dtype=float)
    self.stand.ask(*(self.posture[:2] + self.trim))

  def turn_waist(self, waist: float) -> None:
    """The posture's waist alone turned to `waist`, rad (its command walks
    there, `turned`): the friction's calibration (`friction`)."""
    self.posture[2] = float(waist)

  def waist_home(self) -> bool:
    """Whether the waist is home: its posture's angle zero, commanded there,
    and its driver reading it within `HOME_RAD` (a walk and a get-up hold it
    there: neither policy knows it) -- or, a fresh reach's before its first
    reading, commanded there alone: a body boots and stands up with it home."""
    sensed = self.sensed[self.self_model.waist]
    read = ~np.isnan(sensed)
    return bool(not self.posture[2:].any() and not self.waist_cmd.any()
                and (np.abs(sensed[read]) <= HOME_RAD).all())

  def hold_waist(self) -> None:
    """Once a physics step while the get-up has every other joint: the
    waist walked home to zero (`turned`) and held there stiff, nothing
    read -- no model of itself is posed while it tumbles."""
    if self.steps % self.every == 0:
      self.posture[2:] = 0.0
      self._turn_waist(self.every * self.m.opt.timestep, np.zeros(len(hm.WAIST)))
    self.steps += 1

  def _turn_waist(self, dt: float, feed: np.ndarray, pace: float = 1.0) -> None:
    """The waist's command one step toward the posture's angle (`turned`), at
    `pace`, sent."""
    self.waist_cmd, self.waist_speed = turned(self.waist_cmd, self.waist_speed,
                                              self.posture[2:], dt, pace)
    self.waist.command(self.waist_cmd, feed)

  def held_pitch(self) -> float:
    """The trunk's pitch the posture is held at, rad, by the robot's own
    reckoning: what the standing policy is asked once it is shown it (what
    it is shown on its way there), less the trim that ask carries, which
    only takes up what the policy misses by -- none where the ask is held
    at the deepest bow the policy trained on (`PITCH_RANGE`): taken off
    there too, an 8 s stand's trim (1.3 deg) read the floor's held bow
    2.3 deg tipped, not 1.5. Exactly 0 at the stand. The fall watch reads
    a tip off it or off upright, the nearer (`getup.FallWatch`, #520,
    #724)."""
    shown = self.stand.goal if self.stand.settled else self.stand.posture
    plan = float(self.posture[1])
    carried = min(max(plan + float(self.trim[1]), PITCH_RANGE[0]), PITCH_RANGE[1]) - plan
    return float(shown[1]) - carried

  def set_joints(self, side: str, q) -> None:
    """The arm to joint angles `q` (its six, `hm.ARM` order) in joint space
    and held there: the motor level's (`Body.ramp_routine`), its hand's
    goal let go, and a carry it held (#682)."""
    self.goal[side] = self.cmd[side] = None
    self.outs[side] = []
    self.carry_q[side] = None
    self.half[side] = False
    self.q_to[side] = np.asarray(q, dtype=float).copy()
    self.looking[side] = False
    self._sent(side)
    self.phase[side] = "joints"
    self.homing[side] = False

  def stiffen(self, side: str, stiffness: float) -> None:
    """The stiffness the hand's commands carry from now (a share of
    `model.ARM_GAIN_SCALE`'s gains)."""
    if self.goal[side] is not None:
      self.goal[side].stiffness = stiffness

  def move_goal(self, side: str, pos) -> None:
    """While holding: the hand's goal moved (a pull is the goal drawn back
    with a low stiffness), its command walking there on its line -- a
    `pull`, which pushes on what it holds and so never stops for it."""
    self.goal[side].pos = np.asarray(pos, dtype=float)
    self.speed[side] = HAND_SPEED
    self._sent(side)
    self.phase[side] = "pull"

  def retreat(self, side: str, approach: float = APPROACH_M) -> None:
    """Out along the line it came in on, then home its own way
    (`way_home`); the posture back to the stand. A hand caught on its way out
    from rest came in along none, and goes home from where it is (`lineless`).
    An arm on its way home already goes on."""
    if self.phase[side] in ("rest", "home", "retreat"):
      return
    # ...read before `_sent` takes it
    caught = self.lineless[side] and self.phase[side] != "move"
    self.lifted[side], self._shove[side] = 0, 0.0
    self._sent(side, watched=True, home=True)
    if caught:
      # ...a hand stopped on its way out from rest came in along no line: 8 cm
      # back along its fingers lifted a chest's lid by its side and dropped it
      # (SimNotes, "A hand caught on its way out goes home from where it is")
      self.hand_eased.setdefault("home", []).append([round(float(self.d.time), 3), side])
    if caught or self.phase[side] in ("joints", "move", "held") or self.cmd[side] is None:
      # an arm moved joint by joint (`set_joints`), still walking out to its
      # pre-grasp or stopped there, or held where its way home stopped
      # (`HELD_S`), has no line to come out along: home from where its command
      # is (unhandled, a withdraw waited forever)
      self._go_home(side)
      return
    self.goal[side] = pregrasp(self.goal[side], approach)
    self.speed[side] = HAND_SPEED
    self.looking[side] = False
    self.phase[side] = "retreat"

  def way_home(self, side: str, refuse: bool = False) -> list[np.ndarray] | None:
    """The joint targets an arm walks home through from its command, judged
    on the robot's model of itself as it stands (`HOME_DIP_M`): its rest
    alone -- or, where that walk takes some part of the arm further ahead
    than the robot's front (`front`) and lower than the lowest of it there
    now, the side way: rolled out to its side (`HOME_ROLL`), its other
    joints home but its shoulder pitched back (`HOME_BACK`), its roll, then
    its pitch. The side way only where it dips less. With the body off the
    stand, bowed, crouched or turned, and going home beside the arm, both are
    read on it as it goes (`_turning_home`). A hand that let go of what it
    pulled goes elbow first instead (`gave`, `_elbow_way`), but where such a
    body leaves straight clear. Where another robot stands by (`keep_out`,
    #678), the way judged against its body as it stands and stood up
    (`_kept_off`): None where every way crosses it and `refuse`, else the one
    that comes least near it."""
    return self._judged(side, self.q_cmd[side].copy(), self.home_to(side), out=False,
                        poses=(None, (0.0, 0.0, 0.0)), refuse=refuse)

  def home_to(self, side: str, carry=None) -> np.ndarray:
    """Where an arm's way home ends: the carry pose a walk carries it at
    (`carry_q`, or `carry` given), else its rest."""
    q = self.carry_q[side] if carry is None else carry
    return (self.rest[side] if q is None else np.asarray(q, dtype=float)).copy()

  def home_clear(self, side: str, carry=None) -> bool:
    """Whether some way home -- to its carry pose, carried (`home_to`) --
    keeps off every other robot's body (#678), judged from where it will
    begin (`_home_from`): False sets `kept`, nothing moved; True with none
    by."""
    self.judged_home[side] = None
    if not len(self.keep_out):
      return True
    q0 = self._home_from(side)
    way = self._judged(side, q0, self.home_to(side, carry), out=False,
                       poses=(None, (0.0, 0.0, 0.0)), refuse=True)
    if way is not None:
      self.judged_home[side] = (q0, [np.asarray(w, dtype=float).copy() for w in way],
                                self._posture_goes_too(side, self.home_to(side, carry)),
                                self.turned[side])
    return way is not None

  def carry_pose(self, side: str) -> np.ndarray:
    """The arm's six joints a walk carries a hand at (#682): `CARRY_POSE`'s
    shoulder and elbow (mirrored for the right), its wrist's pitch and roll
    the ones that keep the hand turned as it is now against the floor --
    the floor's up in the hand's own frame as it is held now -- the turn its
    command keeps (as `carry` keeps it), else its model as last posed, never
    its joints read again (each read draws on their noise, and a check
    before a walk would move the flight) -- so what it holds is kept as it
    is: level, lifted level. ⚠ SOLVED ON THE STATUE OF THE STAND (`statue`,
    posture 0), where a walk carries it, never the posture it holds now:
    solved bowed, a plate lifted from a reach's 0.3 rad bow was carried 15-17
    deg tipped once the trunk stood up. Each joint `arms.RANGE_MARGIN` inside
    its range; never what the hand holds, which it cannot know."""
    if self.cmd[side] is not None and self.cmd[side].rot is not None:
      r_now = np.asarray(self.cmd[side].rot, dtype=float)
    else:
      r_now = self.self_model.grip_pose(side)[1]
    up = r_now.T @ np.array([0.0, 0.0, 1.0])
    sm = self._planner_model()
    idx = sm.arm[side]
    lo = sm.ranges[idx, 0] + RANGE_MARGIN
    hi = sm.ranges[idx, 1] - RANGE_MARGIN
    q = seed(side, (*CARRY_POSE, 0.0, 0.0))
    q[:4] = np.clip(q[:4], lo[:4], hi[:4])
    arms = self._arms()
    arms.update({f"{side}_{j}": float(v) for j, v in zip(hm.ARM, q)})
    q0 = np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES])
    statue(sm, (0.0, 0.0, 0.0), q0, arms=arms, fast=True)
    wp, wr = hm.ARM.index("wrist_pitch"), hm.ARM.index("wrist_roll")
    adr = sm.qadr[idx]
    grip = sm.grip[side]

    def off(p_: float, r_: float) -> float:
      q[wp], q[wr] = p_, r_
      sm.d.qpos[adr] = q
      mujoco.mj_kinematics(sm.m, sm.d)
      have = sm.d.site_xmat[grip].reshape(3, 3).T @ np.array([0.0, 0.0, 1.0])
      return float(np.arccos(np.clip(have @ up, -1.0, 1.0)))

    best = (math.inf, 0.0, 0.0)
    for p_ in np.linspace(lo[wp], hi[wp], CARRY_GRID[0]):
      for r_ in np.linspace(lo[wr], hi[wr], CARRY_GRID[1]):
        e = off(p_, r_)
        if e < best[0]:
          best = (e, p_, r_)
    _, p0, r0 = best
    for p_ in np.linspace(max(lo[wp], p0 - CARRY_FINE), min(hi[wp], p0 + CARRY_FINE), 21):
      for r_ in np.linspace(max(lo[wr], r0 - CARRY_FINE), min(hi[wr], r0 + CARRY_FINE), 21):
        e = off(p_, r_)
        if e < best[0]:
          best = (e, p_, r_)
    q[wp], q[wr] = best[1], best[2]
    sm._set_arm(side, q)
    return q.copy()

  def drop_carry(self, side: str) -> None:
    """An arm carried no longer (#682): its way home is its rest again --
    a let-go's, a withdraw's -- and a grip taken half a turn round is over."""
    self.carry_q[side] = None
    self.half[side] = False

  def carried(self, side: str) -> bool:
    """Whether an arm is held at the carry pose a walk took it to (#682)."""
    return self.phase[side] == "carried" and self.carry_q[side] is not None

  def _home_from(self, side: str) -> np.ndarray:
    """Where an arm's way home will begin (`retreat`): a hand on its line in
    comes out along it first, to its pre-grasp `APPROACH_M` back along its
    fingers -- solved on its model of itself as it stands, from where the
    arm is commanded -- else its command, a hand with no line in behind it
    (`lineless`) too."""
    q = self.q_cmd[side].copy()
    if (self.phase[side] in ("rest", "home", "joints", "move") or self.cmd[side] is None
            or self.goal[side] is None or self.lineless[side]):
      return q
    pre = (self.goal[side] if self.phase[side] == "retreat"
           else pregrasp(self.goal[side], APPROACH_M))
    sm = self._planner_model()
    sm.q = self.self_model.q.copy()
    sm.d.qpos[:] = self.self_model.d.qpos
    sm._set_arm(side, q)
    got, ep, _ = sm.solve(side, pre.pos, pre.rot)
    return got if ep <= REPLAN_M else q

  def way_out(self, side: str, q_to, posture=None, refuse: bool = True,
              own: bool | None = None) -> list[np.ndarray] | None:
    """The joint targets an arm walks out through from its command to `q_to`,
    a reach's pre-grasp: the way home's judgment from its other end --
    `q_to` alone, or, from an arm with none of it ahead of the robot's front
    whose walk there takes some part of it further ahead and lower than the
    lowest of it there at `q_to`, the side way home walked back. The side
    way only where it dips less. Judged as the robot stands, never in the
    posture the reach then takes: of 151 reaches planned in a crouch or a
    bow, 10 judged otherwise there, each straight where standing it was the
    side way (#560). Where another robot stands by (`keep_out`, #678),
    judged against its body as it stands and in `posture` (`_kept_off`):
    None where every way crosses it and `refuse`, else the one that comes
    least near it. From a hand already out, judged against its own trunk
    too (`_own_kept`, #722): None where every way passes through it and
    `own` (None: as `refuse`), else the one that comes least near it."""
    return self._judged(side, self.q_cmd[side].copy(), np.asarray(q_to, dtype=float).copy(),
                        out=True, poses=(None, posture), refuse=refuse,
                        own=refuse if own is None else own)

  def _judged(self, side: str, q0, q1, out: bool, poses=(None,),
              refuse: bool = False, own: bool = False,
              beside: bool = True) -> list[np.ndarray] | None:
    """The joint targets from `q0` to `q1` on the robot's model of itself
    as it stands (`HOME_DIP_M`): `q1` alone, or the side way (`_side_way`,
    walked back going `out`) where straight takes some part of the arm
    further ahead than the robot's front (`front`) and lower than the
    lowest of it there at the end over the work -- `q0` going home, `q1`
    going out -- and the side way dips less; a hand already out going out,
    straight, kept off its own trunk (`_own_kept`). With another robot by,
    the first way of today's, straight, the side way and the way drawn in
    that keeps off it (`_kept_off`). A way home beside which the posture goes
    home too is then read on the body as it goes, unless not `beside`
    (`_turning_home`).
    A HAND THAT LET GO OF WHAT IT PULLED GOES HOME ELBOW FIRST (`gave`; SimNotes,
    "A hand that let go of a lid goes home elbow first"): straight and the side
    way both begin by carrying the open hand on, ahead or aside, and at a
    chest's shut lid that went through its handle and threw it open. That way is
    asked of another robot before today's, and never handed to `_turning_home`,
    which chooses between those two alone. ⚠ NOT WHERE THE BODY GOING HOME BESIDE
    IT LEAVES STRAIGHT CLEAR (`_picked_turning`). ⚠ NOR WITH NONE OF THE ARM
    AHEAD: at a drawer pulled close the side way swept a jaw into its face
    (`_dips`). ⚠ NOR TO A CARRY POSE, NOR FOR A PLAN'S QUESTION (`_returns`, not
    `beside`): the reach that is asked for takes the mark."""
    elbow = bool(self.gave[side] and beside and np.array_equal(np.asarray(q1, dtype=float), self.rest[side])
                 and self._ahead(side, q0))
    sm = self._planner_model()
    sm.q = self.self_model.q.copy()
    sm.d.qpos[:] = self.self_model.d.qpos
    pick, dips = self._picked(sm, side, q0, q1, out)
    if elbow and self._posture_goes_too(side, q1):
      # ...but as any hand where the body going home beside it leaves straight clear: low at a
      # shelf, the arm sent out to its side went under a cart's top as the trunk came up
      self._pose_planner(sm, None)
      turned, _ = self._picked_turning(sm, side, q0, q1, dips)
      elbow = turned is None or not _same_way(turned, [np.asarray(q1, dtype=float)])
    if elbow:
      pick = _elbow_way(side, q0, q1)
    clear = None
    if out and dips is None:
      # ...a hand already out (`_picked`): its way judged against its trunk
      pick, clear = self._own_kept(sm, side, q0, q1, pick, own)
      if pick is None:
        return None
    way = pick if not len(self.keep_out) else self._kept_off(
      sm, side, q0, q1, out, pick, dips, poses, refuse, clear)
    if not out:
      self.turned[side] = None
      if beside and not elbow and self._posture_goes_too(side, q1):
        way = self._turning_home(sm, side, q0, q1, pick, way, dips, poses)
    return way

  def _own_kept(self, sm, side, q0, q1, pick, refuse):
    """A WAY OUT FROM A HAND ALREADY OUT KEEPS OFF THE ROBOT'S OWN TRUNK
    (#722; `OWN_CLEAR_M`; SimNotes, "A way out from a hand already out"):
    `pick` (today's, straight) where its arm keeps that much room from the
    trunk above the waist all the way, its end included (`own_rooms`) -- or,
    each of its parts begun nearer one of the trunk's, goes no nearer that
    one -- else the first of the side way and the
    way drawn in that keeps so and dips no deeper over the work than going
    straight on (as `_kept_off` judges a hand already out); else `own` saying
    how, and None where `refuse`, or of those ways the one that comes least
    near it, `own` saying how near -- straight where the pre-grasp itself
    lies in the trunk, every way ending there. Returns that way, and the
    judge of any other (`_kept_off`'s) -- none where no way keeps clear: then
    another robot's ways are weighed as #678 weighs them. ⚠ NEVER A WAY FROM A HAND
    AT REST: there the plan's pre-grasp itself could lie in the trunk, and
    refused, our cube's set-out 7 lost its pass; since #726 a procedure's
    plan keeps it off (`plan`'s `own`), so it could be judged -- not yet."""
    own = own_model(self.head_kind)
    rooms: dict = {}

    def rooms_of(w) -> np.ndarray:
      key = b"".join(np.asarray(x, dtype=float).tobytes() for x in w)
      if key not in rooms:
        rooms[key] = own_rooms(own, side, q0, w)
      return rooms[key]
    # ...each pair of parts no nearer than it began, where it began nearer
    need = np.minimum(OWN_CLEAR_M, rooms_of([])) - OWN_SLACK_M

    def short(w) -> float:
      return float((rooms_of(w) - need).min())

    def clear(w) -> bool:
      return short(w) >= 0.0
    if clear(pick):
      return pick, clear
    best_way = pick
    # ...every way ends at the pre-grasp: one in the trunk leaves no way clear
    if (own_rooms(own, side, q1, []) >= need).all():
      self._pose_planner(sm, None)
      dips = _dips(sm, side, q0, q1, front(sm, side, self.rest[side]))
      deepest = max(HOME_DIP_M, dips(pick))
      # ...today's is straight (`_picked`): the side way, then the way drawn in
      for w in (_aside(side, q0, q1, True), _tucked_way(side, q0, q1)):
        if dips(w) > deepest + 1e-9:
          continue
        if clear(w):
          return w, clear
        if short(w) > short(best_way):
          best_way = w
    r = rooms_of(best_way)
    i = int(np.argmin(r - need))
    part = own.upper[i % len(own.upper)]
    self.own[side] = {"part": "torso" if part == "torso" else "head", "m": round(float(r[i]), 3)}
    return (None, clear) if refuse else (best_way, None)

  def _picked(self, sm, side: str, q0, q1, out: bool):
    """`_judged`'s way with nobody by, and how far a way dips (`_dips`; None
    for a hand already out, whose way is never judged so: `_own_kept` and
    `_kept_off` judge another against it)."""
    ahead = front(sm, side, self.rest[side])
    if out:
      sm._set_arm(side, q0)
      if (outline(sm, side)[:, 0] > ahead).any():
        # a hand already out sweeps nothing aside on its way to the next
        return [q1], None
    dips = _dips(sm, side, q0, q1 if out else q0, ahead)
    if (not out and not np.array_equal(np.asarray(q1, dtype=float), self.rest[side])
            and self.grippers[side].gap_mean < CARRY_THIN_M):
      # ...a carried arm's way, home to its carry pose (`home_to`), holding
      # something thin (`CARRY_THIN_M`): by its hand's descent further out
      # than both where it began and its carry pose (`CARRY_AHEAD_M`), the
      # side way where straight comes down more
      straight = carry_descent(sm, side, q0, [q1])
      if straight <= HOME_DIP_M:
        return [q1], dips
      aside = _aside(side, q0, q1, out)
      return (aside if carry_descent(sm, side, q0, aside) < straight else [q1]), dips
    straight = dips([q1])
    if straight <= HOME_DIP_M:
      return [q1], dips
    aside = _aside(side, q0, q1, out)
    return (aside if dips(aside) < straight else [q1]), dips

  def _off_stand(self) -> tuple[float, float]:
    """Where the body stands off the stand, by the robot's own reckoning: the
    height, m, and the pitch, rad, its legs are shown, less the trim -- each 0
    where the stand would not move it: what they are shown is within `SETTLED` of
    what it asks of them (`hold_posture`: the trim, held inside what the policy
    trained on). ⚠ Asked of the difference alone, a robot at the stand read off it
    in 8 % of its ticks: a trim a crouch left stays while the ask is held at the
    end of its range."""
    low, high = zip(HEIGHT_RANGE, PITCH_RANGE)
    moves = np.abs(self.stand.posture - np.clip(self.trim, low, high)) > SETTLED
    return tuple(float(v) for v in np.where(moves, self.stand.posture - self.trim, 0.0))

  def _posture_goes_too(self, side: str, q1) -> bool:
    """Whether some of the body's posture walks home beside an arm on its way to
    `q1`: its height or its bow off the stand (`_off_stand`) or its waist turned,
    `q1` the arm's rest, and no other hand still out (`_go_home` asks the stand
    then). ⚠ Two more go home beside it and are judged on the body held: an arm
    on its way to its carry pose, and the first home of two hands out."""
    return bool((self.waist_cmd.any() or any(self._off_stand()))
                and np.array_equal(np.asarray(q1, dtype=float), self.rest[side])
                and all(p in (*AT_EASE, "home") for s, p in self.phase.items() if s != side))

  def _turning_home(self, sm, side: str, q0, q1, held, way, dips, poses):
    """A WAY HOME IS JUDGED ON THE POSTURE ITS COMMANDS TAKE HOME (#837; SimNotes,
    "A way home judged on the posture going home beside it"): the way
    `_picked_turning` picks, for `way`, what the judgment on the body held as it
    stands took (`dips`, its judge; `held`, its own pick: picked again, another
    robot that closed it is not asked of again). ⚠ With another robot by, only
    where that pick keeps off it as the robot stands and stood up (`_kept_off`,
    asked of that pick alone) and all the way home (`_swept_clear`), else `way`
    and all it said: the side way beside a turning waist dips nothing, and
    holding every other way to that left an arm no way home where today's kept
    clear. ⚠ NOR STRAIGHT FOR A WAY OUT TO ITS SIDE WHERE A TOUCH ENDED THE HAND'S
    LAST MOVE (`touched`): what stopped it is by the hand still, and in no judge
    -- a jaw lying on a door's top edge went straight down onto it and was held
    there. Sets `turned`: each judge's dips of straight and the side way, m, the
    way each took (`was`, `took`), and, where the picks and the ways differ, whose
    was taken (`by`: "turning", else why not: "held", another robot in it, or
    "touched"). ⚠ None of the arm ahead as it stands (`_ahead`), `way`:
    the stand waits for the arm then, but where the posture is still walking or the
    other arm goes home too (`_go_home`)."""
    if not self._ahead(side, q0):
      return way
    self._pose_planner(sm, None)
    pick, said = self._picked_turning(sm, side, q0, q1, dips)
    if pick is None:
      return way
    ways = {"straight": [q1], "side": _aside(side, q0, q1, False), "tucked": _tucked_way(side, q0, q1)}

    def name(w) -> str:
      return "none" if w is None else next(n for n, v in ways.items() if _same_way(v, w))
    said["was"] = name(way)
    if not _same_way(pick, held) and (way is None or not _same_way(pick, way)):
      kept = self.kept[side]
      if self.touched[side] and _same_way(pick, ways["straight"]):
        said["by"] = "touched"
      elif not len(self.keep_out) or (
          self._kept_off(sm, side, q0, q1, False, pick, dips, poses, True, lambda w: False) is not None
          and self._swept_clear(sm, side, q0, pick)):
        way, said["by"] = pick, "turning"
      else:
        self.kept[side], said["by"] = kept, "held"
    self.turned[side] = {**said, "took": name(way)}
    return way

  def _beside(self, q0, ways) -> list[tuple]:
    """The body's commands and the arm's as both go home, the arm from `q0`
    through `ways`, each on its own clock (`swing_clock`): ((height, pitch,
    waist), arm) at each look, the height and the pitch from where the body
    stands (`_off_stand`) at the rates its legs are shown."""
    return [((h, p, w), q) for _, h, p, w, q in swing_clock(
      self._off_stand(), (0.0, 0.0, 0.0), float(self.waist_cmd[0]), float(self.waist_speed[0]),
      q0, ways, self.every * self.m.opt.timestep)]

  def _body_home(self, sm):
    """`sm` posed as the body stands (`_off_stand`, the waist where it is
    commanded), and what poses it at a moment of its way to the stand (height,
    pitch, waist): between those two statues, the trunk taken straight from one to
    the other, as a reach's swing walks it (`_trunk`). A way home dips on it as on
    a statue at each look, over 125 of them, at an eighth of the time; ahead, an
    arm is up to 2 cm off that statue's, midway. ⚠ ITS LEGS ARE THE STAND'S ALL
    THE WAY: where its feet are is read before it is walked."""
    begin = (*self._off_stand(), float(self.waist_cmd[0]))
    lean = self._lean()
    # ...the stand's own, asked already or not: a posture asked is posed as the body
    # holds it (`Lean.at`), and a trunk still down then never came up
    self._pose_planner(sm, (0.0, 0.0, 0.0), lean and replace(lean, at=None))
    b = sm.d.qpos.copy()
    self._pose_planner(sm, begin)
    a = sm.d.qpos.copy()
    waist = sm.qadr[sm.waist]

    def at(height: float, pitch: float, turn: float) -> None:
      fh, fp, fw = (_progress(x, x0, 0.0) for x, x0 in zip((height, pitch, turn), begin))
      f = fp if fp is not None else fh if fh is not None else fw if fw is not None else 1.0
      q = sm.d.qpos
      q[:] = b
      q[:2] = a[:2] + (b[:2] - a[:2]) * f
      q[2] = a[2] + (b[2] - a[2]) * (fh if fh is not None else f)
      q[3:7] = _slerp(a[3:7], b[3:7], f)
      q[waist] = turn
    return at

  def _swept_clear(self, sm, side: str, q0, ways) -> bool:
    """Whether an arm going home through `ways` as its body goes to the stand
    keeps off every other robot all along (`_beside`, `_body_home`; each 2 deg of
    waist at most) -- begun nearer, going no nearer, as `_kept_off` has it. ⚠ The
    arm is taken to be on its command, where a reach's swing allows it
    `SWING_ARM_LAG_S` behind: of 482 places of a robot, one fell short so, by
    under 0.5 mm."""
    at, rooms = self._body_home(sm), []
    for body, q in self._beside(q0, ways):
      at(*body)
      rooms.append(room(sm, side, q, [], self.keep_out))
    return min(rooms) >= min(OTHER_CLEAR_M, rooms[0])

  def _picked_turning(self, sm, side: str, q0, q1, dips):
    """`_picked`'s choice between straight and the side way, each read with the
    body going to the stand beside the arm (`_dips_turning`), and what both judges
    read (`still`, by `dips`, and `turning`); (None, None) where none of the arm
    is ahead. ⚠ Judged on the body held as it stands, turned 60 deg with a
    shoulder ahead, "out to its side" lay out over the table, the two ways tied
    to a millimetre, and the tie went straight down over the tray: the open jaw
    dragged the plate just set down 5-12 cm. ⚠ And bowed 46-54 deg at a low
    shelf straight read 35-47 cm of a dip that a body coming up never makes, and
    the side way wedged the arm under a cart's top: 15 of 17 fell.
    ⚠ The bar is `HOME_RISE_DIP_M`, the whole way, where the trunk comes up beside
    the arm -- as it sets off as low, or as bowed, as the least a plan's posture is
    (`LEAST_POSTURE`, within `SETTLED`) -- else `HOME_DIP_M`: a straight way's dip
    comes last, 2.3-2.8 s in, the trunk up by then. ⚠ Opened by any of it off the
    stand, 5 of 177 recorded arms went straight with the body put 6 mm low, up to 5
    cm down over the work. ⚠ The commands are not the body: one held back leaves the
    arm to come down over the work."""
    turning = self._dips_turning(sm, side, q0)
    if turning is None:
      return None, None
    straight, aside = [q1], _aside(side, q0, q1, False)
    a, b = turning(straight), turning(aside)
    self._pose_planner(sm, None)
    said = {"still": [round(dips(w), 3) for w in (straight, aside)],
            "turning": [round(a, 3), round(b, 3)]}
    height, pitch = self._off_stand()
    low, bowed = np.array(LEAST_POSTURE) - SETTLED
    least = HOME_RISE_DIP_M if -height >= low or pitch >= bowed else HOME_DIP_M
    return (aside if a > least and b < a else straight), said

  def _dips_turning(self, sm, side: str, q0):
    """`_dips` for an arm going home from `q0` as its body goes to the stand: a
    function of the way, m, the height, the bow, the waist and the arm each on its
    own command's clock (`_beside`), the body between two statues (`_body_home`)
    and the robot's front read at each moment. None where none of the arm is ahead
    of the front at the start. ⚠ ITS TOES ARE READ ONCE, as it sets off, planted:
    off the walked body, whose legs are the stand's, a dip was 18 cm wrong. Leaves
    the planner's model posed at the way's end (`_pose_planner` puts it back)."""
    at = self._body_home(sm)
    toe = toes(sm)
    ahead: dict = {}      # ...by the body: one for both ways, and for all of a way once it stands

    def lowest(body: tuple, arm) -> float | None:
      at(*body)
      if body not in ahead:
        ahead[body] = front(sm, side, self.rest[side], toe)
      sm._set_arm(side, arm)
      p = outline(sm, side)
      p = p[p[:, 0] > ahead[body]]
      return float(p[:, 1].min()) if len(p) else None
    low = lowest((*self._off_stand(), float(self.waist_cmd[0])), q0)
    if low is None:
      return None

    def dips(ways) -> float:
      worst = 0.0
      for body, q in self._beside(q0, ways):
        there = lowest(body, q)
        if there is not None:
          worst = max(worst, low - there)
      return worst
    return dips

  def _mark_turned(self, side: str, said: dict) -> None:
    """`homes_turned`, for a flight's row: one more way home gone that was read
    with the posture going home (`said`, `turned`'s), and, where that picked another
    way than the body held still, when, whose arm and what it said -- whether
    it was taken or another robot stood in it (`by`)."""
    kept = self.homes_turned
    kept["read"] += 1
    if "by" in said:
      kept["changed"] += said["by"] == "turning"
      kept["ways"] = [*kept["ways"], {"t": round(float(self.d.time), 3), "side": side,
                                      **said}][-TURNED_KEPT:]

  def _kept_off(self, sm, side, q0, q1, out, pick, dips, poses, refuse, clear=None):
    """A HAND'S WAY KEEPS OFF ANOTHER ROBOT'S BODY (#678; SimNotes, "The
    arms keep off the other robot"): the first of today's way (`pick`),
    straight, the side way and the way drawn in (`_tucked_way`) whose arm
    keeps `OTHER_CLEAR_M` off every body of `keep_out` (`room`) -- an arm
    begun nearer only going no nearer -- in each of `poses` (None as the
    robot stands, else a posture's statue), and dips no deeper over the
    work than `pick` (a hand already out: than going straight on, judged as
    the arm stands at its end): #539's and #560's rule kept whole, so at a
    counter, where today's way out is the side way, none other is taken.
    Else, `kept` saying how (the nearest robot's middle, stance frame),
    None where `refuse`, or of those ways the one that comes least near it:
    what the loop's own moves take once they have waited
    (`HumanoidMission.ARM_WAIT_S`) -- at a counter, today's. A way out
    another than `pick` keeps off the robot's own trunk too (`clear`,
    `_own_kept`'s)."""
    ways = [pick] + [w for w in ([np.asarray(q1, dtype=float).copy()], _aside(side, q0, q1, out),
                                 _tucked_way(side, q0, q1)) if not _same_way(w, pick)]
    self._pose_planner(sm, None)
    if dips is None:
      # ...a hand already out: another way dips no deeper under the lowest
      # of the arm ahead at its end than going straight on does
      dips = _dips(sm, side, q0, q1, front(sm, side, self.rest[side]))
    deepest = max(HOME_DIP_M, dips(pick))
    posed: dict = {}
    best, best_way = -math.inf, pick
    for i, w in enumerate(ways):
      self._pose_planner(sm, None)
      if i and (dips(w) > deepest + 1e-9 or (clear is not None and not clear(w))):
        continue
      worst = math.inf
      for k, pose in enumerate(poses):
        # ...each posture's statue balanced once a judgment, and the room
        # its arm begins with there
        if k in posed:
          sm.q[:], sm.d.qpos[:], start = posed[k]
          mujoco.mj_kinematics(sm.m, sm.d)
        else:
          self._pose_planner(sm, pose)
          start = room(sm, side, q0, [], self.keep_out)
          posed[k] = (sm.q.copy(), sm.d.qpos.copy(), start)
        worst = min(worst, room(sm, side, q0, w, self.keep_out) - min(OTHER_CLEAR_M, start))
      if worst > best:
        best, best_way = worst, w
      if worst >= 0.0:
        self.kept[side] = None
        return w
    c = np.asarray(self.keep_out, dtype=float).reshape(-1, 2)
    k = int(np.argmin(np.hypot(c[:, 0], c[:, 1])))
    self.kept[side] = {"home": not out, "m": round(float(np.hypot(*c[k])), 2),
                       "x": round(float(c[k, 0]), 2), "y": round(float(c[k, 1]), 2),
                       "short": round(-best, 3)}
    return None if refuse else best_way

  def _pose_planner(self, sm, pose, lean: Lean | None = None) -> None:
    """`sm` as the robot stands (None), or in posture `pose`'s statue, leaning as
    it reads itself now, or as `lean` says."""
    if pose is None:
      sm.q = self.self_model.q.copy()
      sm.d.qpos[:] = self.self_model.d.qpos
      mujoco.mj_kinematics(sm.m, sm.d)
      return
    q0 = np.array([hm.stand_qpos().get(n, 0.0) for n in hm.JOINT_NAMES])
    statue(sm, tuple(float(v) for v in pose), q0, arms=self._arms(),
           lean=lean or self._lean(), fast=True)

  def _ahead(self, side: str, q=None) -> bool:
    """Whether some part of the arm as commanded, or at `q`, stands further ahead
    than the robot's front (`front`), on its model of itself as it stands: where
    none does, its way home was judged straight, unchecked (`_picked`)."""
    sm = self._planner_model()
    sm.q = self.self_model.q.copy()
    sm.d.qpos[:] = self.self_model.d.qpos
    ahead = front(sm, side, self.rest[side])
    sm._set_arm(side, self.q_cmd[side] if q is None else q)
    return bool((outline(sm, side)[:, 0] > ahead).any())

  def _go_home(self, side: str) -> None:
    """The arm on its way home (`way_home`), its goal let go; the posture
    back to the stand once no hand is out -- or, off the stand with none of
    the arm ahead of its front, once its command is home. The mark of a hand
    that let go of what it pulled (`gave`) ends as its way home is chosen: held
    on it and sent home again, the arm goes as any."""
    self.goal[side] = self.cmd[side] = None
    self.outs[side] = []
    self.looking[side] = False
    if self.carry_q[side] is None:
      # ...home to its rest: only a piece carried at the side keeps its grip (`half`)
      self.half[side] = False
    # ...the way home a judgment found clear, where the arm begins it as it
    # was judged (#678: judged afresh from a start a few mm off, a way clear
    # by a hair could cross the other robot unrefused)
    judged, self.judged_home[side] = self.judged_home[side], None
    if judged is None or np.abs(self.q_cmd[side] - judged[0]).max() > HOME_RAD:
      way = self.way_home(side)
    elif judged[2] == self._posture_goes_too(side, self.home_to(side)):
      way, self.turned[side] = judged[1], judged[3]
    else:
      # ...judged while the other hand was out too, and it has gone home since:
      # the posture goes with this one. Only the pick made on the body going home
      # is taken for the way found clear: another robot read 2 cm off would change
      # the rest
      way = self.way_home(side, refuse=True)
      if (self.turned[side] or {}).get("by") != "turning":
        way, self.turned[side], self.kept[side] = judged[1], judged[3], None
    if self.turned[side] is not None:
      self._mark_turned(side, self.turned[side])
    self.rise_home[side] = (self.turned[side] or {}).get("by") == "turning"
    if _same_way(way[1:], _side_way(side, way[0], way[-1])):
      # ...by the elbow's way (`_elbow_way`), told as it sets off
      self.hand_eased.setdefault("elbow", []).append([round(float(self.d.time), 3), side])
    self.gave[side] = False
    self.homes[side] = [w.copy() for w in way]
    self.q_to[side] = self.homes[side].pop(0)
    self.phase[side] = "home"
    self.homing[side], self.held_for[side], self._stall[side] = True, 0.0, 0.0
    self._back[side] = 0.0
    # ...and the stand once no hand is out at its work -- one carried at the
    # side is none (#682); kept the reach's bow, a withdraw left it bowed --
    # but off the stand, an arm with none of it ahead of the robot's front
    # has its command home first (`_update`). ⚠ ITS WAY HOME WAS JUDGED
    # STRAIGHT, UNCHECKED, ON ITS MODEL AS IT STANDS (#693): asked as the arm
    # set off, the stand carried a hand its bow kept behind the toes 3.4 cm
    # past them and down onto a counter's top, and tipped the robot over
    # backward. ⚠
    # NEVER AN ARM AHEAD: held as it came home, a crouch's side way swept the
    # jaws into a cupboard's opened door, and a turn held to the end swung
    # the hanging arm into a table's leg (the check lost 3 doors and 23
    # tables of 32). ⚠ NOR WITH THE OTHER ARM GOING HOME TOO, judged apart,
    # NOR A POSTURE STILL WALKING to a plan a retreat cut short (`settled`):
    # neither is the posture the way was judged in
    if all(p in (*AT_EASE, "home") for p in self.phase.values()):
      alone = [s for s in hm.SIDES if self.phase[s] == "home"] == [side]
      if self.posture.any() and alone and self.stand.settled and not self._ahead(side):
        self.stand_home = True
      else:
        self.hold_posture(0.0, 0.0)

  def _home_again(self, side: str) -> None:
    """An arm on a way home chosen for a body coming up beside it (`rise_home`),
    that rise ended short by a press or by the body's own toes (`press_ended`):
    its way judged again, once, from where its command is and on the body held as
    it stands. ⚠ Gone on with, straight dipped up to 25 cm in front of the robot
    under a trunk that came up no further (SimNotes, "A way home whose rise was
    stopped"). Told in `homes_turned`: `again`, each as [sim s, side, the way]."""
    self.rise_home[side] = False
    q, to = self.q_cmd[side].copy(), self.home_to(side)
    way = self._judged(side, q, to, out=False, poses=(None, (0.0, 0.0, 0.0)), beside=False)
    took = ("straight" if _same_way(way, [to]) else
            "side" if _same_way(way, _aside(side, q, to, False)) else "tucked")
    self.homes[side] = [w.copy() for w in way]
    self.q_to[side] = self.homes[side].pop(0)
    self.homes_turned.setdefault("again", []).append([round(float(self.d.time), 3), side, took])

  def home(self, side: str) -> bool:
    """Whether an arm is home: its rest commanded, and every joint of it
    read there by its driver (`HOME_RAD`) -- drawn in, the rest it was drawn
    in to (`rest_of`)."""
    return self.phase[side] == "rest" and bool(
      np.abs(self.sensed[self.self_model.arm[side]] - self.rest_of(side)).max() <= HOME_RAD)

  def rest_of(self, side: str) -> np.ndarray:
    """An arm's rest as it hangs now: the rest it was drawn in to (`drawn`,
    #798), else its rest."""
    q = self.drawn[side]
    return (self.rest[side] if q is None else q).copy()

  def _pushed_at_rest(self, side: str, dt: float) -> bool:
    """Whether a hand hanging at rest -- its arm's phase `rest`, its way home
    over (`homing`), and read at its rest by its drivers since it came to rest
    (`rested`) -- has just read past `PRESS_REST_N` (its arm's own reading,
    `arm_force`) every command for `PRESS_REST_S` running, the trunk within
    `PRESS_TIP_RAD` of the posture its legs hold (no fall), the standing
    policy's legs or a procedure step's (`stepping`) -- and, as the run
    reaches the hold, its model of itself not putting that arm on the
    robot's own parts (`_on_itself`; on them, the run begins again): True the
    command its run first reaches the hold, once a run; `dt` its tick."""
    over = (self.phase[side] == "rest" and not self.homing[side] and self.rested[side]
            and (self.standing or self.stepping)
            and float(np.linalg.norm(self.arm_force[side])) > PRESS_REST_N
            and abs(self.trunk_back()) <= PRESS_TIP_RAD and abs(self.trunk_roll()) <= PRESS_TIP_RAD)
    before = self._rest_push[side]
    self._rest_push[side] = before + dt if over else 0.0
    if not before < PRESS_REST_S - 1e-9 <= self._rest_push[side]:
      return False
    if self._on_itself(side):
      # ...judged as the run reaches the hold, not every command of it: on
      # its own body, the run begins again
      self._rest_push[side] = 0.0
      return False
    return True

  def _draw_in(self, side: str) -> None:
    """A hanging arm that read a push (`_pushed_at_rest`) drawn in: its
    command walked to its rest with its shoulder pitched `DRAWN_BACK` back and
    held there (`drawn`) -- where that way, from its command and from where its
    drivers read it, keeps off the robot's own parts, and then off another
    robot its look sees (`_own_clear`, `others_look`, `_others_clear`: no
    look for a way its own body refuses), else nothing moves until its push
    has let up and been read again (`_pushed_at_rest`, once a run); and once:
    an arm drawn in already is not moved again. Each is told (`on_draw`)."""
    if self.drawn[side] is not None:
      return
    q1 = self.rest[side].copy()
    q1[hm.ARM.index("shoulder_pitch")] += DRAWN_BACK
    n = round(float(np.linalg.norm(self.arm_force[side])), 1)
    if not self.way_clear(side, q1):
      self._told(side, "refused", n)
      return
    self.drawn[side] = q1
    self.q_to[side] = q1.copy()
    self._draw_wait[side] = 0.0
    self._told(side, "drawn", n)

  def way_clear(self, side: str, q1) -> bool:
    """Whether a hanging arm's way to `q1` in joint space -- a draw-in's, or
    its walk back to its rest (`HumanoidBody.ramp_routine`) -- from its
    command and from where its drivers read it, keeps off the robot's own
    parts (`_own_clear`) and then off another robot ONE look sees
    (`others_look`, `_others_clear`): a way its own body refuses takes no
    look, and alone none is taken."""
    read = self.sensed[self.self_model.arm[side]].copy()
    starts = [self.q_cmd[side].copy()] + ([read] if np.isfinite(read).all() else [])
    if not all(self._own_clear(side, q0, q1) for q0 in starts):
      return False
    keep = self.others_look() if self.others_look is not None else list(self.keep_out)
    return all(self._others_clear(side, q0, q1, keep) for q0 in starts)

  def _told(self, side: str, did: str, n: float) -> None:
    """A draw-in's record handed to whoever listens (`on_draw`): the sim
    time, the hand, what it did -- drawn in, refused, or left where its
    drivers read it -- and the push it read, N."""
    if self.on_draw is not None:
      self.on_draw({"t": round(float(self.d.time), 3), "side": side, "did": did, "n": n})

  def drawing(self, side: str) -> bool:
    """Whether an arm is on its way to the rest it was drawn in to, its
    drivers not yet reading it there (`_drawn_there`): a hand moving."""
    return self._draw_wait[side] >= 0.0

  def _draw_clear(self, side: str, q0, q1, keep=()) -> bool:
    """Whether the arm's way from `q0` to `q1` keeps off the robot's own parts
    (`_own_clear`) and off another robot by (`_others_clear`). Never the
    world: the depth camera never looks beside or behind the hip, and the way
    is watched by its drivers instead (`_drawn_there`)."""
    return self._own_clear(side, q0, q1) and self._others_clear(side, q0, q1, keep)

  def _posed_drawn(self) -> SelfModel:
    """The draw-in's model of itself (`draw_model`), posed as the robot
    stands."""
    sm = draw_model(self.head_kind)
    sm.q = self.self_model.q.copy()
    sm.d.qpos[:] = self.self_model.d.qpos
    mujoco.mj_kinematics(sm.m, sm.d)
    return sm

  def _own_pairs(self, sm: SelfModel, side: str) -> list[tuple[int, int]]:
    """Each of `side`'s arm parts (`model.ARM_GEOMS`) against each of the
    robot's own parts it meets (`model._leg_pairs`: the trunk, both thighs and
    shanks, the other arm), as geom ids on `sm`."""
    m = sm.m
    other = OTHER_SIDE[side]
    theirs = (hm.trunk_geoms(sm.spec) + tuple(f"{s}_{g}" for s in hm.SIDES for g in hm.LEG_GEOMS[:2])
              + tuple(f"{other}_{g}" for g in hm.ARM_GEOMS))
    return [(m.geom(f"{side}_{p}").id, m.geom(g).id) for p in hm.ARM_GEOMS for g in theirs]

  def _on_itself(self, side: str) -> bool:
    """Whether the robot's model of itself, posed as it stands with both arms
    where their drivers read them (`sensed`; an arm not yet read, where it is
    commanded), puts some part of `side`'s arm within `PRESS_OWN_M` of the
    robot's own parts it meets (`_own_pairs`): a push there is its own
    body's."""
    sm = self._posed_drawn()
    for s in hm.SIDES:
      q = self.sensed[self.self_model.arm[s]]
      sm._set_arm(s, q if np.isfinite(q).all() else self.q_cmd[s])
    return any(apart(sm.m, sm.d, a, b) <= PRESS_OWN_M for a, b in self._own_pairs(sm, side))

  def _own_clear(self, side: str, q0, q1) -> bool:
    """Whether the arm's way from `q0` to `q1` in joint space, on the robot's
    model of itself as it stands, keeps each of its parts `DRAWN_CLEAR_M` from
    each of the robot's own parts it meets (`model._leg_pairs`: the trunk,
    both thighs and shanks, the other arm) -- a pair begun nearer going no
    nearer."""
    sm = self._posed_drawn()
    m, d = sm.m, sm.d
    pairs = self._own_pairs(sm, side)
    q0, q1 = np.asarray(q0, dtype=float), np.asarray(q1, dtype=float)
    n = max(1, math.ceil(float(np.abs(q1 - q0).max()) / OWN_SAMPLE_RAD))
    sm._set_arm(side, q0)
    began = np.array([apart(m, d, a, b) for a, b in pairs])
    need = np.minimum(DRAWN_CLEAR_M, began) - OWN_SLACK_M
    for k in range(1, n + 1):
      sm._set_arm(side, q0 + (q1 - q0) * (k / n))
      if (np.array([apart(m, d, a, b) for a, b in pairs]) < need).any():
        return False
    return True

  def _others_clear(self, side: str, q0, q1, keep) -> bool:
    """Whether the arm's way from `q0` to `q1` keeps `OTHER_CLEAR_M` off each
    other robot's body `keep` places (as `keep_out` places one: #678), or,
    begun nearer, goes no nearer (`room`); True with none."""
    if not len(keep):
      return True
    sm = self._posed_drawn()
    q0, q1 = np.asarray(q0, dtype=float), np.asarray(q1, dtype=float)
    start = room(sm, side, q0, [], keep)
    return room(sm, side, q0, [q1], keep) >= min(OTHER_CLEAR_M, start) - OWN_SLACK_M

  def _drawn_there(self, side: str, dt: float) -> None:
    """An arm drawn in whose command has arrived (`_draw_in`): read there by
    its drivers (`HOME_RAD`), it is in; not, `HELD_S` running -- held back on
    its way -- its command and its drawn rest set where they read it,
    pressing on nothing, as a way home something holds is (`_homed`)."""
    arm = self.self_model.arm[side]
    if np.abs(self.sensed[arm] - self.drawn[side]).max() <= HOME_RAD:
      self._draw_wait[side] = -1.0
      return
    self._draw_wait[side] += dt
    if self._draw_wait[side] >= HELD_S - 1e-9:
      q = self.sensed[arm].copy()
      self.drawn[side] = q.copy()
      self.q_cmd[side], self.q_to[side] = q, q.copy()
      self._draw_wait[side] = -1.0
      self._told(side, "held", round(float(np.linalg.norm(self.arm_force[side])), 1))

  def held(self, side: str) -> bool:
    """Whether an arm's way home stopped where something holds it, its
    command eased there (`HELD_S`): out, until a way home begins again."""
    return self.phase[side] == "held"

  def _ease(self, side: str) -> np.ndarray:
    """An arm left held: its command where its drivers read it, pressing on
    nothing (phase "held"); returns that reading."""
    q = self.sensed[self.self_model.arm[side]].copy()
    self.q_cmd[side], self.q_to[side] = q, q.copy()
    self.goal[side] = self.cmd[side] = None
    self.homing[side], self.held_for[side] = False, 0.0
    self.phase[side] = "held"
    return q

  def _stand_at_ease(self) -> None:
    """The stand a way home kept from the robot (`stand_home`, #693), asked
    once every arm is at ease (`AT_EASE`) -- however the last came to it:
    home, carried, or left held (#693b's fourth review: left held, a raise held
    too, the stand never came and the robot stayed bowed). ⚠ WITH AN ARM LEFT
    HELD, ITS HEIGHT AND PITCH ALONE, THE WAIST KEPT WHERE THE POSTURE HAS IT
    (#785's option 1): the held arm is fixed to the torso, and rising with the
    waist turning home, it swung into a cupboard's door at 36-134 N and the
    robot went over backward. The waist goes home with the next posture asked,
    the arm's next way home, or a walk's hand-over (`to_walk_routine` asks it
    home once every arm is at ease)."""
    if self.stand_home and all(p in AT_EASE for p in self.phase.values()):
      self.stand_home = False
      held = any(p == "held" for p in self.phase.values())
      self.hold_posture(0.0, 0.0, float(self.posture[2]) if held else 0.0)

  def _straight_up(self, side: str, dt: float) -> tuple[np.ndarray, float]:
    """A raise's joints this tick, its arm out of reach of its place and its
    turn both (`RAISE_OFF_M`), and how far off its line the solver leaves them,
    m: its turn let go -- for good, or its joints would jump back as the trunk
    sways -- and its place solved alone, from where its joints were last told,
    none told to turn faster than `RAISE_RATE`."""
    sm, c, was = self.self_model, self.cmd[side], self.q_cmd[side]
    self.goal[side].rot = c.rot = None
    sm._set_arm(side, was)
    q, ep, _ = self._follow(side, c.pos)
    most = float(np.abs(q - was).max())
    if most > RAISE_RATE * dt:
      q = was + (q - was) * (RAISE_RATE * dt / most)
      sm._set_arm(side, q)
    return q, ep

  def _raise_short(self, side: str) -> bool:
    """Whether a raise (`_held_home`'s: `_homed`, `_shoved`, `_stalled`,
    `_leaning_back`) whose command has arrived has its arm short of it: its
    grip, by its senses, more than `BLOCKED_M` from it."""
    c, at = self.cmd[side], self.sensed_grip[side]
    return (self.lifted[side] > 0 and not self.homing[side] and c is not None
            and at is not None and float(np.linalg.norm(at - c.pos)) > BLOCKED_M)

  def home_over(self, side: str) -> bool:
    """Whether an arm's last way home is over by its drivers (`_homed`):
    read home or held -- False only for one whose command reached its rest
    and whose drivers have not yet read it either way, `HELD_S` at most, or
    one on its way to the rest it was drawn in to (`drawing`, #798)."""
    return not (self.homing[side] and self.phase[side] == "rest") and not self.drawing(side)

  def _homed(self, side: str, dt: float) -> None:
    """A way home's end as its drivers read it: home, or -- not home
    `HELD_S` running with its rest commanded -- held, its command set where
    they read it, pressing on nothing: lifted `LIFT_M` straight up and sent
    home again from there (`_go_home`'s judgment) `LIFTS` times a way home,
    then left there ("held")."""
    if self.home(side):
      self.homing[side], self.held_for[side] = False, 0.0
      return
    self.held_for[side] += dt
    if self.held_for[side] < HELD_S:
      return
    self._held_home(side)

  def _shoved(self, side: str, dt: float) -> bool:
    """Whether an arm on its way to its rest -- in joint space, or its rest
    commanded and not yet read home (`homing`, `home`) -- reads a tip of the
    body away from its hand, or back over its heels, past `HOME_TIP_NM` for
    `HOME_TIP_S` running (`_tipping_off`, off the force its arm reads it push
    with); `dt` its tick. A carry's way to its pose never does (#682), nor a
    hand still backing out (`retreat`), whose jaw drags off what it held."""
    homing = self.carry_q[side] is None and (
      self.phase[side] == "home"
      or (self.phase[side] == "rest" and self.homing[side] and not self.home(side)))
    over = homing and self._tipping_off(side) > HOME_TIP_NM
    self._shove[side] = self._shove[side] + dt if over else 0.0
    return self._shove[side] >= HOME_TIP_S - 1e-9

  def _stalled(self, side: str, dt: float) -> bool:
    """Whether an arm on its way home in joint space (`way_home`) reads its
    drivers more than `STALL_RAD` off its command, any joint either way, for
    `STALL_S` running -- behind it, as an arm something holds while its
    command walks on; `dt` its tick. A carry's way to its pose never is
    (#682)."""
    arm = self.self_model.arm[side]
    over = (self.phase[side] == "home" and self.carry_q[side] is None
            and float(np.abs(self.sensed[arm] - self.q_cmd[side]).max()) > STALL_RAD)
    self._stall[side] = self._stall[side] + dt if over else 0.0
    return self._stall[side] >= STALL_S - 1e-9

  def trunk_back(self) -> float:
    """How far the trunk has tipped back off the posture its legs hold, rad
    (+ backward), as its IMU reads it: the pitch the standing policy is shown,
    less its trim (`held_pitch`), less the pelvis's pitch off the filter's
    gravity (`policy.TrunkSense`, the one every policy steps)."""
    g = self.stand.trunk.gravity()
    return self.held_pitch() - math.atan2(float(g[0]), -float(g[2]))

  def trunk_roll(self) -> float:
    """How far the trunk has rolled off level, rad (+ to its left), as its
    IMU reads it: the pelvis's sideways axis's tilt off the horizontal, off
    the filter's gravity (`TrunkSense`), whatever its bow -- never the roll
    after the pitch, which grows by 1/cos(pitch) (bowed 60 deg, a 2.5 deg lean
    read 5). No posture the legs hold rolls."""
    g = self.stand.trunk.gravity()
    return math.asin(max(-1.0, min(1.0, float(g[1]))))

  def _leaning_back(self, side: str, dt: float) -> bool:
    """Whether an arm on its way to its rest -- in joint space, or its rest
    commanded and not yet read there (`homing`, `home`) -- and held back from
    it, its drivers more than `TIP_BACK_LAG_RAD` off its command, any joint,
    has had the trunk tipped back past `TIP_BACK_RAD` off the posture its legs
    hold (`trunk_back`), or rolled past `TIP_ROLL_RAD` either way off level
    (`trunk_roll`), as its IMU reads it, for `TIP_BACK_S` running; `dt` its
    tick. A carry's way to its pose never has (#682)."""
    arm = self.self_model.arm[side]
    homing = self.carry_q[side] is None and (
      self.phase[side] == "home"
      or (self.phase[side] == "rest" and self.homing[side] and not self.home(side)))
    over = (homing and float(np.abs(self.sensed[arm] - self.q_cmd[side]).max()) > TIP_BACK_LAG_RAD
            and (self.trunk_back() > TIP_BACK_RAD or abs(self.trunk_roll()) > TIP_ROLL_RAD))
    self._back[side] = self._back[side] + dt if over else 0.0
    return self._back[side] >= TIP_BACK_S - 1e-9

  def _held_home(self, side: str) -> None:
    """A way home held (`_homed`, `_shoved`, `_stalled`, `_leaning_back`):
    eased where its drivers read it, pressing on nothing, then raised `LIFT_M`
    and sent home again `LIFTS` times a way home, else left there ("held") --
    at once with another robot by, or with the trunk, as its IMU reads it,
    rolled past `TIP_ROLL_RAD` either way (`trunk_roll`).
    Its counts begun again: a raise's line never reads them, and the next way
    home has its whole hold; its way still to walk forgotten. ⚠ What held it is a
    touch (`touched`): it stands by the way just taken, and no judge knows it."""
    self.touched[side] = True
    self._shove[side] = self._stall[side] = self._back[side] = 0.0
    self.homes[side] = []
    q = self._ease(side)
    if self.lifted[side] >= LIFTS or len(self.keep_out) or abs(self.trunk_roll()) > TIP_ROLL_RAD:
      self._stand_at_ease()
      return
    self.lifted[side] += 1
    # ...its grip where its drivers put it, on its model of itself as it
    # stands, its line straight up from there; then `_go_home` from the top
    sm = self._planner_model()
    self._pose_planner(sm, None)
    sm._set_arm(side, q)
    pos, rot = sm.grip_pose(side)
    self.cmd[side] = HandGoal(pos.copy(), rot.copy(), 1.0)
    self.goal[side] = HandGoal(pos + np.array([0.0, 0.0, LIFT_M]), rot.copy(), 1.0)
    self.speed[side], self.looking[side] = HAND_SPEED, False
    self.phase[side] = "retreat"

  def done(self, side: str) -> bool:
    """Whether a hand has arrived where it was sent (or hangs), or stopped
    on its way (`blocked`), or an arm sent in joint space is there."""
    if self.phase[side] == "joints":
      return bool(np.allclose(self.q_cmd[side], self.q_to[side]))
    return self.phase[side] in ("hold", "rest", "blocked")

  # ---- the loop ----

  def _pose(self, arms: dict | None = None) -> None:
    q, qd, tau = self.stand.joints.read(self.d)
    self.tau, self.qd, self.sensed = tau, qd, q.copy()
    if arms is not None:
      for s in hm.SIDES:
        q[self.self_model.arm[s]] = arms[s]
    self.self_model.pose(q, self.stand.trunk.gravity())

  def grip_now(self, side: str) -> tuple[np.ndarray, np.ndarray]:
    """Where the robot believes its grip is, stance frame: its model posed
    from its senses."""
    self._pose()
    return self.self_model.grip_pose(side)

  def _posture_there(self, dt: float) -> bool:
    """Whether the body has reached its plan's posture (`POSTURE_TOL`) and
    stopped there (`TRUNK_STILL_RATE`), or has been given `POSTURE_WAIT_S` to."""
    self._posture_wait += dt
    near = (np.abs(self.posture_now() - self.posture) <= POSTURE_TOL).all()
    still = float(np.linalg.norm(self.stand.trunk.rate)) < TRUNK_STILL_RATE
    if (near and still) or self._posture_wait >= POSTURE_WAIT_S:
      self._posture_wait = 0.0
      return True
    return False

  _posture_wait = 0.0

  def _ramps_done(self) -> bool:
    """Whether a hand at its pre-grasp waits for the body's ramps no more:
    they are in, or held back by what the OTHER hand is closed on (`pace`) --
    for as long as that hand pulls, a reach's whole 20 s if it does. ⚠ Not
    while they stand still for a trunk held down (`trunk_held`)."""
    return self.stand.settled or (self.pace < 1.0 and not self.trunk_held)

  def _posture_held(self) -> bool:
    """Whether the body stands still in the posture it holds (`POSTURE_TOL`,
    `TRUNK_STILL_RATE`)."""
    near = (np.abs(self.posture_now() - self.posture) <= POSTURE_TOL).all()
    return bool(near and float(np.linalg.norm(self.stand.trunk.rate)) < TRUNK_STILL_RATE)

  def _line(self, side: str, dt: float) -> bool:
    """The command one step along its line to the goal; True once there."""
    g, c = self.goal[side], self.cmd[side]
    step = g.pos - c.pos
    n = float(np.linalg.norm(step))
    v = self.speed[side]
    c.pos = g.pos.copy() if n <= v * dt else c.pos + step * (v * dt / n)
    if g.rot is not None:
      e = _rot_error(g.rot, c.rot)
      a = float(np.linalg.norm(e))
      if a <= HAND_TURN * dt:
        c.rot = np.array(g.rot, dtype=float)
      else:
        q = np.zeros(4)
        mujoco.mju_axisAngle2Quat(q, e / a, HAND_TURN * dt)
        r = np.zeros(9)
        mujoco.mju_quat2Mat(r, q)
        c.rot = r.reshape(3, 3) @ c.rot
    c.stiffness = g.stiffness
    return n <= v * dt

  def _far(self, side: str, at, dt: float) -> bool:
    """Whether a procedure's reach, its command at its place, has its hand
    (`at`, its senses' place for it) still over `FAR_M` off; counted."""
    if (self.far_for[side] is None
        or float(np.linalg.norm(np.asarray(at) - self.goal[side].pos)) <= FAR_M):
      return False
    self.far_for[side] += dt
    return True

  def _joints(self, side: str, dt: float) -> bool:
    """The arm one step toward `q_to` in joint space; True once there."""
    gap = self.q_to[side] - self.q_cmd[side]
    worst = float(np.abs(gap).max())
    if worst <= JOINT_RATE * dt:
      self.q_cmd[side] = self.q_to[side].copy()
      return True
    self.q_cmd[side] = self.q_cmd[side] + gap * (JOINT_RATE * dt / worst)
    return False

  def step(self) -> None:
    for g in self.grippers.values():
      g.sample()
    self.motion.sample(self.steps, self.stand, self.d)
    if self.steps % self.every == 0:
      self._update(self.every * self.m.opt.timestep)
    self._grips_held()
    self.steps += 1

  #: What a restart carries of a reach (#559, `HumanoidMission.kept_state`):
  #: every hand's phase and commands, its filters and what it last read.
  KEPT = ("phase", "goal", "cmd", "q_to", "q_cmd", "homes", "outs", "sensed", "miss", "slack",
          "_off", "_tip", "steps", "posture", "trim", "tau", "qd", "standing", "force",
          "arm_force", "sensed_grip", "speed", "pulls", "report", "waist_cmd", "waist_speed",
          "allowed", "left", "looks", "looking", "carry_q", "stand_home", "homing",
          "held_for", "lifted", "kept_by", "_shove", "_stall", "_back", "lineless", "gave",
          "drawn", "_rest_push", "_draw_wait", "rested", "stepping",
          "push_stopped", "from_push", "_drag", "_full", "touched", "tied", "pace", "_com_was", "half",
          "shut_at", "raised", "_held_down", "far_for", "_far_run",
          "_trunk_push", "press_ended", "posture_must", "rise_home")

  def kept_state(self) -> dict:
    return {"reach": {k: kept_value(getattr(self, k)) for k in self.KEPT},
            "grippers": {s: {"shut": g.shut_asked, "force": g.force, "gap": g.gap,
                             "gapMean": g.gap_mean, "squeeze": g.squeeze,
                             "rng": g.sense.rng.bit_generator.state}
                         for s, g in self.grippers.items()},
            "motion": self.motion.kept_state(),
            # ...and its model of itself as its loop last posed it: what a
            # spot is placed through between two of the loop's ticks
            "selfModel": self.self_model.kept_state()}

  def restore_kept(self, state: dict) -> None:
    for k, v in state["reach"].items():
      setattr(self, k, value_back(v))
    self.motion.restore_kept(state.get("motion", {}))
    if "selfModel" in state:                  # a save from before it: posed at the next tick
      self.self_model.restore_kept(state["selfModel"])
    self.sensed_force = {s: np.array(f, dtype=float) for s, f in self.force.items()}
    for s, kept in state["grippers"].items():
      g = self.grippers[s]
      g.shut_asked, g.force = bool(kept["shut"]), float(kept["force"])
      g.gap, g.squeeze = float(kept["gap"]), float(kept["squeeze"])
      g.gap_mean = float(kept.get("gapMean", kept["gap"]))     # a save from before it
      g.sense.rng.bit_generator.state = kept["rng"]

  def posture_now(self) -> np.ndarray:
    """The posture as the robot's model of itself has it: the pelvis's
    height off the stand's (its legs' encoders), the trunk's pitch (its
    IMU) and the waist's yaw (its driver), as last posed."""
    sm = self.self_model
    return np.array([sm.d.qpos[2] - hm.stand_height(),
                     math.asin(max(-1.0, min(1.0, float(self.stand.trunk.gravity()[0])))),
                     *sm.q[sm.waist]])

  def _trim(self, dt: float) -> None:
    """The posture as the robot's model has it against the plan's; the
    policy asked that much more, once the posture it was shown has arrived
    (a ramp's lag is not a miss), never past what it trained on. ⚠ IT TRIMS
    ON WHILE THE WALKER HOLDS THE LEGS, off the walker's posture: a walk
    leaves the standing goal pitched forward, 0.008-0.017 rad after a short
    step and 0.020 after a walk of a second or more (the edge of the band
    `settled` reads), taken up again a second or two after the hand-back.
    Trimmed only while the standing policy steps, our table's reference
    laid 20 of 32 from the tour where it lays 27 (#668): every hand job is
    measured on it as it is. ⚠ IT STANDS STILL WHILE A POSTURE A PRESS OR THE
    BODY'S TOES ENDED IS PRESSED ON (`_pressed_on`): it went on lifting the trunk against that arm,
    112 to 203 N in 4 s, and the arm's next move tipped the robot over."""
    have = self.posture_now()[:2]
    if self.stand.settled and not self._pressed_on():
      trim = np.clip(self.trim + TRIM_RATE * (self.posture[:2] - have) * dt,
                     -np.array(TRIM_MAX), TRIM_MAX)
      asked = self.posture[:2] + trim
      inside = (asked >= [HEIGHT_RANGE[0], PITCH_RANGE[0]]) & (asked <= [HEIGHT_RANGE[1], PITCH_RANGE[1]])
      self.trim = np.where(inside, trim, self.trim)
      self.stand.ask(*(self.posture[:2] + self.trim))

  # ---- a hand that is out, carried (#493) ----

  def _far_said(self, side: str, at: str, took) -> None:
    """After a walk's lift looked for a posture (`near_to`), at its `start` or on
    its `way`: the first it left as too far (`too_far`, which without its bound
    it would have taken), told once a lift, AS IT HAPPENS (`on_too_far`) -- a
    lift that ends in a fall never reaches its end -- with the posture asked as
    the lift began (`held`) and the one that search `took` instead, if any (one
    taken later on its way is not told). ⚠ None told is a lift its bound changed
    nothing of."""
    st = self.pulls[side]
    if "near_to" not in st or st.get("told_far") or self.too_far[side] is None:
      return
    st["told_far"] = True
    if self.on_too_far is not None:
      held, left, took = ([round(float(v), 3) for v in p] if p is not None else None
                          for p in (st["near_to"], self.too_far[side], took))
      self.on_too_far({"t": round(float(self.d.time), 3), "hand": side, "held": held,
                       "at": at, "left": left, "took": took})

  def _trunk_said(self, side: str, st: dict, posture) -> None:
    """After a procedure's replan on its way (#763): what every posture's trunk
    would have met where none was taken for it (`trunked`), kept for its
    report -- and nothing where a posture was taken or none reached, so a
    move that ends otherwise never says its trunk held it."""
    if not st.get("verb"):
      return
    if posture is None and self.trunked[side] is not None:
      st["trunk"] = dict(self.trunked[side])
    else:
      st.pop("trunk", None)

  def _end(self, side: str, why: str, h: np.ndarray, r: np.ndarray,
           at_goal: bool = False) -> None:
    """A carry over: held at its goal (one that arrived) or
    where the hand IS -- never at a command the arm could not follow -- and
    its `report`: why, how long, how far it went and where it ended up
    from where it began (stance frame, m), and the hardest it read along
    its way where it watched its force (N) -- a pull's, its arm's joints
    read on their stop as it ended (`stops`, #744)."""
    st = self.pulls[side]
    c = self.cmd[side]
    if st.get("backing") and st.get("pull") is None:
      # ...a carry's body backing off a posture given up held where it has got
      # to, as its back-off holds it (`_held`, #699): left going, it walked all
      # the way back to where the carry began, as a pull's swung a low arm
      # into the counter (935 N)
      self.hold_posture(*self.posture_now())
    if st.get("slowed") and self.tied[side]:
      # ...and a pull's, slowed by its balance (`_take_pace`), its hand still
      # closed: left coming, the body rose on once the pull was over and its
      # hand dragged the lid it had just shut 52 deg open (#763)
      self._stay()
    # ...short of where the move was GOING: a path's end, never the point of
    # it the carry was on its way to (`ways`, those left), where it ended on
    # an earlier leg (loop-1212's review: out of reach 1 cm from a `via`
    # point, 30 cm from its end, read 0.01)
    end, end_rot = st["ways"][-1] if st.get("ways") else (self.goal[side].pos, self.goal[side].rot)
    short = float(np.linalg.norm(end - h))
    # ...and, a procedure's asked a turn, how far its hand's turn is off the
    # end's (#767)
    turn_short = self._turn_short(side, r, end_rot) if st.get("turned") else None
    if not at_goal:
      # where the hand IS, at the turn it was ASKED (`carry`): held at the
      # turn it sagged to, a pull at a time crept the drop handle round
      turn = (np.asarray(c.rot, dtype=float) if c.rot is not None else r).copy()
      self.goal[side] = HandGoal(h.copy(), turn.copy(), c.stiffness)
      self.cmd[side] = HandGoal(h.copy(), turn, c.stiffness)
    disp = h - st["start"]
    rep = {"why": why, "seconds": round(st["t"], 3), "moved": round(float(np.linalg.norm(disp)), 4),
           "shortM": round(short, 4), "dx": round(float(disp[0]), 4),
           "dy": round(float(disp[1]), 4), "dz": round(float(disp[2]), 4)}
    if turn_short is not None:
      rep["turnRad"] = round(turn_short, 4)
      if why == "held back":
        # ...and which held it back: its place, or its place there and its turn not
        rep["heldBy"] = "place" if short > ARRIVE_M else "turn"
    if st.get("loaded"):
      # ...a procedure's carry whose hand, holding nothing, read a load (#699)
      rep["loaded"] = True
      self.touched[side] = why != "arrived"
    if st.get("trunk") is not None:
      # ...and one held where it was, every other posture's trunk meeting what
      # it saw (#763)
      rep["trunk"] = dict(st["trunk"])
    if st.get("pull") is not None:
      pv = st["pull"]
      rep["force"] = round(st["peak"], 2)
      rep["went"] = round(pv["went"] + float((h - pv["last"]) @ pv["way"]), 4)
      # the way the hand was going at its end: its last `TRAIL_M` of travel
      went = h - pv["trail"][0]
      n = float(np.linalg.norm(went))
      rep["way"] = [round(float(v), 4) for v in (went / n if n > STEP_M else pv["way"])]
      rep["stops"] = self._on_stops(side)
      if st.get("verb"):
        self._told_raised(side, why, bool(pv.get("up")), rep["went"], float(h[2]))
    self.report[side] = rep
    self.pulls[side] = None
    self.phase[side] = "hold"

  def _told_raised(self, side: str, why: str, up: bool, went: float, z: float) -> None:
    """A procedure's pull over: what the hand holds has come away where one
    straight up, at most `CARRY_LIFT_N` (`up`), went `CARRY_LIFT_M` and stands
    that far over where the gripper shut -- ⚠ BOTH: a door's lever let up from
    held down goes 2 cm of its own way back -- and has not where one ended held
    fast, ANY way it went, whatever an earlier one showed."""
    if why == "held fast":
      self.raised[side] = False
    elif (up and self.shut_at[side] is not None and went >= CARRY_LIFT_M
          and z - self.shut_at[side] >= CARRY_LIFT_M):
      self.raised[side] = True

  def _grips_held(self) -> None:
    """Each grip as this step's reading has it: one that began, the height it
    shut at; one lost, all that was known of what it held gone."""
    for s, g in self.grippers.items():
      if not g.held() or self.sensed_grip[s] is None:
        self.shut_at[s], self.raised[s] = None, False
      elif self.shut_at[s] is None:
        self.shut_at[s] = float(self.sensed_grip[s][2])

  def pushed(self, side: str) -> float | None:
    """How hard `side`'s hand was pushed on, ANY way, as its last pull ended,
    N: the size of the whole body's reading (`force`), its mean over the last
    `MEAN_S`. None where it ran no such time, or its balance did not close all
    through it. ⚠ The mean of each command's size, never the size of their
    mean: forces that turn within it would cancel."""
    pushes = self._pull_sizes[side]
    if len(pushes) < self._mean_ticks() or None in pushes:
      return None
    return float(np.mean(pushes))

  def _mean_ticks(self) -> int:
    return max(1, round(MEAN_S / (self.every * self.m.opt.timestep)))

  def _on_stops(self, side: str) -> list[str]:
    """The joints of `side`'s arm its drivers last read at an END of the
    range its model of itself gives (#744: held fast at its own wrist's end,
    a pull read as at a lid's open stop): within `JOINT_END_RAD` of it or
    past it -- its arm's solve keeps every joint `RANGE_MARGIN` inside, so
    one read there was pushed onto its stop. Off `sensed`, never read
    afresh: a read draws noise."""
    sm = self.self_model
    arm = sm.arm[side]
    q, lo, hi = self.sensed[arm], sm.ranges[arm, 0], sm.ranges[arm, 1]
    return [j for j, on in zip(hm.ARM, (q - lo < JOINT_END_RAD) | (hi - q < JOINT_END_RAD))
            if on]

  def _held(self, side: str, dt: float, h: np.ndarray, r: np.ndarray) -> float:
    """One command of a carried hand (`carry`), `h` and `r` where its grip
    IS by its senses; its stiffness. Its solve is
    commanded as the reach's always is, near as the arm comes -- ⚠ BUT NEVER
    ONE THAT DIVERGED (`WILD_M`: a miss of 10-15 cm commanded swung an arm
    round a chest's knob and out of it) -- and a miss past `BLOCKED_M` held
    `BLOCKED_S` ends the move where the hand is (`out of reach`), once the
    move has had `SETTLE_S` to begin: a carry stopped at the arm's stretch
    starts the next where its solve cannot quite put it. ⚠ A PROCEDURE'S
    CARRY (`carry`'s `verb`) ENDS WHERE A GRIP IT BEGAN WITH IS LOST, AS A PULL
    DOES (`_pulled`, "let go"; #742): carried on, a jaw slid off a board's edge
    and the empty hand "arrived", the cube where it was set out, 16 carries of
    16. Never the loop's own (a charge's plug), bit for bit as before."""
    st = self.pulls[side]
    st["t"] += dt
    if st.get("gripped") and not self.grippers[side].held():
      self._end(side, "let go", h, r)
      return self.cmd[side].stiffness
    if self._toes_ended(side, h, r):
      return self.cmd[side].stiffness
    # ⚠ A HAND HOLDS STILL WHILE ITS BODY TAKES A NEW POSTURE: carried on
    # meanwhile, a lid was jerked down at 1.7-2.3 rad/s and up to 81 deg
    self._posture_clock(st, dt)
    settling = self._posture_due(st) and not self._posture_held()
    # ...a procedure's hand that holds nothing, read over `MEAN_S` as a pull's
    # (#699): a posture coming is GIVEN UP where it reads a load, the body
    # backing off toward the posture the carry began in -- the hand waiting
    # on it -- until it reads no more, held there; that carry takes no other
    loaded = False
    if st.get("open"):
      # ...off the whole body's balance alone, where it closes (`closed`): one
      # that does not reads nothing, the mean and its run held as they were
      if self.closed[side]:
        km = min(1.0, dt / MEAN_S)
        fm = st["fm"] = (1.0 - km) * st.get("fm", self.force[side]) + km * self.force[side]
        # ...a posture given up only for a load read past the line for
        # `MEAN_S` running (`CARRY_PRESSED_SHARE`)
        st["over"] = st.get("over", 0.0) + dt if self._pressed(fm, 0.0, CARRY_PRESSED_SHARE) else 0.0
      loaded = st.get("fm") is not None and self._pressed(st["fm"], 0.0, CARRY_PRESSED_SHARE)
      # ...and one that reads a load whose arm's reading tips the body away
      # from the hand (`_carry_shoved`, #782) ends there, out of reach, its
      # arm held where its drivers read it, pressing on nothing
      # -- counted from `POSTURE_WAIT_S` after the ask, a held trunk or none
      moving = settling and st["t"] - st["postured"] < POSTURE_WAIT_S
      if self._carry_shoved(side, st, dt, loaded, moving):
        self._carry_held(side, h, r)
        return self.cmd[side].stiffness
    # ...never the body held where it stood at a loaded ask (`held_here`): no
    # posture came, and given up there, the carry took none once light
    if (settling and st.get("over", 0.0) >= MEAN_S - 1e-9 and not st.get("given")
        and not st.get("held_here")):
      self.hold_posture(*st["began"])
      st["postured"], st["given"], st["backing"], st["loaded"] = st["t"], True, True, True
    elif st.get("backing") and not (settling and loaded and self.closed[side]):
      # ...backing off only while a command that closes reads the load: on the
      # mean held through ones that did not, a body rising out of a deep bow
      # was walked all the way back into it, and fell later in its run
      if settling:
        self.hold_posture(*self.posture_now())
      st["backing"] = False
    there = False if settling else self._line(side, dt)
    c = self.cmd[side]
    q, ep, er = self._follow(side, c.pos, c.rot)
    if ((ep > REPLAN_M or er > REPLAN_ROT) and not st.get("fixed") and not self.kept_by[side]
        and st["t"] - st.get("planned", -REPLAN_S) >= REPLAN_S):
      # The arm runs out of reach from this posture: the least bent that
      # reaches the command now, while there is one (`posture_for`) -- none
      # while that hand reads a load, nor once one was given up: asked as
      # soon as it reads light, as a pull's is
      if loaded:
        st["loaded"] = True
      elif not st.get("given"):
        st["planned"] = st["t"]
        # ...a `verb`'s, none its trunk would meet what it saw in (#763)
        posture = self.posture_for(side, c.pos, rot=c.rot,
                                   **({"judge": True} if st.get("verb") else {}))
        self._trunk_said(side, st, posture)
        # ...and one decided reading light, whatever it found, withheld
        # nothing for a load
        st.pop("loaded", None)
        if self._back_up(side, st, posture):
          posture = None                         # ...its command is on its way into reach
        if posture is not None and tuple(posture) != tuple(self.posture):
          if st.get("open") and "began" not in st:
            st["began"] = self._standing_in()
          st.pop("held_here", None)
          self.hold_posture(*posture)
          st["postured"] = st["t"]
    if st.get("recheck") and not loaded and not st.get("given"):
      # ...a path's or a turned carry's, which plans none on its way: the one
      # withheld at its ask planned again over what is left of it, once, at
      # the first command that reads light -- one reading at the ask kept the
      # whole move from the posture its path needed
      del st["recheck"]
      st.pop("loaded", None)
      g = self.goal[side]
      posture = self.path_for(side, [c.pos, g.pos] + [p for p, _ in st["ways"]],
                              rot=[c.rot, g.rot] + [t for _, t in st["ways"]],
                              **({"judge": True} if st.get("verb") else {}))
      self._trunk_said(side, st, posture)
      if posture is not None and tuple(posture) != tuple(float(v) for v in self.posture):
        st.setdefault("began", self._standing_in())
        st.pop("held_here", None)
        self.hold_posture(*posture)
        st["postured"] = st["t"]
    if ep < WILD_M:
      self.q_cmd[side], self.miss[side] = q, ep
    if ep > BLOCKED_M or er > HOLD_ROT_TOL:
      # ...given a posture it took the time to come before it is out of reach
      # -- none once it was given up and the body is held (#699)
      coming = (st["t"] < SETTLE_S or ((not st.get("given") or st.get("backing"))
                                       and self._posture_due(st)))
      self._off[side] = 0.0 if coming else self._off[side] + dt
      if self._off[side] >= BLOCKED_S:
        self._end(side, "out of reach", h, r)
      return c.stiffness
    self._off[side] = 0.0
    if there and self.phase[side] == "carry" and st.get("ways"):
      self.goal[side].pos, self.goal[side].rot = st["ways"].pop(0)
      st.pop("inward", None)                    # ...a new leg's, decided as it begins
      return c.stiffness
    if there and self.phase[side] == "carry":
      # ...a procedure's asked a turn: its command there once its turn is too
      # (`_line` sets it to the goal's within a step of it), the hand turned
      # within `ARRIVE_ROT` of it -- beyond the turn its solve misses it by
      # and the sag the hand carried in (#767)
      turned = st.get("turned", False)
      if turned and float(np.linalg.norm(_rot_error(self.goal[side].rot, c.rot))) > TURN_THERE_RAD:
        return c.stiffness
      # arrived once the HAND is there, never its command alone: on a soft
      # arm a lid held the hand 5 cm back while every command arrived (#493)
      short = float(np.linalg.norm(self.goal[side].pos - h))
      st["there"] = st.get("there", 0.0) + dt
      if short <= ARRIVE_M and (not turned or self._turn_short(side, r)
                                <= ARRIVE_ROT + er + st.get("sag", 0.0)):
        self._end(side, "arrived", h, r, at_goal=True)
      elif st["there"] >= HELD_BACK_S:
        self._end(side, "held back", h, r, at_goal=True)
    return c.stiffness

  def _turn_short(self, side: str, r: np.ndarray, rot: np.ndarray | None = None) -> float:
    """How far a carried hand's grip, turned `r` by its senses, is off its
    goal's turn (or `rot`), rad."""
    return float(np.linalg.norm(_rot_error(self.goal[side].rot if rot is None else rot, r)))

  def _carry_shoved(self, side: str, st: dict, dt: float, loaded: bool,
                    moving: bool) -> bool:
    """Whether a procedure's carry of a hand that holds nothing (`carry`'s
    `verb`), reading a load (`loaded`: its mean past `CARRY_PRESSED_SHARE` of
    `PRESSED_ASK_N`), has read what its arm reads tip the body away from the
    hand past `HOME_TIP_NM` (minus `_tipping`), on commands whose balance
    closes (`closed`), none while a posture the carry asked still comes
    (`moving`, #699's back-off among it: the balance takes the body as
    still), for `HOME_TIP_S` running (#782); `dt` its tick. ⚠ A
    carry that asked no posture, or whose posture has not come in
    `POSTURE_WAIT_S` -- by the clock, the ramps held still for a trunk
    (`trunk_held`) or not -- is counted whatever the body does (#782's review,
    round 2: open). The count is the carry's own (`pulls`): any command under the
    line, unclosed or with its posture coming, begins it again."""
    over = (loaded and not moving and self.closed[side]
            and -self._tipping(side) > HOME_TIP_NM)
    st["shoved"] = st.get("shoved", 0.0) + dt if over else 0.0
    return st["shoved"] >= HOME_TIP_S - 1e-9

  def _carry_held(self, side: str, h: np.ndarray, r: np.ndarray) -> None:
    """A procedure's carry ended where its press tips the body away from its
    hand (`_carry_shoved`, #782): out of reach, loaded -- as one whose arm
    cannot follow from the posture it is kept in ends (`_end`; its words
    `steps.MOVE_LOADED`) -- but its arm held where its drivers read it
    ("blocked": nothing solves it again), pressing on nothing, never on
    toward the command it drove on to below the top; and the body held in
    the posture it is in, or -- one still coming -- where it has got to
    (`_in_or_got_to`), as `halt` holds a move: held at its joints alone, a
    hand rides a posture still coming down into what it pressed."""
    self.pulls[side]["loaded"] = True
    self._end(side, "out of reach", h, r)
    self._stay()
    # ...its command stepped there in one tick, as `_struck`'s and `_ease`'s
    # are: to where the arm stands, its spring let go, no gap for its servo
    self.q_cmd[side] = self.sensed[self.self_model.arm[side]].copy()
    self.phase[side] = "blocked"

  def _pulled(self, side: str, dt: float, h: np.ndarray, r: np.ndarray) -> float:
    """One command of a PULL (`pull`), `h` and `r` where its grip IS by its
    senses: the command walked along the way as the force allows, following
    the hand across it, no faster than its speed, its turn giving; then
    solved and commanded as a carry's is. Its stiffness."""
    st = self.pulls[side]
    pv = st["pull"]
    c = self.cmd[side]
    st["t"] += dt
    w, limit = pv["way"], pv["force"]
    if pv["gripped"] and not self.grippers[side].held():
      # A GRIP LOST ENDS THE PULL where the hand is: else it pulls on through
      # the air to its distance, and its report is that free motion's
      self._end(side, "let go", h, r)
      return c.stiffness
    if self._toes_ended(side, h, r):
      return self.cmd[side].stiffness
    dh = h - pv["last"]
    if float(np.linalg.norm(dh)) >= STEP_M:
      pv["went"] += float(dh @ w)
      pv["last"] = h.copy()
      pv["trail"] = (pv["trail"] + [h.copy()])[-1 - int(round(TRAIL_M / STEP_M)):]
    # held, or GOING along its way (`GO_ON_M` in `GO_S`, or at that pace over
    # `FAST_S`); off its place (`FAST_M`), not held fast at its force
    gone = float((h - st["start"]) @ w)
    pv["past"] = [p for p in pv["past"] if st["t"] - p[0] <= GO_S] + [(st["t"], gone)]
    going = gone - min(p[1] for p in pv["past"]) >= GO_ON_M
    pace = gone - min(p[1] for p in pv["past"] if st["t"] - p[0] <= FAST_S) >= (
      GO_ON_M * FAST_S / GO_S)
    moved = float(np.linalg.norm(h - pv["anchor"])) > FAST_M
    if moved:
      pv["anchor"], pv["still"] = h.copy(), 0.0
    self._posture_clock(st, dt)
    settling = self._posture_due(st) and not self._posture_held()
    # THE FORCE, CLOSED ON WHAT THE HAND FEELS (admittance): along its way the
    # command walks at its speed while the force the hand pushes with along
    # it, a moment ahead (`AHEAD_S`), is under half its limit, slows to a
    # stand as it reaches it, and backs off past it (`BACK_SPEED`) -- through
    # the arm's own springs, its model put 15 N on a drawer's stop for a 5 N
    # limit and 27 for 10, where the hand's reading was within 0.5 N of the
    # truth
    k, km, kr = (min(1.0, dt / s_) for s_ in (ADMIT_SMOOTH_S, MEAN_S, RISE_SMOOTH_S))
    before = st.get("f", self.force[side])
    f = st["f"] = (1.0 - k) * before + k * self.force[side]
    fm = st["fm"] = (1.0 - km) * st.get("fm", self.force[side]) + km * self.force[side]
    rise = st["rise"] = (1.0 - kr) * st.get("rise", 0.0) + kr * float((f - before) @ w) / dt
    along = float(fm @ w)
    st["peak"] = max(st["peak"], along)
    x = 2.0 * (limit - float(f @ w) - AHEAD_S * rise) / limit
    if going and x < 0.0:
      # ...but a hand GOING along its way is held by nothing: where its force
      # is going only slows it, and it backs off past its force as read, at
      # its speed -- the whole body's reading rides 4-5 N on a hand moving in
      # free air, and backed off on where that went, a 4 N pull up 0.3 m
      # stopped after 1.1 cm (#547). ⚠ One that meets a stop goes on reading
      # as going for up to `GO_S`.
      rate = self.speed[side] * min(0.0, max(-1.0, 2.0 * (limit - float(f @ w)) / limit))
    else:
      rate = self.speed[side] * (min(1.0, x) if x >= 0.0 else BACK_SPEED * max(-1.0, x))
    if settling:
      # ...standing while its body takes a posture, but backing off: stood
      # still, it held on reading 15 times its force as a posture stood the
      # body up with the hand on a locked bar (#547)
      rate = min(rate, 0.0)
    pressed = not pv["gripped"] and self._pressed(fm, limit)
    if settling and pressed and not st.get("given"):
      # ...AND THE POSTURE GIVEN UP WHERE THE HAND READS A LOAD (#699): the
      # body backs off toward the posture the pull began in -- the hand
      # still waiting on it -- and this pull takes no other
      self.hold_posture(*st["began"])
      st["postured"], st["given"], st["backing"] = st["t"], True, True
    elif st.get("backing") and not (settling and self._pressed(fm, limit, 1.0)):
      # ...only until the hand reads no more than the ask again (20 N at
      # least), and is held there, as a move stopped is (`halt`) -- or is
      # back; still loaded when its time to come is out, it goes on back
      if settling:
        self.hold_posture(*self.posture_now())
      st["backing"] = False
    prev, prev_rot = c.pos.copy(), c.rot
    to = c.pos + rate * dt * w
    ahead = float((to - h) @ w)
    pinned = ahead > LEAD_MAX_M
    if pinned:
      to = to - (ahead - LEAD_MAX_M) * w
    # ACROSS its way, GIVING, the command follows the hand -- what it holds
    # takes it -- no faster than `ACROSS_SPEED` times its speed (yielding
    # only to a force read past a dead band, it lagged a drop handle's flip
    # and ran out of reach on every lid); HOLDING, it keeps its line (giving,
    # a cube set down slid 13 cm along what it touched)
    if pv["give"]:
      off = to - h
      to = to - (off - float(off @ w) * w)
    step = to - prev
    n = float(np.linalg.norm(step))
    most = ACROSS_SPEED * self.speed[side] * dt
    c.pos = prev + (step if n <= most else step * (most / n))
    # ...and its TURN gives to what it holds, giving -- ⚠ but never about
    # the jaws' own line, which what it holds turns about between the pads:
    # a lid's weight bent the wrist about that line, the give followed it
    # 70 deg down, and the arm ran out of reach at 46-54 deg of lid on 4
    # chests of 8; held there, 7 of 8 opened past 57 (#525)
    if pv["give"] and c.rot is not None:
      e = _rot_error(r, c.rot)
      jaws = c.rot[:, 0]
      e = e - float(e @ jaws) * jaws
      a_ = float(np.linalg.norm(e))
      if a_ > 1e-9:
        quat = np.zeros(4)
        mujoco.mju_axisAngle2Quat(quat, e / a_, GIVE_RATE * a_)
        m9 = np.zeros(9)
        mujoco.mju_quat2Mat(m9, quat)
        c.rot = m9.reshape(3, 3) @ c.rot
    q, ep, er = self._follow(side, c.pos, c.rot)
    pv["beyond"] = False
    if ep > REPLAN_M or er > REPLAN_ROT:
      there = None if going else self._reaching(side, h, c.rot)
      if there is not None:
        # HELD (`GO_ON_M`): the command stays where the arm last reached --
        # backing off, a share of the way to the hand, its arm's joints as
        # far toward those that reach it, none faster than `JOINT_RATE` (a
        # setpoint is ramped, never written across a gap: the solve that
        # reaches the hand begins where one that missed left the arm)
        lead = float((prev - h) @ w)
        back = min(1.0, -rate * dt / lead) if rate < 0.0 and lead > 0.0 else 0.0
        gap = float(np.abs(there - self.q_cmd[side]).max())
        back = min(back, JOINT_RATE * dt / gap) if gap > 0.0 else back
        c.pos, c.rot, pinned = prev + back * (h - prev), prev_rot, True
        q, ep, er = self.q_cmd[side] + back * (there - self.q_cmd[side]), self.miss[side], 0.0
        pv["beyond"] = True
      elif pressed or st.get("given"):
        # ...none while the hand reads a load, nor once one was given up
        # (`PRESSED_SHARE`, #699): it goes as far as its arm reaches
        pass
      elif not self.kept_by[side] and st["t"] - st.get("planned", -REPLAN_S) >= REPLAN_S:
        st["planned"] = st["t"]
        # ...never one it has left this move: free to, two postures could take
        # turns, each switch a fresh wait, and the move never end out of reach
        left_ = st.setdefault("left", [])
        # ...a `verb`'s, none its trunk would meet what it saw in (#763): held
        # where it is, it reaches no further
        posture = self.posture_for(side, c.pos, rot=c.rot, onward=True, past=left_,
                                   **({"judge": True} if st.get("verb") else {}),
                                   **{k: st[k] for k in ("deepest", "near_to") if k in st})
        self._trunk_said(side, st, posture)
        self._far_said(side, "way", posture)
        if posture is not None and tuple(posture) != tuple(self.posture):
          left_.append(tuple(float(v) for v in self.posture))
          st.setdefault("began", self._standing_in())
          self.hold_posture(*posture)
          st["postured"] = st["t"]
    self.goal[side].pos, self.goal[side].rot = c.pos.copy(), c.rot
    # held fast: the hand stays put while it pushes with its whole force, or
    # goes nowhere with its command as far ahead as it may go -- as far as its
    # arm reaches, only where it pushes its whole force: else it can reach no
    # further
    if not moved and along >= FAST_SHARE * limit and not settling:
      pv["still"] += dt
    pv["pinned"] = pv["pinned"] + dt if pinned and not pace and not settling else 0.0
    if ep < WILD_M:
      self.q_cmd[side], self.miss[side] = q, ep
    if ep > BLOCKED_M or er > HOLD_ROT_TOL:
      # ...given a posture, the time it takes to come -- none once it was
      # given up and the body is held (#699): an arm that cannot follow
      # from there is out of reach now
      coming = (st["t"] < SETTLE_S or ((not st.get("given") or st.get("backing"))
                                       and self._posture_due(st)))
      self._off[side] = 0.0 if coming else self._off[side] + dt
      if self._off[side] >= BLOCKED_S:
        self._end(side, "out of reach", h, r)
      return c.stiffness
    self._off[side] = 0.0
    if pv["went"] >= pv["distance"]:
      self._end(side, "distance", h, r)
    elif pv["still"] >= FAST_S:
      self._end(side, "held fast", h, r)
    elif pv["pinned"] >= FAST_S:
      short = pv["beyond"] and along < FAST_SHARE * limit
      self._end(side, "out of reach" if short else "held fast", h, r)
    return c.stiffness

  def _arm_at_cmd(self, side: str) -> None:
    """The model of itself with `side`'s arm at its command
    (`SelfModel._set_arm`), posed afresh only where that moves it: every tick
    `_pose` poses it with every arm at its command, so at rest the command is
    where it stands already, bit for bit, and every member that moves the
    model poses it whole (`SelfModel.pose`, `_set_arm`, `restore_kept`), so
    its frames are its joints'."""
    sm = self.self_model
    q = np.asarray(self.q_cmd[side], dtype=float)
    arm = sm.arm[side]
    if q.shape == arm.shape and sm.d.qpos[sm.qadr[arm]].tobytes() == q.tobytes():
      sm.q[arm] = q
      return
    sm._set_arm(side, self.q_cmd[side])

  def _feel(self) -> None:
    """Each hand's force off the drivers' torques as just read, the model
    posed off the senses (`_pose`), a turning joint's friction taken off
    (the arms' and the waist's): every hand's arm alone, then the whole
    body's for those at work, standing (`FELT_PHASES`) -- and what the robot
    reads of it (`sensed_force`), the same with the body's own motion in it
    as its senses have it for a hand going its own way (`arms.Motion`,
    `HELD_PHASES`, #631)."""
    sm = self.self_model
    motion = self.motion.read(sm, self.qd, self.stand)
    tau = self.tau.copy()
    tau[sm.waist] -= friction.taken_by(self.friction, hm.WAIST, self.qd[sm.waist])
    for s in hm.SIDES:
      arm = sm.arm[s]
      tau[arm] -= friction.taken(self.friction, s, self.qd[arm])
      self.arm_force[s] = sm.hand_force(s, tau[arm])
    self.force = dict(self.arm_force)
    working = [s for s in hm.SIDES if self.phase[s] in FELT_PHASES]
    whole = self.standing and bool(working)
    felt = sm.felt(working, tau, self.still) if whole else {}
    self.force.update(felt)
    self.closed = {s: s in felt for s in hm.SIDES}
    self.sensed_force = dict(self.force)
    going = [s for s in hm.SIDES if self.phase[s] not in HELD_PHASES + ("rest",)]
    if motion is None or not going:
      return
    for s in going:
      if not (whole and s in working):
        self.sensed_force[s] = sm.hand_force(s, tau[sm.arm[s]], motion=motion)
    if whole and all(s in going for s in working):
      self.sensed_force.update(sm.felt(working, tau, self.still, motion))

  def _update(self, dt: float) -> None:
    sm = self.self_model
    self._pose()
    self._feel()
    # Where each hand IS, by its senses (#493): a carried hand's to steer by,
    # and every hand's for a stop condition to read (#554)
    seen = {s: sm.grip_pose(s) for s in hm.SIDES}
    self.sensed_grip = {s: seen[s][0].copy() for s in hm.SIDES}
    have = {s: seen[s] for s in hm.SIDES if self.phase[s] == "carry"}
    self._take_pace(dt)
    self._press_stops(dt)
    self._on_toes(dt)
    self._trim(dt)
    self._pose(self.q_cmd)
    for s in hm.SIDES:
      if self.phase[s] == "retreat" and self._dragged(s, dt):
        # ...a back-out dragging on what a push stopped its hand on is held
        # as a way home is (#821): eased, raised, sent home
        self._held_home(s)
      if self.lineless[s] and self.grippers[s].held():
        # ...a hand that holds something is at its work, and comes out as ever
        self.lineless[s] = False
      phase, stiffness = self.phase[s], 1.0
      if phase != "rest":
        # ...a hand that goes out is drawn in no longer (#798): its way home
        # ends at its rest, and a push at rest is read afresh once its
        # drivers have read it there
        self.drawn[s], self._rest_push[s], self._draw_wait[s] = None, 0.0, -1.0
        self.rested[s] = False
      else:
        self.rested[s] = self.rested[s] or (not self.homing[s] and self.home(s))
        if self._pushed_at_rest(s, dt):
          # ...a hand hanging at rest that reads a push is drawn in (#798)
          self._draw_in(s)
      if phase == "carry":
        pulled = self.pulls[s] is not None and self.pulls[s].get("pull") is not None
        stiffness = (self._pulled if pulled else self._held)(s, dt, *have[s])
        if pulled:
          self._pull_sizes[s] = (self._pull_sizes[s] + [
            float(np.linalg.norm(self.force[s])) if self.closed[s] else None])[-self._mean_ticks():]
        self._arm_at_cmd(s)
      elif phase == "move" and self._tipped(s, dt):
        self._struck(s)
        self._arm_at_cmd(s)
        self.miss[s], stiffness = 0.0, self.cmd[s].stiffness
      elif phase == "move" and (self._dragged(s, dt) or self._full_out(s, dt)):
        # ...a way out dragging on what a push stopped its hand on (#821), or
        # a full hand's pressing on what it met (#837)
        self._struck(s, "pressed")
        self._arm_at_cmd(s)
        self.miss[s], stiffness = 0.0, self.cmd[s].stiffness
      elif phase in ("rest", "move", "joints", "home", "carried", "held"):
        if self._shoved(s, dt) or self._stalled(s, dt) or self._leaning_back(s, dt):
          # ...a way home that would tip the body away from its hand or back
          # over its heels, whose arm stalls as its command walks on, or as
          # the trunk tips back or rolls, is held where its drivers read it,
          # as one its rest is held from (#693's live family, its withdraw
          # case, its second path and its leftover (a); #818): eased, or
          # raised, never on toward its rest
          self._held_home(s)
          phase = self.phase[s]
        elif phase == "rest" and self.homing[s]:
          # ...a way home is over once its drivers read it home, or held
          self._homed(s, dt)
        elif phase == "home" and self.rise_home[s] and self.press_ended is not None:
          # ...its body, that was to come up beside it, stopped on its way
          self._home_again(s)
        there = self._joints(s, dt)
        if phase == "rest" and there and self._draw_wait[s] >= 0.0:
          # ...an arm drawn in, watched as a way home is (#798)
          self._drawn_there(s, dt)
        self._arm_at_cmd(s)
        self.miss[s] = 0.0
        if phase == "move" and there and self.outs[s]:
          self.q_to[s] = self.outs[s].pop(0)
        elif phase == "move" and there and self._ramps_done() and self._posture_there(dt):
          pos, rot = sm.grip_pose(s)
          self.cmd[s] = HandGoal(pos, rot, self.goal[s].stiffness)
          self.phase[s], self.lineless[s] = "approach", False
          # ...once it has looked where it stands (#627): else its hand waits
          # at its pre-grasp while its body takes the posture the look chose
          self.looking[s] = not self._look(s)
        elif phase == "home" and there:
          if self.homes[s]:
            self.q_to[s] = self.homes[s].pop(0)
          else:
            self.phase[s] = "rest" if self.carry_q[s] is None else "carried"
            self.touched[s] = False     # ...held yet, its drivers say so (`_homed`)
            # ...a carry's way ends at its pose, never read home (#682)
            self.homing[s] = self.homing[s] and self.carry_q[s] is None
            # ...its command home: the stand its way home kept from it
            # (`_go_home`), its drivers not yet read
            self._stand_at_ease()
      elif phase == "blocked":
        self._arm_at_cmd(s)
        stiffness = self.cmd[s].stiffness
      else:
        # approach, pull, hold or retreat: a line (`_line`), solved again.
        held = HandGoal(self.cmd[s].pos.copy(), self.cmd[s].rot, self.cmd[s].stiffness)
        waiting = phase == "approach" and self.looking[s]
        if waiting:
          # ...but a hand waiting at its pre-grasp holds there while its body
          # takes the posture its look chose (`_look`), and looks again there
          there = False
          if self._ramps_done() and self._posture_there(dt):
            self.looking[s] = not self._look(s)
        else:
          there = self._line(s, dt)
        far = there and phase == "approach" and self._far(s, seen[s][0], dt)
        c = self.cmd[s]
        q, ep, _ = self._follow(s, c.pos, c.rot)
        if phase == "retreat" and self.lifted[s] and (c.rot is None or ep > RAISE_OFF_M):
          # ...a raise whose arm cannot keep its place and its turn both
          q, ep = self._straight_up(s, dt)
        # Out of reach on its way or while it holds; pushing only on its
        # way in (a hold may carry a weight, and a pull pushes on purpose) --
        # never while its body takes a posture with the hand waiting: the
        # force off the drivers assumes the body still (`BLOCKED_S`).
        pushing = float(np.linalg.norm(self.force[s]))
        pushed = phase == "approach" and pushing > BLOCKED_N
        # ...nor while a hand far from its place is given its time to come in,
        # from the tick after its command arrived: that one is still its way
        arrived = far and self.far_for[s] <= dt
        off = (phase != "retreat" and not waiting and (arrived or not far)
               and (ep > BLOCKED_M or pushed))
        if far:
          n_push, n_miss, n_all, hardest = (0, 0, 0, 0.0) if arrived else self._far_run[s]
          pressed = self.closed[s] and self._pressed(self.force[s], 0.0, 1.0)
          self._far_run[s] = (n_push + pressed, n_miss + (ep > BLOCKED_M), n_all + 1,
                              max(hardest, pushing) if pressed else hardest)
        if off:
          # ...the run behind a stop, counted afresh wherever `_off` begins again
          n_push, n_all, hardest = (0, 0, 0.0) if self._off[s] == 0.0 else self._pushes[s]
          self._pushes[s] = (n_push + pushed, n_all + 1, max(hardest, pushing) if pushed else hardest)
        self._off[s] = self._off[s] + dt if off else 0.0
        stop = None
        if self._off[s] >= BLOCKED_S:
          # Stopped where it was last commanded: the goal is out of its reach,
          # or the hand pushes on something -- the push said where it held at
          # least half the run, both or not (`_pushes`) -- and a push held
          # where the hand is, where its arm can hold its command's turn
          # there, never at the command it drove on to, which pressed it on
          # what it met (`_eased_stop`, #750; SimNotes, "A hand stopped on a
          # push, held where it is").
          n_push, n_all, hardest = self._pushes[s]
          stop = {"by": "pushed", "n": hardest} if 2 * n_push >= n_all else {"by": "reach"}
        elif far and self.far_for[s] < FAR_S - dt / 2:
          there = False
        elif far:
          n_push, n_miss, n_all, hardest = self._far_run[s]
          if 2 * n_push >= n_all:
            stop = {"by": "pushed", "n": hardest}
          elif 2 * n_miss >= n_all:
            stop = {"by": "reach"}
        if stop is not None:
          self.stopped[s] = stop
          # ...marked (#821), and a hand held so already stays so
          self.push_stopped[s] = self.push_stopped[s] or stop["by"] == "pushed"
          self.touched[s] = self.touched[s] or stop["by"] == "pushed"
          self.cmd[s] = held
          if stop["by"] == "pushed":
            q, ep = self._eased_stop(s, seen[s][0], held)
          else:
            q, ep, _ = self._follow(s, held.pos, held.rot)
          self.phase[s], there = "blocked", False
        self.q_cmd[s], self.miss[s], stiffness = q, ep, c.stiffness
        if there and phase in ("approach", "pull"):
          self.phase[s] = "hold"
          if phase == "approach":
            self._arrived(s)
        elif there and phase == "retreat":
          if self._raise_short(s):
            # ...a raise its arm did not follow -- held from above, or under
            # an edge -- is no start for a way home: given `BLOCKED_S` to
            # catch up, then left held where it is
            self.held_for[s] += dt
            if self.held_for[s] >= BLOCKED_S:
              self._ease(s)
              self._stand_at_ease()
              self._arm_at_cmd(s)
          else:
            self._go_home(s)
      self.arms[s].command(self.q_cmd[s], sm.gravity(s), stiffness)
    # ...and the waist to the posture's angle, the trunk above it held as
    # the arms are commanded
    self._turn_waist(dt, sm.waist_gravity(), self.pace)
