# TetraML: truss robots made of lead-screw struts

Goal: one modular, scalable robot built from as few part types as possible (ideally ONE strut) that can grab, push, pull,
carry and move. Prefer planned motion (no machine learning) unless a task really needs it.

## Where things are
- `truss_sim.py`, `truss_train.py`, `truss_eval.py`, `vast/`: reinforcement learning of the small star and snake robots (13 cm struts), run on a rented GPU (`vast/TRUSS.md`).
- `modular/`: planned (not learned) robots with three strut sizes, and a one-size hand (`onehand.py`, `span.py`).
- `modular/one_strut/`: the current direction. `uni.py` = shapes + inverse kinematics, `phys.py` = full physics, `cup.py` = cup from a 75 cm table, `box.py` = carry a box by squeezing, `hook.py` = carry it by its handles (best), `film.py` = videos.
- The strut there is 180-360 mm, 80 g, 120 N, 20 mm/s. These numbers are ASSUMED, no such strut has been built yet.

## Design rules (all found in full-physics simulation, 2026-12-26)
Mechanics
1. A strut must not spin about its own axis (use a universal joint or an anti-spin link). Otherwise a load rolls down the grip like on a rolling pin.
2. Never grip with a bare ball joint: it rolls. Let one strut run on past the joint as a passive spike with a rubber pad.
3. The strut may be longer than the object. What must close is the gap between the spike tips, not the strut.
4. Stretch matters more than motor count: 1.5x grips 7-28 cm, 2x also grips a 1 cm peg.
5. Keep every joint well away from the plane of its three base joints. In a nearly flat cell 0.3 mm of strut error becomes 10 mm at the tip.
6. Motor count of a rigid truss is 3 x joints - 6. Fewer struts = floppy, more = motors fight each other.
7. One contact per side for big objects, above the centre of gravity. Two per side fight each other.
8. Squeezing is expensive: 1 N of grip costs the worst strut about 4-6 N. Carry loads from below or by a handle where possible.
9. Bring a heavy load over the body before walking, so its weight stays between the feet.
10. A tall arm climbs only about 0.3 x strut length per cell. Reach, not balance, is what runs out first.
11. Fingers need force control (motor current), not only position control.
12. Lift by handles or a rim from below: 4 kg with the motors that could squeeze only 1.5 kg. Give the spike a small ball at its tip so the handle cannot slide off.
13. While the feet move, all three belly joints must stand flat on the floor. With one of three touching, the robot rocks and throws its load off.
14. Carry the load just high enough: held too high, the limbs run out of length when the body sits down.

Planning
- Limits belong inside the solver: stroke, strut clearance, balance, floor, obstacles, and no cell turned inside out. A solver without the last one reports reaches that are impossible.
- Rank shapes by reach AND by the motor force they need along the whole motion. Reach alone picked limbs that could not hold the load.
- Turn a hand as one solid piece; do not move its corners along straight lines.
- Put an object down along the reverse of the path it was lifted on.
- Feed the sag seen at the spikes back into the next targets.
- Leave stroke in reserve (about 14 mm) for grip and sag corrections.

Simulation traps
- MuJoCo actuator order can differ from the strut order: look actuators up by name.
- Check that the feet really stand at z = 0 before believing a reach result.
- Light parts make contacts creep: use `noslip_iterations` (verified with a held block) and stiff joints (`solref` 0.002, step 0.001).
- Success tests must also check that nothing was dropped on the way, not only the final position.

## Honest status
- Cup from the table: 7 of 7. Squeezed 1.5 kg box: one good run at 22 N grip; fails at 18 N and with 2.2 kg.
- Box carried by its handles (57 struts): 7 of 7. 2, 3 and 4 kg over three steps; 3 kg with 1-1.5 cm position error and friction 0.5 over one step. At 4 kg the motors reach their 120 N limit.
- Not shown yet: walking the tall cup robot, finding objects with a camera, one robot rebuilding itself into another, real hardware.
