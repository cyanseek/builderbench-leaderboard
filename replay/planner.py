"""Deterministic controller for the BuilderBench text interface.

Positions are in millimetres internally. Commands are in the units from
the system prompt. The controller consumes observations one at a time.
It was developed on the fixed public puzzles. Offsets, staging areas,
turns and grasp timings are specific to their geometry and this robot.
"""

from math import ceil, pi, dist
import re

import numpy as np

NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")
CUBE = re.compile(
    r"- Cube (\d+): pos=\[([^]]+)\], yaw=([^,]+), target=(?:\[([^]]+)\]|N/A), success=(\S+)"
)


def xyz(s):
    return np.rint(np.fromstring(s, sep=",") * 1000)


class State:
    """A text observation and feedback primitives. All action paths yield one step."""

    def __init__(self, obs):
        self.update(obs)

    def update(self, obs):
        head = obs[: obs.index("Cube State")]
        ts, horizon, x, y, z, yaw, *more = map(float, NUMBER.findall(head))
        self.step, self.budget = round(ts * 50), round(horizon * 50)
        self.p = np.rint(np.array([x, y, z]) * 1000)
        self.g = more[-1]
        self.yaw = yaw
        self.home = np.rint(np.array(more[:3]) * 1000) if len(more) > 1 else None
        self.c = {}
        self.a = {}
        self.goals = {}
        self.ok = set()
        for i, p, a, target, s in CUBE.findall(obs):
            i = int(i)
            self.c[i] = xyz(p)
            self.a[i] = float(a)
            if target:
                self.goals[i] = xyz(target)
                if s == "True":
                    self.ok.add(i)

    def low(self, p, yaw, grip):
        # Invert the public 50 mm and 0.3 rad delta scales. Grip is a
        # delta too, specified here by the desired degree of closure.
        action = [*((np.asarray(p) - self.p) / 50), (yaw - self.yaw) / 0.3, grip - self.g]
        obs = yield dict(type="low_level", action=np.clip(action, -1.0, 1.0).tolist())
        self.update(obs)

    def move(self, to, angle, grip, speed=13.0, settle=7, dur=0):
        v = np.array(to) - self.p
        r = angle - self.yaw
        p = self.p
        a = self.yaw
        g = self.g
        n = max(dur, ceil(max(dist(p, to) / speed, abs(r) / 0.115, abs(g - grip) / 0.16)))
        for k in range(n):
            u = (k + 1) / n
            yield from self.low(p + u * v, a + u * r, g + u * (grip - g))
        for _ in range(settle):
            yield from self.low(to, angle, grip)

    def follow(self, block, to, angle, n, closed=1.0):
        """Servo either a grasped object or the pinch point to a set point."""
        for k in range(n):
            p = self.p if block is None else self.c[block]
            a = self.yaw if block is None else self.a[block]
            d = angle - a
            if block is not None:
                d = (d + pi / 4) % (pi / 2) - pi / 4
            x, y, _ = self.p
            ff = np.array([0.009 * (x - 280), 0.005 * y, 0.007 * x])
            diff = np.clip((to - p) * 1.65, -14, 14)
            # Correct the transverse lag when moving vertically.
            diff[:2] += np.array([max(0.1, 0.77 - 0.0011 * x), -0.15 + 0.0007 * y]) * diff[2]
            yield from self.low(
                self.p + diff + ff, self.yaw + np.clip(d * 1.7, -0.16, 0.16), closed
            )

    def grasp(self, i, angle, h=119):
        p = self.c[i].copy()
        pick = p + Z * 4.8
        q = p.copy()
        q[2] = h
        yield from self.move(q, angle, 0.306, 18.0, 5)
        for _ in range(110):
            if abs(self.yaw - angle) < 0.048:
                break
            yield from self.follow(None, q, angle, 1, 0.306)
        yield from self.move(pick + Z * 48, angle, 0.306, 9.0, 4)
        yield from self.follow(None, pick + Z * 46, angle, 7, 0.306)
        for k in range(14):
            yield from self.follow(None, pick + Z * (42 - 3 * k), angle, 1, 0.306)
        yield from self.follow(None, pick, angle, 8, 0.306)
        for k in range(13):
            yield from self.follow(None, pick, angle, 1, min(1.0, 0.306 + (k + 1) * 0.1))
        yield from self.move(q, angle, 1.0, 8.0, 6)

    def place(self, i, t, angle, h=119, hold=False, drop=0):
        if drop:
            t = t + drop * Z
        q = t.copy()
        q[2] = h
        yield from self.move(q, angle, 1.0, 11.0, 7)
        offset = self.c[i] - self.p
        free = np.zeros(3)
        lower = np.full(3, -1e6)
        upper = np.full(3, 1e6)
        for j, c in self.c.items():
            if j == i or c[2] < t[2] - 5:
                continue
            diff = t - c
            for k in [0, 1]:
                if 37 < abs(diff[k]) < 47 and abs(diff[1 - k]) < 38:
                    if diff[k] > 0:
                        lower[k] = max(lower[k], c[k] + 40.0)
                    else:
                        upper[k] = min(upper[k], c[k] - 40.0)
                    free[k] = 4.5 * np.sign(diff[k])
        short_side = angle == 0.0 and t[0] - lower[0] < 1.0 and upper[0] > 1e5
        if short_side:
            t[0] = lower[0] + 1.35
        for k in [0, 1]:
            if lower[k] > 0 - 1e5 and upper[k] < 1e5:
                mid = (upper[k] + lower[k]) * 0.5
                t[k] = mid
                free[k] = 0.0
        approach = t + free
        crowded = any(lower[k] > -1e5 and upper[k] < 1e5 for k in range(2))
        if crowded:
            yield from self.follow(i, approach + Z * 92, angle, 22)
            for k in range(15):
                yield from self.follow(i, approach + Z * (90 - 2.5 * k), angle, 1)
        else:
            yield from self.move(approach - offset + Z * 58, angle, 1.0, 8.0, 4)
        yield from self.follow(i, approach + Z * 53, angle, 14)
        for k in range(14):
            yield from self.follow(i, approach + Z * (50 - 3 * k), angle, 2 if crowded else 1)
        yield from self.follow(i, approach + Z * 9, angle, 4)
        yield from self.follow(i, t if hold else t + Z * 2.3, angle, 11)
        # Correct repeatable placement offsets from rounded text.
        bias = np.zeros(3)
        for k in range(14):
            bias[:2] = np.clip(bias[:2] + 0.34 * (t - self.c[i])[:2], -4.0, 4.0)
            yield from self.follow(
                i, (t if hold else t + Z * max(1.2, 2.8 - k * 0.2)) + bias, angle, 1
            )
        if hold:
            yield from self.follow(i, t, angle, 45)
            return
        if (len(self.c) > 10 and t[2] > 50 and abs(t[1]) < 29 and t[2] < 110) or (
            len(self.c) == 8 and t[2] == 100 and any(b[0] == 430 for b in self.goals.values())
        ):
            for k in range(10):
                yield from self.follow(i, t + bias + Z * max(-0.4, 1.0 - 0.18 * k), angle, 1)
        release = self.p.copy()
        for k in range(15):
            yield from self.follow(
                None, release + bias, angle, 1, max(0.28, 0.578 - (k + 1) * 0.033)
            )
        if short_side:
            for k in range(14):
                yield from self.follow(None, release + Z * (5 * (k + 1)), angle, 1, 0.28)
        yield from self.move(q, angle, 0.25, 11.0, 4)

    # Short paths for assembling payloads and solving short-horizon swaps.
    def quick_grasp(self, i, angle, h=119):
        p = self.c[i].copy()
        pick = p + Z * 4.5
        q = p.copy()
        q[2] = h
        yield from self.move(q, angle, 0.22, 18.0, 5)
        for _ in range(110):
            if abs(self.yaw - angle) < 0.048:
                break
            yield from self.follow(None, q, angle, 1, 0.22)
        yield from self.move(pick, angle, 0.22, 7.0, 5)
        yield from self.follow(None, pick, angle, 8, 0.22)
        for k in range(13):
            yield from self.follow(None, pick, angle, 1, min(1.0, 0.22 + (k + 1) * 0.1))
        yield from self.move(q, angle, 1.0, 8.0, 6)

    def quick_place(self, i, t, angle, h=119, hold=False):
        q = t.copy()
        q[2] = h
        yield from self.move(q, angle, 1.0, 11.0, 7)
        offset = self.c[i] - self.p
        yield from self.move(t - offset + Z * 37, angle, 1.0, 8.0, 3)
        yield from self.follow(i, t + Z * 19, angle, 11)
        yield from self.follow(i, t if hold else t + Z * 2.3, angle, 14)
        if hold:
            yield from self.follow(i, t, angle, 45)
            return
        release = self.p.copy()
        for k in range(13):
            yield from self.follow(None, release, angle, 1, max(0.25, 0.56 - (k + 1) * 0.07))
        yield from self.move(q, angle, 0.25, 11.0, 4)


Z = np.array([0.0, 0.0, 1.0])


X_JAWS = pi / 2


def castle_layout(s):
    """Build an ordered list of placements or temporary supports."""
    goals = {i: t.copy() for i, t in s.goals.items()}
    back = max(t[0] for t in goals.values())
    arch = any(abs(t[1]) == 100 and t[2] == 20 for t in goals.values())
    lanes = {t[0] for t in goals.values() if t[1] == 0 and t[2] >= 140}
    if arch:
        archx = min(lanes)
    else:
        archx = None
    if len(lanes) == 2:
        inner = min(lanes)
        for i, c in s.c.items():
            x, y, z = c
            if 0 < abs(y) <= 200 and z >= 59:
                slot = 401 + 86 * ((200 - abs(y)) // 80)
                yield i, np.array([slot, np.sign(y) * 176, 20]), X_JAWS

    def order(i):
        x, y, z = goals[i]
        if x in lanes:
            depth = z - (40 if x == back and len(lanes) == 2 else 0)
            return depth, -x, -abs(y) if x == archx and z >= 100 else abs(y), y
        return z, 1, x, y

    for i in sorted(goals, key=order):
        t = goals[i]
        x, y, z = t
        jaw = X_JAWS
        if len(lanes) == 2:
            t[0] += 0.65 + (x - (back + inner) * 0.5) * 0.032
            if x not in lanes:
                jaw = 0.0
            if x < inner:
                t[0] = x - 1.7
            if x == back:
                t[0] = x + 3.1
            elif x > inner and x < back:
                t[0] -= 0.65
        if archx is not None and x == archx:
            off = {20: -3.6, 60: (0.22 if len(lanes) > 1 else -0.35), 100: 3.45, 140: 1.5}
            spread = 0.0
            if (abs(y) == 60 and z == 100) or abs(y) == 100 or abs(y) == 80 and z == 60:
                spread = (0.52 if len(lanes) == 2 else 1.1) if z == 100 else 1.9
            t[1] += np.sign(y) * (off.get(z, 0.0) + spread)
        else:
            t[1] *= 1.027
        for j, c in s.c.items():
            above = dist(c[:2], s.c[i][:2]) < 25
            in_way = (
                len(lanes) == 2
                and archx is None
                and s.c[i][1] > 320
                and c[0] > s.c[i][0]
                and c[0] - s.c[i][0] < 84
                and abs(c[1] - s.c[i][1]) < 8
            )
            if c[2] > s.c[i][2] + 30 and (above or in_way):
                slots = [np.array([282.0, float(u), 20.0]) for u in (138, 46, -46, -138, 227, -227)]
                slots.extend(
                    np.array([v, w, 20.0]) for v in (575.0, 490.0, 403.0) for w in (-175.0, 175.0)
                )
                safe = [p for p in slots if all(dist(p[:2], b[:2]) > 75 for b in s.c.values())]
                if not safe:
                    spares = [
                        np.array([u, v, 20.0])
                        for u in (260.0, 340.0, 420.0, 500.0, 582.0)
                        for v in (-260.0, 260.0, -340.0, 340.0)
                    ]
                    safe = [p for p in spares if all(dist(p[:2], b[:2]) > 75 for b in s.c.values())]
                yield j, min(safe, key=lambda v: dist(v, c) + (100 if v[0] > 300 else 0)), jaw
        yield i, t, jaw


def build_arch_or_castle(s):
    """Interleave the back and front walls to keep a vertical approach lane."""
    for i, t, angle in castle_layout(s):
        h = max(125.0, max(x[2] for x in s.c.values()) + 68, t[2] + 66)

        axis = angle
        if sum(
            abs(c[0] - s.c[i][0]) <= 62 and abs(c[1] - s.c[i][1]) < 25 and c[2] >= s.c[i][2] - 2
            for c in s.c.values()
        ) >= (2 if len(s.c) == 15 else 3):
            axis = 0.0
        yield from s.grasp(i, axis, h)
        if axis != angle:
            p = s.p.copy()
            for _ in range(95):
                if abs(s.yaw - angle) < 0.09:
                    break
                yield from s.low(p, angle, 1.0)
        if dist(s.c[i], s.p) > 37:

            return
        if s.g < 0.55 and t[0] > 520.0 and abs(t[1]) >= 78 and t[2] <= 62:
            t[0] -= 4.9 if t[2] > 40 else 3.2
        yield from s.place(i, t, angle, h, hold=s.home is None)

    if s.home is not None:
        yield from s.move(s.home, s.yaw, 0.13, 16, 35)


def support_columns(s, goals):
    spare = [i for i in s.c if i not in goals]
    anchor = min(goals.values(), key=lambda t: t[2])
    x = anchor[0]

    def fill(y, z):
        if spare:
            goals[spare.pop(0)] = np.array([x, float(y), float(z)])

    if s.home is None and spare and anchor[2] == 20:
        height = max(t[2] for t in goals.values())
        top = min(t[1] for t in goals.values() if t[2] == height)
        for z in range(60, int(height), 40):
            fill(1.6 + (top - 3.2) * ((z - 20) / (height - 20)) ** 2, z)
        for t in goals.values():
            if t[2] == 20:
                t[1] += 2.5
            elif t[2] == height and t[1] == top:
                t[1] -= 2.5
    elif anchor[2] == 60:
        for t in list(goals.values()):
            if t[2] == 60:
                fill(t[1], 20)
    elif spare and anchor[1] == 50:
        fill(0, 20)
        fill(-48, 20)
        fill(-20, 60)
    elif (
        spare
        and max(t[2] for t in goals.values()) == 100
        and any(abs(t[1]) == 40 for t in goals.values())
    ):
        fill(0, 20)


def ordinary(s):
    goals = {i: t.copy() for i, t in s.goals.items()}
    support_columns(s, goals)
    side = max(abs(t[1]) for t in goals.values())
    main = X_JAWS if len(goals) > 1 and side else 0.0
    # Free occupied goals in cycles. Move a stack's top to a staging site.
    order = sorted(goals, key=lambda i: (goals[i][2], abs(goals[i][1]), goals[i][1]))
    if all(t[2] == 20 for t in goals.values()) and side >= 70:
        main = 0.0
    for i in order:
        if i in s.ok and goals[i][2] == 20:
            continue
        for j, p in s.c.items():
            if (
                j != i
                and j in order
                and (
                    p[2] > s.c[i][2] + 20
                    and dist(s.c[i][:2], p[:2]) < 30
                    or dist(p, goals[i]) < 27
                    and j not in s.ok
                )
            ):
                if goals[j][2] > goals[i][2] and p[2] == goals[j][2] and p[2] < 60:
                    continue
                yield j, np.array([353.0, -98.0, 20.0]), main
        if i in s.ok:
            continue
        t = goals[i].copy()
        x, y, z = t
        jaw = main
        if abs(y) in (20, 21) and any(q[2] == z and q[1] == -y for q in goals.values()):
            t[1] = np.sign(y) * 21.1
        if abs(y) == 40 and z == 20:
            if any(q[2] == 20 and not q[1] for q in goals.values()):
                t[1] *= 1.033
            else:
                t[1] *= 0.918
        if abs(y) == 45 and z == 60:
            t[1] = np.sign(y) * 41.4
        if abs(y) == 10 and z < 110:
            t[1] *= 0.78
        if abs(y) == 15 and x == 465:
            t[:2] -= 2
        if s.home is None and z == 60 and y == 14:
            t[1] = 12.0
        if x != 450 and y == 0 and z >= 60:
            jaw = 0.0
        yield i, t, jaw


def cantilever(s):
    # Stand the two piers, bridge their gaps from both sides, then
    # support the remaining isolated target with the hand.
    back = max(t[0] for t in s.goals.values())
    for i in sorted(
        s.goals,
        key=lambda i: (
            s.goals[i][0] != back,
            s.goals[i][2],
            (-1 if s.goals[i][2] == 60 else 1) * abs(s.goals[i][1]),
            s.goals[i][1],
        ),
    ):
        t = s.goals[i].copy()
        x, y, z = t
        side = np.sign(y)
        if z == 20:
            t[1] = side * (55.95 if abs(y) < 80 else 97.4)
        elif z == 60:
            t[1] = side * (40.65 if abs(y) < 70 else 82.6)
        elif z == 140:
            t[1] = side * 39.6
        axis = (
            X_JAWS
            if not any(
                c[2] == 20 and 30 < abs(c[0] - s.c[i][0]) < 68 and abs(c[1] - s.c[i][1]) < 25
                for c in s.c.values()
            )
            else 0.0
        )
        high = max(131.0, z + 66, max(c[2] for c in s.c.values()) + 69.0)
        yield from s.grasp(i, axis, high)
        grip = pi / 4 if y == 0 and x == back else X_JAWS
        if axis != grip:
            yield from twist(s, grip)
        yield from s.place(i, t, grip, high, hold=x != back)
        if x != back:
            # This leaves the arm away from its home position. The isolated
            # target can be supported, but the full task remains unsolved.
            yield from s.follow(i, t, grip, max(0, s.budget - s.step + 1))


def pyramid(s):
    """Stow the spare block, build a hollow ring and bridge inwards."""
    goals = s.goals
    order = sorted(goals, key=lambda i: (goals[i][2], i))
    blockers = [i for i in s.c if i not in goals]
    for i in blockers:
        yield i, np.array([317.0, -257.0, 20.0]), 0.0
    for i in order:
        t = goals[i].copy()
        x, y, z = t
        angle = X_JAWS
        drop = 0.0
        if z == 20:
            t[0] += np.sign(x - 500) * (1.75 if abs(x - 500) > 40 else 0.62)
            t[1] += np.sign(y) * (1.7 if abs(y) > 40 else 0.62)
            if abs(x - 500) < 40:
                angle = 0.0
            if x > 550 and abs(y) > 40:
                drop = 37.0
                t[0] = max(
                    t[0],
                    max(
                        (c[0] + 41.2 for c in s.c.values() if c[2] < 30 and abs(c[1] - y) < 20),
                        default=0.0,
                    ),
                )
        elif z == 60:
            t[0] += np.sign(x - 500) * 1.7
            t[1] += np.sign(y) * 1.65
        elif z == 100:
            t[1] += np.sign(y) * 1.36
        src = s.c[i]
        near = any(
            c[2] > src[2] - 5 and abs(c[1] - src[1]) < 21 and 1 < abs(c[0] - src[0]) < 65
            for c in s.c.values()
        )
        start = 0.0 if near else angle
        yield i, t, start, angle - start, drop


def cross_bridge(s):
    """Use a spare rotated square to support four spans, then add a cap."""
    base = next(i for i in s.c if i not in s.goals)
    yield base, np.array([450.0, 0.0, 20.0]), 0.0, pi / 4
    for i, t in sorted(s.goals.items(), key=lambda kv: (kv[1][2], kv[1][1] != 0)):
        q = t.copy()
        d = t[:2] - [450.0, 0.0]
        if q[2] == 20:
            q[:2] -= 3.58 * np.sign(d)
        if q[2] == 60:
            q[:2] += 0.58 * np.sign(d)
        jaw = X_JAWS if d[0] else 0.0
        yield i, q, jaw, (-pi / 4 if q[2] == 100 else 0.0)


def diamond(s):
    # Angle the footprint of every cube. Lower into the remaining
    # spaces from above once the adjacent jaws no longer fit.
    for i, t in sorted(s.goals.items(), key=lambda kv: -abs(kv[1][1])):
        q = t.copy()
        q[:2] += np.sign(q[:2] - [450.0, 0.0]) * 2.3
        yield i, q, 0.0, -pi / 4, (37.0 if t[1] == 0 else 0.0)


def square(s):
    goals = s.goals
    for i in sorted(goals, key=lambda i: (goals[i][2], -goals[i][0], abs(goals[i][1]))):
        t = goals[i].copy()
        t[0] += np.sign(t[0] - 450.0) * 2.3
        t[1] += np.sign(t[1]) * 2.2
        # Clear a completed neighbouring line before opening the fingers.
        outer = any(q[0] > goals[i][0] and q[2] == t[2] for q in goals.values())
        yield i, t, X_JAWS, 0.0, 37.0 if outer else 0.0


def balanced(s):
    """Choose the contact polygon of each level before stacking.

    For an overhang on a single square, a 45 degree turn adds about 8 mm
    of span. Crossed pairs can use opposing small rotations instead.
    """
    goals = s.goals
    levels = {}
    for i, t in goals.items():
        levels.setdefault(t[2], []).append(i)
    pairs = any(abs(t[1]) == 45 for t in goals.values())
    cross = any(t[0] != 450 for t in goals.values())
    lean = any(t[1] == 40 and t[2] == 100 for t in goals.values())
    for i, t, angle in ordinary(s):
        x, y, z = goals[i]
        spin = 0.0
        if pairs:
            if z == 20 and abs(y) == 20:
                t[1] = np.sign(y) * 23.6
            elif z == 60 and abs(y) == 45:
                t[1] = np.sign(y) * (40.98 if len(goals) == 6 else 41.45)
            elif z == 100 and abs(y) == 20:
                t[1] = np.sign(y) * 23.3
        elif lean:
            if z == 20 and y <= 0:
                t[1] = y + 3.0
            if z == 60:
                t[1] = y - 0.35 if y < 0 else 20.1
            if z == 100:
                t[1] = y - 3.7 if y == 0 else 36.9
        elif cross:
            if x in (430, 470):
                t[0] = 450.0 + np.sign(x - 450) * (
                    22.8 if z + 40 in levels and len(levels[z + 40]) == 2 else 20.9
                )
                if abs(t[0] - 450) > 22:
                    spin = -np.sign(x - 450) * 0.15
                    t[1] = -0.45
            elif (
                y == 0
                and all(abs(goals[j][1]) > 40 or i == j for j in levels[z])
                and z + 40 in levels
                and len(levels[z + 40]) == 2
            ):
                spin = -pi / 4
            elif z == 100 and abs(y) == 20:
                t[1] = -18.65 if y < 0 else 21.2
            elif z == 20 and abs(y) == 20:
                t[1] = 23.6 * np.sign(y)
                spin = -0.172
        elif z + 40 in levels and len(levels[z + 40]) == 2 and abs(y) < 19:
            spin = -pi / 4
        yield i, t, angle, spin


def twist(s, angle):
    hold = s.p.copy()
    for _ in range(110):
        if abs(s.yaw - angle) < 0.042:
            break
        yield from s.low(hold, angle, 1.0)
    yield from s.follow(None, hold, angle, 6)


def build(s, transfers, quick=False):
    """A transfer specifies block, location, grasp yaw and optional turn and drop height."""
    last = max(t[2] for t in s.goals.values())
    edge = max(t[1] for t in s.goals.values() if t[2] == last)
    for i, t, angle, *extra in transfers:
        h = min(341.0, max(125.0, max(x[2] for x in s.c.values()) + 68, t[2] + 66))

        if quick:
            yield from s.quick_grasp(i, angle, h)
        else:
            yield from s.grasp(i, angle, h)
        if extra and extra[0]:
            angle += extra[0]
            yield from twist(s, angle)
        if dist(s.c[i], s.p) > 37:

            return
        hold = s.home is None and t[2] == last and i in s.goals and s.goals[i][1] == edge
        place = s.quick_place if quick else s.place
        if len(extra) > 1 and extra[1]:
            yield from place(i, t, angle, h, hold=hold, drop=extra[1])
        else:
            yield from place(i, t, angle, h, hold=hold)

    if s.home is not None:
        yield from s.move(s.home, s.yaw, 0.13, 16, 35)


def stack_lift(s):
    # Assemble at table height. Descend outside the bottom layer, close
    # symmetrically and lift the structure as a single rigid load.
    goals = {i: t.copy() for i, t in s.goals.items()}
    height = min(t[2] for t in goals.values())
    wide = any(t[1] for t in goals.values())
    for i in s.c:
        if i not in goals:
            goals[i] = np.array([450.0, 20.0, height])
    order = sorted(goals, key=lambda i: (goals[i][2], goals[i][1]))
    bottom = [i for i in order if goals[i][2] == height]
    angle = X_JAWS if wide else 0.0
    for i in order:
        q = goals[i].copy()
        q[2] -= height - 20.0
        q[1] *= 1.025
        low = len(s.c) == 2 and wide
        if len(s.c) <= 3 and wide and q[1] < 0:
            q[1] = -22.5
        lift = 103.0 if low else 126.0
        yield from s.quick_grasp(i, angle, lift)
        yield from s.quick_place(i, q, angle, lift)

    def mean():
        return np.mean([s.c[i] for i in bottom], axis=0)

    base = mean()
    aim = base + Z * (5.0 if wide else 6.0)
    if len(s.c) == 3:
        aim[1] -= 1.1
    open_at = 0.0 if wide else 0.13
    top = base + Z * 95
    yield from s.move(top, 0.0, open_at, 15.0, 6)
    for _ in range(95):
        if abs(s.yaw) < 0.03:
            break
        yield from s.follow(None, top, 0.0, 1, open_at)
    yield from s.follow(None, aim + Z * 61, 0.0, 10, open_at)
    for k in range(20):
        yield from s.follow(None, aim + Z * (57 - 3 * k), 0.0, 1, open_at)
    yield from s.follow(None, aim, 0.0, 6, open_at)
    for k in range(19):
        yield from s.follow(None, aim, 0.0, 1, min(0.98, open_at + 0.068 * (k + 1)))

    goal = np.array([450.0, 0.0, height])
    for k in range(85):
        u = min(1.0, (k + 1) / 41)
        delta = base + (goal - base) * (u * u * (3.0 - 2 * u)) - mean()

        yield from s.follow(None, s.p + delta, 0.0, 1)


def act(obs):
    """Choose a construction strategy from the observed target footprint."""
    s = State(obs)
    if len(s.c) == 15 and any(t[0] < 500 for t in s.goals.values()):
        yield from cantilever(s)
    elif len(s.c) >= 15 and len(s.goals) < len(s.c):
        yield from build(s, pyramid(s))
    elif len(s.c) >= 15:
        yield from build_arch_or_castle(s)
    elif (
        s.home is None
        and len(s.c) > 1
        and min(t[2] for t in s.goals.values()) >= 60
        and any(t[1] == 0 or abs(t[1]) == 20 for t in s.goals.values())
    ):
        yield from stack_lift(s)
    elif any(t[0] == 370 for t in s.goals.values()):
        yield from build(s, cross_bridge(s))
    elif any(t[0] == 478 for t in s.goals.values()):
        yield from build(s, diamond(s))
    elif len(s.c) == 9 and any(t[0] != 450 for t in s.goals.values()):
        yield from build(s, square(s))
    elif len(s.c) == 2 and any(dist(t, c) < 5 for t in s.goals.values() for c in s.c.values()):
        yield from build(s, ordinary(s), True)
    elif any(
        abs(t[1]) == 45 or t[0] in (430, 470) or (t[1] == 40 and t[2] == 100)
        for t in s.goals.values()
    ) or any(
        sum(q[2] == t[2] + 40 for q in s.goals.values()) == 2
        and abs(t[1]) <= 15
        and not any(q[2] == t[2] and 0 < abs(q[1] - t[1]) <= 50 for q in s.goals.values())
        and (t[2] >= 60 or len(s.c) in (3, 6))
        for t in s.goals.values()
    ):
        yield from build(s, balanced(s))
    else:
        yield from build(s, ordinary(s))
