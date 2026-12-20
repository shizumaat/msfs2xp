"""Looping (AutoPlay) animations.

A model XML entry
    <Animation name="..." type="Standard" typeParam="AutoPlay" .../>
marks a glTF clip that plays continuously with no trigger. It is written
as an OBJ8 animation on sim/time/total_running_time_sec, wrapped with
ANIM_keyframe_loop set to the clip length.

An ANIM_rotate block has one fixed axis, so a rotation channel is
converted only when all of its keys share an axis (within
_AXIS_TOLERANCE_DEG); otherwise the part stays in its rest pose. Angles are unwrapped so a full turn is
one continuous 0..360 sweep, and keys that a straight line through their
neighbours already gives are dropped.
"""

import math
import re

import numpy as np

AUTOPLAY_DATAREF = "sim/time/total_running_time_sec"
_AXIS_TOLERANCE_DEG = 2.0   # every key's axis within this of the main one
_STILL_DEG = 0.05           # a key turned less than this has no axis to check
_THIN_DEG = 0.25            # dropped keys are at most this far off the line
_THIN_M = 0.005

_ANIMATION_TAG_RE = re.compile(r"<Animation\b([^>]*)>", re.IGNORECASE)
_ATTR_RE = re.compile(r'(\w+)\s*=\s*"([^"]*)"')


def autoplay_animation_names(xml_text):
    """Lower-cased names of the animations a model XML marks AutoPlay."""
    names = set()
    for m in _ANIMATION_TAG_RE.finditer(xml_text or ""):
        attrs = {k.lower(): v for k, v in _ATTR_RE.findall(m.group(1))}
        if attrs.get("typeparam", "").strip().lower() == "autoplay" and attrs.get("name"):
            names.add(attrs["name"].strip().lower())
    return names


def autoplay_lengths(xml_text):
    """{lower-cased name: frames} for the Standard AutoPlay animations whose tag gives a length: the number of frames MSFS
    plays the clip over, whatever the clip itself has (KDFW's people movers: 12000 for a clip of 1200, so ten times slower)."""
    out = {}
    for m in _ANIMATION_TAG_RE.finditer(xml_text or ""):
        attrs = {k.lower(): v for k, v in _ATTR_RE.findall(m.group(1))}
        if attrs.get("typeparam", "").strip().lower() != "autoplay" or attrs.get("type", "").strip().lower() != "standard":
            continue
        try:
            n = float(attrs.get("length", ""))
        except ValueError:
            continue
        if attrs.get("name") and n > 0:
            out[attrs["name"].strip().lower()] = n
    return out


def stretch_clips(gltf_animations, lengths):
    """Retimes the clips (in place) whose length in frames (autoplay_lengths) is not their own, counted at the clip's own
    frame rate (its closest keys)."""
    step = {}                                                # clip -> seconds per frame, over all its nodes
    for a in gltf_animations.values():
        clip = a.get("clip", "").strip().lower()
        for times, _ in a["channels"].values():
            d = np.diff(np.asarray(times, np.float64))
            d = d[d > 1e-4]
            if len(d):
                step[clip] = min(step.get(clip, math.inf), float(d.min()))
    for a in gltf_animations.values():
        clip = a.get("clip", "").strip().lower()
        frames = a.get("clip_length", 0.0) / step[clip] if clip in step else 0.0
        if clip not in lengths or frames < 1:
            continue
        k = lengths[clip] / frames
        if abs(k - 1.0) < 0.05:
            continue
        a["channels"] = {p: (np.asarray(t, np.float64) * k, v) for p, (t, v) in a["channels"].items()}
        a["times"] = np.asarray(a["times"], np.float64) * k
        a["clip_length"] *= k


def _quat_matrix(q):
    x, y, z, w = (float(c) for c in q[:4])
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _axis_angle(m):
    """(unit axis, angle in degrees 0..180) of a rotation matrix."""
    angle = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(m) - 1.0) / 2.0))))
    axis = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]])
    n = np.linalg.norm(axis)
    if n < 1e-9:
        if angle < 90.0:
            return None, 0.0
        # a half turn: the axis is the column of (m + I) with the most length
        sym = m + np.eye(3)
        col = sym[:, int(np.argmax(np.linalg.norm(sym, axis=0)))]
        return col / np.linalg.norm(col), angle
    return axis / n, angle


_TWIST_TOLERANCE_DEG = 30.0  # fork: keys whose axis is within this of the main one keep their twist about it


def _twist_deg(axis_k, ang_deg, axis):
    """The signed angle (deg) about axis of the rotation ang_deg about axis_k (swing-twist decomposition)."""
    h = math.radians(ang_deg) / 2.0
    w = math.cos(h)
    v = np.asarray(axis_k, np.float64) * math.sin(h)
    return math.degrees(2.0 * math.atan2(float(np.dot(v, axis)), w))


def rotation_turn(rest_quat, quats, frame):
    """One fixed axis for a rotation channel, or None.

    rest_quat: the pose the geometry is baked in; quats: each key's
    rotation (x, y, z, w) in the node's parent frame; frame: 3x3 turning
    that parent frame into the model's output frame. Returns (axis,
    [angle_deg per key]) with the angles unwrapped into one continuous
    sweep, or None when the keys don't share one axis."""
    rest_t = _quat_matrix(rest_quat).T
    deltas = []
    for q in quats:
        d = frame @ (_quat_matrix(q) @ rest_t) @ frame.T
        deltas.append(_axis_angle(d))
    main = max(deltas, key=lambda d: d[1])
    if main[0] is None or main[1] < _STILL_DEG:
        return None
    axis = main[0]
    cos_tol = math.cos(math.radians(_AXIS_TOLERANCE_DEG))
    angles = []
    for a, ang in deltas:
        if ang < _STILL_DEG or a is None:
            signed = 0.0
        else:
            dot = float(np.dot(a, axis))
            if abs(dot) < cos_tol and ang < 179.0:
                # fork: a vehicle on a path turns mostly about one axis (yaw) with a little pitch and bank on
                # slopes and curves: keep the turn about the main axis (swing-twist) instead of dropping the
                # whole rotation, which left the KPHX Sky Train cars facing their rest heading on every curve
                if abs(dot) < math.cos(math.radians(_TWIST_TOLERANCE_DEG)) and ang > 5.0:
                    return None
                signed = _twist_deg(a, ang, axis)
            else:
                signed = ang if dot >= 0 else -ang
        if angles:
            prev = angles[-1]
            signed += 360.0 * round((prev - signed) / 360.0)
        angles.append(signed)
    return (float(axis[0]), float(axis[1]), float(axis[2])), angles


def _thin(times, values, tol):
    """Drops the keys a straight line between the kept neighbours passes within tol. values: (N, k) array.

    Every dropped key counts, not just the last one before the line's end: a slow turn sampled 24 times a second never misses
    its next line by more than a hair, and KPDX's light rail kept 12 of 9001 keys, its cars up to 53 degrees off the track."""
    keep, last = [0], 0
    low, high = None, None                       # the slopes from the kept key that pass every key dropped since
    for i in range(1, len(times) - 1):
        span, ahead = times[i] - times[last], times[i + 1] - times[last]
        if span > 1e-9:
            a, b = (values[i] - tol - values[last]) / span, (values[i] + tol - values[last]) / span
            low, high = (a, b) if low is None else (np.maximum(low, a), np.minimum(high, b))
        slope = (values[i + 1] - values[last]) / ahead if ahead > 1e-9 else None
        if slope is None or low is None or np.any(slope < low) or np.any(slope > high):
            keep.append(i); last = i; low = high = None
    keep.append(len(times) - 1)
    return keep


def thin_turn(times, angles, tol_deg=_THIN_DEG):
    idx = _thin(list(times), np.asarray(angles, dtype=float).reshape(-1, 1), tol_deg)
    return [(float(times[i]), float(angles[i])) for i in idx]


def thin_slide(times, offsets, tol_m=_THIN_M):
    arr = np.asarray(offsets, dtype=float)
    idx = _thin(list(times), arr, tol_m)
    return [(float(times[i]), *map(float, arr[i])) for i in idx]
