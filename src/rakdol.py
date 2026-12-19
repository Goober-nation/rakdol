"""Standalone 1–2 second A/B motion bridge from experiment 43."""

import math

import numpy as np

EDGES = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
         (0, 9), (9, 10), (9, 11), (11, 12), (12, 13), (9, 14), (14, 15), (15, 16))
FPS = 30
FEET = (3, 4, 7, 8)


def velocity(p, start, end):
    return (p[end, 0, [0, 2]] - p[start, 0, [0, 2]]) / (end - start)


def rotate(p, angle):
    c, s = math.cos(angle), math.sin(angle)
    out = p.copy()
    out[:, :, 0] = c * p[:, :, 0] + s * p[:, :, 2]
    out[:, :, 2] = -s * p[:, :, 0] + c * p[:, :, 2]
    return out


def support(p, frame):
    floor = float(np.quantile(p[:, FEET, 1], .05))
    result = []
    for ankle, toe in ((3, 4), (7, 8)):
        low = min(p[frame, ankle, 1], p[frame, toe, 1]) < floor + .08
        speed = min(np.linalg.norm(p[frame, ankle, [0, 2]] - p[frame-1, ankle, [0, 2]]),
                    np.linalg.norm(p[frame, toe, [0, 2]] - p[frame-1, toe, [0, 2]])) * FPS
        result.append(bool(low and speed < .5))
    return tuple(result)


def body_turn_peak(output, start, end):
    peaks = []
    for left, right in ((14, 11), (5, 1)):
        across = output[:, left, [0, 2]] - output[:, right, [0, 2]]
        heading = np.unwrap(np.arctan2(across[:, 1], across[:, 0]))
        peaks.append(float(np.max(abs(np.diff(heading)[start-2:end+2])) * 180 / math.pi))
    return max(peaks)


def project_bones(poses, reference):
    out = poses.copy()
    lengths = [float(np.linalg.norm(reference[v]-reference[u])) for u, v in EDGES]
    for (u, v), length in zip(EDGES, lengths):
        vec = poses[:, v]-poses[:, u]
        norm = np.maximum(np.linalg.norm(vec, axis=-1, keepdims=True), 1e-8)
        out[:, v] = out[:, u]+length*vec/norm
    return out


def source_contacts(sequence, lo, hi):
    feet = sequence[:, FEET]
    floor = float(np.quantile(feet[:, :, 1], .05))
    speed = np.linalg.norm(np.diff(feet[:, :, [0, 2]], axis=0), axis=-1)*FPS
    active = (feet[1:, :, 1] < floor+.08) & (speed < .45)
    return active[lo-1:hi-1]


def candidate(a, b, start, entry, duration):
    if start < 6 or entry-duration < 6 or start+duration >= len(a) or \
            entry+len(a)-start-duration > len(b):
        return None
    va = velocity(a, start-5, start-1)
    vb = velocity(b, entry-duration-5, entry-duration-1)
    yaw = (math.atan2(vb[1], vb[0])-math.atan2(va[1], va[0])
           if np.linalg.norm(va) > .006 and np.linalg.norm(vb) > .006 else 0.)
    aligned = rotate(b, yaw)
    floor_a = float(np.quantile(a[:, FEET, 1], .05))
    floor_b = float(np.quantile(b[:, FEET, 1], .05))
    aligned[:, :, 1] += floor_a-floor_b
    target = a[start-1, 0, [0, 2]] + va
    aligned[:, :, [0, 2]] += target-aligned[entry-duration, 0, [0, 2]]
    aa = a[start:start+duration]
    bb = aligned[entry-duration:entry]
    u = (np.arange(duration, dtype=np.float32)+1)/(duration+1)
    weight = 6*u**5-15*u**4+10*u**3
    proposal = (1-weight[:, None, None])*aa+weight[:, None, None]*bb
    middle = project_bones(proposal, a[start-1])
    output = np.concatenate((a[:start], middle,
                             aligned[entry:entry+len(a)-start-duration]))
    if output.shape != a.shape:
        return None
    lengths_a = np.array([np.linalg.norm(a[start-1, v]-a[start-1, u]) for u, v in EDGES])
    lengths_b = np.array([np.linalg.norm(aligned[entry, v]-aligned[entry, u]) for u, v in EDGES])
    anatomy = float(np.quantile(abs(lengths_a-lengths_b), .95))
    lengths_middle = np.stack([np.linalg.norm(middle[:, v]-middle[:, u], axis=-1)
                               for u, v in EDGES], axis=-1)
    bone_error = float(np.quantile(abs(lengths_middle-lengths_a), .95))
    seam_start = np.linalg.norm(output[start]-output[start-1], axis=-1)
    seam_end = np.linalg.norm(output[start+duration]-output[start+duration-1], axis=-1)
    seam_joint = float(max(seam_start.mean(), seam_end.mean()))
    seam_foot = float(max(seam_start[list(FEET)].max(), seam_end[list(FEET)].max()))
    accel = np.linalg.norm(np.diff(output[start-2:start+duration+2, 0, [0, 2]],
                                   n=2, axis=0)*FPS*FPS, axis=-1)
    root_accel_peak = float(accel.max())
    penetration = float(max(0, floor_a-middle[:, FEET, 1].min()))
    turn_peak = body_turn_peak(output, start, start+duration)
    contact_a = source_contacts(a, start, start+duration)
    contact_b = source_contacts(aligned, entry-duration, entry)
    contact = np.where(weight[:, None] < .5, contact_a, contact_b)
    output_speed = np.linalg.norm(np.diff(output[start-1:start+duration, FEET, :][:, :, [0, 2]],
                                          axis=0), axis=-1)*FPS
    contact_speed = float(np.quantile(output_speed[contact], .95)) if contact.any() else 0.
    reasons = []
    for key, value, limit in (("anatomy", anatomy, .04), ("bone", bone_error, .04),
                              ("joint_seam", seam_joint, .09), ("foot_seam", seam_foot, .12),
                              ("root_accel_peak", root_accel_peak, 15.),
                              ("floor", penetration, .04),
                              ("body_turn_speed", turn_peak, 6.),
                              ("contact_speed", contact_speed, .5)):
        if value > limit:
            reasons.append(key)
    info = {"mode": "long_pose_blend", "start_frame": start,
            "end_frame": start+duration, "duration_frames": duration,
            "target_entry_frame": entry, "status": "needs_review" if not reasons else "rejected",
            "reasons": reasons, "anatomy_delta_p95_m": anatomy,
            "bone_error_p95_m": bone_error, "joint_seam_m": seam_joint,
            "foot_seam_m": seam_foot, "root_accel_peak_mps2": root_accel_peak,
            "floor_penetration_m": penetration, "body_turn_peak_deg_per_frame": turn_peak,
            "contact_foot_speed_p95_mps": contact_speed,
            "score": seam_joint+.3*seam_foot+.003*root_accel_peak+.01*contact_speed}
    return output, aligned, info


def plan(a, b, durations=(30, 45, 60)):
    """Find a numeric passing transition of at least one second, or abstain."""
    valid = []
    counts = {}
    for duration in durations:
        count = 0
        for start in range(10, len(a)-duration):
            for entry in range(max(30, duration+6), min(len(b), start+duration+1)):
                result = candidate(a, b, start, entry, duration)
                if result and result[2]["status"] == "needs_review":
                    valid.append(result)
                    count += 1
        counts[duration] = count
    if not valid:
        return None, None, {"mode": "needs_assist", "status": "unavailable",
                            "reasons": ["no_valid_long_bridge"],
                            "valid_candidates_by_duration": counts}
    output, aligned, info = min(
        valid, key=lambda x: (-x[2]["duration_frames"], x[2]["score"]))
    return output, aligned, {**info, "valid_candidates_by_duration": counts}
