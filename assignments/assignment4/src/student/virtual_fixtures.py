"""
YOUR CODE -- constraints and bias terms for the Step 3 optimization problem.

Every period the controller solves for the joint increment dq (6 unknowns):

    dq = argmin  sum_i w_i || A_i dq - b_i ||^2
         s.t.    G dq <= h          (e.g. virtual fixtures)
                 lb <= dq <= ub     (joint limits)

This module builds the G/h and lb/ub pieces and the centering bias. The
objective terms are put together in approach.py and cooperative.py.
"""

import numpy as np

# TODO: your design parameters (minimum clearances, gains, ...) go here
CLEARANCE = {"A": 0.5, "B": 1.0, "C": 1.0, "D": 0.1}
GAMMA = 0.5
K_CENTER = 0.2
F_CENTER_MAX = 1.0

def joint_motion_bounds(q, qdot, limits, dt):
    """
    Box constraints on the joint increment for one period.

    input:  q, qdot -- current joint positions / velocities (from ReadState)
            limits  -- JointLimits(q_min, q_max, qd_max, qdd_max)
            dt      -- controller period (s)
    output: (lb, ub), each shape (6,), so that lb <= dq <= ub keeps
              q_min <= q + dq <= q_max,
              |dq / dt| <= qd_max,
              |dq / dt - qdot| <= qdd_max dt
    Think about: what if these windows don't overlap? (lb must be <= ub.)
    A little margin below the exact limits avoids round-off tripping the robot's rc flags.
    """
    q = np.asarray(q, dtype=float)
    qdot = np.asarray(qdot, dtype=float)
    m = 0.99
    a = m * limits.qdd_max

    room_up = np.maximum(limits.q_max - q, 0.0)
    room_down = np.maximum(q - limits.q_min, 0.0)
    v_stop_up = a * (np.sqrt(dt**2 + 2 * room_up / a) - dt)
    v_stop_down = a * (np.sqrt(dt**2 + 2 * room_down / a) - dt)

    v_lo = np.maximum.reduce([-m * limits.qd_max, qdot - a * dt, -v_stop_down])
    v_hi = np.minimum.reduce([m * limits.qd_max, qdot + a * dt, v_stop_up])

    for k in range(6):
        if v_lo[k] > v_hi[k]:
            if qdot[k] > 0:
                v_lo[k] = v_hi[k] = qdot[k] - a[k] * dt
            else:
                v_lo[k] = v_hi[k] = qdot[k] + a[k] * dt

    lb = np.maximum(v_lo * dt, limits.q_min - q)
    ub = np.minimum(v_hi * dt, limits.q_max - q)
    lb = np.minimum(lb, ub)
    return lb, ub


def structure_constraints(scene, p_R, J_p):
    """
    Linearized SDF virtual fixtures.

    input:  scene -- Scene (iterate scene.structures; each has distance_at(p_R),
                     gradient_at(p_R) in robot coordinates, d_range, type, ...)
            p_R   -- tool tip position, robot coordinates (3,)
            J_p   -- 3x6 matrix, tip displacement in robot coordinates per dq
    output: (G, h) with G of shape (m, 6) so that G dq <= h keeps the tip out of
            every structure within d_range. To first order
                D_S(p + dp) ~= D_S(p) + grad D_S . dp
            Decide how much clearance to keep from each structure type, and how
            fast the tip may use up the clearance it has.
            Return np.zeros((0, 6)), np.zeros(0) if no structure is in range.
    """
    p_R = np.asarray(p_R, dtype=float).reshape(3)
    J_p = np.asarray(J_p, dtype=float).reshape(3, 6)
    G_rows = []
    h_vals = []
    for s in scene.structures:
        d = s.distance_at(p_R)
        if d > s.d_range:
            continue
        g = s.gradient_at(p_R)
        d_min = CLEARANCE.get(s.type, 1.0)
        G_rows.append(-g @ J_p)
        h_vals.append(max(GAMMA * (d - d_min), 0.0))
    if len(G_rows) == 0:
        return np.zeros((0, 6)), np.zeros(0)
    return np.array(G_rows), np.array(h_vals)

def centering_bias(scene, p_R) -> np.ndarray:
    """
    input:  scene, p_R -- as above
    output: a bias "force" (N, robot coordinates, shape (3,)) that pulls the tip
            toward the tube's centerline (scene.to_tube(p_R) gives tube coordinates;
            the tube axis is the tube z axis). It is added to the hand force in
            the admittance law, so keep it well below phi_max or it will fight the user.
    """
    x = scene.to_tube(p_R)
    f_tube = np.array([-K_CENTER * x[0], -K_CENTER * x[1], 0.0])
    n = np.linalg.norm(f_tube)
    if n > F_CENTER_MAX:
        f_tube = f_tube * F_CENTER_MAX / n
    R_tube = scene.F_tube.R.matrix
    return R_tube @ f_tube
