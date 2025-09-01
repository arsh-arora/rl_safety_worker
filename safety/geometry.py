# safety/geometry.py
import numpy as np
import mujoco as mj

def ee_pos_and_jac(model, data, ee_site_name):
    Jp = np.zeros((3, model.nv))
    Jr = np.zeros((3, model.nv))
    site_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, ee_site_name)
    mj.mj_jacSite(model, data, Jp, Jr, site_id)
    pos = data.site_xpos[site_id].copy()
    return pos, Jp

def proximity_cbf(model, data, ee_site, p_human, v_human, d_min, alpha):
    p_e, Jp = ee_pos_and_jac(model, data, ee_site)
    v_e = Jp @ data.qvel
    diff = p_human - p_e
    h = diff @ diff - d_min**2
    dh_dr = -2.0 * diff  # derivative wrt p_e
    A = (dh_dr @ Jp)       # row vector (1 x nv)
    b = - (diff * 2.0) @ v_human - alpha * h
    
    # Safety check for numerical stability
    if np.any(np.isnan(A)) or np.any(np.isinf(A)) or np.any(np.isnan([b])) or np.any(np.isinf([b])):
        # Return trivial constraint if numerical issues
        A = np.zeros((1, A.shape[0] if A.ndim > 0 else 3))
        b = np.array([0.0])
    
    # Constraint form for QP:  -A u <= -b  becomes A u >= b
    return A, b

def signed_distance_to_box(p, center, halfsize):
    d = np.abs(p - center) - halfsize
    outside = np.maximum(d, 0.0)
    return np.linalg.norm(outside) + np.minimum(np.max(d), 0.0)

def gas_cbf(model, data, ee_site, gas_center, gas_halfsize, inflate, alpha):
    p_e, Jp = ee_pos_and_jac(model, data, ee_site)
    # For box SDF, gradient approximation:
    # Use finite differences for simplicity here (ok at 1kHz)
    eps = 1e-4
    def sdf(x):
        return signed_distance_to_box(x, gas_center, gas_halfsize + inflate)
    d0 = sdf(p_e)
    grad = np.zeros(3)
    for i in range(3):
        d = np.zeros(3); d[i] = eps
        grad[i] = (sdf(p_e + d) - d0) / eps
    h = d0  # want h >= 0 outside inflated gas box
    # dh/dt = grad^T * v_e  with v_e = Jp qdot ; enforce dh/dt + alpha h >= 0 -> grad^T Jp u >= -alpha h
    A = grad @ Jp
    b = -alpha * h
    
    # Safety check for numerical stability
    if np.any(np.isnan(A)) or np.any(np.isinf(A)) or np.any(np.isnan([b])) or np.any(np.isinf([b])):
        # Return trivial constraint if numerical issues
        A = np.zeros((1, A.shape[0] if A.ndim > 0 else 3))
        b = np.array([0.0])
    
    return A, b
