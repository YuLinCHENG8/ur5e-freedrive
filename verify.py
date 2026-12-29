"""Check the controller against finite differences of gravitational potential."""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from controller import GravityController
from run import INITIAL_Q_RAD


POSES_RAD = {
    "experiment_initial": INITIAL_Q_RAD,
    "zero": [0, 0, 0, 0, 0, 0],
    "bent": [0.3, -1.1, 1.4, -0.8, 0.6, -0.2],
    "mirrored": [-0.6, 0.9, -1.2, 0.4, -0.7, 0.5],
}
DIFFERENCE_STEP_RAD = 1e-5
TORQUE_TOLERANCE_NM = 1e-5


def potential_energy(model, data, angles):
    """U = -sum(m_i * g dot r_i), using world-space inertial-frame origins."""
    data.qpos[:] = angles
    mujoco.mj_kinematics(model, data)
    return -float(model.body_mass @ (data.xipos @ model.opt.gravity))


def potential_gradient(model, data, angles):
    gradient = np.empty(model.nv)
    for joint in range(model.nv):
        delta = np.zeros_like(angles)
        delta[joint] = DIFFERENCE_STEP_RAD
        upper = potential_energy(model, data, angles + delta)
        lower = potential_energy(model, data, angles - delta)
        gradient[joint] = (upper - lower) / (2 * DIFFERENCE_STEP_RAD)
    return gradient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, default=Path(__file__).with_name("ur5e.xml")
    )
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(args.model))
    if (
        model.nq != 6
        or model.nv != 6
        or model.njnt != 6
        or np.any(model.jnt_type != mujoco.mjtJoint.mjJNT_HINGE)
    ):
        parser.error("expected a fixed-base model with six hinge joints")

    controller = GravityController(model, {})
    energy_scratch = mujoco.MjData(model)
    worst_error = 0.0
    maximum_torque = 0.0
    for name, pose in POSES_RAD.items():
        angles = np.asarray(pose, dtype=float)
        # Gravity acts as -dU/dq, so the compensating torque is +dU/dq.
        reference = potential_gradient(model, energy_scratch, angles)
        torque = np.asarray(controller.gravity(angles))
        if torque.shape != reference.shape or not np.all(np.isfinite(torque)):
            raise SystemExit(f"FAIL {name}: invalid compensation vector {torque}")
        error = float(np.max(np.abs(torque - reference)))
        print(f"{name}: max |torque - dU/dq| = {error:.3e} N·m")
        worst_error = max(worst_error, error)
        maximum_torque = max(maximum_torque, float(np.max(np.abs(reference))))

    if maximum_torque <= TORQUE_TOLERANCE_NM:
        raise SystemExit("FAIL: all reference torques are effectively zero")
    if worst_error > TORQUE_TOLERANCE_NM:
        raise SystemExit(f"FAIL: error exceeds {TORQUE_TOLERANCE_NM:.1e} N·m")
    print(f"PASS: all {len(POSES_RAD)} poses within {TORQUE_TOLERANCE_NM:.1e} N·m")


if __name__ == "__main__":
    main()
