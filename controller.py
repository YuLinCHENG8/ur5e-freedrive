"""Pinocchio gravity feedforward and dissipative joint feedback."""

import json
from pathlib import Path

import mujoco
import numpy as np
import pinocchio as pin


SETTINGS_PATH = Path(__file__).with_name("controller.json")


def load_settings(path, mj_model):
    settings = json.loads(path.read_text(encoding="utf-8"))
    settings.setdefault("hold_damping_nm_s_rad", [30, 40, 20, 4, 1.0, 0.13])
    for key in ("plant_frictionloss_nm", "plant_damping_nm_s_rad",
                "controller_damping_nm_s_rad", "hold_damping_nm_s_rad", "hold_stiffness_nm_rad"):
        values = np.asarray(settings[key], dtype=float)
        if values.shape != (mj_model.nv,) or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"{key} must contain six finite nonnegative values")
        settings[key] = values
    mj_model.dof_frictionloss[:] = settings["plant_frictionloss_nm"]
    mj_model.dof_damping[:] = settings["plant_damping_nm_s_rad"]
    return settings


class GravityController:
    def __init__(self, mj_model, settings):
        self.model = pin.Model()
        self.model.gravity.linear = np.array(mj_model.opt.gravity)
        self.settings = settings
        # For this MJCF, each moving body has one +Z hinge at its body origin.
        parent = 0
        for index in range(mj_model.njnt):
            body = mj_model.jnt_bodyid[index]
            if (
                mj_model.jnt_type[index] != mujoco.mjtJoint.mjJNT_HINGE
                or not np.allclose(mj_model.jnt_axis[index], [0, 0, 1])
                or not np.allclose(mj_model.jnt_pos[index], 0)
                or mj_model.body_parentid[body] != body - 1
                or index != mj_model.jnt_qposadr[index]
                or index != mj_model.jnt_dofadr[index]
                or mj_model.qpos0[index] != 0
            ):
                raise ValueError("Unexpected UR5e joint layout")
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, mj_model.body_quat[body])
            placement = pin.SE3(rotation.reshape(3, 3), mj_model.body_pos[body].copy())
            parent = self.model.addJoint(
                parent, pin.JointModelRZ(), placement, mj_model.joint(index).name
            )
            mujoco.mju_quat2Mat(rotation, mj_model.body_iquat[body])
            axes = rotation.reshape(3, 3)
            tensor = axes @ np.diag(mj_model.body_inertia[body]) @ axes.T
            inertia = pin.Inertia(mj_model.body_mass[body], mj_model.body_ipos[body].copy(), tensor)
            self.model.appendBodyToJoint(parent, inertia, pin.SE3.Identity())
        if (
            (self.model.nq, self.model.nv, mj_model.nu) != (6, 6, 6)
            or not np.array_equal(mj_model.actuator_trnid[:, 0], np.arange(6))
            or not np.allclose(mj_model.actuator_gear[:, 0], 1)
        ):
            raise ValueError("Expected six same-order unit-gear motors")
        self.data = self.model.createData()

    def gravity(self, q):
        return pin.computeGeneralizedGravity(self.model, self.data, q).copy()

    def command(self, q, velocity, target=None):
        damping_key = "controller_damping_nm_s_rad" if target is None else "hold_damping_nm_s_rad"
        torque = self.gravity(q) - self.settings[damping_key] * velocity
        if target is not None:
            torque += self.settings["hold_stiffness_nm_rad"] * (target - q)
        return torque
