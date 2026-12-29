"""Measure commanded-axis motion and cross-axis leakage using applied wrenches."""

import mujoco
import numpy as np
import pinocchio as pin

from axis_guide import AXIS_NAMES, AxisGuide
from controller import GravityController, SETTINGS_PATH, load_settings
from observer import SensorlessGuide
from run import INITIAL_Q_RAD, MODEL_PATH


def main():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    controller = GravityController(model, load_settings(SETTINGS_PATH, model))
    for tool in (False, True):
        for axis, name in enumerate(AXIS_NAMES):
            data = mujoco.MjData(model)
            data.qpos[:] = INITIAL_Q_RAD
            mujoco.mj_forward(model, data)
            motion = AxisGuide(model, controller)
            motion.axis = axis
            motion.tool_frame = tool
            motion.capture(data)
            guide = SensorlessGuide(controller, model.opt.timestep)
            guide.arm(data.qpos)
            direction = motion.basis[:, axis % 3]
            # Force/torque along selected axis plus a side force.
            body = model.site(motion.site).bodyid.item()
            peak = np.zeros(6)
            opened = False
            drive = np.zeros(model.nv)
            for step in range(650):
                wrench = data.xfrc_applied[body]
                wrench[:] = 0
                if 100 <= step < 200:
                    if axis < 3:
                        wrench[:3] = 24 * direction
                    else:
                        wrench[3:] = 3 * direction
                    wrench[:3] += 5 * motion.basis[:, (axis + 1) % 3]
                command, _ = guide.update(data.qpos, data.qvel, drive)
                opened |= guide.target is None
                drive = motion.step(data, command)
                mujoco.mj_kinematics(model, data)
                rotation = data.site_xmat[motion.site].reshape(3, 3)
                delta = np.concatenate((
                    1000 * motion.basis.T @ (data.site_xpos[motion.site] - motion.position),
                    np.rad2deg(motion.basis.T @ pin.log3(rotation @ motion.rotation.T)),
                ))
                peak = np.maximum(peak, np.abs(delta))
            blocked = np.arange(6) != axis
            linear = max(peak[:3][blocked[:3]])
            angular = max(peak[3:][blocked[3:]])
            unit = "mm" if axis < 3 else "deg"
            print(f"{motion.label}: allowed {peak[axis]:.2f} {unit}, blocked "
                  f"{linear:.2f} mm / {angular:.2f} deg, GUIDE={opened}")
            if not opened or not np.isfinite(peak).all() or peak[axis] < 1 or linear > 0.2 or angular > 0.2:
                raise SystemExit(f"Axis tracking check failed: {name}")


if __name__ == "__main__":
    main()
