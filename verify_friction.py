"""Exercise release damping and pose hold across simulated friction settings."""

import mujoco
import numpy as np

from controller import GravityController, SETTINGS_PATH, load_settings
from run import INITIAL_Q_RAD, MODEL_PATH
from verify import POSES_RAD


def main():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    settings = load_settings(SETTINGS_PATH, model)
    controller = GravityController(model, settings)
    for scale in (0.0, 1.0, 3.0):
        model.dof_frictionloss[:] = scale * np.array([0.25, 0.25, 0.18, 0.08, 0.05, 0.02])
        model.dof_damping[:] = scale * np.array([0.4, 0.4, 0.25, 0.1, 0.06, 0.02])
        worst_speed = 0.0
        for pose in POSES_RAD.values():
            data = mujoco.MjData(model)
            data.qpos[:] = pose
            data.qvel[:] = [0.2, -0.35, 0.4, 0.4, -0.5, 0.6]
            mujoco.mj_forward(model, data)
            for _ in range(round(4 / model.opt.timestep)):
                data.ctrl[:] = controller.command(data.qpos, data.qvel)
                mujoco.mj_step(model, data)
            worst_speed = max(worst_speed, float(np.max(np.abs(data.qvel))))
        print(f"Friction scale {scale:g}: worst residual speed at 4 s = {worst_speed:.3e} rad/s")
        if not np.isfinite(worst_speed) or worst_speed > 0.015:
            raise SystemExit("FAIL: release damping")

    # With a mild plant mismatch, pose feedback should bound static error.
    model.body_mass[-3:] *= 1.05
    model.body_inertia[-3:] *= 1.05
    data = mujoco.MjData(model)
    mujoco.mj_setConst(model, data)
    model.dof_frictionloss[:] = 0
    model.dof_damping[:] = 0
    data.qpos[:] = INITIAL_Q_RAD
    mujoco.mj_forward(model, data)
    for _ in range(round(5 / model.opt.timestep)):
        data.ctrl[:] = controller.command(data.qpos, data.qvel, INITIAL_Q_RAD)
        mujoco.mj_step(model, data)
    error = float(np.max(np.abs(np.rad2deg(data.qpos - INITIAL_Q_RAD))))
    print(f"Holding, +5% wrist mass/inertia: final max error = {error:.3f} deg")
    if not np.isfinite(error) or error > 2.0:
        raise SystemExit("FAIL: pose hold")


if __name__ == "__main__":
    main()
