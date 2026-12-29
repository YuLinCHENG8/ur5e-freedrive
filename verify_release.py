"""Compare endpoint overshoot after a simulated release."""

import mujoco
import numpy as np

from controller import GravityController, SETTINGS_PATH, load_settings
from run import MODEL_PATH
from verify import POSES_RAD


def main():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    settings = load_settings(SETTINGS_PATH, model)
    controller = GravityController(model, settings)
    flange = model.site("tool_flange").id
    for friction in (0.0, 1.0, 3.0):
        model.dof_frictionloss[:] = friction * np.array([0.25, 0.25, 0.18, 0.08, 0.05, 0.02])
        model.dof_damping[:] = friction * np.array([0.4, 0.4, 0.25, 0.1, 0.06, 0.02])
        worst = {}
        for hold in (False, True):
            peak = 0.0
            for pose in POSES_RAD.values():
                data = mujoco.MjData(model)
                data.qpos[:] = pose
                data.qvel[:] = [0.2, -0.35, 0.4, 0.4, -0.5, 0.6]
                mujoco.mj_forward(model, data)
                start = data.site_xpos[flange].copy()
                target = data.qpos.copy() if hold else None
                for _ in range(round(4 / model.opt.timestep)):
                    data.ctrl[:] = controller.command(data.qpos, data.qvel, target)
                    mujoco.mj_step(model, data)
                    mujoco.mj_kinematics(model, data)
                    displacement = np.linalg.norm(data.site_xpos[flange] - start)
                    if not np.isfinite(displacement):
                        raise SystemExit("Non-finite release displacement")
                    peak = max(peak, displacement * 1000)
            worst[hold] = peak
        print(f"Friction {friction:g}x, worst peak EE displacement: "
              f"damped {worst[False]:.2f} mm, capture {worst[True]:.2f} mm")
        if worst[True] >= worst[False]:
            raise SystemExit("Release capture failed to reduce peak displacement")


if __name__ == "__main__":
    main()
