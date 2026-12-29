"""Inject known forces into the plant, never into the sensorless state machine."""

import mujoco
import numpy as np

from controller import GravityController, SETTINGS_PATH, load_settings
from observer import SensorlessGuide
from run import MODEL_PATH
from verify import POSES_RAD


def trial(model, controller, pose, axis, force):
    data = mujoco.MjData(model)
    data.qpos[:] = pose
    mujoco.mj_forward(model, data)
    guide = SensorlessGuide(controller, model.opt.timestep)
    guide.arm(data.qpos)
    flange_body = model.site("tool_flange").bodyid.item()
    engaged = None
    locked = None
    false_entries = 0
    was_free = False
    dt = model.opt.timestep
    start, stop = 0.5, 1.0
    for step in range(round(3 / dt)):
        t = step * dt
        data.xfrc_applied[flange_body, axis] = force if start <= t < stop else 0
        data.ctrl[:], _ = guide.update(data.qpos, data.qvel, data.qfrc_actuator)
        free = guide.target is None
        if free and not was_free:
            if force and start <= t < stop:
                engaged = t if engaged is None else engaged
            else:
                false_entries += 1
        if not free and was_free and t >= stop and locked is None:
            locked = t - stop
        was_free = free
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all():
            raise RuntimeError("Non-finite simulation")
    return engaged, locked, false_entries


def main():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    controller = GravityController(model, load_settings(SETTINGS_PATH, model))
    configurations = list(POSES_RAD.values())
    for scale in (0, 1, 3):
        model.dof_frictionloss[:] = scale * np.array([0.25, 0.25, 0.18, 0.08, 0.05, 0.02])
        model.dof_damping[:] = scale * np.array([0.4, 0.4, 0.25, 0.1, 0.06, 0.02])
        cases = [(q, axis) for q in configurations for axis in (0, 2)]
        idle = [trial(model, controller, q, axis, 0)[2] for q, axis in cases]
        thresholds = []
        for q, axis in cases:
            first = next((f for f in range(1, 21)
                          if trial(model, controller, q, axis, f)[0] is not None), None)
            thresholds.append(first)
        reference_force = 15
        results = [trial(model, controller, q, axis, reference_force) for q, axis in cases]
        latencies = [round(result[1] * 1000) if result[1] is not None else None for result in results]
        releases = sum(value is not None for value in latencies)
        print(f"{scale}x | idle false entries {sum(idle)}/{len(cases)} trials | "
              f"minimum detected N by case {thresholds} | "
              f"{reference_force} N release ms {latencies} ({releases}/{len(cases)} locked) | "
              f"extra triggers {sum(result[2] for result in results)}", flush=True)


if __name__ == "__main__":
    main()
