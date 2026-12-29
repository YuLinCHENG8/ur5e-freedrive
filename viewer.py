"""Interactively debug the UR5e gravity compensation example in MuJoCo."""

import argparse
from pathlib import Path
from queue import Empty, SimpleQueue
from time import monotonic, sleep

import mujoco
import mujoco.viewer
import numpy as np

from axis_guide import AxisGuide
from controller import GravityController, SETTINGS_PATH, load_settings
from observer import SensorlessGuide
from run import INITIAL_Q_RAD, MODEL_PATH


def reset(model, data):
    mujoco.mj_resetData(model, data)
    data.qpos[:] = INITIAL_Q_RAD
    mujoco.mj_forward(model, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, default=SETTINGS_PATH)
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    controller = GravityController(model, load_settings(args.settings, model))
    data = mujoco.MjData(model)
    keys = SimpleQueue()
    enabled = True
    running = False
    guide = SensorlessGuide(controller, model.opt.timestep)
    reset(model, data)
    guide.arm(data.qpos)
    axis_guide = AxisGuide(model, controller)
    axis_guide.capture(data)
    level = 0.0
    drive = np.zeros(model.nv)

    steps_per_frame = 8
    frame_period = steps_per_frame * model.opt.timestep
    with mujoco.viewer.launch_passive(
        model, data, key_callback=keys.put, show_left_ui=False, show_right_ui=False
    ) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [0.25, 0, 0.40]
            viewer.cam.distance = 1.65
            viewer.cam.azimuth = 125
            viewer.cam.elevation = -20
        while viewer.is_running():
            start = monotonic()
            with viewer.lock():
                while True:
                    try:
                        key = keys.get_nowait()
                    except Empty:
                        break
                    if key == ord("G"):
                        enabled = not enabled
                        guide.arm(data.qpos)
                        axis_guide.capture(data)
                    elif ord("0") <= key <= ord("6"):
                        axis_guide.axis = key - ord("1") if key != ord("0") else None
                        axis_guide.capture(data)
                    elif key == ord("T"):
                        axis_guide.tool_frame = not axis_guide.tool_frame
                        axis_guide.capture(data)
                    elif key == ord("P"):
                        running = not running
                    elif key == ord("R"):
                        running = False
                        reset(model, data)
                        guide.arm(data.qpos)
                        axis_guide.capture(data)
                        level = 0.0
                        drive[:] = 0
                if running:
                    for _ in range(steps_per_frame):
                        if enabled:
                            torque, level = guide.update(
                                data.qpos, data.qvel, drive
                            )
                            drive = axis_guide.step(data, torque)
                        else:
                            data.ctrl[:] = 0
                            level = 0.0
                            mujoco.mj_step(model, data)
                elif enabled:
                    data.ctrl[:] = controller.command(data.qpos, data.qvel, guide.target)
                else:
                    data.ctrl[:] = 0
                mode = "OFF" if not enabled else "HOLD" if guide.target is not None else "GUIDE"
                status = f"{mode}   {'RUNNING' if running else 'PAUSED'}"
                elapsed = data.time
                torque = " ".join(f"{value:+.2f}" for value in data.ctrl)
            viewer.set_texts((
                None,
                mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                "Sensorless guide\nAxis mode\nSim time\nResidual norm (N m)\nTorque (N m)\nControls",
                f"{status}\n{axis_guide.label}\n{elapsed:.2f} s\n{level:.2f}\n{torque}\n0 free   1/2/3 X/Y/Z   4/5/6 RX/RY/RZ\nT frame   G toggle   P run/pause   R reset",
            ))
            viewer.sync()
            sleep(max(0, frame_period - (monotonic() - start)))


if __name__ == "__main__":
    main()
