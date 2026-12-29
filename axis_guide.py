"""Single-axis end-effector compliance with five active Cartesian constraints."""

import mujoco
import numpy as np
import pinocchio as pin


AXIS_NAMES = ("X", "Y", "Z", "RX", "RY", "RZ")


class AxisGuide:
    def __init__(self, model, controller):
        self.model = model
        self.pin_model = controller.model
        self.pin_data = self.pin_model.createData()
        self.site = model.site("tool_flange").id
        self.jacobian = np.zeros((6, model.nv))
        self.axis = None
        self.tool_frame = False

    def capture(self, data):
        mujoco.mj_kinematics(self.model, data)
        self.position = data.site_xpos[self.site].copy()
        self.rotation = data.site_xmat[self.site].reshape(3, 3).copy()
        self.basis = self.rotation if self.tool_frame else np.eye(3)

    @property
    def label(self):
        if self.axis is None:
            return "FREE"
        return f"{'TOOL' if self.tool_frame else 'BASE'} {AXIS_NAMES[self.axis]}"

    def geometry(self, data):
        mujoco.mj_kinematics(self.model, data)
        mujoco.mj_comPos(self.model, data)
        mujoco.mj_jacSite(self.model, data, self.jacobian[:3], self.jacobian[3:], self.site)
        jacobian = np.vstack((
            self.basis.T @ self.jacobian[:3], self.basis.T @ self.jacobian[3:]
        ))
        rotation = data.site_xmat[self.site].reshape(3, 3)
        error = np.concatenate((
            self.basis.T @ (data.site_xpos[self.site] - self.position),
            self.basis.T @ pin.log3(rotation @ self.rotation.T),
        ))
        return jacobian, error

    def step(self, data, torque):
        if self.axis is None:
            data.ctrl[:] = torque
            mujoco.mj_step(self.model, data)
            return data.qfrc_actuator.copy()

        jacobian, _ = self.geometry(data)
        allowed = jacobian[self.axis]
        mass = pin.crba(self.pin_model, self.pin_data, data.qpos)
        mobility = float(allowed @ np.linalg.solve(mass, allowed))
        damping = 35.0 if self.axis < 3 else 3.0
        dt = self.model.opt.timestep
        data.ctrl[:] = torque - allowed * (
            damping * (allowed @ data.qvel) / (1 + dt * damping * mobility)
        )
        previous_pose = data.qpos.copy()
        mujoco.mj_step(self.model, data)
        unconstrained_velocity = data.qvel.copy()

        # Correct only blocked pose coordinates. Use a trust region near singularities.
        blocked = np.arange(6) != self.axis
        for _ in range(4):
            jacobian, error = self.geometry(data)
            blocked_jacobian = jacobian[blocked]
            if np.linalg.norm(error[blocked]) < 1e-7:
                break
            correction = np.linalg.lstsq(blocked_jacobian, -error[blocked], rcond=1e-3)[0]
            data.qpos[:] += correction * min(1.0, 0.075 / max(np.linalg.norm(correction), 1e-12))

        jacobian, error = self.geometry(data)
        if np.linalg.norm(error[blocked]) > 1e-4:
            data.qpos[:] = previous_pose
            data.qvel[:] = 0
            self.geometry(data)
            mass = pin.crba(self.pin_model, self.pin_data, data.qpos)
            return data.qfrc_actuator - mass @ unconstrained_velocity / dt

        blocked_jacobian = jacobian[blocked]
        mass = pin.crba(self.pin_model, self.pin_data, data.qpos)
        response = np.linalg.solve(mass, blocked_jacobian.T)
        impulse = np.linalg.lstsq(
            blocked_jacobian @ response, -(blocked_jacobian @ data.qvel), rcond=1e-5
        )[0]
        data.qvel[:] += response @ impulse
        speed_limit = 0.25 if self.axis < 3 else 1.0
        rate = abs(float(jacobian[self.axis] @ data.qvel))
        if rate > speed_limit:
            data.qvel[:] *= speed_limit / rate
        # The modeled fixture impulse enters the momentum balance as a known input.
        return data.qfrc_actuator + mass @ (data.qvel - unconstrained_velocity) / dt
