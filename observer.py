"""Sensorless external joint torque estimation and hand-guiding state."""

import numpy as np
import pinocchio as pin


class MomentumObserver:
    """Estimate external torque from momentum balance using prior actuator torque."""

    def __init__(self, controller, dt):
        self.model = controller.model
        self.data = self.model.createData()
        self.dt = dt
        self.gain = 35.0
        self.reset()

    def reset(self):
        self.predicted = None
        self.residual = np.zeros(self.model.nv)
        self.previous_drift = np.zeros(self.model.nv)

    def update(self, q, velocity, previous_actuator_torque):
        mass = pin.crba(self.model, self.data, q)
        momentum = mass @ velocity
        coriolis = pin.computeCoriolisMatrix(self.model, self.data, q, velocity)
        gravity = pin.computeGeneralizedGravity(self.model, self.data, q)
        drift = coriolis.T @ velocity - gravity
        if self.predicted is None:
            self.predicted = momentum.copy()
        else:
            self.predicted += self.dt * (
                previous_actuator_torque + self.previous_drift + self.residual
            )
        self.residual = self.gain * (momentum - self.predicted)
        self.previous_drift = drift
        return self.residual


class SensorlessGuide:
    def __init__(self, controller, dt):
        self.observer = MomentumObserver(controller, dt)
        self.controller = controller
        self.dt = dt
        self.reset()

    def reset(self):
        self.target = None
        self.dwell = 0.0
        self.observer.reset()

    def update(self, q, velocity, previous_actuator_torque):
        residual = self.observer.update(q, velocity, previous_actuator_torque)
        level = float(np.linalg.norm(residual))
        condition = level < 1.15 if self.target is None else level > 1.8
        self.dwell = self.dwell + self.dt if condition else 0.0
        limit = 0.12 if self.target is None else 0.045
        if self.dwell >= limit:
            self.target = q.copy() if self.target is None else None
            self.dwell = 0.0
        return self.controller.command(q, velocity, self.target), level

    def arm(self, q):
        self.reset()
        self.target = q.copy()
