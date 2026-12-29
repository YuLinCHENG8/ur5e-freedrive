# UR5e 模型参数

模型采用 UR5e 公布的名义运动学参数和 Universal Robots 官方 ROS 2 描述包中的连杆动力学参数。长度单位为 m，质量为 kg，惯量为 kg·m²，关节角为 rad，输入力矩为 N·m。

| 顺序 | 关节 | 对应连杆质量（kg） | 质心在该连杆坐标系的位置（m） |
| --- | --- | ---: | --- |
| 1 | `shoulder_pan_joint` | 3.761 | (0, −0.00193, −0.02561) |
| 2 | `shoulder_lift_joint` | 8.058 | (−0.2125, 0, 0.11336) |
| 3 | `elbow_joint` | 2.846 | (−0.2422, 0, 0.0265) |
| 4 | `wrist_1_joint` | 1.370 | (0, −0.01634, −0.0018) |
| 5 | `wrist_2_joint` | 1.300 | (0, 0.01634, −0.0018) |
| 6 | `wrist_3_joint` | 0.365 | (0, 0, −0.001159) |

- 运动学采用 ROS 2 名义连杆坐标系。各关节绕自身局部 +Z 旋转。基座绕 Z 的 π 偏置对应 ROS 2 的 `base_link` 到 `base_link_inertia` 变换。腕部名义变换里约 2×10⁻¹¹ m 的残差按零处理。[UR 官网 DH 表](https://www.universal-robots.com/articles/ur/application-installation/dh-parameters-for-calculations-of-kinematics-and-dynamics/) · [ROS 2 名义运动学](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description/blob/rolling/config/ur5e/default_kinematics.yaml)
- 动力学使用官方 ROS 2 质心和完整惯量。肩部、腕 1 和腕 2 的惯量张量由惯性坐标系旋转到连杆坐标系，按 MuJoCo 的 `Ixx Iyy Izz Ixy Ixz Iyz` 顺序写入。[ROS 2 动力学参数](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description/blob/rolling/config/ur5e/physical_parameters.yaml) · [URDF 链与坐标系定义](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description/blob/rolling/urdf/ur_macro.xacro)

固定底座、空载、世界重力 (0, 0, −9.81) m/s²，六个执行器均为传动比 1 的理想力矩源。几何体用于显示，所有碰撞均禁用。模型省略关节限位、摩擦、传动惯量和实机标定，适用于无接触重力补偿对照。
