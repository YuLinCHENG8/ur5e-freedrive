# UR5e Axis Freedrive

这是一个 Python + MuJoCo 的 UR5e 仿真项目。从纯重力补偿开始，逐步加入速度阻尼、姿态保持、无力传感器拖动和末端单轴 Freedrive。用鼠标施加扰动，观察六关节力矩、动量观测残差和控制状态。

## 快速开始

实测环境为 Linux、Python 3.10、MuJoCo 3.17.0、Pinocchio 3.8.0。推荐在项目根目录创建独立 Python 环境。用于导入 Pinocchio 的 PyPI 软件包名为 `pin`。

```bash
git clone https://github.com/YuLinCHENG8/ur5e-freedrive.git
cd ur5e-freedrive
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python viewer.py
```

如果 Debian 或 Ubuntu 上的 Python 缺少 `venv`，安装对应版本的 `python3-venv` 软件包。如果 GLFW 的 Wayland 路径无法打开窗口，可在提供 X11 或 XWayland 的桌面上用以下命令启动：

```bash
PYGLFW_LIBRARY_VARIANT=x11 .venv/bin/python viewer.py
```

### 操作

窗口启动时暂停，在初始姿态等待。按 `P` 运行，双击末端圆形法兰选中它。按住 `Ctrl` 加鼠标右键施加平移力，或用 `Ctrl` 加鼠标左键施加转动扰动。窗口显示关节指令力矩、仿真时间和残差范数。观测残差达到阈值后显示 `GUIDE`，撤力后显示 `HOLD`。

| 按键 | 操作 |
| --- | --- |
| `P` | 运行或暂停 |
| `G` | 开启或关闭控制输出 |
| `R` | 恢复初始姿态并暂停 |
| `0` | 自由拖动 |
| `1` / `2` / `3` | 沿 X / Y / Z 平移，保持末端姿态 |
| `4` / `5` / `6` | 绕 X / Y / Z 旋转，保持法兰中心 |
| `T` | 切换基座轴与工具轴 |

例如，运行后按 `T`、`3`，确认窗口显示 `TOOL Z`，再拖动末端。工具轴取选轴时的法兰方向并固定。重置、切换参考系或重新开启控制时会重新记录参考位姿。

## 技术路线

### 1. 模型和重力补偿

MuJoCo 用固定底座、六个转动关节和六个单位传动比的理想力矩电机模拟 UR5e。名义运动学、质量、质心和惯量来自 Universal Robots 公布的资料。几何体用于显示，模型空载且禁用碰撞。[参数来源、坐标变换及质量表](model-notes.md)

`controller.py` 从同一个 MuJoCo 模型读取关节顺序、轴、连杆变换、质量和质心。它把 MuJoCo 的主轴惯量旋转到连杆坐标系，然后建立 Pinocchio 刚体链。这让两套库共享名义参数，减少手抄两套机器人模型引入的符号和坐标错误。重力补偿由 `computeGeneralizedGravity` 独立计算，并用质量质心的势能差分校验。

纯重力补偿只消除重力产生的加速度。拖动撤力时，已有的关节速度仍会使机械臂滑移，因此交互模式增加两级反馈：

- `GUIDE` 施加重力前馈和较轻的速度阻尼，即 `τ = g(q) − D_guide · v`，便于被推动。
- `HOLD` 捕获当前关节角 `q_hold`，施加 `τ = g(q) − D_hold · v + K_hold · (q_hold − q)`，用较强的速度阻尼和位置反馈制动。释放距离仍受初速度、负载和观测延迟影响。

### 2. 无力传感器的广义动量观测

关节动力学写作 `M(q)·v̇ + C(q,v)·v + g(q) = τ_drive + τ_dist`。这里的扰动项包含外力、未知摩擦和其他模型误差。令 `p = M(q)·v`，利用刚体动力学的关系可写成：

```text
ṗ = τ_drive + C(q,v)ᵀ·v − g(q) + τ_dist
r  = Kobs · (p − p̂)
p̂̇ = τ_drive + C(q,v)ᵀ·v − g(q) + r
```

`observer.py` 用 Pinocchio 的 CRBA、科氏矩阵和重力向量离散更新上述关系。观测增益为 35 s⁻¹，仿真步长为 2 ms，无需对编码器速度显式求导。自由拖动时，观测器读取关节位置、速度和上一仿真步的 MuJoCo 执行器力矩。鼠标外力只注入仿真对象，测试也采用同样的输入隔离。

- 残差范数超过 **1.8 N·m** 约 **45 ms**，从 `HOLD` 切到 `GUIDE`。
- 残差范数低于 **1.15 N·m** 达 **120 ms**，记录当前关节角并切回 `HOLD`。
- 阈值之间的滞回和持续时间要求可减少抖动，也会带来检测延迟。较大的摩擦会污染残差，增加轻推漏检和撤力锁位延迟的可能性。

### 3. 末端单轴约束

`axis_guide.py` 根据选轴时的参考位姿建立仿真虚拟夹具。在每个仿真步，用末端 6×6 雅可比将关节速度映射为参考系下的线速度与角速度。选择 1 个自由方向，把其余 5 个方向作为约束：

1. MuJoCo 先推进动力学，再根据末端位置误差和旋转对数误差，用受限雅可比作最小二乘位姿修正。
2. 用质量矩阵加权的速度投影消除受限方向的速度。概念上求解 `(J_b M⁻¹ J_bᵀ) λ = −J_b v`，再令 `v ← v + M⁻¹ J_bᵀ λ`，其中 `J_b` 只取受限方向的行。
3. 将夹具造成的已知动量变化折算为力矩，输入下一步观测器，避免将虚拟夹具的约束反力误算成人手施力。放行轴带有阻尼和速度上限，平移上限 0.25 m/s，旋转上限 1 rad/s。约束求解在奇异位形附近可能停住。

这种投影直接修改 MuJoCo 的仿真状态，适合验证单轴交互。部署到实机需用执行器实现连续的笛卡尔约束控制，并重新验证驱动器、限位、碰撞和安全功能。本项目展示类似 Freedrive 的交互；Universal Robots 公开文档描述了 Freedrive 的使用行为。[UR5e Freedrive 官方说明](https://www.universal-robots.com/manuals/EN/HTML/SW10_11/Content/prod-usr-man/complianceUR5e/PolyX_SW/psx-freedrive_ur5e.htm)

## 调摩擦和控制增益

编辑 `controller.json` 后重启窗口，也可以传入另一份配置：

```bash
.venv/bin/python viewer.py --settings ./controller.json
```

所有数组按 shoulder_pan、shoulder_lift、elbow、wrist_1、wrist_2、wrist_3 排列。

| 配置项 | 含义 | 单位 |
| --- | --- | --- |
| `plant_frictionloss_nm` | 仿真对象的干摩擦力矩上限 | N·m |
| `plant_damping_nm_s_rad` | 仿真对象的黏性阻尼 | N·m·s/rad |
| `controller_damping_nm_s_rad` | GUIDE 速度反馈增益 | N·m·s/rad |
| `hold_damping_nm_s_rad` | HOLD 速度反馈增益 | N·m·s/rad |
| `hold_stiffness_nm_rad` | HOLD 位置反馈增益 | N·m/rad |

查看器默认采用零仿真摩擦。验证脚本覆盖的基准摩擦和 3 倍摩擦由脚本显式设置。摩擦不会自动进入 Pinocchio 的估算，改变摩擦或控制增益后可以重跑下方实验比较效果。

## 实验复现与结果

下面的脚本均可在没有 GUI 的环境运行：

```bash
.venv/bin/python verify.py
.venv/bin/python run.py --output-dir results
.venv/bin/python verify_friction.py
.venv/bin/python verify_release.py
.venv/bin/python verify_observer.py
.venv/bin/python verify_axes.py
```

| 实验 | 方法和已有结果 |
| --- | --- |
| 重力项校验 | 4 个姿态，势能梯度与 Pinocchio 力矩最大差约 1.45×10⁻⁹ N·m。[日志](results/verification.txt) |
| 补偿开关 | 同一初始角 `[0, -60, 75, -35, 45, 10]°`，零初速，运行 2 s。关闭组自由下落，开启组最大漂移约 1.77×10⁻¹¹°。这里用纯重力项以隔离效果。[指标](results/summary.json) · [时序](results/trace.csv) · [图表](results/comparison.png) |
| 阻尼与模型偏差 | 4 个姿态、3 档摩擦。另将仿真腕部质量和惯量增加 5%，记录保持模式误差。[日志](results/friction-verification.txt) |
| 释放制动 | 对同一释放速度对比持续 GUIDE 与立即捕获姿态的 HOLD。零摩擦下末端最大偏移约由 179.7 mm 降至 22.4 mm。该实验隔离制动效果。[日志](results/release-verification.txt) |
| 无传感器切换 | 4 个姿态、世界系 +X/+Z，0.5 s 推力，1 N 步进扫描。另用 15 N 测撤力锁位延迟。[日志](results/observer-verification.txt) |
| 单轴运动 | 基座和工具坐标系共 12 个工况，注入选轴扰动和额外侧向力。当前测试中受限方向偏差低于 0.2 mm、0.2°。[日志](results/axis-verification.txt) |

| 观测器实验摩擦 | 静止误触发 | 各工况最低检出推力 | 15 N 撤力到重新锁位 |
| --- | ---: | ---: | ---: |
| 无摩擦 | 0/8 | 2–6 N | 132–190 ms |
| 基准摩擦 | 0/8 | 3–8 N | 128–176 ms |
| 3 倍基准摩擦 | 0/8 | 4–10 N | 398–830 ms |

零误触发仅覆盖已测的静止、无测量噪声仿真。补偿关闭组的角度按未折返的连续转角累计，模型省略了关节限位和接触。真实电流或编码器的量化、噪声、负载估计误差和通信延迟需要额外实验。

## 代码结构

| 路径 | 内容 |
| --- | --- |
| `ur5e.xml`、`model-notes.md` | UR5e 模型和参数来源 |
| `controller.py`、`controller.json` | Pinocchio 模型组装、重力补偿和关节控制参数 |
| `observer.py` | 广义动量观测、滞回和 HOLD/GUIDE 状态机 |
| `axis_guide.py` | 单轴虚拟夹具、参考系、位姿和速度投影 |
| `viewer.py` | MuJoCo 交互窗口 |
| `run.py`、`verify*.py`、`results/` | 对照实验、验证脚本及参考结果 |
| `AGENTS.md`、`.codex/` | Codex 主 Agent 与动力学、仿真、验证三个子 Agent 的项目约定 |

在项目目录运行 `codex` 后，可以按 `AGENTS.md` 要求主 Agent 并行委派动力学、仿真与验证工作，再由主 Agent 负责集成和复跑。
