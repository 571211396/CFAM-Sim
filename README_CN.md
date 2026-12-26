# CFAM-Sim 连续纤维增材制造多物理场仿真平台

[English](README.md) · [原生求解配置](docs/native.md) · [验证范围](docs/verification.md) · [v1.4.0 下载](https://github.com/571211396/CFAM-Sim/releases/tag/v1.4.0)

CFAM-Sim 面向连续纤维增材制造中的热史、固化与残余应力研究。工作台从一块基板和一条待打印道开始，按路径激活材料，更新激光与散热载荷，将已经提交的温度和化学状态传给结构模型。桌面和命令行共用项目文件与编译器。

![从已编译热流得到的激光与沉积前沿图](docs/images/beams.png)

入门例第 31 个增量的采样时刻为 1.375 s。喷嘴在 x = 6.4375 mm，后方 A 束在 x = 4.4375 mm 照射新道，前方 B 束在 x = 9.4375 mm 照射基板。图中的颜色表示实际编译的面热流密度。这张图可在求解前用来检查热源位置。

## Windows 快速安装

使用 64 位 Windows 和带 Tcl/Tk 的 64 位 CPython 3.12。将 ZIP 解压至非系统盘上可写、路径较短的本地目录，优先使用英文目录名。避免网络盘、目录联接和同步盘。在该目录打开 PowerShell。

~~~powershell
.\install.cmd
.\cfam.cmd --help
.\start.cmd
~~~

安装脚本会创建独立的 `.venv`，联网安装[基础依赖](requirements.txt)。若系统的 Python 启动器没有识别到 3.12，可预先将环境变量 `CFAM_PYTHON` 设为对应 python.exe 的完整路径。建模、预览、网格检查及 APDL 输入编译可脱离 ANSYS 执行，无需 AI 服务或外部账号。

![工作台实际截图，显示基板、打印道、材料分区及时间线](docs/images/workbench.png)

## 从基板和单道开始

1. 打开 **单道双激光示例**，点击 **保存**，将项目存到 `workbench/user_projects`。保留示例原件。用 **新建项目** 可以从默认几何开始，使用 **另存副本** 可以保留当前参数并更换项目 ID。
2. 在 **项目配置 → 基板与参数化打印道** 编辑尺寸、网格、层数、道数、顺序、材料编号和冷却时间。基板初始激活，打印道按时序出生，基板不占打印层数。
3. 在 **材料库** 录入有来源的参数。**科研工具 → 编辑激光和打印头** 支持独立功率、光斑半径、偏移及开关。局部 X 正向指向喷嘴前进方向。有效吸收功率已经包含吸收作用，不能再次乘吸收率。
4. 打开 **打印路径 → 编译与预览**，检查材料区域、喷嘴轨迹和出生顺序。在 **喷嘴与激光载荷** 核对有效受照表面。改变激光设置后再次编译。
5. 在 **求解管理** 检查资源设置并生成模型。离线编译会生成工艺时钟、网格、模型和逐步载荷，不会启动求解。APDL 输入包含与控制器交接的命令，原生计算请走工作台入口。

也可以在发布目录依次运行以下命令。输出目录须使用新名称，最后一条用于建立独立默认项目。

~~~powershell
.\cfam.cmd validate examples\single_track.apdl.json
.\cfam.cmd plan examples\single_track.apdl.json
.\cfam.cmd estimate examples\single_track.apdl.json
.\cfam.cmd build examples\single_track.apdl.json workbench\user_projects\tutorial_deck
.\cfam.cmd new my_track workbench\user_projects\my_track.apdl.json
~~~

在 `PLAN.json` 中核对规模，在 `PROCESS_INPUT.json` 的 `clock` 中检查逐步位置、出生和每束能量，在 `thermal/*.inp` 中核对实际载荷。

| 检查项 | [单道示例](examples/single_track.apdl.json)的预期值 |
|---|---|
| 几何 | 基板 12 × 4.5 × 0.8 mm，单道 6 × 1.5 × 0.7 mm，无基板主动加热 |
| 网格与出生 | 560 节点，324 个六面体，初始活动 252 个，12 次出生各 6 个 |
| 物理时钟 | 150 mm/min，打印 2.4 s，冷却 0.6 s，最大步长 0.05 s，共 65 个变步长增量 |
| 激光 A | 喷嘴后方 2 mm，20 mW 有效功率，半径 0.55 mm |
| 激光 B | 喷嘴前方 3 mm，10 mW 有效功率，半径 0.55 mm |
| 有效映射热量 | 合计约 0.07156417 J。超出有效表面的光斑能量不会重新分摊 |
| 离线检查 | MAPDL 启动 0 次，SOLVE 0 次 |

## 热、固化和结构分析

- **温度场**。单元按连续路径经过单元中心的时刻激活。共形界面共享温度节点。支持温变显热比热、方向性导热、对流和可选的表面辐射。项目内部使用 SI，温度单位 K。
- **固化与反应热**。单向模式从温度历程积分固化度。双向显式模式用已提交状态计算下一增量反应热，并核对体积热源积分。必须说明反应焓按树脂质量还是复合材料质量定义。
- **应力和变形**。在顺序耦合中，结构阶段读取已提交的热史及材料点状态，处理凝胶参考、方向性热膨胀、化学收缩、夹持冷却和释放。先核对实际释放条件，再解释释放变形。
- **原生求解**。运行 `.\install.cmd native`，配置自行安装并获许可的 Mechanical APDL 2025 R1、DPF 9.1 及兼容的 FlexNet 环境。自动读取 `AWP_ROOT251`，也可将 `CFAM_ANSYS_ROOT` 指向 `v251` 目录。原生预检还需要使用者自己的小型 DB/RTH 及对应 APDL 温度向量。详见[本地配置与确认流程](docs/native.md)。发布候选仅生成本机输入与核验清单，正式启动须另行在本机明确确认。
- **结果分析**。打开本机已提交结果，查询固定材料点、移动区域和界面温度，对比曲线，导出 CSV、Excel、PNG 和 PDF。安装 PyVista 后可导出 VTU。原生检查点可用独立副本进入 APDL 调整视角和色标。外部材料场及重建显示保留独立标识。

[热–固化示例](examples/coupled.apdl.json)与[顺序结构释放示例](examples/release.apdl.json)使用另一套小模型，均含 56 个实体、120 个节点、43 个热学增量，历时 2 s。释放项目须先取得有效原生热史，才能发布结构候选。所有示例均为合成教学材料。

![独立合成双材料算例的温度、固化度和位移](docs/images/fields.png)

图示来自开发阶段另一个已计算的双材料合成算例。前两幅分别显示 12 s 上表面节点相对 300 K 的温差和顶层单元八个材料点的平均固化度。右图为 20 s 上表面节点位移模。各图的网格、物理时间和单位分别标注。软件包未附历史求解档案。

## 验证范围和使用限制

原研发版本已经完成长程纯热计算和中等规模热–固化计算，并对五个代表结构事件取得原生证据。**本次可移植公开版完成离线复核，未重新执行原生求解。** 见[验证记录和限制](docs/verification.md)。科研使用前应核实材料适用范围、工艺条件及实验依据，针对关注的物理量开展网格和时间步敏感性分析。自由边附近局部应力峰值未收敛，不能据此判定强度或损伤。

## 引用和许可

董万鹏（2026），CFAM-Sim: Continuous Fiber Additive Manufacturing Simulator，v1.4.0。可通过 GitHub 的 **Cite this repository** 或 [CITATION.cff](CITATION.cff) 获取引用信息，请注明实际使用版本。

© 2026 董万鹏。自主代码采用 [GNU GPL 第 3 版](LICENSE)（`GPL-3.0-only`），[第三方组件](docs/third-party.md)保留各自许可。ANSYS Mechanical APDL 是独立的商业软件，须自行安装并取得许可。CFAM-Sim 独立开发，未获得或宣称 Ansys 官方背书。
