# CFAM-Sim

**Continuous Fiber Additive Manufacturing Simulator** · [中文说明](README_CN.md) · [Native setup](docs/native.md) · [Verification](docs/verification.md) · [v1.4.0](https://github.com/571211396/CFAM-Sim/releases/tag/v1.4.0)

CFAM-Sim is an open-source multiphysics simulation platform for continuous fiber additive manufacturing. It integrates progressive material deposition, independently controlled moving laser heat sources, transient heat transfer, curing kinetics and residual stress analysis with ANSYS Mechanical APDL.

Use it to ask where a second laser deposits energy, how long an interface stays hot, or how a bonded track deforms when its fixture is removed. Start with a substrate and one track. The desktop editor and command line share the same project files, activation clock and APDL compiler.

![Heat flux applied to the exposed faces of a track and its substrate](docs/images/beams.png)

*Tutorial, increment 31.* The nozzle is at x = 6.4375 mm. The trailing spot is on deposited material at x = 4.4375 mm. The leading spot heats the substrate at x = 9.4375 mm. The colours show the compiled face loads. No temperature solution is needed to inspect them.

## Try it offline on Windows

Use **64-bit Windows, CPython 3.12 x64 with Tcl/Tk**, and a short, writable local folder on a non-system volume. Choose a path without junctions, network shares or non-ASCII characters for the simplest setup. Extract the release ZIP before starting. Run these commands from its root in PowerShell.

~~~powershell
.\install.cmd
.\cfam.cmd --help
.\start.cmd
~~~

The installer creates a local `.venv` and downloads the [Python dependencies](requirements.txt). If the Python launcher cannot find 3.12, set `CFAM_PYTHON` to the absolute path of a compatible Python executable before installing. Modelling and compilation work without ANSYS, a licence server or an AI service.

![CFAM-Sim desktop showing a substrate, a single track, material regions and the process timeline](docs/images/workbench.png)

The desktop uses Chinese labels. Select **单道双激光示例** (two lasers), then **保存** (Save) to a new file in `workbench/user_projects`. In **项目配置 → 基板与参数化打印道** edit geometry, sequence and material IDs. In **科研工具 → 编辑激光和打印头** edit each beam. Open **打印路径 → 编译与预览** and **喷嘴与激光载荷** to inspect the process. In **求解管理** review the estimate and compile the input before considering a native run.

## Reproduce the first example

The [single-track project](examples/single_track.apdl.json) deposits a 6 × 1.5 × 0.7 mm track at 150 mm/min on a 12 × 4.5 × 0.8 mm substrate. Deposition lasts 2.4 s and cooling lasts 0.6 s. The base starts active. No heater is prescribed. All material and power values are synthetic.

~~~powershell
.\cfam.cmd validate examples\single_track.apdl.json
.\cfam.cmd plan examples\single_track.apdl.json
.\cfam.cmd estimate examples\single_track.apdl.json
.\cfam.cmd build examples\single_track.apdl.json workbench\user_projects\tutorial_deck
.\cfam.cmd new my_track workbench\user_projects\my_track.apdl.json
~~~

Use a fresh output name each time. The last command creates an editable default project. For the tutorial settings use **另存副本** (Save a copy) on the example. Inspect `PLAN.json`, the `clock` in `PROCESS_INPUT.json` and the generated `thermal/*.inp`. The deck uses controller handshakes. Run it through the guarded workbench.

| Check | Expected for the tutorial |
|---|---|
| Mesh | 560 nodes, 324 HEX8 solids, 252 active initially |
| Birth | 12 events of 6 solids each, driven by passage over cell centres |
| Time | 65 variable increments, a 0.05 s upper bound, final time 3 s |
| Beam A | −2 mm along the nozzle path, 20 mW effective, 0.55 mm radius |
| Beam B | +3 mm along the nozzle path, 10 mW effective, 0.55 mm radius |
| Mapped energy | 0.07156417 J across both beams. Part of the leading beam exits the active footprint |
| Offline actions | Zero MAPDL launches and zero SOLVE calls |

## From process to fields

1. **Geometry and deposition.** Define layers, parallel tracks, alternating passes, waits and materials. Structured bricks share interface nodes. The toolpath sets the continuous nozzle position. Separate events activate cells. Power is mapped onto live, exposed surfaces without redistributing clipped energy.
2. **Heat and cure.** Specify SI data and material axes, tabulated sensible heat capacity and conductivity, film cooling and optional radiation. Choose deposition heat transfer, one-way cure or explicit reaction heat feedback. Gauss-point conversion belongs to each material. Reaction enthalpy needs an explicit mass basis.
3. **Mechanics.** A committed thermal history drives the sequential structural stage. Material subcells carry the gel reference, thermal expansion and chemical shrinkage. Check fixture conditions and the release criteria before interpreting residual stresses or warpage.
4. **Native execution.** Install the optional dependencies with `.\install.cmd native`. The controller targets licensed Mechanical APDL **2025 R1**, DPF **9.1** and a compatible Windows FlexNet site. It detects `AWP_ROOT251` or accepts `CFAM_ANSYS_ROOT` pointing at the local `v251` folder. A trusted local DB/RTH with an APDL temperature vector is required for the protected preflight. Follow [native setup and local confirmation](docs/native.md). A candidate is a frozen local input bundle. Publishing a candidate only prepares it. A separate local confirmation authorises one start.
5. **Review.** Inspect committed frames in **结果分析**, select a material point or a moving region, compare histories and export CSV, Excel, PNG or PDF. PyVista enables VTU. For native checkpoints, open a separate database/result copy in Mechanical APDL. Derived fields and reconstructed views have distinct provenance.

[Heat and cure](examples/coupled.apdl.json) and [sequential release](examples/release.apdl.json) are two **different configurations** of a smaller synthetic model with 56 solids, 120 nodes and 43 thermal increments. The latter requires a successfully committed native thermal history before a structural candidate can be prepared.

![Surface temperature relative to 300 K, conversion and displacement from a separate synthetic benchmark](docs/images/fields.png)

*Separate synthetic two-material benchmark from development.* The first two panels show the upper surface at 12 s. Temperature is from thermal nodes and cure is an external eight-point mean per upper cell. The last panel shows displacement magnitude at 20 s from structural nodes. The meshes, times and units differ. These images illustrate previously computed fields. The release contains no historical solver archives.

## Scientific scope

The development line ran long pure-thermal jobs and a medium thermal–cure history with five selected structural states. **This portable release has been checked offline. It has not repeated a native solve.** See [checks and limitations](docs/verification.md) before reporting results. Resolve spot size and activation with the mesh and time step. Demonstrate convergence for each target quantity. A local free-edge stress peak remained mesh-sensitive. A synthetic material card cannot substantiate a claim about a real resin.

## Cite and license

董万鹏 (2026). *CFAM-Sim: Continuous Fiber Additive Manufacturing Simulator*, version 1.4.0. [Source and citation metadata](CITATION.cff). Use GitHub’s **Cite this repository** or cite the exact version used.

Copyright © 2026 董万鹏. Original CFAM-Sim code is distributed under [GNU GPL version 3 only](LICENSE) (`GPL-3.0-only`). Dependencies retain their own licences. ANSYS Mechanical APDL is a separately installed commercial solver. CFAM-Sim is an independent research project with no claimed Ansys affiliation or endorsement. See [third-party software](docs/third-party.md).
