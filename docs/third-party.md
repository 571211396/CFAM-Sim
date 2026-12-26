# Third-party software · 第三方软件

Copyright © 2026 董万鹏. The author confirmed permission to distribute the original CFAM-Sim code under [GPL-3.0-only](../LICENSE). The full licence text is from the [GNU Project](https://www.gnu.org/licenses/gpl-3.0.txt). The [SPDX identifier](https://spdx.org/licenses/GPL-3.0-only.html) specifies version 3 only.

The source distribution contains no Python installation, external package wheels, third-party solver, licence manager, personal laboratory file or licensed result database. Users install dependencies separately. Package names below refer to the versions checked on the release workstation. Actual installed versions are set by the dependency constraints and the local installer.

| Package | Version checked | Licence declared by project or package metadata |
|---|---|---|
| Python / Tk | 3.12.x | PSF / Tcl–Tk terms |
| NumPy | 2.5.5 | BSD-3-Clause and additional component notices |
| SciPy | 1.18.1 | BSD and additional bundled-component notices |
| Matplotlib | 3.11.2 | Matplotlib licence, based on PSF terms |
| Pillow | 13.0.0 | MIT-CMU |
| openpyxl | 3.1.5 | MIT |
| psutil | 7.2.2 | BSD-3-Clause |
| [PyDPF-Core](https://github.com/ansys/pydpf-core) | 0.16.1 | MIT, Python client only |
| PyVista / VTK | 0.48.4 / 9.6.2 | MIT / BSD |
| pytest | 9.2.0 | MIT, tests only |

No conflicting notice was identified in the selected source or the reviewed direct dependency declarations. This review applies to a **source-only** publication. Anyone redistributing compiled artefacts, third-party packages or an installer that bundles them must check the precise versions, transitive components, notices and applicable terms again.

Ansys, Mechanical APDL and DPF are names used to identify interoperability. The commercial MAPDL runtime, the native DPF software and licence tools are separately supplied by their vendor. They are not covered by the CFAM-Sim grant. No endorsement, partnership or right to bypass vendor licensing is implied.

本仓库仅发布自有源代码、教学配置和说明材料。第三方 Python 依赖由使用者另行安装。商业求解器、原生 DPF 和许可证工具均不随包分发，须使用合法授权。本次核查仅适用于源代码发布。如需重新封装二进制组件，请另行核对其分发条件和通知要求。
