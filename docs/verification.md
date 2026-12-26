# Verification and limitations · 验证与限制

[English](../README.md) · [中文](../README_CN.md) · [Native setup](native.md)

## What can be reproduced from this release

- The independent Windows build uses CPython 3.12. Command-line validation, example compilation, desktop creation, save, reopen and path preview were exercised outside the research installation. The three synthetic configurations were also compiled as local **thermal** candidates on a machine with the optional runtime installed. All three stopped before confirmation. No native job was started for this release.
- The single-track audit reads the generated node and solid definitions, reconstructs each birth from the track geometry and travel speed, checks the inactive set and compares each applied surface flux with the exposed top faces. Across 65 intervals the two offsets agree to within 4 × 10⁻¹⁵ mm. The largest power difference between face integration and both beam ledgers was below 2 × 10⁻¹⁷ W on the build machine. This checks internal consistency, not the physical accuracy of the synthetic absorbed powers.
- From two small, independent synthetic development frames, the workbench exported and re-read 75 nodal temperatures, 256 material-point cure values and 729 displacement magnitudes in CSV and VTU. Only the field illustration is distributed. Values between sampling locations and a result from a different time must not be inferred from that illustration.
- `config/program.json` records the SHA-256 of the runtime Python files, APDL controller templates and storage policy. Editing code or converting line endings invalidates that inventory. Review changes and generate a new version before native use. Candidate identity also binds the project snapshot, local runtime, controller, inputs and scientific references.

### Offline regression

From a fresh installation, install the optional test runner locally and run the tests. No solver is needed.

~~~powershell
.\.venv\Scripts\python.exe -I -m pip install pytest
.\.venv\Scripts\python.exe -I -B -X utf8 -m pytest -p no:cacheprovider -q tests
~~~

Test sources cover thermal tables, deposition, radiative exchange, history transfer, release logic, structural reference interfaces, checkpoint handling, the public input deck and local decision matching. Use the Windows launcher with `--help` for the available commands. For diagnostic subcommands use the command's own `--help` to inspect required evidence.

## Scope of the earlier native evidence

All figures below describe **development tests**, not physical experiments or claims about a particular fibre or resin. Original job results, approval records and private projects are not distributed. The figures are not target accuracies or guaranteed capacities for new machines.

| Development case | Evidence | Interpretation |
|---|---|---|
| Pure thermal | 55,264 nodes, 40,528 solids, 2,134 increments, 45 s, restart | Demonstrates the earlier long thermal production route only |
| Medium thermal and cure | 1,049 increments, 24.8 s, committed recovery | Synthetic explicit heat feedback in the tested regime |
| Sequential mechanics | 30,048 structural solids, five native states including before and after release | Static reconstructions from committed material history. Not a 1,049-solve mechanical history |
| Spatial mapping | Uniform SOLID185 subcells for material-point states | No claim of independent constitutive laws at eight points inside one native element |
| Large coupled scale | Compilation and conditional resource estimate only | No native demonstration at the long pure-thermal scale |

## Choosing a model

| Project mode | Inputs and interpretation |
|---|---|
| `DEPOSITION_THERMAL` | Substrate and track geometry, initial and deposition temperatures, density, sensible heat capacity, conductivity, laser absorption basis, cooling and events |
| `THERMAL_CURE` | Add kinetics, initial conversion and material history. Conversion evolves without reaction heating |
| `COUPLED` | Add reaction enthalpy, mass basis and resin fraction where required. Recheck time-step sensitivity for exothermic systems |
| `THERMAL_STRESS` | Sequential elastic response requires mechanical properties, material axes, reference state and supports |
| `THERMAL_CURE_RESIDUAL` | Also needs stress formation, conversion-dependent stiffness, directional cure shrinkage, cooling and release criteria |

Specify SI units and the provenance of measured, published, assumed or calibrated data. Use temperature tables only within the measured range. Keep sensible heat and reaction heat distinct. Do not automatically reuse a fitted effective laser power after changing heat capacity or adding an exotherm. The optional effective variable-density mode uses fixed volumes and lacks native qualification. Do not apply thermoset cure laws to thermoplastic feedstock by default.

The supported substrate route uses structured, conforming bricks and bonded interfaces. Check registration, path direction, overlap ownership, travel segments and exposure changes. Path parsing alone does not qualify arbitrary non-planar geometry. Active platform heating, a contact-resistance law, optical ray tracing, flow, viscoelasticity, plasticity, debonding, damage and delamination are outside this workflow.

For mechanics, the model uses small strains, post-gel elastic response and a sequential transfer without deformation feedback. The current synthetic rule requires all material points of a parent to reach the load-bearing threshold. Check subcell aspect ratio and through-thickness resolution. Separate event identity from physical time at release. Report deformation, fixed-position stresses, averages over fixed physical regions, equilibrium and free-edge peaks separately. **The historical global free-edge stress peak did not converge.** Even agreement in curvature does not establish convergence of that peak.

## 中文摘要

- 可移植公开版完成了 Windows 离线建模、界面读写、三个热阶段候选的本机生成、逐步载荷核验和已有样帧导出。没有启动新的 MAPDL 求解，未在外部使用者的许可环境中复验。
- 研发版本的纯热长程规模为 55,264 节点、40,528 个实体、2,134 步、45 s。中等热–固化案例完成 1,049 步、24.8 s 和真实恢复。顺序结构原生证据覆盖 30,048 个结构实体的五个状态。超大规模热–固化只完成离线评估。
- 选择纯热时只需要该物理问题所需的参数。双向耦合还需反应焓质量基准、适用的动力学和初始固化状态。结构需要应力形成、刚度演化、膨胀、收缩、约束和释放依据。确认输入单位、质量基准及温区，避免重复计入反应热或吸收率。
- 热–固化生产路线采用显式反应热更新。更强放热应重新评估步长和稳定性。温变密度仅作固定体积有效热容的开发选项。当前结构路线为凝胶后小应变弹性，材料点映射到属性均匀的结构子单元。未证明任意复杂约束、高级历史本构或超大规模多物理场原生能力。
- 自由边局部应力峰值未收敛。请分别报告全域峰值、固定坐标应力、固定物理区域平均值、位移、曲率及力和力矩平衡。不得用已收敛的整体变形推断峰值或界面破坏。
