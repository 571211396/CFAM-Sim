# Native execution on Windows · 本机原生计算

[English overview](../README.md) · [中文入口](../README_CN.md) · [Validation boundaries](verification.md)

The public version has two distinct entry points. `build` emits inspectable APDL without contacting a solver. `publish` prepares a local candidate and requires installed runtime binaries and a bound preflight reference. A subsequent `run` is the licence-consuming operation. **No public package contains a launch approval, server setting, reference DB/RTH or solver.**

## 1. Installation and storage

Run commands in PowerShell at the root of an extracted release. Use a short writable path on a local **non-system** volume. All project, result and scratch paths used by the controller must resolve on that volume. Avoid junctions and network shares. Keep the installed source unchanged for the life of a candidate.

~~~powershell
.\install.cmd native
.\cfam.cmd --version
.\cfam.cmd validate examples\coupled.apdl.json
~~~

| Setting | Resolution or requirement |
|---|---|
| Python | Windows x64 CPython 3.12 with Tk, local `.venv`. For the installer, `CFAM_PYTHON` can select a Python executable. |
| `CFAM_WORKSPACE` | Optional absolute local directory. Defaults to the extracted root. Put user files under its `workbench/user_projects`. Examples remain in the installation folder. |
| `CFAM_SCRATCH` | Optional absolute ASCII directory on the same volume. Defaults to `.cfam` under the workspace. Use a dedicated, empty directory. |
| `CFAM_ANSYS_ROOT` | The **v251** directory containing `ansys/bin/winx64/ANSYS251.exe`, the DPF binaries and licensing client. Other detection paths are `AWP_ROOT251`, the parent of `ANSYS251_DIR`, then conventional Program Files installations. |
| `ANSYSLMD_LICENSE_FILE` | Your site’s single floating FlexNet `port@host` endpoint. The guarded runner recognises the reviewed English `lmutil lmstat -f ansys` format. Other server layouts, features or formats can block execution. Do not edit licence files. |
| Local resources | Check the actual request for each job. The tutorial's production guard requires at least 28 GiB available RAM and 96 GiB free disk at startup, even for this small input. The 64 GiB working cap and 16 GiB owned RSS cap are ceilings, not forecasts. |

If necessary, set variables **in the same PowerShell session** before starting the desktop or command line. Enter your own values at the prompts. Leave workspace variables unset to follow the relative-path tutorial.

~~~powershell
$env:CFAM_ANSYS_ROOT = Read-Host 'Absolute local path to the v251 directory'
$env:ANSYSLMD_LICENSE_FILE = Read-Host 'Licensed FlexNet port@host supplied by your administrator'
~~~

## 2. Bind a trusted local reader check

Before a thermal launch, the isolated reader must return the exact nodal temperatures of a known, small thermal checkpoint under file protection. Use a **previously verified case owned by your site**. The test does not have to come from CFAM-Sim. The reader requires one result set (load step 1, substep 1), binary64 results with PrecKey 0, real nodal temperatures, contiguous node IDs 1…N, and at most 100,000 nodes. Use the RTH result set time, which can differ from global process time. Do not supply an interpolated vector, rounded report or unverified files.

In `workbench/local` under the workspace create these three files as copies. Keep them private.

| Name | Contents |
|---|---|
| `reference.db` | Matching database, below 512 MiB |
| `reference.rth` | Single thermal result, below 512 MiB |
| `temperature.txt` | APDL nodal temperatures in ascending node ID order, one full-precision value per line, no header, below 16 MiB |

For example, in a **separate postprocessing directory** with copies of your own files, use this APDL input to export the vector. Use an empty job with no unsaved work. Run it as an input file so the format line is read. It contains no solve command.

~~~text
RESUME,reference,db
/POST1
FILE,reference,rth
SET,1,1
ALLSEL,ALL
*GET,CFN,NODE,0,COUNT
*DIM,CFT,ARRAY,CFN
*VGET,CFT(1),NODE,1,TEMP
*CFOPEN,temperature,txt
*VLEN,CFN
*VWRITE,CFT(1)
(E26.17)
*CFCLOS
FINISH
~~~

After checking the vector, run the binding tool once. It checks the header, sizes, finite values and local executable inventory. DPF comparison and licence availability are checked only during an authorised run. The tool refuses to overwrite a binding. Use a new workspace after changing the bound runtime, endpoint or reference.

~~~powershell
$t = Read-Host 'Local set time in seconds'
.\.venv\Scripts\python.exe -I -B -X utf8 scripts\bind_native.py --time-s $t
~~~

Without a suitable checkpoint, keep using the offline workflow until a local reference is available. If the reader disagrees with the reference, check the node order, export precision, time and paired files. Do not weaken the comparison.

## 3. Review and authorise one run

~~~powershell
$p = 'examples\single_track.apdl.json'
.\cfam.cmd publish $p
$c = (.\cfam.cmd candidate $p | ConvertFrom-Json).candidate
.\cfam.cmd status $c
.\cfam.cmd approval $c
~~~

Check the model, energy budget, resource limits, number of solves and file identities. The launch request is unapproved. In a real terminal run **only if you intend to authorise a single native start**.

~~~powershell
.\cfam.cmd confirm $c
~~~

Read the prompt and type the last eight characters of the release digest exactly. A new record is created under `workbench/v14/runtime/confirmations`. Supply the path shown under `author_record` to the next command. In the desktop, review the same decision in the confirmation dialog. Only one interface is needed.

~~~powershell
$record = Read-Host 'Path to the local confirmation JSON'
.\cfam.cmd run $c $record
~~~

Do not start another instance while this runs. A consumed launch cannot be retried. The control record guards against accidental starts on a trusted local installation. SHA-256 integrity manifests do not authenticate a remote publisher or protect against someone with write access to the entire installation. Keep your working directory private. Never run untrusted candidate scripts.

## 4. Results, structure and recovery

After a successful commit, use the same workspace and candidate. Choose new output names. The commands below assume the default workspace.

~~~powershell
.\cfam.cmd status $c
.\cfam.cmd post $c
.\cfam.cmd history $c workbench\user_projects\temperature.csv --xyz-mm 6 2.25 0.8 --field temperature
.\cfam.cmd apdl-export $c workbench\user_projects\thermal_view --step 65 --field temperature
~~~

- Inspect `results/apdl_smp_candidates` for local snapshots, `results/apdl_smp_runs` for evidence and `workbench/v14/runtime` for associations. Keep the claim and all inputs on which a run depends. Check solver convergence, scientific acceptance, committed steps and engineering closeout separately.
- For the sequential example, set `$p` to `examples\release.apdl.json` and repeat the candidate and confirmation steps for its **thermal stage**. Only after successful, eligible thermal POSTs use `.\cfam.cmd structure-publish $c` on that thermal candidate. Inspect the structural event list, actual release eligibility, supports, through-thickness resolution and memory. Confirm the resulting structural candidate separately. The public build has not natively rerun that workflow.
- `replay` reads an eligible committed checkpoint offline. `resume-publish` is limited to supported original thermal channels, with explicit `--checkpoint` and `--last`. Interrupted jobs may require a matching independent review and `resume-interrupted-publish`. A resume is a new candidate. There is no general restart from a temperature snapshot for history-dependent mechanics.
- Export a native pair only at retained checkpoints. The interactive APDL button can use a licence for viewing. External cure variables and reconstructed intermediate displays retain separate data sources. Never overwrite an original result to display a derived field.
- `clean-test` defaults to a preview. Inspect dependencies and retained checkpoints before any explicit clean-up. Do not publish local results, licence logs or confirmation records.

## 中文操作要点

1. 离线使用只需基础安装。本机原生路线要求 Windows x64、MAPDL 2025 R1、DPF 9.1、独立许可及受支持的 FlexNet 英文状态输出。使用上面的命令配置当前会话，启动器从本地文件与环境变量读取路径。
2. 将自己核实过的小型热算例的数据库、单结果集双精度热文件及按节点顺序导出的温度向量复制到工作区的 `workbench/local`，按上表命名。用真实结果集时间执行 `bind_native.py`。没有样本时仍可建模和编译。绑定不等于已通过原生读回。
3. `publish` 只在本地生成候选。审查完输入和资源后，桌面点击确认或在命令行执行 `confirm`，用返回的记录调用 `run`。确认与单个版本绑定，已用记录不能再次启动。
4. 在 **结果分析** 查看已提交状态，使用结果副本进入 APDL。原生出图可能占用许可。顺序结构阶段需另行发布和确认，释放必须满足项目判据。故障时保留原始回执、输入和最后有效检查点，先查明科学或工程原因。
