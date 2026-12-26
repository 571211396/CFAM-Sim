from pathlib import Path

import re

from ansys_simulation_agent.apdl_platform.native_messages import COMPLETED, EOF, RAW_BLOCKERS, read_warnings

from ansys_simulation_agent.apdl_platform.paths import PROJECT, project_path


from ansys_simulation_agent.apdl_platform_smp import runner as smp

from ansys_simulation_agent.apdl_platform_smp.evidence import read_json, sha, write_json

from ansys_simulation_agent.apdl_platform_smp.surface import need


def pinned_path(path, index):
    """Resolve the exact path first and compare a digest from the native evidence index."""
    path = Path(path)
    need(path == path.resolve(strict=True) and sha(path) == index[str(path)],
         f"Native evidence changed: {path.name}")
    return path
