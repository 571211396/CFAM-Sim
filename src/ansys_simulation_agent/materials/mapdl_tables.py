"""Generate and independently audit MAPDL MPTEMP/MPDATA material tables."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .interpolation import evaluate_property
from .schema import MaterialDefinition, TabulatedProperty
from .validation import validate_material


MAPDL_LABELS = {"rho": "DENS", "cp": "C", "kx": "KXX", "ky": "KYY", "kz": "KZZ"}


def _number(value: float) -> str:
    return f"{value:.16g}"


@dataclass(frozen=True)
class MaterialTableAudit:
    material_id: str
    material_number: int
    temperature_point_count: int
    property_point_counts: dict[str, int]
    common_temperatures_K: tuple[float, ...]
    command_count: int
    strictly_increasing: bool
    unique_temperatures: bool
    si_units: dict[str, str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _common_grid(material: MaterialDefinition) -> tuple[float, ...]:
    varying = [prop for prop in material.properties if not prop.is_constant]
    if not varying:
        # Two equal endpoints force a real tabular constant-property limit case.
        return material.validity_range_K
    common_min, common_max = material.validity_range_K
    grid = sorted(
        {
            point
            for prop in varying
            for point in prop.temperatures_K
            if common_min <= point <= common_max
        }
        | {common_min, common_max}
    )
    # Every varying property must cover the entire harmonized grid. This is
    # deliberately stricter than MAPDL's constant endpoint extrapolation.
    for prop in varying:
        if grid[0] < prop.temperatures_K[0] or grid[-1] > prop.temperatures_K[-1]:
            raise ValueError(f"{prop.name}: table does not cover common material validity range")
    return tuple(grid)


def _values_on_grid(prop: TabulatedProperty, grid: tuple[float, ...]) -> tuple[float, ...]:
    return tuple(float(value) for value in evaluate_property(prop, grid))


def generate_mapdl_material_commands(
    material: MaterialDefinition, *, material_number: int = 1
) -> tuple[list[str], MaterialTableAudit]:
    """Emit command-reference syntax in chunks of at most six values."""
    validate_material(material)
    if material_number <= 0:
        raise ValueError("material_number must be positive")
    grid = _common_grid(material)
    commands = ["MPTEMP"]  # clear the active temperature table
    for start in range(0, len(grid), 6):
        values = ",".join(_number(value) for value in grid[start : start + 6])
        commands.append(f"MPTEMP,{start + 1},{values}")
    property_counts: dict[str, int] = {}
    for prop in material.properties:
        values = _values_on_grid(prop, grid)
        label = MAPDL_LABELS[prop.name]
        property_counts[prop.name] = len(values)
        for start in range(0, len(values), 6):
            value_text = ",".join(_number(value) for value in values[start : start + 6])
            commands.append(f"MPDATA,{label},{material_number},{start + 1},{value_text}")
    commands.append(f"MPLIST,{material_number}")
    audit = MaterialTableAudit(
        material_id=material.material_id,
        material_number=material_number,
        temperature_point_count=len(grid),
        property_point_counts=property_counts,
        common_temperatures_K=grid,
        command_count=len(commands),
        strictly_increasing=all(right > left for left, right in zip(grid, grid[1:])),
        unique_temperatures=len(set(grid)) == len(grid),
        si_units={prop.name: prop.unit_SI for prop in material.properties},
    )
    return commands, audit
