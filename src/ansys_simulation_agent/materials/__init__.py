"""Traceable thermal-material definitions independent of MAPDL."""

from .interpolation import evaluate_property, volumetric_enthalpy_change_J_m3
from .loader import load_material
from .structural_loader import load_structural_material
from .structural_schema import (
    StructuralMaterialDefinition,
    StructuralProperty,
    StructuralProvenanceClass,
    ThermalExpansionDefinition,
)
from .thermal_expansion import alpx_secant_strain, free_expansion, restrained_thermal_stress
from .temperature_dependent_structural import (
    CTEDefinitionType,
    StructuralPropertyTable,
    TemperatureDependentStructuralMaterial,
    accumulated_strain_from_instantaneous,
    instantaneous_to_secant,
    structural_table_commands,
)
from .temperature_dependent_structural_loader import (
    load_temperature_dependent_structural_material,
)
from .orthotropic_composite import (
    ALL_PROPERTIES,
    MAPDL_LABELS,
    CompositeProvenance,
    ContinuousFiberOrthotropicMaterial,
    OrthotropicPropertyTable,
    compliance_matrix,
    global_strain_under_global_stress,
    orthotropic_mapdl_commands,
    rotation_about_global_z,
    thermal_strain_material,
)
from .orthotropic_composite_loader import load_orthotropic_composite_material
from .orthotropic_thermal import (
    DirectionalThermalProperty,
    OrthotropicThermalMaterial,
    ThermalMaterialSymmetry,
    ThermalPropertyProvenance,
    conductivity_tensor_global,
    heat_flux_global,
    orthotropic_thermal_mapdl_commands,
)
from .orthotropic_thermal_loader import load_orthotropic_thermal_material
from .mapdl_tables import MaterialTableAudit, generate_mapdl_material_commands
from .schema import (
    MaterialDefinition,
    PropertyProvenance,
    ProvenanceClass,
    TabulatedProperty,
)
from .validation import (
    ExtrapolationPolicy,
    RangeAssessment,
    assess_temperature_range,
    validate_material,
)

__all__ = [
    "ExtrapolationPolicy",
    "CTEDefinitionType",
    "MaterialDefinition",
    "MaterialTableAudit",
    "PropertyProvenance",
    "ProvenanceClass",
    "RangeAssessment",
    "StructuralMaterialDefinition",
    "StructuralPropertyTable",
    "StructuralProperty",
    "StructuralProvenanceClass",
    "TabulatedProperty",
    "ThermalExpansionDefinition",
    "TemperatureDependentStructuralMaterial",
    "accumulated_strain_from_instantaneous",
    "alpx_secant_strain",
    "assess_temperature_range",
    "evaluate_property",
    "generate_mapdl_material_commands",
    "free_expansion",
    "load_material",
    "load_structural_material",
    "load_temperature_dependent_structural_material",
    "restrained_thermal_stress",
    "instantaneous_to_secant",
    "structural_table_commands",
    "ALL_PROPERTIES",
    "MAPDL_LABELS",
    "CompositeProvenance",
    "ContinuousFiberOrthotropicMaterial",
    "OrthotropicPropertyTable",
    "compliance_matrix",
    "global_strain_under_global_stress",
    "load_orthotropic_composite_material",
    "DirectionalThermalProperty",
    "OrthotropicThermalMaterial",
    "ThermalMaterialSymmetry",
    "ThermalPropertyProvenance",
    "conductivity_tensor_global",
    "heat_flux_global",
    "orthotropic_thermal_mapdl_commands",
    "load_orthotropic_thermal_material",
    "orthotropic_mapdl_commands",
    "rotation_about_global_z",
    "thermal_strain_material",
    "validate_material",
    "volumetric_enthalpy_change_J_m3",
]
