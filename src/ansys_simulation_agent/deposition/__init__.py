"""Optional thermal deposition framework."""

from .energy import (
    DepositionEnergyBalance,
    active_nodal_volume_weights_m3,
    element_volumes_m3,
    specific_sensible_enthalpy_J_kg,
    stored_sensible_energy_J,
)
from .router import PhysicsRouter
from .schedule import (
    ActivationState,
    BirthTemperature,
    BirthTemperaturePolicy,
    DepositionSchedule,
    DepositionTrack,
    ElementActivation,
    initialize_newborn_node_temperatures,
)
from .surface import ExposedFace, exposed_faces, upward_exposed_faces
from .structural_birth import (
    StructuralBirthReference,
    StructuralBirthReferencePolicy,
    activation_identity_rows,
    assign_structural_birth_references,
    inactive_only_nodes,
)

__all__ = [
    "ActivationState", "BirthTemperature", "BirthTemperaturePolicy",
    "DepositionEnergyBalance", "DepositionSchedule", "DepositionTrack",
    "ElementActivation", "ExposedFace", "PhysicsRouter",
    "active_nodal_volume_weights_m3", "element_volumes_m3", "exposed_faces",
    "initialize_newborn_node_temperatures", "specific_sensible_enthalpy_J_kg",
    "stored_sensible_energy_J", "upward_exposed_faces",
    "StructuralBirthReference", "StructuralBirthReferencePolicy",
    "activation_identity_rows", "assign_structural_birth_references",
    "inactive_only_nodes",
]
