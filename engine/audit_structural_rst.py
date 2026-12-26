import numpy as np
from collections import Counter
def open_result(dpf, server, path):
    model = dpf.Model(str(path), server=server)
    clock = model.metadata.time_freq_support
    time_field = clock.time_frequencies
    if (clock.n_sets != 1 or not np.array_equal(time_field.scoping.ids, [1])
            or not np.array_equal(time_field.data, [1.]) or clock.get_cumulative_index(step=0, substep=0) != 0):
        raise ValueError(f"Wrong local load step, substep or time in {path}")
    fields = []
    for name, location in (("displacement", dpf.locations.nodal), ("stress", dpf.locations.elemental_nodal),
                           ("elastic_strain", dpf.locations.elemental_nodal), ("reaction_force", dpf.locations.nodal)):
        values = getattr(model.results, name)().eval()
        if len(values) != 1 or values.get_label_space(0) != {"time": 1} or values[0].location != location:
            raise ValueError(f"Wrong result-set scope or location in {path}: {name}")
        fields.append(values[0])
    return model.metadata.meshed_region, fields

def entity_data(field, scoped_ids, rows, columns):
    array = np.stack([field.get_entity_data_by_id(int(i)) for i in scoped_ids])
    if array.shape != (len(scoped_ids), rows, columns) or not np.isfinite(array).all():
        raise ValueError("Missing or nonfinite structural RST entity data")
    return array


def field_error(native, independent):
    active = np.isfinite(native)
    if not np.array_equal(active, np.isfinite(independent)) or not active.any():
        raise ValueError("Native and independent comparison masks differ or are empty")
    error = native[active] - independent[active]
    return {"max_abs": float(np.max(np.abs(error))), "rmse": float(np.sqrt(np.mean(error**2)))}


def verify_mean_export(corners, exported):
    average = corners.mean(axis=1)
    # Both readers rotate local tensors. In the 90-degree region, roundoff can
    # leak from a large normal component into a small shear component. Budget
    # binary64 roundoff for two 3x3 products, engineering shear conversion,
    # the eight-corner mean and decimal export against the full tensor scale.
    rounding = 64 * np.finfo(np.float64).eps * np.max(np.abs(corners), axis=(1, 2))[:, None]
    if np.any(np.abs(average-exported) > rounding):
        raise ValueError("The RST corner averages disagree with the native APDL export")
    return field_error(average, exported)
