"""Traceable temperature and cure-dependent property tables in SI."""

from copy import deepcopy
import math
from pathlib import Path

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase5.material import Card
from ansys_simulation_agent.apdl_workbench import project, stages


FIELDS=("density_kg_m3","heat_capacity_J_kgK","Kx_W_mK","Ky_W_mK","Kz_W_mK")


def thermal_table(rows, temperature_unit):
    require(temperature_unit in {"K","C"},"State the temperature unit")
    output=[]
    for i,row in enumerate(rows,1):
        require(set(row)=={"T",*FIELDS},f"Temperature row {i} needs T, density, heat capacity and three local conductivities")
        temperature=project.si(row["T"],temperature_unit)
        numbers=[float(row[k]) for k in FIELDS]
        require(temperature>0 and all(math.isfinite(v) and v>0 for v in numbers),f"Nonphysical temperature table row {i}")
        output.append({"temperature_K":temperature,**dict(zip(FIELDS,numbers,strict=True))})
    knots=[r["temperature_K"] for r in output]
    require(len(knots)>=2 and all(b>a for a,b in zip(knots,knots[1:])),"Provide at least two strictly ascending temperature knots")
    return output


def elasticity_table(card, rows, *, temperature_unit, modulus_unit):
    require(temperature_unit in {"K","C"} and modulus_unit in {"Pa","MPa","GPa"}, "Declare the column units")
    model=deepcopy(stages.card_entry(card,False))
    symmetry=model["symmetry"]
    knots={}
    for i,row in enumerate(rows,1):
        t=project.si(row["T"],temperature_unit)
        a=float(row["alpha"])
        require(0<=a<=1 and (t,a) not in knots,f"Repeated or nonphysical (temperature, cure) pair in row {i}")
        if symmetry=="isotropic":
            value={"E_Pa":project.si(row["E"],modulus_unit),"nu":float(row["nu"])}
        else:
            value={"E_xyz_Pa":[project.si(v,modulus_unit) for v in row["E_xyz"]],
                   "G12_23_13_Pa":[project.si(v,modulus_unit) for v in row["G12_23_13"]],
                   "nu12_23_13":[float(v) for v in row["nu12_23_13"]]}
        knots[t,a]=value
    temperatures=sorted({t for t,a in knots})
    fractions=sorted({a for t,a in knots})
    require(bool(knots) and len(temperatures)*len(fractions)==len(knots),"The rectangular temperature/cure grid is incomplete")
    model.update(elastic_temperature_K=temperatures,elastic_alpha=fractions,
                 elastic=[knots[t,a] for t in temperatures for a in fractions])
    Card.parse(card["name"],model)
    return model


def inspect(card, root, *, purpose="validation"):
    cards=project.material_cards({"materials":[card]},root)
    raw=next(iter(cards.values()))
    actual=raw["classification"]!="SYNTHETIC_BENCHMARK"
    if actual:
        require(raw.get("batch") and raw.get("validity_source"),"Real or literature cards need batch/source identification and a validity reference")
    table=raw["thermal"].get("temperature_table")
    t=raw["thermal"]
    moments={}
    if table:
        restored=thermal_table([{"T":r["temperature_K"],**{k:r[k] for k in FIELDS}} for r in table],"K")
        bounds=[restored[0]["temperature_K"],restored[-1]["temperature_K"]]
        require(t.get("valid_T_K")==bounds and bounds[0]<=t["birth_K"]<=bounds[1],"Thermal table and material validity bounds differ")
        moments["table_K"]=bounds
    else:
        thermal=project.thermal_properties(raw["thermal"])
        moments["local_k_W_mK"]=thermal.conductivity_W_mK

    status={"thermal":"CARD_READY","small_native_thermal":"TABLE_NEEDS_A_VALIDATED_PRODUCTION_CHANNEL" if table else "CONSTANTS_READY",**moments}
    for key,feedback in (("cure",False),("coupled",True)):
        try:
            if actual and purpose=="validation":
                raise ValueError("Select documented exploration or prediction for a non-synthetic material")
            project.material_cure(raw,root,feedback=feedback,purpose=purpose)
        except (ValueError, KeyError, TypeError) as exc:
            status[key]=f"MATERIAL_NOT_READY: {exc}"
        else:
            status[key]="CARD_READY"
    try:
        Card.parse(raw["name"],stages.card_entry(raw,False))
    except (ValueError, KeyError, TypeError) as exc:
        status["structure"]=f"MATERIAL_NOT_READY: {exc}"
    else:
        status["structure"]="CARD_READY"
    return status


def publish_version(card, target, *, parent=None, change, purpose="validation"):
    require(isinstance(change,str) and change.strip(),"Need a named material change")
    p=project.output_directory(target)
    new=deepcopy(card)
    new["units"]="SI"
    if parent is not None:
        original=Path(parent).resolve(strict=True)
        source=project.load_json(original)
        require(source["classification"]==new["classification"],"Changing the material evidence class requires a new independent material card")
        parent_info={"path":str(original),"sha256":sha_file(original)}
    else:
        parent_info=None
    status=inspect(new,p.parent,purpose=purpose)
    new["revision"]={"previous":parent_info,"change":change,"content_sha256":project.identity({k:v for k,v in new.items() if k!="revision"})}
    project.write_exclusive(p,new)
    return {"material":str(p),"sha256":sha_file(p),"module_status":status}
