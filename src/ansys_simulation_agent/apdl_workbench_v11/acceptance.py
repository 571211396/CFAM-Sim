"""Audit actual Workbench thermal results and export through the desktop callbacks."""

import re

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_platform_phase4.engine import Policy
from ansys_simulation_agent.apdl_platform_smp.surface_run import vector
from ansys_simulation_agent.apdl_workbench import native, project, results

from . import recovery, structure


def native_audit(dataset, path):
    model=dataset.model
    raw=project.load_json(dataset.evidence/"BATCH_NATIVE_RECEIPT.json")
    before=project.load_json(dataset.evidence/"JOINT_PRELAUNCH_INTEGRITY.json")
    after=project.load_json(dataset.evidence/"JOINT_POSTRUN_INTEGRITY.json")
    require(before["files"]==after["files"],"Frozen protected history changed")
    diagnostic=project.load_json(dataset.evidence/"LOG_DIAGNOSTICS.json")
    job=project.load_json(dataset.evidence/"JOB_EXIT.json")
    require(job["job_drained_and_retained_processes_signalled"] is True and job["all_kernel_member_exit_codes_proven"] is True
            and job["all_retained_exit_codes_zero"] is True and raw["licenses"]["after"]["in_use"]==raw["licenses"]["before"]["in_use"],
            "Native process or licensing closure is unproven")

    checkpoints=[]
    warning_totals={"inactive_HGEN_queries":0,"shared_SURF152_real_sets":0}
    peak_temp=0.
    peak_alpha=0.
    max_hgen_roundtrip=0.
    max_ref={"temperature_global_K":0.,"temperature_local_K":0.,"alpha":0.,"energy_percent":0.}
    expected=model.rows()
    policy=Policy("explicit")
    births=[]
    for i,(ledger,row) in enumerate(zip(dataset.series,expected,strict=True),1):
        actual=results.NativeDataset.frame(dataset,i-1)
        tag=f"{i:03}"
        material=vector(dataset.read(dataset.work/f"mat{tag}.txt"),len(model.definition.element_ids))
        axes=vector(dataset.read(dataset.work/f"esys{tag}.txt"),len(model.definition.element_ids))
        require(np.array_equal(material,model.definition.material_ids) and np.array_equal(axes,model.orientation.coordinate_ids),
                f"Native PRE material assignment differs at {i}")
        peak_temp=max(peak_temp,results.extrema(actual,"temperature")["max"]["value"])
        peak_alpha=max(peak_alpha,results.extrema(actual,"alpha")["max"]["value"])
        comparison=ledger["temperature_comparison"]
        max_ref["temperature_global_K"]=max(max_ref["temperature_global_K"],comparison["max_active_global_reference_abs_K"])
        max_ref["temperature_local_K"]=max(max_ref["temperature_local_K"],comparison["max_active_local_reference_abs_K"])
        max_ref["alpha"]=max(max_ref["alpha"],ledger["global_alpha_difference"])
        cumulative=ledger["cumulative"]
        normal=cumulative["laser_J"]+cumulative["reaction_J"]+abs(cumulative["birth_J"])
        max_ref["energy_percent"]=max(max_ref["energy_percent"],abs(ledger["cumulative_residual_J"])/normal*100)
        if row["born"]:
            births.append({"step":i,"elements":row["born"],"time_left_s":row["left_s"],"motion":row["motion"]})
        require(ledger["born_elements"]==len(row["born"]) and ledger["physical_time_s"]==row["right_s"],
                f"Birth or exact time differs at {i}")
        nhgen=vector(dataset.read(dataset.work/f"nhgen{tag}.txt"),len(model.definition.element_ids))
        live=actual.active
        mapped=actual.fields["hgen"].data
        require(np.all(nhgen[~live]==0) and np.allclose(nhgen[live],mapped[live],
                rtol=policy.load_readback_relative,atol=policy.load_readback_abs_W_m3),
                f"Native HGEN POST differs at {i}")
        max_hgen_roundtrip=max(max_hgen_roundtrip,float(np.max(np.abs(nhgen[live]-mapped[live]),initial=0.)))
        err=dataset.evidence/"raw_logs"/f"s{tag}.err"
        error_text=dataset.read(err).decode("ascii")
        alerts=re.findall(r"\*\*\* WARNING \*\*\*[^\n]*\n\s*([^\n]+)",error_text)
        inactive=sum("ELEM item HGEN and face= 1 is not defined" in a for a in alerts)
        real=sum("Real constant 2 referenced by at least element types 2 and 3" in a for a in alerts)
        require(inactive==int((~live).sum()) and len(alerts)==inactive+real,
                f"Unclassified native warning at step {i}")
        warning_totals["inactive_HGEN_queries"]+=inactive
        warning_totals["shared_SURF152_real_sets"]+=real
        if i in model.checkpoints:
            state,_=recovery.restore(dataset,i)
            check=dpf=ledger["checkpoint"]["readback"]
            checkpoints.append({"step":i,"exact_s":str(state.time_s),"nnod":check["nnod"],"PrecKey":check["PrecKey"],
                                "DPF":dpf["dpf_version"],"same_temperature_binary64":True,
                                "RTH_SHA256":dpf["RTH_SHA256"],"DB_SHA256":ledger["checkpoint"]["db"]["sha256"]})
    require(len(checkpoints)==4 and diagnostic["hard_error_line_count"]==0 and
            diagnostic["emitted_warnings"]==2*sum(warning_totals.values()),"Raw MAPDL warning categories do not close")
    safety={"job_closeout":job["nature"],"all_exit_codes_zero":True,"licenses_before":raw["licenses"]["before"]["in_use"],
            "licenses_after":raw["licenses"]["after"]["in_use"],"protected_files_sha_equal":len(before["files"]),
            "signed_resource_fault":raw["resource_fault"]}
    plan=structure.assessment(dataset)
    report={"workflow":dataset.metadata,"mesh":native.summary(model),"actual_mapdl_launches":raw["MAPDL_launches"],
            "scientifically_verified_steps":raw["progress"]["scientifically_verified_steps"],"formal_POST":raw["committed_steps"],
            "birth_events":births,"maximum_temperature_K":peak_temp,"maximum_alpha":peak_alpha,
            "maximum_reference_differences":max_ref,"max_native_vs_mapped_HGEN_W_m3":max_hgen_roundtrip,
            "native_cumulative_energy_J":raw["joint_ledger"],
            "checkpoints":checkpoints,"engineering_observations":safety,"diagnostic_classification":diagnostic["status"],
            "warnings_primary_events":warning_totals,"native_warning_record_count":diagnostic["emitted_warnings"],
            "warning_evidence_interpretation":{"inactive_HGEN":"Undefined for inactive cells; native export zero and active HGEN matches the committed source.",
              "shared_SURF152":"Thermal boundary/source elements share RC2; signed face flux, area and heat balance checked per step."},
            "structural_usability":plan}
    project.write_exclusive(project.output_directory(path),report)
    return report
