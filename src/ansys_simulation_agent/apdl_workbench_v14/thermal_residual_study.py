"""Reconstruct and qualify the native nonlinear heat-flow stopping accuracy."""

from contextlib import closing
from fractions import Fraction
import json
import math
from pathlib import Path
import re

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu

from ansys_simulation_agent.apdl_bpr_r2.reader import protected_input
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file
from ansys_simulation_agent.apdl_platform_phase4 import checkpoint
from ansys_simulation_agent.apdl_platform_phase4.engine import ThermalTrial
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.evidence import read_handle
from ansys_simulation_agent.apdl_platform_smp.surface_run import vector
from ansys_simulation_agent.apdl_workbench import project

from . import native_data, reference, surf152_reference, thermal_dyadic


HEAT_NORM_W = 1e-8
NATIVE_ITERATION_LIMIT = 15
REPORT = "NATIVE_HEAT_RESIDUAL_REVIEW.json"


class Increment:
    """Independent backward-Euler solve with an explicit L2 heat residual."""

    def __init__(self, heat, frame, seed, hgen):
        self.heat, self.frame, self.seed = heat, frame, seed
        self.dt = float(frame.right_s-frame.left_s)
        heat._update(frame)
        book = heat.face_book
        ids = np.fromiter((book.index[k] for k in frame.heat), dtype=np.intp, count=len(frame.heat))
        power = np.fromiter(frame.heat.values(), dtype=float, count=len(ids)) * book.areas[ids]
        self.laser = math.fsum(power)
        laser_load = np.bincount(book.nodes[ids].ravel(), np.repeat(power/4,4), minlength=heat.n)
        reaction_load = np.bincount(heat.mesh.connectivity.ravel(), np.repeat(hgen*heat.mesh.volume_m3/8,8),
                                    minlength=heat.n)
        self.q = laser_load+reaction_load
        ids = heat.radiation_faces_for(frame)
        self.rad_nodes, self.rad_areas = book.nodes[ids], book.areas[ids]
        self.environment = heat.radiation.environment_K

    def equation(self, temperature):
        heat = self.heat
        capacity, stiffness = heat._matrix_terms(self.frame,temperature)
        weights = surf152_reference.film_diagonal(heat.radiation,temperature[self.rad_nodes],self.rad_areas)
        rad = np.bincount(self.rad_nodes.ravel(), weights.ravel(), minlength=heat.n)
        data = self.dt*stiffness
        data[heat.diagonal] += capacity+self.dt*(heat.film_load+rad)
        matrix = csr_matrix((data,heat.columns,heat.indptr),shape=(heat.n,heat.n))
        rhs = capacity*(self.seed-heat.ambient)+self.dt*(self.q+heat.bath_load+rad*(self.environment-heat.ambient))
        return matrix,rhs,rad

    def residual(self, temperature, equation):
        matrix,rhs,_ = equation
        return float(np.linalg.norm(matrix@(temperature-self.heat.ambient)-rhs)/self.dt)

    def update(self, equation):
        matrix,rhs,_ = equation
        return self.heat.ambient+splu(matrix.tocsc(),permc_spec="MMD_AT_PLUS_A").solve(rhs)

    def converge(self):
        equation = self.equation(self.seed)
        for iteration in range(1,NATIVE_ITERATION_LIMIT+1):
            temp = self.update(equation)
            equation = self.equation(temp)
            residual = self.residual(temp,equation)
            if residual <= HEAT_NORM_W:
                return temp, residual, iteration, equation[2]
        raise ValueError(f"离线第 {self.frame.index} 步未达到 {HEAT_NORM_W:g} W 节点热流残差")


def native_window(candidate, evidence, index):
    smp.configure()
    from windows_path_guard import RootLease

    root,location,index,release_sha,pins,receipt,work = native_data.authenticated_run(candidate,evidence,index)
    meta = thermal_dyadic.verify(root)
    require(receipt["status"]=="FAIL_OR_BLOCKED" and receipt["SOLVE_calls"]==4
            and receipt["committed_steps"]==3 and receipt["resource_fault"] is None
            and receipt["progress"]["native_exported_step_numbers"]==[1,2,3,4]
            and "Temperature differs from the like-discretized reference" in receipt["failures"]["run"]["detail"],
            "热残差回放需要第 4 步温度阻断的原生证据")
    case,coupler = thermal_dyadic.load_model(root,meta)
    metrics,files = [],{}
    with closing(RootLease(work)) as lease, reference.locked(root,meta) as exact:
        def read(name):
            path = work / name
            with protected_input(lease,path,128<<20) as (handle,info):
                raw,pin = read_handle(lease.api,handle,info.size,retain_bytes=True)
            require(pins.get(str(path),pin)==pin, f"首窗原生证据身份不符 {name}")
            files[name] = {"sha256":pin,"in_original_index":str(path) in pins}
            return raw

        log = read("batch2a.out")
        pattern = rb"HT FLOW CONVERGENCE VALUE=\s*([0-9.E+-]+)\s+CRITERION=\s*([0-9.E+-]+)\s+<<< CONVERGED"
        log_norms = [(float(a),float(b)) for a,b in re.findall(pattern,log)]
        iterations = [int(n) for n in re.findall(rb"SOLUTION CONVERGED AFTER EQUILIBRIUM ITERATION\s+(\d+)",log)]
        require(len(log_norms)==4 and iterations==[1,1,1,1],"四步原生收敛迭代记录不完整")
        for step,(reported,criterion) in enumerate(log_norms,1):
            frame = case.interval(step)
            tag = case.tag(step)
            seed_deck = read(f"seed{tag}.inp").decode("ascii").splitlines()
            require(len(seed_deck)==case.mesh.node_count and
                    all(line.startswith(f"IC,{node},TEMP,") for node,line in enumerate(seed_deck,1)),
                    "原生初值命令未按签名节点排序")
            seed = np.array([float(line.split(",")[-1]) for line in seed_deck])
            temp = vector(read(f"t{tag}.txt"),case.mesh.node_count)
            hgen = vector(read(f"nhgen{tag}.txt"),len(case.conn))
            volume = vector(read(f"nvol{tag}.txt"),len(case.conn))
            live = vector(read(f"live{tag}.txt"),len(case.conn))
            require(np.array_equal(live,np.where(frame.active,1.,-1.))
                    and np.allclose(volume,case.definition.volume_m3,rtol=1e-9,atol=0.),
                    "原生活动单元或体积不符")
            if step<=3:
                ledger = json.loads(read(f"dual{tag}.json"))
                coord = ledger["checkpoint"]["readback"]["coordinate_readback"]
                require(coord["adjacent_binary64_components"]==0 and coord["max_abs_difference_m"]==0.,
                        "修订候选未取得逐位坐标一致证据")
            increment = Increment(case.physics,frame,seed,hgen)
            nodes = np.unique(case.definition.connectivity[frame.active])
            found = increment.residual(temp,increment.equation(temp))
            one = increment.update(increment.equation(seed))
            close = increment.converge()
            max_one = float(np.max(np.abs(one[nodes]-temp[nodes])))
            # The native log prints the residual to four significant figures.
            require(math.isclose(found,reported,rel_tol=4e-4,abs_tol=0.)
                    and max_one<2e-6,"一次迭代与原生温度或热流残差未对上")
            local = case.physics.prepare(frame,seed,seed)(hgen).temperature_K
            metrics.append({
                "physical_step":step,"physical_time_s":str(frame.right_s),
                "committed":step<=receipt["committed_steps"],"native_iterations":iterations[step-1],
                "native_active_peak_T_K":float(temp[nodes].max()),"active_solids":int(frame.active.sum()),
                "born_solids":int(frame.born.sum()),"native_HGEN_J":float(volume@hgen*increment.dt),
                "native_heat_residual_W":reported,"native_default_criterion_W":criterion,
                "reconstructed_heat_residual_W":found,"one_update_vs_native_max_K":max_one,
                "original_local_difference_K":float(np.max(np.abs(local[nodes]-temp[nodes]))),
                "original_history_difference_K":float(np.max(np.abs(exact["temperature_K"][step-1,nodes]-temp[nodes]))),
                "tight_offline_iterations":close[2],"tight_offline_residual_W":close[1],
                "tight_vs_independent_local_solution_max_K":float(np.max(np.abs(close[0][nodes]-local[nodes]))),
            })
    return root,meta,case,coupler,{
        "original_native": {"release_sha256":release_sha,"evidence":str(location),"index_sha256":index,
            "receipt_sha256":pins[str(location/"BATCH_NATIVE_RECEIPT.json")],"SOLVE":receipt["SOLVE_calls"],
            "POST":receipt["committed_steps"],"native_status":receipt["status"]},
        "native_files":files,"native_replay":metrics,
    }


def full_history(root, meta, case, coupler):
    physics = case.physics
    require(coupler.policy.scheme=="explicit","热残差筛查需要已签名的一步一解显式固化反馈")
    contract = case.contract(coupler,meta["model"]["payload_sha256"],meta["code"])
    state = coupler.initial(np.full(physics.n,case.start_temperature),checkpoint.identity(contract))
    limits = meta["science_limits"]
    aggregate = {"max_heat_residual_W":0., "max_active_temperature_history_difference_K":0.,
                 "max_active_alpha_history_difference":0., "max_energy_gate_fraction":0.,
                 "resolved_feedback_signal_K":0., "total_matrix_solves":0}
    counts = {}
    with reference.locked(root,meta) as exact:
        for step in range(1,case.steps+1):
            frame = case.interval(step)
            seed = physics.seed(state.temperature_K,state.active,frame)
            prepared = coupler.prepare(state,frame.right_s,seed,frame.active)
            chemical = coupler.chemistry(prepared,prepared.seed_K)
            hgen = chemical.hgen_W_m3
            equation = Increment(physics,frame,seed,hgen)
            temperature, residual, iterations, rad = equation.converge()
            case.require_temperature_domain(temperature,frame.active)
            rise = temperature-physics.ambient
            convection = float(physics.film_load@rise-physics.bath_load.sum())*equation.dt
            radiation = float(rad@(temperature-case.radiation.environment_K))*equation.dt
            loss = convection+radiation
            birth,stored = physics.energy(frame,state.temperature_K,seed,temperature)
            native_like = ThermalTrial(step,frame.right_s,temperature,hgen,case.definition.volume_m3,
                equation.laser*equation.dt,birth,loss,stored,"OFFLINE_TIGHT_HEAT_RESIDUAL_SCREEN")
            accepted = coupler.finish(prepared,native_like,chemical,hgen)
            state = accepted.state
            nodes = np.unique(case.definition.connectivity[frame.active])
            reactive = frame.active & coupler.reactive
            history_delta = float(np.max(np.abs(temperature[nodes]-exact["temperature_K"][step-1,nodes])))
            alpha = float(np.max(np.abs(state.alpha[reactive]-exact["alpha"][step-1,reactive]),initial=0.))
            signal = float(np.max(np.abs(temperature[nodes]-exact["zero_temperature_K"][step-1,nodes])))
            discrete = physics.time_discrete_storage_J(frame,seed,temperature)
            applied = equation.dt*float(case.definition.volume_m3@hgen)
            input_J = native_like.laser_J
            ratio_physical = abs(state.ledger.residual_J)/(limits["energy_abs_floor_J"]+
                            limits["cumulative_enthalpy_relative"]*case.energy_scale(state.ledger))
            ratio_discrete = abs(input_J+applied-loss-discrete)/(limits["energy_abs_floor_J"]+
                            limits["cumulative_enthalpy_relative"]*(input_J+applied+abs(loss)+abs(discrete)))
            ratio = max(ratio_physical,ratio_discrete)
            # Use only half of the existing temperature and chemistry error budgets in this screen.
            require(history_delta<=.5*limits["global_active_temperature_abs_K"]
                    and alpha<=.5*limits["global_active_alpha_abs"] and ratio<=1.,
                    f"第 {step} 步的收敛修订离线筛查超过预留误差预算")
            aggregate["max_heat_residual_W"] = max(aggregate["max_heat_residual_W"],residual)
            aggregate["max_active_temperature_history_difference_K"] = max(
                aggregate["max_active_temperature_history_difference_K"],history_delta)
            aggregate["max_active_alpha_history_difference"] = max(aggregate["max_active_alpha_history_difference"],alpha)
            aggregate["max_energy_gate_fraction"] = max(aggregate["max_energy_gate_fraction"],ratio)
            aggregate["resolved_feedback_signal_K"] = max(aggregate["resolved_feedback_signal_K"],signal)
            aggregate["total_matrix_solves"] += iterations
            counts[str(iterations)] = counts.get(str(iterations),0)+1
            if step % 128 == 0 or step == case.steps:
                print(f"{step}/{case.steps} 步离线热残差核验完成",flush=True)
    return aggregate | {"steps":case.steps,"terminal_s":str(Fraction(state.time_s)),
                        "iteration_histogram":counts,"native_result":False}


def run(candidate, evidence, index, output):
    root,meta,case,coupler,findings = native_window(candidate,evidence,index)
    findings |= {"status":"OFFLINE_RESIDUAL_QUALIFICATION_COMPLETE","heat_l2_residual_W":HEAT_NORM_W,
                 "native_input_changed":False,"scientific_limits":meta["science_limits"],
                 "study_source_sha256":sha_file(__file__),"screen":full_history(root,meta,case,coupler)}
    project.write_exclusive(Path(output),findings)
    return findings
