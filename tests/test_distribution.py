"""Check the public example against its dimensions and the generated APDL files."""
from fractions import Fraction as F
import json
from math import isclose, fsum
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ansys_simulation_agent import storage, consent, distribution
from ansys_simulation_agent.portable import WORK
from ansys_simulation_agent.apdl_workbench import project
from ansys_simulation_agent.apdl_workbench_v14 import thermal_publication


def test_confirmation_not_reusable_across_versions():
    req = dict(decision="APPROVE_SINGLE_START", version="one")
    record = dict(format="CFAM_LOCAL_CONFIRMATION_V1", accepted_utc="2026-01-01T00:00:00+00:00",
                  nonce="a"*32, decision=req)
    consent.verify_message(record, req)
    for wrong in (dict(req, version="two"), dict(req, decision="REJECT")):
        try:
            consent.verify_message(record, wrong)
        except ValueError:
            continue
        raise AssertionError("Wrong release accepted")


def test_single_track_decks():
    storage.configure_process_storage()
    assert distribution.program_pins()
    with tempfile.TemporaryDirectory(dir=WORK / "workbench/user_projects") as session:
        config = ROOT / "examples/single_track.apdl.json"
        saved = Path(session) / "copy.apdl.json"
        project.save_project(saved, project.read_project(config))
        assert project.read_project(config) == project.read_project(saved)
        d = Path(session) / "deck"
        thermal_publication.build(saved, d)
        audit(d)


def audit(d):
    inp=json.loads((d/'PROCESS_INPUT.json').read_bytes());plan=json.loads((d/'PLAN.json').read_bytes())
    assert (plan['MAPDL_launches'],plan['SOLVE_calls'])==(0,0)
    assert plan['physical_steps']==65 and plan['nodes']==560 and plan['solid_elements']==324
    assert plan['backend']=={'name':'ANSYS_BATCH_SMP','threads':4}
    assert plan['deck_audit']['verified_steps']==65
    def lines(name):return [s.split(',') for s in (d/'thermal'/(name+'.inp')).read_text().splitlines()]
    deck=lines('model')
    nodes={int(a[1]):tuple(float(x)*1000 for x in a[2:]) for a in deck if a[0]=='N'}
    els={int(a[1]):tuple(map(int,a[2:])) for a in deck if a[0]=='EN'}
    assert len(nodes)==560 and len(els)==324
    assert [list(els[k]) for k in sorted(els)]==inp['process']['connectivity_1_based']
    def box(nds):
     return tuple((round(min(col),9),round(max(col),9)) for col in zip(*(nodes[k] for k in nds)))
    boxes={i:box(e) for i,e in els.items()}
    def correct_t(i):
     x,y,z=boxes[i]
     if z[1]<=.8:return None
     assert 0.8<=z[0]<z[1]<=1.5 and 3<=x[0]<x[1]<=9 and 1.5<=y[0]<y[1]<=3
     return ((F(str(x[0]))+F(str(x[1])))/2-3)*F(2,5)
    birth={i:correct_t(i) for i in els}
    sums=[0.,0.];largest=0;poserr=0;numflux=0;first=[];mid=None;prev=F(0);energy=0
    for n,fr in enumerate(inp["clock"],1):
     t0,t1,ts=map(F,[fr['left_s'],fr['right_s'],fr['source_sample_s']])
     assert n==fr['step'] and prev==t0 and 0<float(t1-t0)<=.05000000001 and abs(float(ts-(t0+t1)/2))<1e-10
     prev=t1
     xx=3+2.5*min(float(ts),2.4);move=ts<F(12,5)
     assert fr['motion']==('deposit' if move else 'cool')
     assert abs(xx-fr['path_mid_m'][0]*1000)<1e-10
     live={k for k,t in birth.items() if t is None or float(t-t0)<=1e-10}
     add={k for k,t in birth.items() if t is not None and abs(float(t-t0))<1e-10}
     assert len(live)==fr['active_count'] and add==set(fr['born'])
     if add:first.append((str(t0),len(add)))
     setup=lines("setup"+fr['tag']); dead=set()
     for a in setup:
      if a[0]=='ESEL' and a[2]=='ELEM':
       assert a[1] in ['S','A']
       if a[1]=='S':dead.clear()
       ii,jj,kk=map(int,a[4:7]);dead.update(range(ii,jj+1,kk))
     assert dead==els.keys()-live and (['EKILL','ALL'] in setup)==bool(dead)
     assert any(a[0]=='TIME' and abs(float(a[1])-float(t1-t0))<1e-12 for a in setup)
     surface={}
     for k in live:
      x,y,z=boxes[k];top=z[1]
      if (x,y) not in surface or surface[(x,y)][0]<top:surface[(x,y)]=(top,k)
     beams=fr['beam_balance'];assert len(beams)==2
     for j,(offset,power) in enumerate([(-2,.02),(3,.01)]):
      b=beams[j]
      assert b['id']==('laser_a','laser_b')[j] and b['P_nominal_W']==(power if move else 0.)
      xyz=b['spot_reference_m']; poserr=max(poserr,*[abs(1000*v-c) for v,c in zip(xyz,[xx+offset,2.25,1.5])])
      sums[j]+=b['P_FE_applied_total_W']*float(t1-t0)
      assert abs(sums[j]-b['P_mapped_cumulative_J'])<1e-12
     if n==31:mid=(ts,xx,[[round(v*1000,6) for v in b['center_intercept_m']] for b in beams])
     face={}; loads={};applied=[]
     for a in lines("film"+fr['tag']):
      if a[0]=='EN':face[a[1]]=box(list(map(int,a[2:])))
      if a[0]=='SFE' and a[3]=='HFLUX':
       x,y,z=face[a[1]];zz,k=surface[(x,y)]
       assert z[0]==z[1]==zz and k not in loads and float(a[5])>0 and k in live
       loads[k]=float(a[5]);applied.append(loads[k]*(x[1]-x[0])*(y[1]-y[0])*1e-6)
     assert all(f==6 and k in loads and isclose(loads[k],q,rel_tol=1e-12) for k,f,q in fr['laser'])
     assert len(fr['laser'])==len(applied)
     if not move:assert not loads
     largest=max(largest,abs(fsum(applied)-fsum(b['P_FE_applied_total_W'] for b in beams)))
     energy+=fsum(applied)*float(t1-t0);numflux+=len(loads)
    assert prev==3 and len(first)==12 and sum(m for _,m in first)==72
    assert largest<1e-12 and poserr<1e-10 and abs(energy-sum(sums))<1e-12
    print('clock+loads OK. position max error mm',poserr,'peak absolute power difference W',largest,'faces',numflux)
    print('births (s, cells)',first,'TOTAL s',prev,'sample (t, nozzle x, intercept XYZ mm)',mid)
    print('SFE energy J',energy,'by source J',sums,'live',len(live),'steps',len(inp['clock']))
