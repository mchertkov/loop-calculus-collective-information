"""Audited scientific workflow with process-isolated advisory roles.

All scientific tools are executed in the trusted orchestrator, not the role
worker. Every role event has a separate subprocess, explicit input, and
message output. Real-LLM replacement is in agents_llm.py; not run by default.
"""
import os,sys,json,subprocess,time
from dataclasses import dataclass,asdict
import numpy as np
from .model import Ising
from .solvers import ModularExact,generic_variable_elimination,bp,special_case_checks
from .planar import planar_logz_kw
from .minibucket import mini_bucket_interval

@dataclass
class Query:
    name:str='logz_task'
    query:str='logz'
    eps_logz:float=1e-6
    certify:bool=True
    expected_reuse_count:int=1
    task_id:str=''

class TeamController:
    def __init__(self,engine=None):
        self.engine=engine or ModularExact()
    def run(self,model: Ising,task:Query,policy='process_team',include_scout=True):
        t0=time.perf_counter();events=[]
        checks=special_case_checks(model)
        cache_found,cache_total=self.engine.cache_coverage(model)
        features={'cache_reuse_blocks':cache_found,'n':model.n,'zero_field':checks['zero_field'],
                  'planar':checks['planar'],'modular':model.block_id is not None,
                  'has_field':not checks['zero_field'],
                  'cache_ready':(cache_total>0 and cache_found==cache_total),
                  'interfaces':len(model.interface or [])}
        def step(role,payload):
            cmd=[sys.executable,'-m','acadi.roles_process']
            obj={'role':role,'task':asdict(task),'features':features,**payload}
            env=os.environ.copy()
            # Child inherits package path via editable install or caller PYTHONPATH.
            out=subprocess.run(cmd,input=json.dumps(obj),text=True,capture_output=True,
                               timeout=15,env=env,check=True)
            ret=json.loads(out.stdout)
            events.append({'event_id':len(events)+1,'kind':'role_message',
                           'role':role,'worker_pid':ret['pid'],'input':obj,
                           'output':ret['output']})
            return ret['output']
        if policy=='process_team':
            s=step('structure_explorer',{})
            a=step('amortization_strategist',{})
            choice=step('method_designer',{'incoming_messages':[s,a]})['proposal']
            chk=step('tester',{'candidate':choice})
            if not chk['accept']:choice='variable_elimination'
        elif policy=='single_controller':
            if task.query in ('marginals','joint','samples') and features['modular']:choice='cutset'
            elif features['zero_field'] and features['planar'] and task.query=='logz':choice='kac_ward'
            elif task.query=='logz' and features['modular'] and features['cache_ready']:choice='cutset'
            else:choice='variable_elimination'
        elif policy=='bound_then_exact':
            if task.query!='logz':raise ValueError('bound_then_exact only supports logZ')
            choice='mini_bucket_bound'
        elif policy in ('variable_elimination','cutset','kac_ward','mini_bucket_bound','loopy_bp'):
            choice=policy
        else:raise ValueError(policy)
        if include_scout and choice in ('variable_elimination','cutset') and task.query=='logz' and features['modular']:
            # Structural bound is cheap relative to enumerating entire model; we count its runtime.
            st=time.perf_counter()
            low,hi=self.engine.structural_logz_bound(model)
            events.append({'event_id':len(events)+1,'kind':'tool_result','tool':'interface_bound',
                           'elapsed':time.perf_counter()-st,'lower':low,'upper':hi})
            if (hi-low)*.5<=task.eps_logz:
                choice='interface_bound'
        if choice=='kac_ward':res=planar_logz_kw(model)
        elif choice=='variable_elimination':res=generic_variable_elimination(model)
        elif choice=='cutset':res=self.engine.solve(model,compute_means=task.query in ('marginals','joint'),
                                                    nsamples=2 if task.query in ('samples','joint') else 0)
        elif choice=='loopy_bp':res=bp(model)
        elif choice=='mini_bucket_bound':
            b=mini_bucket_interval(model,i_bound=3)
            res=type('Res',(),dict(logz=.5*(b['lower']+b['upper']),elapsed=b['elapsed'],details=b,means=None,status='bound_float64',method='mini_bucket_bound'))()
        elif choice=='interface_bound':
            res=type('Res',(),dict(logz=.5*(low+hi),elapsed=0,details={'lower':low,'upper':hi},means=None,status='bound_float64',method='interface_bound'))()
        else:raise RuntimeError(choice)
        events.append({'event_id':len(events)+1,'kind':'tool_result','tool':choice,
                       'status':res.status,'elapsed':res.elapsed,'details':res.details})
        if policy=='bound_then_exact' and (res.details['upper']-res.details['lower'])/2>task.eps_logz:
            prior_bound=res.details
            exact=generic_variable_elimination(model)
            events.append({'event_id':len(events)+1,'kind':'fallback_exact',
                           'tool':'variable_elimination','elapsed':exact.elapsed,
                           'reason':'mini-bucket interval not tight enough'})
            choice='variable_elimination';res=exact
            res.details['fallback_from_mini_bucket']=prior_bound

        if policy=='process_team':
            ver=step('verifier',{'candidate':'mini_bucket_bound' if choice=='interface_bound' else choice})
            accepted=ver['accept']
        else: accepted=choice!='loopy_bp'
        if choice in ('mini_bucket_bound','interface_bound'):
            interval=[res.details['lower'],res.details['upper']]
            meets=(interval[1]-interval[0])/2 <=task.eps_logz
        elif choice=='loopy_bp': interval=None;meets=False
        else:interval=[res.logz,res.logz];meets=True
        return {'task':asdict(task),'policy':policy,'method':choice,'logz_estimate':res.logz,
                'interval':interval,'algebraic_accuracy_target_met':bool(meets and accepted),
                'numerics_note':'float64, not outward-rounded arithmetic; exact formula claims refer to real arithmetic',
                'runtime_total':time.perf_counter()-t0,'runtime_solver':res.elapsed,
                'means':res.means.tolist() if res.means is not None else None,
                'events':events,'structure':features,'details':res.details}
