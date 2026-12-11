"""Interpretable, public-data-fitted decisions at an actual intermediate state."""
from .trajectory_program import planned
from .query_routing import route

ACTIONS={'unsplit':None,'svd-balanced':('svd','balanced','provisional'),
         'lp-walsh':('lp','walsh','provisional'),'lp-structural':('lp','structural','provisional'),
         'lp-derived':('lp','balanced','derived'),'lp-rollback':('lp','balanced','rollback')}
FEATURES=('remaining','factor_entries','walsh_mass','next_bucket','range','sv_ratio')


def measure(s):
    p=s.profile();sv=p['singular_values']
    return dict(remaining=len(s.remaining),factor_entries=p['largest_entries'],walsh_mass=p['higher_order_l1'],
                next_bucket=p['next_max_bucket'],range=p['log_range'],sv_ratio=sv[1]/sv[0] if len(sv)>1 else 0.),p['profile_work']


def apply(s,xy,step):
    if step['below']==step['above']:
        val=None;arm=step['below']
    else:
        vals,cost=measure(s);val=vals[step['feature']]
        arm=step['below'] if val<=step['cut'] else step['above']
        s=s._advance(s.factors,'measure_query_switch',dict(feature=step['feature'],value=val),cost,0)
    chosen=ACTIONS[arm]
    out=planned(s,xy).finish() if chosen is None else route(s,xy,*chosen,step['epsilon'])
    return {**out,'selected_action':arm,'feature_value':val}
