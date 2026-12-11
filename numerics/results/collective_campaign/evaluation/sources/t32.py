import time
import numpy as np
import parent_t20 as physical
import parent_t24 as gauge_peer


def _geometry(policy):
    r, c = policy.get('row_cuts'), policy.get('col_cuts')
    if (r is None) != (c is None):
        raise ValueError('row_cuts and col_cuts must be supplied together')
    return {'row_cuts': r, 'col_cuts': c} if r is not None else {}


def _timed(trace, route, fn, **fields):
    rec = {'route': route, **fields}
    trace.append(rec)
    start = time.process_time()
    try:
        x = fn()
        rec['status'] = 'ok'
        return x
    except Exception as exc:
        rec['status'] = 'failed'
        rec['error'] = (type(exc).__name__ + ': ' + str(exc))[:300]
        raise
    finally:
        rec['cpu_s'] = float(time.process_time() - start)


def _cut_result(H, V, h, geometry, col, rank):
    obj = physical._cut(H, V, h, geometry, col, rank)
    if isinstance(obj, (tuple, list)):
        candidates = [x for x in obj if hasattr(x, 'solve')]
        if len(candidates) != 1:
            raise ValueError('cannot identify cut object')
        obj = candidates[0]
    result = obj.solve()
    if not isinstance(result, dict):
        raise ValueError('cut.solve did not return a dictionary')
    F, I = float(result['F']), float(result['I'])
    if not np.isfinite(F) or not np.isfinite(I) or I < -1e-8:
        raise ValueError('nonfinite or negative cut estimate')
    return result


def _physical_local(H, V, h, policy):
    geometry = _geometry(policy)
    pairs = policy.get('pairs', [])
    if geometry:
        import marginals
        out = marginals.marginals((H, V, h, geometry), pairs)
    else:
        import infer
        out = infer.infer(dict(H=H, V=V, h=h, geometry=geometry,
                               method='physical', task='marginals', pairs=pairs))
        if 'local' in out and isinstance(out['local'], dict):
            out = out['local']
    out = dict(out)
    longer = out.get('longer', [])
    if isinstance(longer, dict):
        longer = [{'i': list(i), 'j': list(j), 'probabilities': p}
                  for (i, j), p in longer.items()]
    out['longer'] = longer
    for key in ('singleton', 'horizontal', 'vertical'):
        if key not in out:
            raise ValueError('physical marginal result missing ' + key)
    return {k: out[k] for k in ('singleton', 'horizontal', 'vertical', 'longer')}


def _gauged(H, V, h):
    rng = np.random.default_rng(1729)
    g = rng.choice(np.array([-1.0, 1.0]), size=h.shape)
    return H * g[:, :-1] * g[:, 1:], V * g[:-1, :] * g[1:, :], h * g


def _choose(H, V, h, geometry, col, policy, trace):
    mode = policy.get('information_method', 'exact')
    def run(rank, a=H, b=V, c=h, label=None):
        return _timed(trace, label or ('exact' if rank is None else 'rank%d' % rank),
                      lambda: _cut_result(a, b, c, geometry, col, rank), rank=rank)
    if mode == 'exact':
        return run(None)
    if mode in ('rank2', 'rank8'):
        return run(2 if mode == 'rank2' else 8)
    if mode == 'ladder':
        a = run(2)
        b = run(4)
        if abs(float(a['I']) - float(b['I'])) <= 0.001:
            trace.append({'route': 'decision', 'choice': 'rank2', 'rule': 'abs(I2-I4)<=0.001', 'status': 'ok', 'cpu_s': 0.0})
            return a
        c = run(8)
        if abs(float(b['I']) - float(c['I'])) <= 0.001:
            chosen, name = b, 'rank4'
        else:
            chosen, name = c, 'rank8'
        trace.append({'route': 'decision', 'choice': name, 'rule': 'fixed consecutive-rank gap 0.001', 'status': 'ok', 'cpu_s': 0.0})
        return chosen
    if mode == 'gauge_gap':
        a = run(2)
        Hg, Vg, hg = _gauged(H, V, h)
        b = run(2, Hg, Vg, hg, 'rank2_gauge')
        if abs(float(a['I']) - float(b['I'])) <= 0.001:
            chosen, name = a, 'rank2'
        else:
            chosen, name = run(8), 'rank8'
        trace.append({'route': 'decision', 'choice': name, 'rule': 'fixed gauge gap 0.001', 'status': 'ok', 'cpu_s': 0.0})
        return chosen
    raise ValueError('unknown information_method')


def _probe(H, V, h, policy):
    geometry = _geometry(policy)
    col = int(policy.get('cut_column', h.shape[1] // 2))
    trace = []
    values = {}
    def attempt(name, fn):
        try:
            values[name] = _timed(trace, name, fn)
        except Exception:
            values[name] = None
    for rank in (2, 4, 8):
        attempt('rank%d' % rank, lambda rank=rank: _cut_result(H, V, h, geometry, col, rank))
    Hg, Vg, hg = _gauged(H, V, h)
    attempt('rank2_gauge', lambda: _cut_result(Hg, Vg, hg, geometry, col, 2))
    # Record the actual peer trace: the flags are requested, not assumed to be honored.
    peer_policy = dict(policy, information_method='gauge_gap', mode='gauge_gap', strategy='gauge_gap')
    attempt('peer_t24_requested_gauge_gap', lambda: gauge_peer.solve(H, V, h, 'MI', peer_policy))
    attempt('physical_local', lambda: _physical_local(H, V, h, policy))
    # Reference is deliberately evaluated after all candidate calculations.
    attempt('exact_control', lambda: _cut_result(H, V, h, geometry, col, None))
    times = {r['route']: r['cpu_s'] for r in trace}
    result = {'trace': trace, 'threshold_nats': 0.001,
              'decision_rule': 'frozen before control; no reference is used',
              'physical_local_status': 'ok' if values['physical_local'] is not None else 'failed'}
    exact = values['exact_control']
    control_I = None if exact is None else float(exact['I'])
    result['control_I'] = control_I
    for name in ('rank2', 'rank4', 'rank8', 'rank2_gauge'):
        v = values[name]
        if v is None:
            result[name] = None
            continue
        entry = {'I': float(v['I']), 'F': float(v['F']), 'cpu_s': times[name]}
        if control_I is not None:
            entry['abs_I_error'] = abs(float(v['I']) - control_I)
            entry['abs_F_error'] = abs(float(v['F']) - float(exact['F']))
            # Report raw cut-output differences without asserting their physical meaning.
            for key in ('m', 'n', 'q'):
                try:
                    a, b = np.asarray(v[key], dtype=float), np.asarray(exact[key], dtype=float)
                    if a.shape == b.shape and a.size:
                        entry['max_abs_%s_difference' % key] = float(np.max(np.abs(a-b)))
                except (KeyError, ValueError, TypeError):
                    pass
        result[name] = entry
    def selection(name, names, choice):
        cost = sum(times.get(n, 0.0) for n in names)
        entry = {'choice': choice, 'decision_cpu_s': cost, 'attempts': names}
        if values.get('physical_local') is not None:
            entry['joint_cpu_s_including_local'] = cost + times['physical_local']
        if choice is not None and values.get(choice) is not None:
            entry['I'] = float(values[choice]['I'])
            if control_I is not None:
                entry['abs_I_error'] = abs(entry['I'] - control_I)
        result[name] = entry
    for name in ('rank2', 'rank8'):
        selection('static_' + name, [name], name if values[name] is not None else None)
    a, b, c, g = (values[k] for k in ('rank2', 'rank4', 'rank8', 'rank2_gauge'))
    ladder_names = ['rank2', 'rank4']
    choice = None
    if a is not None and b is not None:
        if abs(float(a['I']) - float(b['I'])) <= 0.001:
            choice = 'rank2'
        else:
            ladder_names.append('rank8')
            if c is not None:
                choice = 'rank4' if abs(float(b['I']) - float(c['I'])) <= 0.001 else 'rank8'
    selection('ladder', ladder_names, choice)
    gauge_names = ['rank2', 'rank2_gauge']
    choice = None
    if a is not None and g is not None:
        if abs(float(a['I']) - float(g['I'])) <= 0.001:
            choice = 'rank2'
        else:
            gauge_names.append('rank8')
            if c is not None:
                choice = 'rank8'
    selection('fixed_gauge_gap', gauge_names, choice)
    p = values['peer_t24_requested_gauge_gap']
    if isinstance(p, dict):
        entry = {'cpu_s': times['peer_t24_requested_gauge_gap'], 'trace': p.get('trace', []),
                 'warning': 'Inspect peer trace to verify requested gauge-gap policy was actually selected.'}
        if 'I' in p:
            entry['I'] = float(p['I'])
            if control_I is not None:
                entry['abs_I_error'] = abs(entry['I'] - control_I)
        if values['physical_local'] is not None:
            entry['joint_cpu_s_including_local'] = entry['cpu_s'] + times['physical_local']
        result['peer_t24'] = entry
    else:
        result['peer_t24'] = None
    return result


def solve(H, V, h, task, policy):
    H, V, h = (np.asarray(x, dtype=float) for x in (H, V, h))
    policy = {} if policy is None else dict(policy)
    if h.ndim != 2 or H.shape != (h.shape[0], h.shape[1]-1) or V.shape != (h.shape[0]-1, h.shape[1]):
        raise ValueError('inconsistent Ising array shapes')
    if not all(np.all(np.isfinite(x)) for x in (H, V, h)):
        raise ValueError('nonfinite input')
    if task == 'probe':
        return _probe(H, V, h, policy)
    if task not in ('MI', 'scalar', 'local', 'joint'):
        raise ValueError('unknown task')
    trace = []
    if task == 'local':
        out = _timed(trace, 'physical_local', lambda: _physical_local(H, V, h, policy))
        out['trace'] = trace
        return out
    geom = _geometry(policy)
    col = int(policy.get('cut_column', h.shape[1] // 2))
    if col <= 0 or col >= h.shape[1]:
        raise ValueError('cut_column must be an interior column')
    try:
        cut = _choose(H, V, h, geom, col, policy, trace)
        out = {'trace': trace}
        if task in ('MI', 'joint'):
            out['I'] = max(0.0, float(cut['I']))
        if task in ('scalar', 'joint'):
            out['F'] = float(cut['F'])
        if task == 'joint':
            out.update(_timed(trace, 'physical_local', lambda: _physical_local(H, V, h, policy)))
        return out
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(str(exc)) from exc
