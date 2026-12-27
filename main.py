"""JINGO and FGES-JINGO. Run python main.py --help for benchmark selection."""
import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import json
from dataclasses import dataclass
from itertools import combinations, product
import numpy as np
from scipy.optimize import minimize
from benchmarks import _cv_from, get_problem, F17_KEYS, RC_KEYS


PARAMETERS = {
    'H': 6,
    'allocation_lr': 0.12,
    'alpha_max': 0.5,
    'alpha_min': 0.1,
    'arc_rate': 2.0,
    'beta_max': 0.8,
    'beta_min': 0.2,
    'c_eps': 25.0,
    'chi_max': 2.0,
    'chi_min': 0.2,
    'eps_q': 0.7,
    'kappa': 0.6,
    'lam_eps': 1.0,
    'local_alt_period': 3,
    'local_budget': 0.3,
    'local_fraction': 0.025,
    'local_period': 0.02,
    'local_rescue_budget': 0.45,
    'local_rescue_tau': 0.6,
    'local_start': 0.07,
    'p': 0.15,
    'stall_window': 0.04,
    'phase1_end': 0.1,
    'phase1_feedback': 0.35,
    'phase1_start': 0.4,
    'projection_budget': 0.06,
    'projection_max_step': 0.3,
    'projection_period': 0.004,
    'projection_start': 0.2,
    'projection_steps': 5,
    'refresh_fraction': 0.25,
    'refresh_window': 0.06,
    'rho0': 2.0,
    'tau_deb': 0.95,
    'theta': 0.15,
    'zeta_max': 0.98,
    'zeta_min': 0.85,
}


def lhs(n, d, lb, ub, rng):
    """Latin-hypercube initialisation (one point per stratum in every dimension)."""
    u = (np.arange(n)[:, None] + rng.random((n, d))) / float(n)
    for j in range(d):
        rng.shuffle(u[:, j])
    return lb + (ub - lb) * u


def repair_mid(U, P, lb, ub):
    """Move an out-of-bounds coordinate to the midpoint of the parent and bound."""
    U = np.where(U < lb, (P + lb) / 2.0, U)
    return np.where(U > ub, (P + ub) / 2.0, U)


def repair_rand(U, lb, ub, rng):
    """Random re-initialisation of the offending variables inside the bounds."""
    bad = (U < lb) | (U > ub)
    return np.where(bad, lb + (ub - lb) * rng.random(U.shape), U)


def cauchy_f(mu, rng, n):
    """F_i ~ Cauchy(mu_F, 0.1), resampled while <= 0 and truncated to 1  ->  F_i in (0, 1]."""
    F = mu + 0.1 * rng.standard_cauchy(n)
    for _ in range(25):
        bad = ~(F > 0)
        if not bad.any():
            break
        F[bad] = mu[bad] + 0.1 * rng.standard_cauchy(int(bad.sum()))
    F = np.where(F > 0, F, 0.5)
    return np.minimum(F, 1.0)


def sort_keys(f, cv, mode, eps):
    """Lexicographic key (k1, k2, k3); smaller is better.
       obj : unconstrained                    (0, 0, f)
       deb : strict Deb's feasibility rules   (cv>0, cv, f)
       eps : eps-level comparison             (cv>eps, cv, f)      (Takahama & Sakai)
       cv  : CV-first comparison              (0, cv, f)
    """
    if mode == "obj":
        return np.zeros(f.size), np.zeros(f.size), f
    if mode == "cv":
        return np.zeros(f.size), cv, f
    feas = cv <= eps
    return (~feas).astype(float), np.where(feas, 0.0, cv), np.where(feas, f, 0.0)


def lex_less(a, b):
    """a < b lexicographically for tuples of equal-shape arrays."""
    k1a, k2a, k3a = a
    k1b, k2b, k3b = b
    return (k1a < k1b) | ((k1a == k1b) & ((k2a < k2b) | ((k2a == k2b) & (k3a < k3b))))


def better(fn, cvn, fo, cvo, mode, eps):
    """True where the new point (fn, cvn) beats the old point (fo, cvo)."""
    return lex_less(sort_keys(fn, cvn, mode, eps), sort_keys(fo, cvo, mode, eps))


def ranked(f, cv, mode, eps):
    k1, k2, k3 = sort_keys(f, cv, mode, eps)
    return np.lexsort((k3, k2, k1))


def rand_excl(rng, n, hi, excl):
    """n uniform integers in [0, hi) that are different from excl[i] (requires hi >= 2)."""
    out = rng.integers(hi - 1, size=n)
    return out + (out >= excl)


def distinct_pool(rng, n, hi, e1, e2, tries=12):
    """n uniform integers in [0, hi) different from e1 and e2."""
    out = rng.integers(hi, size=n)
    for _ in range(tries):
        bad = (out == e1) | (out == e2)
        if not bad.any():
            return out
        out[bad] = rng.integers(hi, size=int(bad.sum()))
    out = np.where(out == e1, (e1 + 1) % hi, out)
    return np.where(out == e2, (e2 + 1) % hi, out)




class BudgetExhausted(Exception):
    pass


@dataclass
class LocalResult:
    x: np.ndarray
    f: float
    cv: float
    evaluations: int


def refine_point(problem, start, max_evals, mode, precise=True):
    """Use CV minimization or constrained objective refinement from a search point."""
    lb,ub=problem.lb,problem.ub
    width=ub-lb
    d=problem.dim
    n=0
    best=None
    near=None
    work_limit=max_evals-32 if precise and max_evals>=128 else max_evals
    zcache=None
    ycache=None
    jcache=None
    bounds=[(0.0,1.0)]*d

    def evaluate(z):
        nonlocal n,best,near
        z=np.clip(np.atleast_2d(z),0.0,1.0)
        if n+len(z)>work_limit:
            raise BudgetExhausted
        x=lb+z*width
        f,g,h=problem.evaluate_components(x)
        cv=_cv_from(g,h,len(x))
        n+=len(x)
        k=np.lexsort((f,cv))[0]
        candidate=(float(cv[k]),float(f[k]),x[k].copy())
        if best is None or candidate[:2]<best[:2]:
            best=candidate
        if precise:
            close=np.flatnonzero((cv>0)&(cv<=1e-2))
            if len(close):
                q=close[np.argmin(f[close])]
                trial=(float(f[q]),float(cv[q]),x[q].copy())
                if near is None or trial[:2]<near[:2]:
                    near=trial
        g=g if g is not None else np.empty((len(x),0))
        h=h if h is not None else np.empty((len(x),0))
        return np.column_stack((f,g,h)),g.shape[1],h.shape[1]

    def value(z):
        nonlocal zcache,ycache,jcache
        z=np.clip(z,0.0,1.0)
        if zcache is None or not np.array_equal(z,zcache):
            y,_,_=evaluate(z)
            zcache=z.copy()
            ycache=y[0]
            jcache=None
        return ycache

    def derivative(z):
        nonlocal jcache
        z=np.clip(z,0.0,1.0)
        base=value(z)
        if jcache is None:
            # Finite differences in normalized coordinates, with an inward step
            # at a bound. Every point is independently evaluated and counted.
            size=2e-7
            if precise:
                size=2e-9 if mode in ('feasibility','raw_cv') and np.max(np.abs(base[1:]),initial=0.)<1. else 2e-8
            step=np.where(z<1-size,size,-size)
            zz=np.repeat(z[None,:],d,axis=0)
            zz[np.arange(d),np.arange(d)]+=step
            y,_,_=evaluate(zz)
            jcache=((y-base[None,:])/step[:,None]).T
        return jcache

    z0=np.clip((np.asarray(start)-lb)/width,0.0,1.0)
    try:
        first,ng,nh=evaluate(z0)
        zcache=z0.copy()
        ycache=first[0]
        g0=first[0,1:1+ng]
        h0=first[0,1+ng:]
        # A smooth logarithmic residual merit avoids the poor absolute scaling
        # of high-curvature sum-of-squares equalities near their feasible set.
        g_scale=np.maximum(1e-4,np.minimum(1.0,np.abs(g0)))
        h_scale=np.full(nh,1e-4)

        def merit(z):
            y=value(z)
            j=derivative(z)
            g=y[1:1+ng]
            h=y[1+ng:]
            gp=np.maximum(g,0.0)
            residual=np.concatenate((gp/g_scale,h/h_scale))
            cost=float(np.log1p(residual**2).sum())
            multiplier=np.concatenate((2*gp/(g_scale*g_scale+gp*gp),2*h/(h_scale*h_scale+h*h)))
            return cost,multiplier@j[1:]

        def raw_merit(z):
            y=value(z)
            j=derivative(z)
            g=y[1:1+ng]
            h=y[1+ng:]
            scale=max(1.,float(np.maximum(g0,0).sum()+np.maximum(np.abs(h0)-1e-4,0).sum()))
            cost=(np.maximum(g,0).sum()+np.maximum(np.abs(h)-1e-4,0).sum())/scale
            multiplier=np.concatenate((g>0,np.sign(h)*(np.abs(h)>1e-4)))/scale
            return float(cost),multiplier@j[1:]

        if mode in ('feasibility','raw_cv'):
            minimize(raw_merit if mode=='raw_cv' else merit,z0,method='L-BFGS-B',jac=True,bounds=bounds,
                     options={'maxiter':max(20,max_evals//max(1,d+1)),
                              'ftol':1e-14,'gtol':1e-10,'maxls':40})
        else:
            # A slightly interior evaluation target counters rounding at
            # active constraints. Strict CV is always evaluated independently.
            j0=derivative(z0)
            gs=np.maximum(1.0,np.maximum(np.abs(g0),.01*np.linalg.norm(j0[1:1+ng],axis=1)))
            hs=np.maximum(1.0,np.maximum(np.abs(h0),.01*np.linalg.norm(j0[1+ng:],axis=1)))
            fs=max(1.0,abs(float(first[0,0])))
            interior_g=np.minimum(1e-7,1e-10*np.maximum(1.,np.abs(g0)))
            margin_h=.00009999
            if precise:
                interior_g=np.minimum(1e-9,1e-12*np.maximum(1.,np.abs(g0)))
                margin_h=.00009999999

            def objective(z):
                return float(value(z)[0]/fs)

            def objective_jac(z):
                return derivative(z)[0]/fs

            def limits(z):
                y=value(z)
                g=y[1:1+ng]
                h=y[1+ng:]
                return np.concatenate(((-g-interior_g)/gs,(margin_h-h)/hs,(margin_h+h)/hs))

            def limits_jac(z):
                j=derivative(z)
                g=j[1:1+ng]
                h=j[1+ng:]
                return np.vstack((-g/gs[:,None],-h/hs[:,None],h/hs[:,None]))

            constraints=[{'type':'ineq','fun':limits,'jac':limits_jac}]
            minimize(objective,z0,method='SLSQP',jac=objective_jac,bounds=bounds,
                     constraints=constraints,
                     options={'maxiter':max(20,max_evals//max(1,d+1)),
                                  'ftol':1e-12,'disp':False})
    except (BudgetExhausted,ValueError,np.linalg.LinAlgError,FloatingPointError):
        pass

    # Recover a point on the strict-feasible side of a locally improved
    # boundary whenever a numerically nearby trial has the better objective.
    # Each bisection point uses the same evaluation and budget accounting.
    if precise and best is not None and best[0]==0 and near is not None and near[0]<best[1]:
        work_limit=max_evals
        good=np.clip((best[2]-lb)/width,0.,1.)
        bad=np.clip((near[2]-lb)/width,0.,1.)
        for _ in range(28):
            if n>=max_evals: break
            mid=(good+bad)*.5
            y,ng,nh=evaluate(mid)
            g=y[:,1:1+ng] if ng else None
            h=y[:,1+ng:] if nh else None
            if _cv_from(g,h,1)[0]==0:
                good=mid
            else:
                bad=mid
    if best is None:
        return None
    return LocalResult(best[2],best[1],best[0],n)


def integer_neighborhood(problem,start,max_evals,rng,deep=False):
    """Refine integer-encoded elite coordinates under the native evaluator.

    Single and paired changes preserve small coupled feasibility moves.
    Randomized wider moves are attempted when the local neighborhood is stalled.
    """
    ix=np.asarray(problem.integer_indices,dtype=int)
    if not len(ix) or max_evals<1:
        return None
    base=np.asarray(start).copy()
    base[ix]=np.clip(np.floor(base[ix]+.5),np.ceil(problem.lb[ix]),np.floor(problem.ub[ix]))
    f,cv=problem.evaluate(base[None,:])
    n=1
    best=LocalResult(base.copy(),float(f[0]),float(cv[0]),n)
    stalled=0
    center=best.x.copy()
    current=(best.cv,best.f)
    while n<max_evals:
        rows=[]
        for radius in (1,2,3):
            for i in ix:
                for a in (-radius,radius):
                    z=center.copy(); z[i]+=a; rows.append(z)
            for i,j in combinations(ix,2):
                for a,b in product((-radius,radius),repeat=2):
                    z=center.copy(); z[i]+=a; z[j]+=b; rows.append(z)
        if deep and len(ix)==problem.dim:
            for i,j,k in combinations(ix,3):
                for a,b,c in product((-1,1),repeat=3):
                    z=center.copy(); z[i]+=a; z[j]+=b; z[k]+=c; rows.append(z)
        if stalled:
            m=min(1000 if deep else 400,max_evals-n)
            z=np.repeat(center[None,:],m,axis=0)
            mask=rng.random((m,len(ix)))<min(.65,.2+.1*stalled)
            delta=rng.integers(-max(2,stalled+2),max(2,stalled+2)+1,size=mask.shape)
            z[:,ix]+=mask*delta
            rows.extend(z)
        if not rows: break
        candidates=np.asarray(rows)
        candidates[:,ix]=np.clip(candidates[:,ix],np.ceil(problem.lb[ix]),np.floor(problem.ub[ix]))
        candidates=np.unique(candidates,axis=0)
        if len(candidates)>max_evals-n:
            candidates=candidates[rng.choice(len(candidates),max_evals-n,replace=False)]
        f,cv=problem.evaluate(candidates); n+=len(candidates)
        k=np.lexsort((f,cv))[0]
        key=(float(cv[k]),float(f[k]))
        if key<(best.cv,best.f):
            best=LocalResult(candidates[k].copy(),key[1],key[0],n)
        if key<current:
            center=candidates[k].copy(); current=key
            stalled=0
        else:
            stalled+=1
            if deep and stalled%2==0:
                # Leave a discrete local basin using a near-elite evaluated
                # neighbor while retaining the globally best strict point.
                order=np.lexsort((f,cv))
                j=int(order[rng.integers(min(20,len(order)))])
                center=candidates[j].copy(); current=(float(cv[j]),float(f[j]))
            if stalled>=(8 if deep else 4): break
    best.evaluations=n
    return best




def _segment(prob, max_fes, np_, seed, p, recruit):
    """Two-phase search under one segment's evaluation ceiling."""
    rng = np.random.default_rng(seed)
    (lb, ub) = (prob.lb, prob.ub)
    (D, N) = (prob.dim, int(np_))
    H = p['H']
    kappa = p['kappa']
    arc = np.empty((0, D))
    X = lhs(N, D, lb, ub, rng)
    (f, cv) = prob.evaluate(X)
    fes = N
    ids = np.arange(N)
    next_id = N
    previous = set()
    ceiling = np.inf
    renewed = False
    last_reset = 0
    pos = cv[cv > 0]
    eps0 = float(np.quantile(pos, p['eps_q'])) if pos.size else 0.0
    MF = np.full(H, 0.5)
    MCR = np.full(H, 0.5)
    mem = 0
    gb_f = np.inf
    gb_x = None
    best_cv = np.inf
    best_bad_f = np.inf
    best_bad_x = None
    last_improve = fes
    projection_evals = 0
    last_projection = 0
    rate1 = rate2 = 0.2
    local_evals = 0
    local_calls = 0
    last_local = 0

    def incumbent(V, fv, cvv):
        nonlocal gb_f, gb_x, best_cv, best_bad_f, best_bad_x, last_improve
        good = np.where(cvv == 0)[0]
        if good.size:
            k = good[np.argmin(fv[good])]
            if fv[k] < gb_f:
                if not np.isfinite(gb_f) or gb_f - fv[k] > 1e-12 * (1 + abs(gb_f)):
                    last_improve = fes
                gb_f = float(fv[k])
                gb_x = V[k].copy()
        k = np.lexsort((fv, cvv))[0]
        if cvv[k] < best_cv or (cvv[k] == best_cv and fv[k] < best_bad_f):
            if gb_x is None and (not np.isfinite(best_cv) or best_cv - cvv[k] > 1e-12 * (1 + best_cv)):
                last_improve = fes
            best_cv = float(cvv[k])
            best_bad_f = float(fv[k])
            best_bad_x = V[k].copy()

    def trim_archive():
        nonlocal arc
        cap = max(1, int(round(N * p['arc_rate'])))
        if len(arc) > cap:
            arc = arc[rng.choice(len(arc), cap, replace=False)]

    def add_archive(A):
        nonlocal arc
        if len(A):
            arc = np.vstack((arc, A))
            trim_archive()

    def replace(target, V, fv, cvv, accept):
        nonlocal next_id
        ix = target[accept]
        if ix.size:
            X[ix] = V[accept]
            f[ix] = fv[accept]
            cv[ix] = cvv[accept]
            ids[ix] = np.arange(next_id, next_id + ix.size)
            next_id += ix.size

    # Bounded least-squares correction before first feasibility.
    def constraint_projection():
        """Refine the CV-best direction using a budgeted, residual-based correction.

        Numerical probes and backtracking trials consume the ordinary FEs budget.
        In robust mode, the internal path may follow a normalized residual merit
        before a strict-CV improvement is offered to the population.
        """
        nonlocal fes, projection_evals, last_projection
        last_projection = fes
        if gb_x is not None:
            return
        width = ub - lb
        idx = int(np.argmin(cv))
        base = best_bad_x.copy() if best_cv < cv[idx] else X[idx].copy()
        for _ in range(p['projection_steps']):
            limit = min(max_fes - fes, int(p['projection_budget'] * max_fes) - projection_evals)
            if limit < D + 5:
                break
            z = np.clip((base - lb) / width, 0, 1)
            step = np.where(z < 1 - 1e-05, 1e-05, -1e-05)
            zp = np.repeat(z[None, :], D + 1, axis=0)
            zp[1 + np.arange(D), np.arange(D)] += step
            probe = lb + width * zp
            (fp, G, Hraw) = prob.evaluate_components(probe)
            cp = _cv_from(G, Hraw, len(probe))
            fes += len(probe)
            projection_evals += len(probe)
            incumbent(probe, fp, cp)
            blocks = []
            residuals = []
            inequality_count = 0
            if G is not None and G.size:
                mask = np.ones(G.shape[1], bool)
                inequality_count = G.shape[1]
                if mask.any():
                    residuals.append(G[0, mask])
                    blocks.append(G[:, mask])
            if Hraw is not None and Hraw.size:
                residuals.append(Hraw[0])
                blocks.append(Hraw)
            if not blocks:
                break
            r = np.concatenate(residuals)
            residual_matrix = np.concatenate(blocks, axis=1)
            jac = ((residual_matrix[1:] - residual_matrix[0]) / step[:, None]).T
            row_norm = np.linalg.norm(jac, axis=1)
            valid = np.isfinite(r) & np.isfinite(row_norm) & (row_norm > 1e-12) & (np.abs(r) < 1e+25)
            if not valid.any():
                break
            if inequality_count:
                active = np.ones(len(r), bool)
                active[:inequality_count] = r[:inequality_count] > 0
            else:
                active = np.ones(len(r), bool)
            step_rows = valid & active
            if not step_rows.any():
                break
            scale_all = np.maximum(np.maximum(np.abs(r), row_norm), 1e-12)
            j = jac[step_rows] / scale_all[step_rows, None]
            residual = r[step_rows] / scale_all[step_rows]
            try:
                from scipy.optimize import lsq_linear
                bound_step = p['projection_max_step']
                dl = np.maximum(-z, -bound_step)
                du = np.minimum(1 - z, bound_step)
                direction = lsq_linear(j, -residual, bounds=(dl, du), method='bvls', tol=1e-10, max_iter=100).x
            except (np.linalg.LinAlgError, ValueError):
                break
            norm = np.max(np.abs(direction))
            if not np.isfinite(norm) or norm <= 1e-14:
                break
            direction *= min(1.0, p['projection_max_step'] / norm)
            zn = np.clip(z + np.asarray([1.0, 0.5, 0.2, 0.05])[:, None] * direction, 0, 1)
            zn = np.where(zn < 1e-12, 0.0, np.where(zn > 1 - 1e-12, 1.0, zn))
            points = lb + width * zn
            (fnew, GG, HH) = prob.evaluate_components(points)
            cnew = _cv_from(GG, HH, len(points))
            fes += len(points)
            projection_evals += len(points)
            incumbent(points, fnew, cnew)
            all_x = np.vstack((probe, points))
            all_cv = np.concatenate((cp, cnew))
            all_f = np.concatenate((fp, fnew))
            k = np.lexsort((all_f, all_cv))[0]
            improved = all_cv[k] < cv[idx] or (all_cv[k] == cv[idx] and all_f[k] < f[idx])
            if improved:
                add_archive(X[idx:idx + 1].copy())
                replace(np.array([idx]), all_x[k:k + 1], all_f[k:k + 1], all_cv[k:k + 1], np.array([True]))
            if gb_x is not None:
                break
            base_res = r.copy()
            base_res[:inequality_count] = np.maximum(0, base_res[:inequality_count])
            trial_res = np.concatenate([v for v in (GG, HH) if v is not None and v.size], axis=1)
            trial_res[:, :inequality_count] = np.maximum(0, trial_res[:, :inequality_count])
            merit = np.linalg.norm(trial_res[:, valid] / scale_all[valid], axis=1)
            old_merit = np.linalg.norm(base_res[valid] / scale_all[valid])
            jbest = int(np.argmin(merit))
            if np.isfinite(merit[jbest]) and merit[jbest] < old_merit * (1 - 1e-09):
                base = points[jbest].copy()
            elif improved:
                base = X[idx].copy()
            else:
                break

    # Local refinement and discrete neighborhood search.
    def elite_refinement(trials, trial_f, trial_cv):
        nonlocal fes, local_evals, local_calls, last_local
        budget = p['local_budget']
        if gb_x is None and fes / max_fes >= p['local_rescue_tau']:
            budget = max(budget, p['local_rescue_budget'])
        limit = min(max_fes - fes, int(budget * max_fes) - local_evals, max(300, int(p['local_fraction'] * max_fes)))
        if limit < max(50, D + 1):
            return
        strict_order = ranked(f, cv, 'deb', 0.0)
        if gb_x is None:
            arg = int(strict_order[min(N - 1, local_calls // 2 % max(1, N // 4))])
            start = best_bad_x if local_calls % 2 == 0 else X[arg]
            mode_local = 'feasibility'
        else:
            arg = int(strict_order[min(N - 1, local_calls % max(1, N // 3))])
            start = X[arg] if local_calls % p['local_alt_period'] == p['local_alt_period'] - 1 and cv[arg] == 0 else gb_x
            mode_local = 'objective'
        stalled = fes - last_improve >= p['stall_window'] * max_fes
        if stalled:
            cycle = local_calls % 5
            if gb_x is None:
                if cycle == 2:
                    start = lb + rng.random(D) * (ub - lb)
                elif cycle == 3:
                    mode_local = 'raw_cv'
                elif cycle == 4:
                    start = trials[int(np.argmin(trial_f))]
                    mode_local = 'objective'
            elif cycle == 1:
                low_cv = np.argsort(trial_cv)[:max(1, len(trial_cv) // 3)]
                start = trials[int(low_cv[np.argmin(trial_f[low_cv])])]
            elif cycle == 2:
                start = trials[int(np.argmin(trial_f))]
            elif cycle == 3:
                rank_f = np.empty(len(trial_f), int)
                rank_f[np.argsort(trial_f)] = np.arange(len(trial_f))
                rank_cv = np.empty(len(trial_cv), int)
                rank_cv[np.argsort(trial_cv)] = np.arange(len(trial_cv))
                start = trials[int(np.argmin(rank_f + rank_cv))]
            elif cycle == 4 and True:
                start = gb_x.copy()
                coords = rng.choice(D, size=min(D, int(rng.integers(1, 4))), replace=False)
                (low, high) = (0.02, 0.18) if prob.n_eq else (0.1, 0.45)
                move = rng.choice([-1.0, 1.0], size=len(coords)) * rng.uniform(low, high, size=len(coords)) * (ub[coords] - lb[coords])
                start[coords] = np.clip(start[coords] + move, lb[coords], ub[coords])
        last_local = fes
        local_calls += 1
        if prob.integer_indices:
            count = limit if len(prob.integer_indices) == D else max(1, limit // 3)
            discrete = integer_neighborhood(prob, start, count, rng, deep=True)
            if discrete is not None:
                fes += discrete.evaluations
                local_evals += discrete.evaluations
                incumbent(discrete.x[None, :], np.array([discrete.f]), np.array([discrete.cv]))
                start = discrete.x
                limit -= discrete.evaluations
                if len(prob.integer_indices) == D or limit < D + 1:
                    ix = int(strict_order[-1])
                    if (discrete.cv, discrete.f) < (cv[ix], f[ix]):
                        add_archive(X[ix:ix + 1].copy())
                        replace(np.array([ix]), discrete.x[None, :], np.array([discrete.f]), np.array([discrete.cv]), np.array([True]))
                    return
        result = refine_point(prob, start, limit, mode_local, precise=True)
        if result is None:
            return
        fes += result.evaluations
        local_evals += result.evaluations
        V = result.x[None, :]
        fv = np.asarray([result.f])
        cvv = np.asarray([result.cv])
        incumbent(V, fv, cvv)
        ix = int(strict_order[-1])
        if result.cv < cv[ix] or (result.cv == cv[ix] and result.f < f[ix]):
            add_archive(X[ix:ix + 1].copy())
            replace(np.array([ix]), V, fv, cvv, np.array([True]))
    incumbent(X, f, cv)
    while fes < max_fes:
        tau = fes / max_fes
        FRs = float(np.mean(cv == 0))
        early = recruit and tau < p['local_start']
        if recruit and (not early) and (not renewed) and (fes + N <= max_fes):
            top = gb_x if gb_x is not None else best_bad_x
            X[0] = top
            f[0] = gb_f if gb_x is not None else best_bad_f
            cv[0] = 0.0 if gb_x is not None else best_cv
            X[1:] = lhs(N - 1, D, lb, ub, rng)
            (f[1:], cv[1:]) = prob.evaluate(X[1:])
            fes += N - 1
            incumbent(X[1:], f[1:], cv[1:])
            ids[:] = np.arange(next_id, next_id + N)
            next_id += N
            arc = np.empty((0, D))
            MF[:] = 0.5
            MCR[:] = 0.5
            mem = 0
            rate1 = rate2 = 0.2
            last_reset = fes
            renewed = True
            continue
        eps = 0.0
        if tau < p['tau_deb']:
            progress = min(1.0, tau / p['tau_deb'])
            eps = eps0 * (1 - progress) ** p['c_eps']
            eps *= 1 + p['lam_eps'] * (1 - FRs)
        if early:
            eps = min(eps, ceiling)
        FRe = float(np.mean(cv <= eps))
        recovery = FRs == 0 and FRe < p['theta']
        mode = 'deb' if tau >= p['tau_deb'] else 'cv' if recovery else 'eps'
        order = ranked(f, cv, mode, eps)
        rank_of = np.empty(N, int)
        rank_of[order] = np.arange(N)
        NE = min(N, max(2, int(np.ceil(N * (p['alpha_max'] + (p['alpha_min'] - p['alpha_max']) * tau)))))
        elites = order[:NE]
        phi = FRe
        beta = p['beta_min'] + (p['beta_max'] - p['beta_min']) * tau * phi
        if early:
            # Elite turnover sets both the next cap and the current trial scale.
            active = set(ids[elites].tolist())
            e = len(active & previous) / NE
            previous = active
            turnover = 1.0 - e
            unresolved = float(np.mean(cv[elites] > 0))
            ceiling = eps * np.exp(-4.0 * turnover * unresolved)
            radius = np.sqrt(max(1.0 / NE, turnover))
            beta = p['beta_max'] - (p['beta_max'] - p['beta_min']) * tau
        zeta = p['zeta_min'] + (p['zeta_max'] - p['zeta_min']) * tau * phi
        q = p['phase1_end'] + (p['phase1_start'] - p['phase1_end']) * (1 - tau) * (1 - p['phase1_feedback'] * phi)
        q = np.clip(q * (0.45 + 1.6 * rate1 / (rate1 + rate2 + 1e-12)), p['phase1_end'] * 0.5, min(1.0, p['phase1_start'] * 1.25))
        m = min(max(1, int(np.ceil(q * N))), max_fes - fes)
        target = rng.choice(N, m, replace=False) if m < N else np.arange(N)
        prey = rand_excl(rng, m, N, target)
        take = rng.random(m)
        use_el = take < beta
        parents = X[target]
        if early:
            rv = rng.random((m, D))
            eta = rng.integers(1, 3, size=m)[:, None]
            k = min(NE, max(2, int(np.ceil(p['p'] * N))))
            pick = rng.integers(k - 1, size=m)
            pick += pick >= rank_of[target]
            pick = np.where(rank_of[target] >= k, rng.integers(k, size=m), pick)
            a = order[pick]
            b = order[(pick + 1 + rng.integers(NE - 1, size=m)) % NE]
            # Preserve the random stream of the reference runs.
            rng.integers(NE - 1, size=m)
            rng.integers(NE, size=m)
            elite_trial = X[order[0]] + radius * (2 * rv - 1) * (X[b] - X[a])
        else:
            if use_el.any():
                elite_rank = np.full(N, -1)
                elite_rank[elites] = np.arange(NE)
                ek = rng.integers(NE, size=m)
                inside = elite_rank[target] >= 0
                ek = np.where(inside, (elite_rank[target] + 1 + rng.integers(NE - 1, size=m)) % NE, ek)
                prey = np.where(use_el, elites[ek], prey)
            rv = rng.random((m, D))
            eta = rng.integers(1, 3, size=m)[:, None]
            chi = p['chi_min'] + (p['chi_max'] - p['chi_min']) * (1 - tau)
            elite_trial = parents + chi * rv * (X[prey] - parents)
        ngo = parents + rv * np.where((rank_of[prey] < rank_of[target])[:, None], X[prey] - eta * parents, parents - X[prey])
        V = np.where(use_el[:, None], elite_trial, ngo)
        V = repair_mid(V, parents, lb, ub)
        refresh_window = p['refresh_window']
        refresh_now = bool(fes - max(last_improve, last_reset) > max(2 * N, int(refresh_window * max_fes)) and tau < 0.9)
        if refresh_now:
            m = min(m, max(1, int(p['refresh_fraction'] * N)))
            m = min(m, max_fes - fes)
            if m < 1:
                break
            target = order[-m:]
            parents = X[target].copy()
            V = lhs(m, D, lb, ub, rng)
            last_reset = fes
        (fv, cvv) = prob.evaluate(V)
        fes += len(V)
        incumbent(V, fv, cvv)
        did_refresh = refresh_now
        acc = np.ones(len(V), bool) if did_refresh else better(fv, cvv, f[target], cv[target], mode, eps)
        add_archive(X[target][acc].copy())
        if not did_refresh:
            rate1 = (1 - p['allocation_lr']) * rate1 + p['allocation_lr'] * float(np.mean(acc))
        replace(target, V, fv, cvv, acc)
        if fes >= max_fes:
            break
        # Phase 2 uses the ranking after prey search.
        order = ranked(f, cv, mode, eps)
        m = min(N, max_fes - fes)
        target = np.arange(m)
        parents = X[target].copy()
        rec = (cv[target] > eps) & recovery
        use_j = rng.random(m) < zeta
        rec_idx = np.flatnonzero(rec & ~use_j)
        ngo_idx = np.flatnonzero(~rec & ~use_j)
        ji = np.flatnonzero(use_j)
        V = parents.copy()
        if len(ngo_idx):
            rho = p['rho0'] * (1 - tau)
            V[ngo_idx] += rho * (2 * rng.random((len(ngo_idx), D)) - 1) * V[ngo_idx]
        if len(rec_idx):
            jcv = int(np.argmin(cv))
            V[rec_idx] += rng.random((len(rec_idx), D)) * (X[jcv] - V[rec_idx])
        if len(ji):
            h = rng.integers(H, size=len(ji))
            F = cauchy_f(MF[h], rng, len(ji))
            CR = np.clip(rng.normal(MCR[h], 0.1), 0, 1)
            ktop = max(2, int(np.ceil(p['p'] * N)))
            guide = order[rng.integers(ktop, size=len(ji))]
            r1 = rand_excl(rng, len(ji), N, ji)
            pool = np.vstack((X, arc))
            r2 = distinct_pool(rng, len(ji), len(pool), ji, r1)
            mutation = parents[ji] + F[:, None] * (X[guide] - parents[ji] + X[r1] - pool[r2])
            cross = rng.random((len(ji), D)) < CR[:, None]
            cross[np.arange(len(ji)), rng.integers(D, size=len(ji))] = True
            V[ji] = np.where(cross, mutation, parents[ji])
        V = repair_rand(V, lb, ub, rng)
        (fv, cvv) = prob.evaluate(V)
        fes += m
        incumbent(V, fv, cvv)
        oldf = f[target].copy()
        oldcv = cv[target].copy()
        acc = better(fv, cvv, oldf, oldcv, mode, eps)
        arch_accept = acc
        add_archive(parents[arch_accept])
        if len(ji) and acc[ji].any():
            js = acc[ji]
            j = ji[js]
            fs = F[js]
            cr = CR[js]
            gain = np.maximum(0, oldf[j] - fv[j]) / (1 + np.abs(oldf[j]) + np.abs(fv[j]))
            vg = np.maximum(0, oldcv[j] - cvv[j]) / (1 + oldcv[j] + cvv[j])
            imp = np.where(np.isfinite(gain + vg), gain + vg, 0.0)
            w = imp / imp.sum() if imp.sum() > 0 else np.full(len(j), 1 / len(j))
            lf = np.sum(w * fs ** 2) / np.sum(w * fs)
            lc = np.sum(w * cr)
            MF[mem] = (1 - kappa) * MF[mem] + kappa * lf
            MCR[mem] = (1 - kappa) * MCR[mem] + kappa * lc
        mem = (mem + 1) % H
        if len(ji):
            rate2 = (1 - p['allocation_lr']) * rate2 + p['allocation_lr'] * float(np.mean(acc[ji]))
        replace(target, V, fv, cvv, acc)
        if gb_x is None and tau >= p['projection_start'] and (fes - last_projection >= max(N, int(p['projection_period'] * max_fes))):
            constraint_projection()
        if tau >= p['local_start'] and fes - last_local >= max(N, int(p['local_period'] * max_fes)):
            elite_refinement(V, fv, cvv)
    k = ranked(f, cv, 'deb', 0.0)[0] if gb_x is None else 0
    return dict(best_f=gb_f if gb_x is not None else float(f[k]), best_cv=0.0 if gb_x is not None else float(cv[k]), feasible=gb_x is not None, best_x=gb_x if gb_x is not None else X[k].copy(), fes=fes)


def fges_jingo(problem, budget, population, seed):
    """Two independent segments with a single shared evaluation limit."""
    n2 = int(.65 * budget)
    if population < 8 or min(budget - n2, n2) < population:
        raise ValueError("Budget must allow both populations to initialize.")
    seed1 = int(np.random.SeedSequence([seed, 1, 179]).generate_state(1)[0])
    first = _segment(problem, budget - n2, population, seed1, PARAMETERS, True)
    second = _segment(problem, n2, population, seed, PARAMETERS, False)
    result = min((first, second), key=lambda z: (z["best_cv"], z["best_f"])).copy()
    result["fes"] = first["fes"] + second["fes"]
    assert result["fes"] == budget
    return result


def jingo(problem, budget, population, seed):
    """Bound-constrained JINGO with coordinate-wise attraction and JADE-lite."""
    rng = np.random.default_rng(seed)
    lb, ub = problem.lb, problem.ub
    n, dim = population, problem.dim
    if n < 8 or budget < n:
        raise ValueError("Budget must cover initialization of at least eight points.")
    floor = min(n, max(8, int(np.ceil(.30 * population))))
    X = lhs(n, dim, lb, ub, rng)
    f, _ = problem.evaluate(X)
    fes = last = n
    best = int(np.argmin(f))
    best_f, best_x = float(f[best]), X[best].copy()
    archive = np.empty((0, dim))
    mf = np.full(6, .5)
    mc = np.full(6, .5)
    slot = 0

    def trim():
        nonlocal archive
        if len(archive) > 2*n:
            archive = archive[rng.choice(len(archive), 2*n, replace=False)]

    def select(target, trials, refresh=False):
        nonlocal archive, fes, last, best_f, best_x
        values, _ = problem.evaluate(trials)
        fes += len(trials)
        k = int(np.argmin(values))
        if values[k] < best_f:
            if best_f - values[k] > 1e-12 * (1 + abs(best_f)):
                last = fes
            best_f, best_x = float(values[k]), trials[k].copy()
        old = f[target].copy()
        accept = np.ones(len(trials), bool) if refresh else values < old
        ix = target[accept]
        if ix.size:
            archive = np.vstack((archive, X[ix]))
            trim()
            X[ix], f[ix] = trials[accept], values[accept]
        return accept, old, values

    while fes < budget:
        tau = fes / budget
        order = ranked(f, np.zeros(n), 'obj', 0.)
        ne = min(n, max(2, int(np.ceil(n * (.5 + (.1-.5)*tau)))))
        elite = order[:ne]
        beta = .2 + (.8-.2)*tau
        zeta = .83 + (.98-.83)*tau
        q = .1 + (.4-.1)*(1-tau)*(1-.35)
        m = min(max(1, int(np.ceil(q*n))), budget-fes)
        target = rng.choice(n, m, replace=False) if m < n else np.arange(n)
        prey = rand_excl(rng, m, n, target)
        use_elite = rng.random(m) < beta
        if use_elite.any():
            rank = np.full(n, -1)
            rank[elite] = np.arange(ne)
            pick = rng.integers(ne, size=m)
            pick = np.where(rank[target]>=0, (rank[target]+1+rng.integers(ne-1,size=m))%ne, pick)
            prey = np.where(use_elite, elite[pick], prey)
        parents = X[target]
        steps = rng.random((m, dim))
        rng.integers(1, 3, size=m)  # Maintain the seeded sequence.
        chi = .2 + (2.-.2)*(1-tau)
        trials = repair_mid(parents+chi*steps*(X[prey]-parents), parents, lb, ub)
        refresh = fes-last > max(2*n, int(.06*budget)) and tau < .9
        if refresh:
            m = min(m, max(1, int(.25*n)))
            target, trials = order[-m:], lhs(m, dim, lb, ub, rng)
            last = fes
        select(target, trials, refresh)
        if fes >= budget:
            break

        # Differential search and ordinary pursuit use disjoint target sets.
        order = ranked(f, np.zeros(n), 'obj', 0.)
        m = min(n, budget-fes)
        target = np.arange(m)
        parents = X[target].copy()
        use_de = rng.random(m) < zeta
        ji, other = np.flatnonzero(use_de), np.flatnonzero(~use_de)
        trials = parents.copy()
        trials[other] += (2.*(1-tau))*(2*rng.random((len(other), dim))-1)*trials[other]
        size = len(ji)
        if size:
            h = rng.integers(6, size=size)
            F = cauchy_f(mf[h], rng, size)
            CR = np.clip(rng.normal(mc[h], .1), 0, 1)
            guide = order[rng.integers(max(2,int(np.ceil(.15*n))), size=size)]
            r1 = rand_excl(rng, size, n, ji)
            pool = np.vstack((X, archive))
            r2 = distinct_pool(rng, size, len(pool), ji, r1)
            mutant = parents[ji]+F[:,None]*(X[guide]-parents[ji]+X[r1]-pool[r2])
            cross = rng.random((size, dim)) < CR[:,None]
            cross[np.arange(size), rng.integers(dim, size=size)] = True
            trials[ji] = np.where(cross, mutant, parents[ji])
        accept, old, new = select(target, repair_mid(trials, parents, lb, ub))
        if size and accept[ji].any():
            good = accept[ji]
            j, scales, rates = ji[good], F[good], CR[good]
            gain = np.maximum(0, old[j]-new[j])/(1+np.abs(old[j])+np.abs(new[j]))
            gain = np.where(np.isfinite(gain), gain, 0.)
            w = gain/gain.sum() if gain.sum()>0 else np.full(len(j), 1/len(j))
            mf[slot] = .4*mf[slot]+.6*(np.sum(w*scales**2)/np.sum(w*scales))
            mc[slot] = .4*mc[slot]+.6*np.sum(w*rates)
        slot = (slot+1)%6
        progress = np.clip((fes/budget-.20)/(1-.20), 0, 1)
        desired = int(round(population+(floor-population)*progress))
        if desired < n:
            keep = ranked(f, np.zeros(n), 'obj', 0.)[:desired]
            X, f, n = X[keep], f[keep], desired
            trim()
    return dict(best_f=best_f, best_x=best_x, best_cv=0., feasible=True, fes=fes)


# Suite index, evaluation budget, population size and supported functions.
SUITES = {
    'cec2006': (1, 500000, 100, range(1,25)),
    'cec2010_10': (2, 200000, 60, range(1,19)),
    'cec2010_30': (3, 600000, 100, range(1,19)),
    'cec2017': (4, 300000, 100, F17_KEYS),
    'cec2020': (5, 200000, 60, RC_KEYS),
}


def solve(suite, problem, run=0, budget=None):
    group, limit, population, keys = SUITES[suite]
    if problem not in keys or run not in range(25):
        raise ValueError(f"Use a run index from 0 to 24 and one of {list(keys)}.")
    seed = 100000*group + 1000*problem + run
    obj = get_problem(suite, problem)
    optimizer = jingo if suite == "cec2017" else fges_jingo
    result = optimizer(obj, limit if budget is None else budget, population, seed)
    return dict(suite=suite, problem=obj.name, algorithm=optimizer.__name__,
                seed=seed, evaluations=result["fes"], objective=result["best_f"],
                violation=result["best_cv"], feasible=bool(result["feasible"]),
                x=result["best_x"].tolist())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Run a single benchmark instance.")
    cli.add_argument("suite", choices=SUITES)
    cli.add_argument("problem", type=int, help="Function number, e.g. 17 for RC17")
    cli.add_argument("--run", type=int, default=0, help="Run index from 0 to 24")
    cli.add_argument("--budget", type=int, help="Default: full published budget")
    args = cli.parse_args()
    print(json.dumps(solve(args.suite, args.problem, args.run, args.budget), indent=2))
