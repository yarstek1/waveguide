"""Diffraction by a zero-thickness Neumann screen in a 2D Neumann waveguide.

Dependencies: numpy, scipy, matplotlib.
Conventions: exp(-i omega t), incident mode exp(+i beta z), gamma=-i beta.
The solution is a weighted least-squares modal approximation, not a
convergence-certified solution of the infinite dual-series equations.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import lstsq
from numpy.polynomial.legendre import leggauss


def complement(a, intervals):
    intervals = sorted((float(l), float(r)) for l, r in intervals)
    out, pos = [], 0.0
    for l, r in intervals:
        if l < pos - 1e-12*a or l < 0 or r > a or l >= r:
            raise ValueError('Screen intervals must be non-overlapping subsets of [0,a]')
        if l > pos:
            out.append((pos, l))
        pos = r
    if pos < a:
        out.append((pos, a))
    return out


def modes(x, a, count):
    n = np.arange(count)
    phi = np.cos(np.pi * np.asarray(x)[..., None] * n / a)
    phi = phi * np.sqrt(2 / a)
    phi[..., 0] /= np.sqrt(2)
    return phi


def gamma_values(a, k, count):
    n = np.arange(count)
    g = np.sqrt((np.pi*n/a)**2 - complex(k)**2 + 0j)
    # For real positive k, numpy's sqrt gives +i beta. Outgoing +z is -i beta.
    g = np.where(np.abs(g.real) < 1e-12 * max(1, abs(k)), -1j * np.abs(g.imag), g)
    if np.any(np.abs(g) < 1e-10 * max(1, abs(k))):
        raise ValueError('Cutoff frequency encountered: gamma_n = 0')
    return g


def quadrature(intervals, order):
    nodes, weights = leggauss(order)
    if not intervals:
        return np.array([]), np.array([])
    xs, ws = [], []
    for l, r in intervals:
        xs.append((r-l)*nodes/2 + (r+l)/2)
        ws.append((r-l)*weights/2)
    return np.concatenate(xs), np.concatenate(ws)


def solve_screen(a, k, K, screen, incident_mode=1, quad_order=None,
                 relative_weight=1.0):
    """Return coefficients w[0:K] for u_inc + u_scat(right), u_inc + u_refl(left).

    On M: sum gamma_n*w_n*s_n = u_inc,1.
    On N: sum w_n*s_n = 0.
    Both boundary conditions are enforced in weighted L2 least squares.
    """
    if a <= 0 or K < 2 or incident_mode < 0 or incident_mode >= K:
        raise ValueError('Invalid a, K, or incident_mode')
    N = complement(a, screen)
    if not screen or not N:
        raise ValueError('This example requires nonempty screen and aperture')
    if quad_order is None:
        quad_order = max(2*K, 80)
    g = gamma_values(a, k, K)
    inc = np.zeros(K, complex)
    inc[incident_mode] = 1.0
    xM, qM = quadrature(screen, quad_order)
    xN, qN = quadrature(N, quad_order)
    SM, SN = modes(xM, a, K), modes(xN, a, K)
    # scale derivative by 1/k to give both blocks the same units
    scale = max(abs(k), 1/a)
    AM = (SM * g) * (np.sqrt(qM) / scale)[:, None]
    bM = (SM @ (-g*inc)) * np.sqrt(qM) / scale
    AN = SN * (np.sqrt(qN) * relative_weight)[:, None]
    bN = np.zeros(len(xN), complex)
    A = np.vstack([AM, AN])
    b = np.concatenate([bM, bN])
    w, _, rank, svals = lstsq(A, b, lapack_driver='gelsd')
    return {'w':w, 'gamma':g, 'incident':inc, 'screen':screen, 'aperture':N,
            'a':a, 'k':k, 'K':K, 'rank':rank,
            'condition':svals[0]/svals[-1] if svals[-1] else np.inf,
            'fit_residual':np.linalg.norm(A@w-b)}


def field(sol, x, z):
    """Return u(x,z), with x,z arrays broadcastable to a common shape."""
    x, z = np.broadcast_arrays(np.asarray(x), np.asarray(z))
    S = modes(x, sol['a'], sol['K'])
    g, w, inc = sol['gamma'], sol['w'], sol['incident']
    # Exponentials decay away from screen for evanescent modes.
    left = np.sum(S * (inc*np.exp(-g*z[...,None])
                       -w*np.exp(g*z[...,None])), axis=-1)
    right = np.sum(S * ((inc+w)*np.exp(-g*z[...,None])), axis=-1)
    return np.where(z < 0, left, right)


def diagnostics(sol, order=400):
    a, g, w, inc = sol['a'], sol['gamma'], sol['w'], sol['incident']
    xM, qM = quadrature(sol['screen'], order)
    xN, qN = quadrature(sol['aperture'], order)
    SM, SN = modes(xM,a,sol['K']), modes(xN,a,sol['K'])
    # At z=0, both faces on M have derivative inc1 - sum(g*w*s).
    err_M = SM @ (g*(inc+w))
    # On N, total-field jump is -2 sum(w*s). Derivative jump = 0 identically.
    jump_N = -2 * (SN @ w)
    # Relative L2 norms, normalized by incident trace L2 norms on [0,a]
    inc1_norm = np.linalg.norm(g*inc)
    inc0_norm = np.linalg.norm(inc)
    m_rel = np.sqrt(np.sum(qM*np.abs(err_M)**2)) / inc1_norm
    n_rel = np.sqrt(np.sum(qN*np.abs(jump_N)**2)) / inc0_norm
    beta = -g.imag
    prop = (np.abs(g.real) < 1e-9 * max(1,abs(sol['k']))) & (beta > 0)
    p = np.flatnonzero(np.abs(inc)>0)
    if len(p)!=1 or not prop[p[0]]:
        energy = None
    else:
        R, T = -w, inc+w
        pin = beta[p[0]]*abs(inc[p[0]])**2
        reflected = np.sum(beta[prop]*np.abs(R[prop])**2)/pin
        transmitted = np.sum(beta[prop]*np.abs(T[prop])**2)/pin
        energy = (reflected, transmitted, reflected+transmitted)
    return {'neumann_M_relative_L2':m_rel,
            'field_jump_N_relative_L2':n_rel,
            'derivative_jump_N':'identically zero by modal construction',
            'energy_R_T_sum':energy}


def plot_field(sol, zextent=None, nx=180, nz=420):
    a = sol['a']
    if zextent is None:
        zextent = 2*a
    x = np.linspace(0,a,nx)
    z = np.linspace(-zextent,zextent,nz)
    Z, X = np.meshgrid(z,x)
    U = field(sol,X,Z)
    figs, axes = plt.subplots(1,3,figsize=(16,4.6),constrained_layout=True)
    for ax, data, label, cmap in zip(
        axes, [U.real, np.abs(U), np.angle(U)],
        ['Re u', '|u|', 'arg u (rad)'],
        ['RdBu_r','viridis','twilight']):
        im = ax.pcolormesh(z/a,x/a,data,shading='auto',cmap=cmap)
        for l,r in sol['screen']:
            ax.plot([0,0],[l/a,r/a],color='black',lw=4)
        ax.set_xlabel('z/a')
        ax.set_ylabel('x/a')
        ax.set_title(label)
        figs.colorbar(im,ax=ax)
    return figs


def convergence(a,k,screen,incident_mode,K_values=(10,20,30,40)):
    print('K     w_0                 w_1                 BC_M      BC_N      energy')
    for K in K_values:
        sol=solve_screen(a,k,K,screen,incident_mode)
        d=diagnostics(sol)
        energy=d['energy_R_T_sum']
        energy_sum=energy[2] if energy is not None else float('nan')
        print(f'{K:2d}  {sol["w"][0]: .5g}  {sol["w"][1]: .5g}  '
              f'{d["neumann_M_relative_L2"]:.2e}  '
              f'{d["field_jump_N_relative_L2"]:.2e}  {energy_sum:.6f}')


if __name__ == '__main__':
    a=0.005
    k=116.7
    K=40
    screen=[(0.0,a/2)]
    incident_mode=0
    sol=solve_screen(a,k,K,screen,incident_mode)
    d=diagnostics(sol)
    print('First scattering coefficients:')
    for n,c in enumerate(sol['w'][:10]):
        print(f'w_{n} = {c.real:+.8f} {c.imag:+.8f}j')
    print('\nDiagnostics:',d)
    print('\nConvergence study:')
    convergence(a,k,screen,incident_mode)
    plot_field(sol)
    plt.show()
