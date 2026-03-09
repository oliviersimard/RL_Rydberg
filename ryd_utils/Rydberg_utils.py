import numpy as np
from scipy.linalg import norm
import pulser
from typing import Any
from .emu_mps import CorrelationMatrix, Occupation
from .emu_mps.mps_backend_impl import MPS, MPO, MPSBackendImpl
import torch

__all__ = ["tup_edges", "afm_sequence_from_register", "compute_afm_signature", "compute_spin_spin_reward", "compute_fidelity"]

def tup_edges(Lx,Ly,*,is_NNN=False,is_periodic=True):
    a1, a2 = np.array([1.,0.]), np.array([0.,1.]) # rectangular lattice
    coordinates = []
    for y in range(Ly):
        for x in range(Lx):
            a_tmp = x*a1+y*a2
            coordinates.append(a_tmp)
    # create graph
    edges = []
    for idx_i in range(len(coordinates)):
        ii = coordinates[idx_i]
        for idx_j in range(len(coordinates)):
            jj = coordinates[idx_j]
            if is_periodic:
                dist_direct = norm(jj - ii)
                dist_yplus  = norm(jj - ii + a2 * Ly)
                dist_yminus = norm(jj - ii - a2 * Ly)
                dist_xplus  = norm(jj - ii + a1 * Lx)
                dist_xminus = norm(jj - ii - a1 * Lx)
                dist = min((dist_direct, dist_yplus, dist_yminus, dist_xplus, dist_xminus))
            else:
                dist = norm(jj-ii)
            edges.append((idx_i,idx_j,dist))
    paths_by_length = {}
    for ee in edges:
        path_length = np.round(ee[2],8)
        if path_length not in paths_by_length:
            paths_by_length[path_length] = []
        paths_by_length[path_length].append((ee[0], ee[1]))
    keys = sorted(list(paths_by_length.keys()))

    edges = None
    if not is_NNN:
        edges = paths_by_length[keys[1]]
    else:
        edges = paths_by_length[keys[1]] + paths_by_length[keys[2]]
    
    NN_len, NNN_len = len(paths_by_length[keys[1]]), len(paths_by_length[keys[2]])

    return edges, NN_len, NNN_len

def afm_sequence_from_register(
    reg: pulser.Register,
    Omega_max: float,
    delta_0: float,
    delta_f: float,
    t_rise: int,
    t_fall: int,
    factor_sweep: int,
    device: Any = pulser.devices.MockDevice,
) -> pulser.Sequence:
    """Sequence that creates AntiFerromagnetic State (AFM) for 1d chain of atoms using pulser.
    This function constructs a sequence of pulses to transition a system of qubits
    distributed in a 1D chain (represented by `reg`) into an AFM state using a specified device.
    The sequence consists of three phases: a rise, a sweep, and a fall.
    For more information, check this [arxiv article](https://arxiv.org/abs/1711.01185)."""

    t_sweep = (delta_f - delta_0) / (2 * np.pi * 10) * 1000 * factor_sweep
    rise = pulser.Pulse.ConstantDetuning(
        pulser.waveforms.RampWaveform(t_rise, 0.0, Omega_max), delta_0, 0.0
    )
    sweep = pulser.Pulse.ConstantAmplitude(
        Omega_max, pulser.waveforms.RampWaveform(int(t_sweep), delta_0, delta_f), 0.0
    )
    fall = pulser.Pulse.ConstantDetuning(
        pulser.waveforms.RampWaveform(t_fall, Omega_max, 0.0), delta_f, 0.0
    )

    seq = pulser.Sequence(reg, device)
    seq.declare_channel("ising_global", "rydberg_global")
    seq.add(rise, "ising_global")
    seq.add(sweep, "ising_global")
    seq.add(fall, "ising_global")

    return seq

# def compute_afm_signature(mps: MPS):
#     L = mps.n_qudits
#     afm = 0.0

#     dim = mps.dim
#     op = torch.zeros(1, dim, dim, dtype=torch.complex128, device=mps.factors[0].device)
#     op[0, 1, 1] = 1.0
#     exp_value = mps.expect_batch(op).real.view(-1).cpu()
#     for i in range(L):
#         n_i = exp_value[i]
#         afm += ((-1)**i) * n_i

#     val = abs(afm) / L
    
#     return np.float32(val)

def compute_afm_signature(mps: MPS):
    afm = 0.0
    L = mps.n_qudits
    dim = mps.dim
    op = torch.zeros(1, dim, dim, dtype=torch.complex128, device=mps.factors[0].device)
    op[0, 1, 1] = 1.0
    exp_value = mps.expect_batch(op).real.view(-1).cpu()
    print(f"EXP VAL = {exp_value}")
    for ii in range(L):
        afm += (-1)**ii * exp_value[ii]
        
    return np.float32(afm)/L

def compute_spin_spin_reward(mps: MPS, ham: MPO, Lx: int, Ly: int):
    """
    Computes staggered spin-spin structure factor S_AFM.
    """

    N = mps.n_qudits
    device = mps.factors[0].device

    corr = CorrelationMatrix()
    res = corr.apply(state=mps, hamiltonian=ham)
    mag = Occupation()
    res_mag = mag.apply(state=mps, hamiltonian=ham)
    total = 0.0

    for y in range(Ly):
        for x in range(Lx):
            i = x + Lx * y

            # Right neighbor
            if x < Lx - 1:
                j = (x + 1) + Lx * y
                total += res[i][j] - res_mag[i]*res_mag[j] #(1.0 - res[i][j])

            # Up neighbor
            if y < Ly - 1:
                j = x + Lx * (y + 1)
                total += res[i][j] - res_mag[i]*res_mag[j] #(1.0 - res[i][j])

    print(f"val = {total}")
    val = (total / N / N).real
    return np.float32(val)

def compute_fidelity(backend: MPSBackendImpl):
    fidelity_rwrd = 0.0
    # num_times = 0
    for obs in backend.config.observables:
        if "fidelity" in obs.__repr__():
            time_fetch = backend.current_time/backend.target_last_time
            fidelity = backend.results.get_result(obs, time_fetch)
            fidelity_rwrd += fidelity
            # num_times+=1
        
    return np.float32(fidelity_rwrd) # /num_times