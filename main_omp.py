import pulser
import emu_mps
import numpy as np
import logging #used to turn off logging in emu_mps
from pulser.devices import AnalogDevice
import sys, os
import statistics
import pickle
from glob import glob
from RydUtils import *
import matplotlib.pyplot as pl
import torch
from pathlib import Path

num_devs = torch.cuda.device_count()
NUM_GPUS = num_devs #len(cuda_visible.split(",")) if cuda_visible else 0
print(f"NUM GPUS = {NUM_GPUS}")

path_to_datafolder = "./data/"

# Physical parameters
Lx, Ly = 3, 3 # if the system is periodic along the two sides, both need to be even numbers for the interleaved sublattices
is_NNN = True
is_periodic = False
U = 2.0 * np.pi
Omega_max = 2.0 * U
delta_0 = -6 * Omega_max / 2
delta_f = 1 * Omega_max / 2
t_rise = 500
t_fall = 1000
sweep_factor = 1
mult_factor = 0.01 # percentage number about nominal distance within which displacements are allowed
dt = 10
include_noise = False
extra_str = "Plain" if not include_noise else "Noise"
# **register**: Thermal fluctuations in the
# register positions, parametrized by ``temperature``, ``trap_waist``
# and, ``trap_depth``, which must all be defined.

# (1) Plane standard deviation fluctuation given by:
# :math:`\sigma^{xy} = \sqrt{\frac{T w²}{4 U_{trap}}}`, where T is
# temperature, w is the trap waist and :math:`U_{trap}` is
# the trap depth.

# (2) Off plane standard deviation fluctuation given by:
# :math:`\sigma^z = \frac{\pi}{\lambda}\sqrt{2} w \sigma^{xy}`, where
# :math:`\lambda` is the trap wavelength with a constant value of 0.85 µm.
noise_dict = { # all the data here is in microKelvins
    "runs": None,
    "trap_waist": 0,
    "trap_depth": None,
    "temperature": 0.,
    "relaxation_rate": .0, 
    "dephasing_rate": .0
}
if include_noise:
    noise_dict = { # all the data here is in microKelvins (https://www.nature.com/articles/s41597-024-02926-9)
        "runs": 20,
        #"samples_per_run": 5,
        "trap_waist": 1.,
        "trap_depth": 1000.,
        "temperature": 50.,
        "relaxation_rate": .01, 
        "dephasing_rate": .1
    }
    extra_str = "Noise"

# noise modelling (NEED TO DISCUSS WITH EXPERIMENTALISTS TO KNOW WHAT NOISE IS MOST RELEVANT AND LEAST COMPROMISING TO THE METHOD)
noise = pulser.NoiseModel(**noise_dict)

datafolder_name = extra_str+"_U_{:.8f}_delta0_{:.8f}_deltaf_{:.8f}_trise_{:d}_tfall_{:d}_dt_{:d}_sweepfct_{:d}_mult_factor_{:.3f}_runs_{}_trapw_{:.4f}_trapd_{}_temp_{:.4f}_relax_r_{:.4f}_deph_r_{:.4f}/Lx_{:d}_Ly_{:d}/".format(
    U, delta_0, delta_f, t_rise, t_fall, dt, sweep_factor, mult_factor, "{:d}".format(noise_dict["runs"]) if noise_dict["runs"] is not None else "None", noise_dict["trap_waist"], 
    "{:.2f}".format(noise_dict["trap_depth"]) if noise_dict["trap_depth"] is not None else "None", noise_dict["temperature"], noise_dict["relaxation_rate"], noise_dict["dephasing_rate"], Lx, Ly
)

# create the folders recursively if it doesn't already exist
# fetch the actual number of iterations already performed
offset = 0
path_to_files = path_to_datafolder + datafolder_name
if not os.path.isdir(path_to_files):
    os.makedirs(path_to_files,exist_ok=True)
else:
    list_ordered_corrs = sorted(glob(path_to_files+"CorrFunc_dict_*"), key=lambda x: os.path.getctime(x))
    try:
        file_recent = list_ordered_corrs[-1]
        offset = int(file_recent.split("_it_")[-1].split(".")[0]) + 1
    except (ValueError,IndexError) as err:
        pass

print(f"offset = {offset}")
start_val_terminal = int(sys.argv[1])
offset += start_val_terminal
interval_sims = int(sys.argv[2])
# number of runs to build statistics and average the noise channels
nruns = interval_sims

# lattice bonds
edges, NN_len, NNN_len = tup_edges(Lx,Ly,is_NNN=is_NNN,is_periodic=is_periodic) # this function outputs the edges of a lattice ordered along Lx first, then Ly.
edges = np.array(edges)
print(f"edges = {edges}")

# setting the Rydberg blockade radius based off the maximum Rabi frequency (experimentally-inspired device)
R_interatomic = AnalogDevice.rydberg_blockade_radius(Omega_max / 2)
print(f"R_atomic = {R_interatomic}")
# setting up the register object (loops over x first, and then y)
coords = np.array([[i,j] for j in range(Ly) for i in range(Lx)],dtype=np.float64)
coords *= R_interatomic
print(f"coords = {coords}")
basis = ("r", "g") # basis set
# state to calculate the fidelity with
afm_pure_state_strs = ["".join("r" if (x + y) % 2 == 0 else "g" for x in range(Lx)) for y in range(Ly)] #["rg"*int(Lx//2) if ii%2==0 else "gr"*int(Lx//2) for ii in range(Ly)]
afm_pure_state_str = "".join(afm_pure_state_strs)
afm_string_pure = {afm_pure_state_str: 1.0} # |101010..10> in ground-rydberg basis
# the AFM state with -1 sign difference
afm_pure_state_strs_2 = ["".join("g" if (x + y) % 2 == 0 else "r" for x in range(Lx)) for y in range(Ly)] #["gr"*int(Lx//2) if ii%2==0 else "rg"*int(Lx//2) for ii in range(Ly)]
afm_pure_state_str_2 = "".join(afm_pure_state_strs_2)
afm_string_pure_2 = {afm_pure_state_str_2: 1.0} # |101010..10> in ground-rydberg basis

results = []
# binning the results of the simulations leading to noisy wave function estimations
for ii in range(nruns):
    # should be a different lattice configuration here each time
    random_disps = np.random.rand(Ly*Lx,2) * mult_factor * R_interatomic
    random_disps -= np.mean(random_disps, axis=0, keepdims=True)
    coord_displ = coords+random_disps
    coord_diff = coord_displ[:, None, :] - coord_displ[None, :, :]  # shape (N, N, d) <----- make this for periodic boundary conditions
    # coord_diff = np.sqrt(np.sum(coord_diff**2, axis=-1))
    coord_diff = np.linalg.norm(coord_diff, axis=-1)
    NN_coords_diff = coord_diff[edges[:NN_len][:,0], edges[:NN_len][:,1]]
    NNN_coords_diff = coord_diff[edges[NN_len:][:,0], edges[NN_len:][:,1]]
    print(f"ii = {ii} and coords = {NN_coords_diff}, {NNN_coords_diff} and shape = {NN_coords_diff.shape}")

    del random_disps
    reg = pulser.Register.from_coordinates(coord_displ,prefix='q')
    # reg.draw(blockade_radius=R_interatomic, draw_graph=True, draw_half_radius=True) #draw blockade radius as 0, since we will mask interactions in the MPSConfig

    # this is a ramp that brings the system from a PM state to an AFM state (https://journals.aps.org/prx/pdf/10.1103/PhysRevX.8.021070)
    seq = afm_sequence_from_register(
        reg, Omega_max, delta_0, delta_f, t_rise, t_fall, sweep_factor, AnalogDevice
    )
    if ii==0:
        print(f"Total protocol duration = {seq.get_duration()}")

    # full time window defining the time ramp
    times = np.arange(dt, seq.get_duration()+1e-8, dt, dtype=np.float64) #need to include last value.
    times /= seq.get_duration() # needs to be within [0,1]
    magnetization = emu_mps.Occupation(evaluation_times=times) # definition of the magnetization operator

    # checking out and compiling the fidelity of the time-evolved state with respect to the pure AFM state 
    nqubits = len(seq.register.qubit_ids) # number of qubits in the register
    assert len(afm_pure_state_str)==nqubits, "The state to compare with must have the same number of qubits as in the register"
    # afm_string_pure = {"rg"*(nqubits//2): 1.0}
    afm_mps_state = emu_mps.MPS.from_state_amplitudes(
        eigenstates=basis, amplitudes=afm_string_pure
    )
    fidelity_mps_pure = emu_mps.Fidelity(evaluation_times=times, state=afm_mps_state, tag_suffix="1")
    afm_mps_state_2 = emu_mps.MPS.from_state_amplitudes(
        eigenstates=basis, amplitudes=afm_string_pure_2
    )
    fidelity_mps_pure_2 = emu_mps.Fidelity(evaluation_times=times, state=afm_mps_state_2, tag_suffix="2")

    # sampling/binning the most prominent states of the ground state wave function
    sampling_times = 1000
    bitstrings = emu_mps.BitStrings(evaluation_times=times, num_shots=sampling_times)

    # defining the correlation function object to compute the time-dependent spin-spin correlation function
    correlation_matrix = emu_mps.CorrelationMatrix(evaluation_times=times)

    #define config and backend
    config = emu_mps.MPSConfig( # dt defaults to 10ns
        dt=dt,
        noise_model=noise,
        optimize_qubit_ordering=False, #qubist ordering will not converge for 2 qubits
        num_gpus_to_use=NUM_GPUS, #small systems are faster on cpu
        interaction_cutoff=1e-3, # interaction cut-off to reduce the computational burden
        #initial_state=initial_state,
        observables=[magnetization, fidelity_mps_pure, fidelity_mps_pure_2, bitstrings, correlation_matrix],#[magnetization, fidelity_mps_pure, fidelity_mps_pure_2, bitstrings, correlation_matrix],
        log_level = logging.WARN, #don't print stuff for the many runs
        log_file=Path("emu_mps_run.log")
    )
    backend = emu_mps.MPSBackend(seq, config=config)
    
    res = backend.run()
    results.append(res) # nruns in noise object improve statistics...

    # print(res.get_tagged_results()["fidelity_1"])
    print(res.get_tagged_results()["occupation"])

    # contains the NN relative distances 
    # with open(path_to_files+"/NN_diff_dict_it_{ii}.pkl".format(ii=(ii+offset)), "wb") as tf:
    #     pickle.dump(NN_coords_diff, tf)
    # # contains the NNN relative distances 
    # with open(path_to_files+"/NNN_diff_dict_it_{ii}.pkl".format(ii=(ii+offset)), "wb") as tf:
    #     pickle.dump(NNN_coords_diff, tf)
    # to be loaded for the register
    with open(path_to_files+"/Reg_dict_it_{ii}.pkl".format(ii=(ii+offset)), "wb") as tf:
        pickle.dump(coord_displ, tf)

def median_qubit_density(qubit_density_values: list[list[float]]):
    return [statistics.median(qubit_density[qubit_index] for qubit_density in qubit_density_values) for qubit_index in range(Lx*Ly)]

# API for kwargs of `Results.aggregate` is `callback_name=callable_aggregator`
aggregated_median_qubit_density = pulser.backend.Results.aggregate(results, occupation=median_qubit_density)
# aggregated_median_qubit_density.get_result(magnetization.tag, 100/seq.get_duration())[0] # median magnetization of qubit 0 at time 100ns

def set_density(qubit_density_values: list[list[float]]):
    return [set(qubit_density[qubit_index] for qubit_density in qubit_density_values) for qubit_index in range(Lx*Ly)]

aggregated_set_qubit_density = pulser.backend.Results.aggregate(results, occupation=set_density)
# aggregated_median_qubit_density.get_result(magnetization.tag, 100/seq.get_duration())[0]
# The extra 0.999 value comes from floating-point maths, Monte-Carlo logic and state renormalization.

def densities(results, n):
    return [density[0] for density in pulser.backend.Results.aggregate(results[:n]).occupation]

# expected = [np.exp(-1*t*seq.get_duration()/1000) for t in times]
aggregated_results = pulser.backend.Results.aggregate(results)
magnetization_times = aggregated_results.get_result_times("occupation")
magnetization_values = np.array(aggregated_results.get_tagged_results()["occupation"]) #["correlation_matrix"]
#print(magnetization_values)
dict_corr = {}
for ii,res in enumerate(results):
    res_stats = np.array(res.get_tagged_results()["statistics"])
    res_fidelity = np.array(res.get_tagged_results()["fidelity_1"])
    #res_fidelity_2 = np.array(res.get_tagged_results()["fidelity_2"])
    res_mag = np.array(res.get_tagged_results()["occupation"])
    # res.get_tagged_results()["correlation_matrix"] ----> complete connected correlation function
    res_NN_edgs = np.array(res.get_tagged_results()["correlation_matrix"])[:, edges[:NN_len, 0], edges[:NN_len, 1]]
    print("corr func NN = ", res_NN_edgs)
    res_NNN_edgs = np.array(res.get_tagged_results()["correlation_matrix"])[:, edges[NN_len:, 0], edges[NN_len:, 1]]
    print("corr func NNN = ", res_NNN_edgs)
    # dictionary of observables saved for all the time steps defining the ramp, for a given simulation in the container results.
    dict_corr[ii] = {"CorrFunc": res_NN_edgs, "CorrFunc2": res_NNN_edgs, "Mag": res_mag, "Fidelity": res_fidelity, "Stats": res_stats}

for ii in range(nruns):
    # saving the results for each instances of simulation
    with open(path_to_files+"/CorrFunc_dict_it_{ii}.pkl".format(ii=(ii+offset)), "wb") as tf:
        pickle.dump(dict_corr[ii]["CorrFunc"], tf) # SHOULD SAVE HERE THE NN CORR FUNCTIONS ONLY <--------------------------------------
    with open(path_to_files+"/CorrFunc_NNN_dict_it_{ii}.pkl".format(ii=(ii+offset)), "wb") as tf:
        pickle.dump(dict_corr[ii]["CorrFunc2"], tf)
    with open(path_to_files+"/Mag_dict_it_{ii}.pkl".format(ii=(ii+offset)), "wb") as tf:
        pickle.dump(dict_corr[ii]["Mag"], tf)
    with open(path_to_files+"/Fidelity_dict_it_{ii}.pkl".format(ii=(ii+offset)), "wb") as tf:
        pickle.dump(dict_corr[ii]["Fidelity"], tf)
    with open(path_to_files+"/Stats_dict_it_{ii}.pkl".format(ii=(ii+offset)), "wb") as tf:
        pickle.dump(dict_corr[ii]["Stats"], tf)

del dict_corr

times = times*seq.get_duration() # time rescaling
# pl.plot(times, expected, label="expected")
for n in [10, 20, 50]:
    pl.plot(times, densities(results, n), label=f"n = {n}")
pl.xlabel("Time [ns]")
pl.ylabel("Occupation")
pl.title("Occupation of the excited state of the first atom")
pl.legend(loc="upper right")
pl.tight_layout()

# rescaling the time
real_times = np.array(magnetization_times) * seq.get_duration()

fig, ax = pl.subplots(figsize=(8, 4), layout="constrained")

num_time_points = len(magnetization_values)
x, y = np.meshgrid(np.arange(num_time_points), np.arange(1, Lx*Ly + 1))
im = pl.pcolormesh(real_times, y, magnetization_values.T, shading="auto")
ax.set_xlabel("Time [ns]")
ax.set_ylabel("Qubit")
ax.set_title("State Density")
cb = fig.colorbar(im, ax=ax)

pl.show()