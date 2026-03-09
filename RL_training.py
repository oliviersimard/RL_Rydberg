import sys, os
sys.path.insert(0, os.path.dirname(__file__)) # to ensure that the emu_mps package is the one I modified, located in the same folder !
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from ryd_utils.emu_mps.mps_backend_impl import MPSBackendImpl, MPS, MPO, PulserData, Statistics, Results
from ryd_utils.emu_mps import CorrelationMatrix, MPSConfig, Fidelity, BitStrings
from pulser.devices import AnalogDevice
from pulser import NoiseModel, Register, Sequence, Pulse, waveforms
import logging
from pathlib import Path
from ryd_utils import *

DTYPE = torch.float32
torch.set_default_dtype(DTYPE)

if __name__=="__main__":

    num_devs = torch.cuda.device_count()
    NUM_GPUS = num_devs #len(cuda_visible.split(",")) if cuda_visible else 0
    print(f"NUM GPUS = {NUM_GPUS}")

    path_to_datafolder = "./data/"
    model_filename = "./models/ppo_afm_controller"

    # loading the command line parameters
    try:
        batch_size, n_epochs, n_steps, gamma, ent_coef = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
        n_layers, pi, vf = int(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8])
        dt, segment_steps = int(sys.argv[9]), int(sys.argv[10])
    except: # default values
        batch_size, n_epochs, n_steps, gamma, ent_coef = 32, 10, 20, 0.99, 0.01
        n_layers, pi, vf = 4, 64, 64
        dt, segment_steps = 10, 20

    # Physical parameters
    Lx, Ly = 3, 3 # if the system is periodic along the two sides, both need to be even numbers for the interleaved sublattices
    is_NNN = True
    is_periodic = False
    U = 2.0 * np.pi
    Omega_max = 2.0 * U # 2.0 * U
    delta_0 = -6 * Omega_max / 2
    delta_f = 1 * Omega_max / 2
    clck_rate = AnalogDevice.channels['rydberg_global'].clock_period
    t_sim = 2200
    assert t_sim % clck_rate == 0, "The total duration of the simulation should be modulo the clock rate of the atomic array."
    mult_factor = 0.01 # percentage number about nominal distance within which displacements are allowed
    max_segment = t_sim // dt
    eval_times = [t / t_sim for t in np.arange(0.0, t_sim+dt, dt)]
    max_segment //= segment_steps
    assert t_sim % (dt * segment_steps) == 0, "The total simulation needs to be a multiplicative of both `dt' and `segment_steps'."
    include_noise = False
    extra_str = "Plain" if not include_noise else "Noise"
    model_filename_extra = "_Lx_{:d}_Ly_{:d}_U_{:.4f}_delta0_{:.4f}_deltaf_{:.4f}_tsim_{:d}_multfct_{:.4f}_dt_{:d}_max_seg_{:d}_seg_steps_{:d}_pi_{:d}_vf_{:d}_nlay_{:d}_isNNN_{}_isPeriod_{}_inclNoise_{}".format(
        Lx, Ly, U, delta_0, delta_f, t_sim, mult_factor, dt, max_segment, segment_steps, pi, vf, n_layers, is_NNN, is_periodic, include_noise
    )
    model_filename += model_filename_extra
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
    noise = NoiseModel(**noise_dict)

    # setting the Rydberg blockade radius based off the maximum Rabi frequency (experimentally-inspired device)
    R_interatomic = AnalogDevice.rydberg_blockade_radius(Omega_max / 2)
    print(f"R_atomic = {R_interatomic}")
    # setting up the register object (loops over x first, and then y)
    coords = np.array([[i,j] for j in range(Ly) for i in range(Lx)],dtype=np.float32)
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
    
    # should be a different lattice configuration here each time
    random_disps = np.random.rand(Ly*Lx,2) * mult_factor * R_interatomic
    random_disps -= np.mean(random_disps, axis=0, keepdims=True)
    coord_displ = coords+random_disps
    
    reg = Register.from_coordinates(coord_displ,prefix='q')

    afm_mps_state = MPS.from_state_amplitudes(
        eigenstates=basis, amplitudes=afm_string_pure
    )
    fidelity_mps_pure = Fidelity(state=afm_mps_state, evaluation_times=eval_times, tag_suffix="1")
    afm_mps_state_2 = MPS.from_state_amplitudes(
        eigenstates=basis, amplitudes=afm_string_pure_2
    )
    fidelity_mps_pure_2 = Fidelity(state=afm_mps_state_2, evaluation_times=eval_times, tag_suffix="2")

    # sampling/binning the most prominent states of the ground state wave function
    sampling_times = 1000
    bitstrings = BitStrings(num_shots=sampling_times, evaluation_times=eval_times)

    # defining the correlation function object to compute the time-dependent spin-spin correlation function
    correlation_matrix = CorrelationMatrix(evaluation_times=eval_times)

    pm_pure_state_str = "".join(["g"]*Lx*Ly)
    pm_pure_state = {pm_pure_state_str: 1.0}
    pm_mps_pure = MPS.from_state_amplitudes(eigenstates=basis, amplitudes=pm_pure_state)
    #define config and backend
    config = MPSConfig( # dt defaults to 10ns
        dt=dt,
        noise_model=noise,
        optimize_qubit_ordering=False, #qubist ordering will not converge for 2 qubits
        num_gpus_to_use=NUM_GPUS, #small systems are faster on cpu
        interaction_cutoff=1e-3, # interaction cut-off to reduce the computational burden
        initial_state=pm_mps_pure,
        observables=[fidelity_mps_pure, fidelity_mps_pure_2, bitstrings, correlation_matrix],
        log_level = logging.WARN, #don't print stuff for the many runs
        log_file=Path("emu_mps_run.log")
    )
    # Build static geometry
    #reg = Register.from_coordinates(coords)
    seq = Sequence(reg, AnalogDevice)
    seq.declare_channel("rydberg", "rydberg_global")

    # Minimal dummy pulse
    dummy = Pulse.ConstantAmplitude(
        0.0,
        waveforms.ConstantWaveform(t_sim, 0.0), # dt here must be at least 16ns
        0.0,
    )

    seq.add(dummy, "rydberg")

    # SHOULD FORCE THE INITIAL STATE TO ALWAYS START FROM AN PM STATE AT THE BEGINNING ---<<<<<<<<<< TO DO. 

    # Create PulserData
    initial_pulser_data = PulserData(
        sequence=seq,
        config=config,
        dt=dt
    )

    # Build RL env
    env = DummyVecEnv([
        lambda: QuantumPulseEnv(config, initial_pulser_data, Lx, Ly, Omega_max, 
                                segment_steps=segment_steps, max_segments=max_segment)
    ])

    policy_kwargs = dict(
        activation_fn=torch.nn.Tanh,
        net_arch=[dict(pi=[pi]*n_layers, vf=[vf]*n_layers)]
    )

    model_path = Path(model_filename+".zip")
    if model_path.exists():
        print("Loading existing model...")
        model = PPO.load(model_path, env=env)
    else:
        print("Creating new model...")
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            learning_rate=3e-4,
            n_steps=n_steps*max_segment, # Collect n_steps transitions. Freeze that dataset
            batch_size=batch_size,
            gamma=gamma,          # long-term focus
            ent_coef=ent_coef,
            n_epochs=n_epochs, # Perform n_epochs passes over that same data
            policy_kwargs=policy_kwargs
        )

    total_params = sum(p.numel() for p in model.policy.parameters())
    trainable_params = sum(p.numel() for p in model.policy.parameters() if p.requires_grad)

    print(f"Total parameters: {total_params}")
    print(f"Trainable parameters: {trainable_params}")

    model.learn(total_timesteps=max_segment*1000)

    model.save(model_filename)

    obs = env.reset()

    actions = []
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=False)
        actions.append(action)
        obs, reward, done, _ = env.step(action)
        print(f"obs = {obs}")

    np.save("./AFM_optimized_actions"+model_filename_extra+".npy", actions)

# def step(self, action):

#     slope_factor_omega = -1.0 + 0.1 * action[0]
#     slope_factor_delta = -1.0 + 0.1 * action[1]

#     omega_seg = torch.ones(
#         self.segment_steps,
#         self.backend.state.n_qudits,
#         device=self.backend.state.factors[0].device
#     ) * slope_factor_omega

#     delta_seg = torch.ones(
#         self.segment_steps,
#         self.backend.state.n_qudits,
#         device=self.backend.state.factors[0].device
#     ) * slope_factor_delta

#     phi_seg = torch.zeros_like(omega_seg)

#     with torch.no_grad():
#         self.backend.evolve_segment(
#             omega_seg, delta_seg, phi_seg
#         )

#     afm = compute_afm_signature(self.backend.state)
#     corr = compute_spin_spin_reward(self.backend.state, self.backend.hamiltonian) # should be a scalar value

#     # Long-term weighting
#     reward = (self.gamma_long ** self.current_segment) * afm
#     reward += (self.gamma_long ** self.current_segment) * corr

#     self.current_segment += 1
#     done = self.current_segment >= self.max_segments

#     return self._get_obs(), reward, done, False, {}
