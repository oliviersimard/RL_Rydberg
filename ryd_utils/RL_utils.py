import sys, os
sys.path.insert(0, os.path.dirname(__file__)) # to ensure that the emu_mps package is the one I modified, located in the same folder !
import gymnasium as gym
import numpy as np
import torch
from .emu_mps.mps_backend_impl import MPSBackendImpl, PulserData, Statistics, Results
from .emu_mps import MPSConfig
from .emu_mps import optimatrix as optimat
from typing import List, AnyStr, Tuple
from .Rydberg_utils import *

DTYPE = torch.float32
torch.set_default_dtype(DTYPE)

class QuantumPulseEnv(gym.Env):

    def __init__(self, config: MPSConfig, initial_pulser_data: PulserData, Lx: int, Ly: int, Omega_max: float,
                 *,
                 segment_steps: int=4,
                 max_segments: int=20,
                 basis: Tuple[AnyStr,...] = ("r", "g")):

        super().__init__()

        self.segment_steps = segment_steps
        self.max_segments = max_segments
        self.basis = basis
        self.Lx = Lx
        self.Ly = Ly
        self.Omega_max = Omega_max

        self.current_omega = 0.0
        self.current_delta = 0.0   # or 0 if preferred
        self.previous_afm = 0.0
        self.previous_fidelity = 0.0
        # self.previous_corr_afm = 0.0

        self.backend = MPSBackendImpl(config, initial_pulser_data)
        self.backend.init()
        # the very final time
        self.backend.target_last_time = initial_pulser_data.target_times[-1]

        # # Action: discrete slope scaling
        # self.action_space = gym.spaces.MultiDiscrete([21,21])

        # Action: continuous slope scaling
        self.action_space = gym.spaces.Box(
            low=np.array([-1.0,-1.0]), # valid range of lower bounds on the actions
            high=np.array([1.0,1.0]),
            shape=(2,),
            dtype=np.float32)

        # Observation: simple global observables
        self.observation_space = gym.spaces.Box(
            low=np.array([0.0,0.0]), # valid range of lower bounds on the observations in the order [afm, corr_afm, fid]
            high=np.array([1.0,1.0]), # valid range of lower bounds on the observations
            shape=(2,),
            dtype=np.float32
        )

        self.current_segment = 0

    # -------------------------------------------------------

    def reset(self, seed=None, options=None): # this function resets the environement once one full run of the time ramp has been simulaated and used for learning process 
        print(f"Resetting simulation : target_last_time = {self.backend.target_last_time} and {self.backend.timestep_index}")
        self.backend.timestep_index = 0
        # Need to reset the interaction matrix from which the Hamiltonian is updated. Departing from the same initail state.
        self.qubit_permutation = (
            optimat.minimize_bandwidth(self.backend.pulser_data.full_interaction_matrix)
            if self.backend.config.optimize_qubit_ordering
            else optimat.eye_permutation(self.backend.qubit_count)
        )
        self.full_interaction_matrix = optimat.permute_tensor(
            self.backend.pulser_data.full_interaction_matrix, self.qubit_permutation
        )
        self.masked_interaction_matrix = optimat.permute_tensor(
            self.backend.pulser_data.masked_interaction_matrix, self.backend.qubit_permutation
        )
        self.backend.results = Results(
            atom_order=optimat.permute_tuple(
                self.backend.pulser_data.qubit_ids, self.backend.qubit_permutation
            ),
            total_duration=self.backend.target_last_time, ## MODIFICATION : self.target_times[-1]
        )
        self.backend.statistics = Statistics(
            evaluation_times=[t / self.backend.target_last_time for t in self.backend.target_times], ## MODIFICATION : [t / self.target_times[-1] for t in self.target_times]
            data=[],
            timestep_count=self.backend.timestep_count,
        )
        self.backend.init()  # reset state, i.e, prepare the initial Hamiltonian once again 
        self.current_segment = 0
        self.current_omega = 0.0
        self.current_delta = 0.0

        self.previous_afm = 0.0
        self.previous_fidelity = 0.0
        self.previous_corr_afm = 0.0
        return self._get_obs(), {}

    # -------------------------------------------------------

    def step(self, action):
        """
        The actions should change the end value of the Omega and delta sequences only, since they are made up in 
        a piece-wise fashion.
        
        :param self: 
        :param action: 
        """
        # Map discrete action to small incremental slope
        delta_omega = action[0]
        delta_delta = action[1]
        # print(f"delta_omega = {delta_omega} and delta_delta = {delta_delta}")

        # New target values
        new_omega = self.current_omega + delta_omega
        new_delta = self.current_delta + delta_delta

        # Clip to physical bounds
        new_omega = np.clip(new_omega, -self.Omega_max, self.Omega_max, dtype=np.float64) #np.clip(new_omega, 0.0, Omega_max, dtype=np.float64)
        new_delta = np.clip(new_delta, -6*self.Omega_max, 6*self.Omega_max, dtype=np.float64)
        # print(f"new_omega = {new_omega}, current_omega = {self.current_omega} and new_delta = {new_delta}, current_delta = {self.current_delta}")

        device = self.backend.state.factors[0].device
        # Build ramp segment
        omega_seg = torch.linspace(
            self.current_omega,
            new_omega,
            self.segment_steps,
            device=device,
            dtype=torch.complex128
        ).unsqueeze(1).repeat(1, self.backend.state.n_qudits)

        delta_seg = torch.linspace(
            self.current_delta,
            new_delta,
            self.segment_steps,
            device=device,
            dtype=torch.complex128
        ).unsqueeze(1).repeat(1, self.backend.state.n_qudits)

        phi_seg = torch.zeros_like(omega_seg,dtype=torch.complex128)

        t_index = self.backend.timestep_index
        self.backend.omega[t_index:t_index+self.segment_steps,:] = omega_seg
        self.backend.delta[t_index:t_index+self.segment_steps,:] = delta_seg
        self.backend.phi[t_index:t_index+self.segment_steps,:] = phi_seg
        # print(f"t_index = {t_index} and omega_seq = {self.backend.omega.shape} and {self.backend.delta.shape} and {omega_seg.shape}")

        print(f"current_segment = {self.current_segment} and max_segment = {self.max_segments}")
        # Evolve this incremental segment
        with torch.no_grad():
            self.backend.init_baths()
            self.backend.evolve_segment( # self.timestep_index is updated in the fucntion sweep_complete() inside progress()
                self.segment_steps, self.current_segment
            )

        # Update stored values
        self.current_omega = float(new_omega)
        self.current_delta = float(new_delta)

        #### SAVING THE OBSERVABLES FROM THE EVALUATION TIMES WHICH ARE COMPRISED IN THE ARRAY OF ACCESSIBLE TIMES.
        # Compute reward
        new_afm = compute_afm_signature(self.backend.state)
        reward = new_afm #- self.previous_afm
        # self.previous_afm = new_afm
        
        new_corr_afm = compute_spin_spin_reward(self.backend.state, self.backend.hamiltonian, self.Lx, self.Ly) # should be a scalar value
        # reward += new_corr_afm #- self.previous_corr_afm
        # self.previous_corr_afm = new_corr_afm

        new_fidelity_rwrd = compute_fidelity(self.backend)
        reward += new_fidelity_rwrd #- self.previous_fidelity
        self.previous_fidelity = new_fidelity_rwrd
        print(f"Total reward = {reward}")

        self.current_segment += 1
        done = self.current_segment >= self.max_segments # the done here should mean that THE FULL TIME SEQUENCE HAS BEEN CARRIED OUT

        # if done:
        #     new_fidelity_rwrd = compute_fidelity(self.backend)
        #     reward += new_fidelity_rwrd
        #     print(f"Total reward = {reward} ")

        print(f"afm = {new_afm}, new_corr_afm = {new_corr_afm} and fidelity = {new_fidelity_rwrd}")

        return self._get_obs(), reward, done, False, {}

    # -------------------------------------------------------

    def _get_obs(self):

        N = self.backend.state.n_qudits
        afm = compute_afm_signature(self.backend.state)
        # corr_afm = compute_spin_spin_reward(self.backend.state, self.backend.hamiltonian, self.Lx, self.Ly)
        fid = self.previous_fidelity #compute_fidelity(self.backend)
        # ent = 0
        # for ii in np.arange(N):
        #     ent += self.backend.state.entanglement_entropy(ii)
        # ent /= N

        return torch.tensor([afm, fid], dtype=DTYPE)