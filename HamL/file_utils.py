import numpy as np
import torch
#dataloader
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from scipy.linalg import norm
import pickle

__all__=["split_string_around_substring","tup_edges","load_datasets_mag_NN_NNN_δ"]

def split_string_around_substring(s, substring):
    # Find the index of the first occurrence of the substring
    index = s.find(substring)
    
    if index != -1:
        # Split the string at the found index
        part1 = s[:index]
        part2 = s[index + len(substring):]
        return part1, part2
    else:
        # If no match is found, return the original string and an empty string
        return s, ""
    
def tup_edges(Lx,Ly,*,is_NNN=False):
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

def load_datasets_mag_NN_NNN_δ(num_realizations, Ls, time_jump, data_folder, R_interatomic, deltas, Omegas, *, incl_scnd=False, is_NNN=True, 
                               datasets = ["training", "validation", "test"], batch_sizes = [32, 32, 32], dtype=torch.float64):
    """
    Prepares the batches of data for training. It loads the training datasets and properly set up the `Dataloader` objects, 
    which consist in lists of `Data` objects.

        Args:
            num_realizations: total number of `Data` objects that will be split into training, validation and test sets.
            Ls: array of square lattice lengths describing the Rydberg arrays.
            data_folder: path string to the dataset folder.
            batch_sizes: array of batch sizes for the training, validation and test sets.

        Returns:
            A three-tuple of training, validation and test sets.
    """
    print(f"data folder = {data_folder}")
    train_loader, validation_loader, test_loader = None, None, None
    if incl_scnd:
        is_NNN=True
    for it in range(len(datasets)):
        data_list = []
        
        for L in Ls:
            Lx, Ly = L.split('x')
            Lx, Ly = int(Lx), int(Ly)
            edges, NN_len, NNN_len = tup_edges(Lx,Ly,is_NNN=is_NNN)
            num_edges = len(edges)
            num_nodes = Lx*Ly
            # Load datasets
            with open(data_folder + "/Combined_dict_{Lx}x{Ly}_{d}.pkl".format(Lx=Lx, Ly=Ly, d=datasets[it]), "rb") as tf:
                results_dict = pickle.load(tf)

            edge_index = torch.as_tensor(edges, dtype=torch.long).T

            for realization in range(num_realizations[it]):
                Reg = torch.as_tensor(results_dict[realization]['Reg'],dtype=dtype)
                coord_diff = Reg[:, None, :] - Reg[None, :, :]  # shape (N, N, d) <----- make this for periodic boundary conditions
                coord_diff = np.linalg.norm(coord_diff, axis=-1)
                NN_coords_diff = coord_diff[np.array(edges)[:NN_len,0], np.array(edges)[:NN_len,1]]
                # NNN_coords_diff = coord_diff[np.array(edges)[NN_len:,0], np.array(edges)[NN_len:,1]]
                DeltaRs =  torch.as_tensor(NN_coords_diff,dtype=dtype) - R_interatomic
                # DeltaRs = torch.tensor(results_dict[realization]['Rs']) - R_interatomic
                if not incl_scnd: # decide to include the second-nearest neighbor targets in the training or not
                    if not is_NNN:
                        edge_labels = torch.as_tensor(DeltaRs,dtype=dtype).reshape(-1,1)
                    else:
                        edge_labels = torch.as_tensor( # the NNN correlation functions are not associated to any couplings of the Hamiltonian, hence the zeros
                            np.concatenate(
                                (DeltaRs,torch.zeros(NNN_len)), axis=0
                            ), 
                            dtype=dtype
                            ).reshape(-1,1) # Jzzs remain constant
                else:
                    raise NotImplementedError("incl_scnd not implemented")
                # print(f"realization = {realization} gives edge labels = {edge_labels.shape}")
                # global sequence affecting all the nodes the same 
                x_labels = torch.as_tensor(np.concatenate(
                                (deltas,Omegas), axis=0), dtype=dtype
                                ).unsqueeze(dim=0).repeat(num_nodes,1) # shape (n_nodes,2*n_times)
                
                # print(f"realization = {realization} gives x_labels = {x_labels.shape}")
                x = torch.as_tensor(results_dict[realization]['Mg'][::time_jump,:],dtype=dtype).repeat(2,1).T # shape (n_nodes,n_times)
                # print(f"realization = {realization} gives x = {x.shape}")
                
                if not is_NNN:
                    edge_attr =  torch.as_tensor(results_dict[realization]['NN_corrs'][::time_jump,:],dtype=dtype).T # shape (n_edges,n_times)
                else:
                    edge_attr =  torch.as_tensor(
                            np.concatenate(
                                (torch.tensor(results_dict[realization]['NN_corrs'][::time_jump,:],dtype=dtype),
                                 torch.tensor(results_dict[realization]['NNN_corrs'][::time_jump,:],dtype=dtype)), axis=-1
                            ), 
                            dtype=dtype
                        ).T
                # print(f"realization = {realization} gives edge_attr = {edge_attr.shape}")

                graph = Data(
                    x = x, # node features
                    edge_index = edge_index,
                    edge_attr = edge_attr, # edge features
                    x_labels = x_labels,
                    edge_labels = edge_labels
                )

                data_list.append(graph)

                if realization==0:
                    print(f"For size {Lx}x{Ly} and dataset {datasets[it]}, x.shape = {x.shape}, x_labels.shape = {x_labels.shape}, edge_index.shape = {edge_index.shape}, edge_attr = {edge_attr.shape}")

        if datasets[it] == "training":
            train_loader = DataLoader(data_list, batch_size = batch_sizes[it])
        elif datasets[it] == "validation":
            validation_loader = DataLoader(data_list, batch_size = batch_sizes[it])
        elif datasets[it] == "test":
            test_loader = DataLoader(data_list, batch_size = batch_sizes[it])
        else:
            raise ValueError("Nonexisting dataset keyword inputted!")
    
    return train_loader, validation_loader, test_loader