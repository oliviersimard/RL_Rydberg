import torch
#miscellaneous
from matplotlib import pyplot as plt
import numpy as np
import sklearn.metrics as metrics
import sys, os
from time import time
from re import search
import h5py
from pulser.devices import AnalogDevice
from pulser import Register

from HamL import *
from RydUtils import *

if __name__=='__main__':

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    assert len(sys.argv) > 1, "A path to the model must be passed in."

    model_path = str(sys.argv[1])

    num_layers = int(search(r'(?<=_NLay_)\d+',model_path).group())
    hidden_channels = int(search(r'(?<=_hidC_)\d+',model_path).group())  # Hidden node feature dimension in which message passing happens
    hidden_edges = int(search(r'(?<=_hidE_)\d+',model_path).group())
    hidden_nodes = int(search(r'(?<=_hidN_)\d+',model_path).group())
    num_times = int(search(r'(?<=_Ntimes_)\d+',model_path).group())
    out_channels = int(search(r'(?<=_outC_)\d+',model_path).group()) # Dimension of output per each node

    print(f"num_layers = {num_layers}, hidden_channels = {hidden_channels}, hidden_edges = {hidden_edges}, num_times = {num_times}, out_channels = {out_channels}")

    LLs = ['4x4','4x5','5x5','5x6','6x6','6x7','7x7','7x8','8x8']
    num_times = 22 # number of equally-spaced time slices considered
    test_samples = 100
    incl_scnd = False # whether the relative/full distances to second-nearest neighbors is included in the target set
    save_to_one_shots = True
    save_variances = False
    datasets = ['test'] # to get the largest size
    realizations = [test_samples] #np.random.randint(0,high=total_samples,size=test_samples) # number of disorder realizations per training, validation, and test set PER system size
    print(f"realizations = {realizations}")
    print_freq = 5
    # variable important whenever num_ds is set to 1. Determines what the colorplot is about.
    var_or_delta = 'var_NN' # 'var', 'var_NN' or 'delta'
    is_NNN = False

    data_folder =  "./data/Plain_U_6.28318531_delta0_-37.69911184_deltaf_6.28318531_trise_500_tfall_1000_dt_10_sweepfct_1_runs_None_trapw_0.0000_trapd_None_temp_0.0000_relax_r_0.0000_deph_r_0.0000" #"./dataset_mps_NNN_CTN_RYD" #"./dataset_mps_NNN_OutScope" # path to datasets

    torch.manual_seed(int(time())) # int(time())
    np.random.seed(int(time())) # int(time())

    weight_decay = 1e-2 # Adam optimizer
    batch_size = 1 # batch size 1 for testing

    ##### RAMP DETAILS 

    dt = int(search(r"(?<=_dt_)\d+",data_folder).group(0)) # this value sets the time step
    U = 2 * np.pi #float(search(r"(?<=_U_)[+-]?\d*\.\d+",data_folder).group(0))
    Omega_max = 2 * U
    delta_0 = float(search(r"(?<=_delta0_)[+-]?\d*\.\d+",data_folder).group(0)) #-6 * Omega_max / 2
    delta_f = float(search(r"(?<=_deltaf_)[+-]?\d*\.\d+",data_folder).group(0)) #1 * Omega_max / 2
    t_rise = int(search(r"(?<=_trise_)\d+",data_folder).group(0))
    t_fall = int(search(r"(?<=_tfall_)\d+",data_folder).group(0))
    sweep_factor = int(search(r"(?<=_sweepfct_)\d+",data_folder).group(0))
    print(f"Omega = {Omega_max}, delta_0 = {delta_0}, delta_f = {delta_f}, t_rise = {t_rise}, t_fall = {t_fall} and sweep_fct = {sweep_factor}")

    R_interatomic = AnalogDevice.rydberg_blockade_radius(Omega_max / 2)
    coords = np.array([[i,j] for j in range(2) for i in range(2)], dtype=np.float64) # does not matter. The goal is to recover the global time ramps
    coords *= R_interatomic
    reg = Register.from_coordinates(coords, prefix='q') # coordinates don't matter! Only need the sequences of parameters
    seq = afm_sequence_from_register(
        reg, Omega_max, delta_0, delta_f, t_rise, t_fall, sweep_factor, AnalogDevice
    )

    # get the time-dependent amplitude and detuning sequences
    key = list(seq.declared_channels.keys())[0]
    ramp_duration = seq.get_duration()
    print(f"ramp duration = {ramp_duration} and num_times = {num_times}")
    assert ramp_duration % num_times == 0, "The number of times to use in the training must be an integer dividend of the total duration!"
    t_jump = ramp_duration // num_times
    print(f"t_jump = {t_jump} and {ramp_duration}")
    Omegas = seq._schedule[key].get_samples().amp[::t_jump]
    deltas = seq._schedule[key].get_samples().det[::t_jump]
    t_jump //= dt # since the time separation of measurements is dt....VERIFY???
    print(f"len = {len(seq._schedule[key].get_samples().amp)}")

    # generating the datasets
    for Ls in LLs:
        train_loader, validation_loader, test_loader = load_datasets_mag_NN_NNN_δ(
                                                                realizations, 
                                                                [Ls], 
                                                                t_jump, 
                                                                data_folder,
                                                                R_interatomic,
                                                                deltas,
                                                                Omegas,
                                                                incl_scnd = incl_scnd,
                                                                datasets=datasets,
                                                                batch_sizes = [batch_size],
                                                                is_NNN=is_NNN)

        merged_histogram = merge_histograms(test_loader.dataset)
        # sys.exit()

        in_channels_node = num_times # Number of input features that nodes have (would be the time length if it were time-dependent)
        in_channels_edge = in_channels_node # Number of input features that edges have
        
        model = NodeEdgePNA(in_channels_node, 
                        in_channels_edge, 
                        out_channels, 
                        hidden_channels,
                        merged_histogram, 
                        num_layers = num_layers,
                        hidden_edges = hidden_edges,
                        hidden_nodes = hidden_nodes)
                
        # some metrics recorded in dicts
        validation_loss = {'edge_level': []}
        validation_loss_mean = {'edge_level': []}

        validation_r2 = {'edge_level': []}
        validation_r2_mean = {'edge_level': []}

        validation_r2 = {'edge_level': []}
        validation_mae = {'edge_level': []}
        validation_mape = {'edge_level': []}

        NN_tot_std = []
        try:
            print(f"Loading the model parameters saved in {model_path}!")
            model.load_state_dict(torch.load(model_path))
        except Exception as err:
            raise FileNotFoundError("The model parameters passed in was not found and couldn't be loaded: {}!".format(err))
                                                                            
        model.to(device)
        
        run_name = "testing_trans_Ising_hidC_{:d}_hidE_{:d}_hidN_{:d}_NLay_{:d}_Ndeltas_{:d}_outC_{:d}".format(hidden_channels,hidden_edges,hidden_nodes,num_layers,num_times,out_channels)
        
        preds_vs_targets = []
        model.eval()  # Set model to evaluating mode
        print(f"len = {len(test_loader.dataset)}")
        Lx, Ly = int(Ls.split('x')[0]), int(Ls.split('x')[1])
        index_prds_trgts = 2*(2*Lx*Ly-Lx-Ly) if not incl_scnd else 2*(2*Lx*Ly-Lx-Ly) + 2*4*((Lx-1)*(Ly-1))
        with torch.no_grad():
            for graphs in test_loader: 
                graphs = graphs.to(device)
                edge_predictions = model(graphs)
                preds_vs_targets = preds_vs_targets+list(zip(edge_predictions[:index_prds_trgts],graphs.edge_labels[:index_prds_trgts]))
                # print(f"edge_predictions = {edge_predictions} and labels = {graphs.edge_labels}")
                # print(f"preds vs targets = {len(preds_vs_targets)}")

                edge_r2_metric = metrics.r2_score(graphs.edge_labels.cpu().numpy()[:index_prds_trgts], edge_predictions.cpu().numpy()[:index_prds_trgts])
                edge_mae_metric = metrics.mean_absolute_error(graphs.edge_labels.cpu().numpy()[:index_prds_trgts], edge_predictions.cpu().numpy()[:index_prds_trgts])
                edge_mape_metric = metrics.median_absolute_error(graphs.edge_labels.cpu().numpy()[:index_prds_trgts], edge_predictions.cpu().numpy()[:index_prds_trgts])
                if num_times==1:
                    if var_or_delta=='delta':
                        validation_r2['edge_level'].append((edge_r2_metric,graphs.x_labels[0])) # h field is constant for all nodes
                        validation_mae['edge_level'].append((edge_mae_metric,graphs.x_labels[0]))
                        validation_mape['edge_level'].append((edge_mape_metric,graphs.x_labels[0]))
                    elif var_or_delta=='var':
                        data_to_get_var = np.delete(graphs.edge_labels.cpu().numpy(),np.where(graphs.edge_labels.cpu().numpy()==0.0)[0])
                        validation_r2['edge_level'].append((edge_r2_metric,np.std(data_to_get_var))) # h field is constant for all nodes
                        validation_mae['edge_level'].append((edge_mae_metric,np.std(data_to_get_var)))
                        validation_mape['edge_level'].append((edge_mape_metric,np.std(data_to_get_var)))
                    elif var_or_delta=='var_NN':
                        data_to_get_var = np.delete(graphs.edge_attr.cpu().numpy(),np.where(graphs.edge_attr.cpu().numpy()==0.0)[0])
                        # print("yoyoy = ", data_to_get_var)
                        NN_tot_std.append(np.std(np.abs(data_to_get_var[:index_prds_trgts])))
                        validation_r2['edge_level'].append((edge_r2_metric,np.std(data_to_get_var))) # h field is constant for all nodes
                        validation_mae['edge_level'].append((edge_mae_metric,np.std(data_to_get_var)))
                        validation_mape['edge_level'].append((edge_mape_metric,np.std(data_to_get_var)))
                elif num_times>1:
                    if var_or_delta=='var_NN' and save_variances:
                        data_to_get_var = np.delete(graphs.edge_attr.cpu().numpy(),np.where(graphs.edge_attr.cpu().numpy()==0.0)[0])
                        print("yoyoy = ", data_to_get_var, " and ", 2*(2*Lx*Ly-Lx-Ly), " and ", data_to_get_var[:num_times*2*(2*Lx*Ly-Lx-Ly)])
                        NN_tot_std.append(np.std(np.abs(data_to_get_var[:index_prds_trgts])))
                        validation_r2['edge_level'].append((edge_r2_metric,np.std(data_to_get_var))) # h field is constant for all nodes
                        validation_mae['edge_level'].append((edge_mae_metric,np.std(data_to_get_var)))
                        validation_mape['edge_level'].append((edge_mape_metric,np.std(data_to_get_var)))
                    else:
                        validation_r2['edge_level'].append(edge_r2_metric) # h field is constant for all nodes
                        validation_mae['edge_level'].append(edge_mae_metric)
                        validation_mape['edge_level'].append(edge_mape_metric)

            print(f"a = {len(validation_r2['edge_level'])}, c = {len(preds_vs_targets)}")

        print(f"len trgt vs preds {len(preds_vs_targets)}")
        for key in validation_r2.keys():
            if num_times==1:
                validation_r2_mean[key].append(np.mean(list(map(lambda x: x[0],validation_r2[key]))))
            elif num_times>1:
                validation_r2_mean[key].append(np.mean(validation_r2[key]))

        # Plot the losses
        path_to_fig,_ = split_string_around_substring(model_path,'_lr_')

        fig, ax = plt.subplots(nrows=1, sharex=True, figsize=(10,8))
        ax.grid()
        fig.subplots_adjust(hspace=0.1)
        
        trgts = list(map(lambda x: x[1].item(), preds_vs_targets))
        prds = list(map(lambda x: x[0].item(), preds_vs_targets))
        # sys.exit()
        ax.scatter(trgts[:], prds[:])
        ax.set_xlabel('Targets',fontsize=20)
        ax.set_ylabel("Predictions",fontsize=20)
        ax.tick_params(axis='both',which='major',labelsize=18)
        ax.set_title("Targets vs predictions",fontsize=20)
        # ax.legend()
        # fig.savefig("./Figs/Targets_vs_preds_{}_".format('x'.join(list(map(lambda x: str(x),Ls)))) + run_name + '_{}'.format(os.path.basename(data_folder)) + ".pdf", dpi=10)

        # Plot the R^2 across the training
        fig2, ax2 = plt.subplots(nrows=1)
        fig2.subplots_adjust(hspace=0.1)

        if num_times==1:
            color_list=list(map(lambda x: x[1],validation_r2['edge_level']))
            cc = ax2.scatter(
                np.arange(len(test_loader)),
                list(map(lambda x: x[0],validation_r2['edge_level'])), 
                c=color_list,
                cmap='coolwarm')
            cbar = fig2.colorbar(cc,ax=ax2,label=r'$\delta$')
        elif num_times>1:
            ax2.scatter(np.arange(len(test_loader)),validation_r2['edge_level'])
            
        ax2.set_xlabel('graphs')
        ax2.set_title("$R^2$")
        # fig2.savefig(path_to_fig + "/R2_pred_sizes_{}_".format('_'.join(list(map(lambda x: str(x),Ls)))) + run_name + '_{}'.format(os.path.basename(data_folder)) + ".pdf")
        
        # Plot the mae across the training
        fig3, ax3 = plt.subplots(nrows=1)
        fig3.subplots_adjust(hspace=0.1)

        if num_times==1:
            cc = ax3.scatter(
                np.arange(len(test_loader)),
                list(map(lambda x: x[0],validation_mae['edge_level'])), 
                c=list(map(lambda x: x[1],validation_mae['edge_level'])),
                cmap='coolwarm')
            cbar = fig3.colorbar(cc,ax=ax3,label=r'$\delta$')
        elif num_times>1:
            ax3.scatter(np.arange(len(test_loader)),validation_mae['edge_level'])
            
        ax3.set_xlabel('graphs')
        ax3.set_title("Mean absolute error")
        # fig3.savefig(path_to_fig + "/MAE_pred_sizes_{}_".format('_'.join(list(map(lambda x: str(x),Ls)))) + run_name + '_{}'.format(os.path.basename(data_folder)) + ".pdf")

        # Plot the mae across the training
        fig4, ax4 = plt.subplots(nrows=1)
        fig4.subplots_adjust(hspace=0.1)

        if num_times==1:
            cc = ax4.scatter(
                np.arange(len(test_loader)),
                list(map(lambda x: x[0],validation_mape['edge_level'])), 
                c=list(map(lambda x: x[1],validation_mape['edge_level'])),
                cmap='coolwarm')
            cbar = fig4.colorbar(cc,ax=ax4)
        elif num_times>1:
            ax4.scatter(np.arange(len(test_loader)),validation_mape['edge_level'])

        ax4.set_xlabel('graphs')
        ax4.set_title("Mean absolute percentage error")
        # fig4.savefig(model_path + "/R2_" + run_name + ".png")

        # storing values of metrics per size
        if save_to_one_shots:
            # training_sizes = str(search(r'(?<=_sizes_)\d+[x]\d+[_]\d+[x]\d+',model_path).group())
            # training_sizes = str(search(r'(?<=_sizes_)\d+[x]\d+[_]\d+[x]\d+[_]\d+[x]\d+',model_path).group())
            training_sizes = str(search(r'(?<=_sizes_)\d+[x]\d+?[_]\d+[x]\d+?[_]\d+[x]\d+?[_]\d+[x]\d+',model_path).group())
            print(f"training sizes = {training_sizes}")
            full_R2_metric = metrics.r2_score(trgts,prds)
            full_mae_metric = metrics.mean_absolute_error(trgts,prds)
            full_medae_metric = metrics.median_absolute_error(trgts,prds)
            full_std_metric = np.std(np.array(prds)-np.array(trgts))
            print(f"full_std_metric = {full_std_metric}")
            filename = path_to_fig + "/cluster_one_shots_" + run_name + '.h5'
            with h5py.File(filename,'a') as ff:
                try:
                    gg = ff.require_group(training_sizes)
                    gg = gg.require_group(Ls)
                    gg.require_dataset('R2',shape=(1,),data=full_R2_metric,dtype=float)
                    gg.require_dataset('MAE',shape=(1,),data=full_mae_metric,dtype=float)
                    gg.require_dataset('MEDAE',shape=(1,),data=full_medae_metric,dtype=float)
                    gg.require_dataset('STD',shape=(1,),data=full_std_metric,dtype=float)
                except Exception as err:
                    raise Exception("Error arisen: {}".format(err))
                
        if save_variances:
            training_sizes = str(search(r'(?<=_sizes_)\d+[x]\d+[_]\d+[x]\d+[_]\d+[x]\d+',model_path).group())
            print(f"training sizes = {training_sizes}")
            filename = path_to_fig + "/variances_" + run_name + '.h5'
            with h5py.File(filename,'a') as ff:
                try:
                    gg = ff.require_group(training_sizes)
                    gg = gg.require_group(Ls[0])
                    print("Variance = ", np.mean(NN_tot_std))
                    gg.require_dataset('NN_corr',shape=(1,),data=np.mean(NN_tot_std),dtype=float)
                except Exception as err:
                    raise Exception("Error arisen: {}".format(err))

    plt.show()
