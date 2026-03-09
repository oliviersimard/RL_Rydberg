import torch
#miscellaneous
from matplotlib import pyplot as plt
import numpy as np
import sklearn.metrics as metrics
import datetime
import os, sys
from time import time
from glob import glob
from re import search
from functools import partial
import h5py
from pulser.devices import AnalogDevice
from pulser import Register
import pickle

from HamL import *
from RydUtils import *

if __name__=='__main__':

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # GNN hyperparameters
    num_layers = 4
    hidden_channels = 8 #32  # Hidden node feature dimension in which message passing happens
    hidden_edges = 2
    hidden_nodes = 2

    # Training set hyperparameters
    Ls = ['4x4','4x5','5x5','5x6','6x6']
    total_samples = 1000
    num_times = 55 # number of equally-spaced time slices considered
    portion = 0.1
    training_samples = int(total_samples*(1.-2.*portion))
    validation_samples = int(total_samples*portion)
    test_samples = int(total_samples*portion)
    num_realizations = [training_samples, validation_samples, test_samples] # number of disorder realizations per training, validation, and test set PER system size
    print_freq = 5
    load_former_models = False # whether to load previously saved model if compatible. Requires that foldername be provided
    incl_scnd = False # whether the relative/full distances to second-nearest neighbors is included in the target set
    is_NNN = False

    if not len(sys.argv)>1:
        raise Exception("You must provide as terminal entry the data pathname.")
    
    foldername = str(sys.argv[1]) # the pathname to the folder that contain the combined datasets shall be passed
    abspath = os.path.abspath(os.getcwd())
    # Data folder to get DMRG data from
    data_folder =  abspath+'/'+foldername
    # Data folder in which saving model parameters
    data_folder_mp = data_folder + "/models/"
    print(f"data_folder_mp = {data_folder_mp}")
    if not os.path.isdir(data_folder_mp):
        os.makedirs(data_folder_mp, exist_ok=True)

    # fetching all the relevant parameters
    # Omega_max = 2*float(search(r"(?<=_U_)[+-]?\d*\.\d+",foldername).group(0)) <----------------------- Need to refine the precision over the parameters...include more digits
    # delta_0 = float(search(r"(?<=_delta0_)[+-]?\d*\.\d+",foldername).group(0))
    # delta_f = float(search(r"(?<=_deltaf_)[+-]?\d*\.\d+",foldername).group(0))
    dt = int(search(r"(?<=_dt_)\d+",foldername).group(0)) # this value sets the time step
    U = 2 * np.pi
    Omega_max = 2 * U
    delta_0 = -6 * Omega_max / 2
    delta_f = 1 * Omega_max / 2
    t_rise = int(search(r"(?<=_trise_)\d+",foldername).group(0))
    t_fall = int(search(r"(?<=_tfall_)\d+",foldername).group(0))
    sweep_factor = int(search(r"(?<=_sweepfct_)\d+",foldername).group(0))
    print(f"Omega = {Omega_max}, delta_0 = {delta_0}, delta_f = {delta_f}, t_rise = {t_rise}, t_fall = {t_fall} and sweep_fct = {sweep_factor}")

    R_interatomic = AnalogDevice.rydberg_blockade_radius(Omega_max / 2)
    print(f"R_interatomic = {R_interatomic}")
    coords = np.array([[i,j] for j in range(2) for i in range(2)], dtype=np.float64) # does not matter. The goal is to recover the global time ramps
    coords *= R_interatomic
    reg = Register.from_coordinates(coords, prefix='q') # coordinates don't matter! Only need the sequences of parameters
    print(f"reg = {reg}")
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
    
    print(f"num_realizations = {num_realizations}")

    torch.manual_seed(int(time())) # int(time())
    np.random.seed(int(time())) # int(time())

    # Learning-rate hyperparameters
    learning_rate = 5e-3 # initial learning rate
    warmup_height = 1.0 # maximum height of the learning rate during warmup
    warmup_ratio = 0.1 # ratio of epochs dedicated to the first linear up-ramp
    minimum_lr_ratio = 0.05 # minimum value of the learning rate w.r.t initial learning rate reached at the end

    weight_decay = 1e-2 # Adam optimizer
    num_epochs = 350 # 550
    batch_sizes = [32, 32, 32] #[64, 64, 64] # batch sizes for training, validation and testing

    is_early_stopping = False
    patience = 4

    # generating the datasets depending on the case of study
    train_loader, validation_loader, test_loader = load_datasets_mag_NN_NNN_δ(
        num_realizations, 
        Ls, 
        t_jump, 
        data_folder,
        R_interatomic,
        deltas,
        Omegas,
        incl_scnd = incl_scnd,
        batch_sizes = batch_sizes,
        is_NNN=is_NNN)
        
    after_loading = datetime.datetime.now()

    print(f"train_loader = {len(train_loader.dataset)}")
    
    # bining the 'in-node' degrees
    # calculating the degree.
    # This calculates the "in-degree" of nodes, which is the number of edges coming into a node. 
    # This is used when considering the perspective of a destination node receiving information from its neighbors (normalization).
    merged_histogram = merge_histograms(train_loader.dataset)
    # merged_histogram_NN = merge_histograms_NN(train_loader.dataset)
    # merged_histogram_NNN = merge_histograms_NNN(train_loader.dataset)

    in_channels_node = num_times # Number of input features that nodes have (would be the time length if it were time-dependent)
    in_channels_edge = in_channels_node # Number of input features that edges have
    out_channels = 8 # Dimension of output per each node
    
    model = NodeEdgePNA(in_channels_node, 
                        in_channels_edge, 
                        out_channels, 
                        hidden_channels,
                        merged_histogram, 
                        num_layers = num_layers,
                        hidden_edges = hidden_edges,
                        hidden_nodes = hidden_nodes)
    # model = NodeEdge_2(in_channels_node, 
    #                 in_channels_edge, 
    #                 hidden_channels,
    #                 hidden_edges = hidden_edges,
    #                 hidden_nodes = hidden_nodes)

    # Calculate the number of parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Number of variational parameters: {num_params}")
    
    criterion = torch.nn.MSELoss() # mean-square loss

    # Train the model
    epoch_time = []

    # some metrics recorded in dicts
    training_loss = {'edge_level': []}
    training_loss_mean = {'edge_level': []}
    training_loss_std = {'edge_level': []}

    validation_loss = {'edge_level': []}
    validation_loss_mean = {'edge_level': []}
    validation_loss_std = {'edge_level': []}

    training_r2 = {'edge_level': []}
    training_r2_mean = {'edge_level': []}

    training_mae = {'edge_level': []}
    training_mape = {'edge_level': []}

    validation_r2 = {'edge_level': []}
    validation_r2_mean = {'edge_level': []}

    validation_mae = {'edge_level': []}
    validation_mape = {'edge_level': []}

    sizes = '_'.join(list(map(lambda x: str(x),Ls)))
    
    run_name = "trans_Ising_inclscdn_{}_totsmpl_{:d}_hidC_{:d}_hidE_{:d}_hidN_{:d}_NLay_{:d}_Ntimes_{:d}_time_{:d}_outC_{:d}_sizes_{}_isNNN_{}".format(
            incl_scnd,total_samples,hidden_channels,hidden_edges,hidden_nodes,num_layers,num_times,ramp_duration,out_channels,sizes,is_NNN)

    if not os.path.exists(data_folder_mp):
        os.makedirs(data_folder_mp)
    elif load_former_models: # check if model parameters have been saved
        list_files_pt = [ff for ff in glob(data_folder_mp+run_name+'_lr_'+'*') if ff.endswith('.pt')]
        # pick out the latest saved model
        if len(list_files_pt)>0:
            model_to_load = sorted(list_files_pt, key=lambda x: os.path.getmtime(x))[-1]
            print(f"Loading the model parameters saved in {model_to_load}!")
            model.load_state_dict(torch.load(model_to_load))
            learning_rate = float(search(r'(?<=_lr_)\d*\.\d+',model_to_load).group())
        else:
            print(f"Did not find any models for that particular system configuration...")

    optimizer = torch.optim.AdamW(model.parameters(), lr = learning_rate, weight_decay = weight_decay)
    
    custom_scheduler = partial(custom_scheduler,
                                lr=learning_rate,
                                wrm_rt=warmup_ratio,
                                wrm_hght=warmup_height,
                                min_lr_rt=minimum_lr_ratio,
                                n_epchs=num_epochs)
    
    lambda_scheduler = ArrayLRScheduler(optimizer, lr_array=[custom_scheduler(x) for x in range(num_epochs)])
                                                                        
    # initialize the early_stopping object
    path_to_save = data_folder_mp + run_name
    early_stopping = EarlyStopping(patience = patience)
    model.to(device)

    st = time()
    for epoch in range(num_epochs):
        
        model.train()  # Set model to training mode
        for i, graphs in enumerate(train_loader):

            graphs = graphs.to(device)

            # Forward pass
            edge_predictions = model(graphs)
            edge_loss = criterion(edge_predictions, graphs.edge_labels)

            # Backward and optimize
            optimizer.zero_grad()
            edge_loss.backward()
            optimizer.step()

            training_loss['edge_level'].append(edge_loss.item())
            edge_r2_metric = metrics.r2_score(graphs.edge_labels.cpu().detach().numpy(), edge_predictions.cpu().detach().numpy())
            training_r2['edge_level'].append(edge_r2_metric)
            edge_mae_metric = metrics.mean_absolute_error(graphs.edge_labels.cpu().detach().numpy(), edge_predictions.cpu().detach().numpy())
            training_mae['edge_level'].append(edge_mae_metric)
            edge_mape_metric = metrics.mean_absolute_percentage_error(graphs.edge_labels.cpu().detach().numpy(), edge_predictions.cpu().detach().numpy())
            training_mape['edge_level'].append(edge_mape_metric)

        for key in training_loss.keys():
            training_loss_mean[key].append(np.mean(training_loss[key]))
            training_loss_std[key].append(np.std(training_loss[key]))
        for key in training_r2.keys():
            training_r2_mean[key].append(np.mean(training_r2[key]))
        
        if epoch % print_freq == 0:
            print("Epoch: ", epoch, "Loss: ", edge_loss.item(), flush=True)

        model.eval()  # Set model to evaluating mode
        with torch.no_grad():
            for graphs in validation_loader: 
                graphs = graphs.to(device)

                edge_predictions = model(graphs)
                val_loss_edge = criterion(edge_predictions, graphs.edge_labels)

                validation_loss['edge_level'].append(val_loss_edge.item())
                edge_r2_metric = metrics.r2_score(graphs.edge_labels.cpu().numpy(), edge_predictions.cpu().numpy())
                validation_r2['edge_level'].append(edge_r2_metric)
                edge_mae_metric = metrics.mean_absolute_error(graphs.edge_labels.cpu().numpy(), edge_predictions.cpu().numpy())
                validation_mae['edge_level'].append(edge_mae_metric)
                edge_mape_metric = metrics.mean_absolute_percentage_error(graphs.edge_labels.cpu().numpy(), edge_predictions.cpu().numpy())
                validation_mape['edge_level'].append(edge_mape_metric)

        for key in validation_loss.keys():
            validation_loss_mean[key].append(np.mean(validation_loss[key]))
            validation_loss_std[key].append(np.std(validation_loss[key]))
        for key in validation_r2.keys():
            validation_r2_mean[key].append(np.mean(validation_r2[key]))

        if epoch % print_freq == 0:
            print("Epoch: ", epoch, "Val loss: ", val_loss_edge.item(), "t_elapsed/epoch: ", (time() - st) / print_freq, flush=True)
            epoch_time.append((time() - st) / print_freq)
            st = time()
        
        # early_stopping needs the validation loss to check if it has decreased, 
        # and if it has, it will make a checkpoint of the current model
        filename_to_save = path_to_save+'_lr_{:.5f}'.format(lambda_scheduler.get_last_lr()[0]) + '.pt'
        if is_early_stopping is True:
            early_stopping(validation_loss_mean['edge_level'][0], model, path=filename_to_save)
            
            if early_stopping.early_stop:
                print("Early stopping", flush = True)
                break
        
        if epoch == num_epochs - 1:
            # Save the model checkpoint
            torch.save(model.state_dict(), filename_to_save)

        lambda_scheduler.step() # here for ExpLR scheduler
        if epoch%print_freq == 0:
            print(f"Learning rate = {lambda_scheduler.get_last_lr()[0]} at epoch {epoch}")
        #schedulerMSLR.step # here for milestones scheduler

    # Load either the final model or early-stopped model
    model.load_state_dict(torch.load(filename_to_save))

    preds_vs_targets = []
    model.eval()  # Set model to evaluating mode
    with torch.no_grad():
        for graphs in test_loader:
            graphs = graphs.to(device)

            edge_predictions = model(graphs)
            val_loss_edge = criterion(edge_predictions, graphs.edge_labels)
            # print(f"edge_predictions = {edge_predictions} and {edge_predictions.shape} and labels = {graphs.edge_labels} and {graphs.edge_labels.shape}")
            preds_vs_targets=preds_vs_targets+list(zip(edge_predictions,graphs.edge_labels))
    
    preds = np.array(list(map(lambda x: x[0].item(),preds_vs_targets)))
    targets = np.array(list(map(lambda x: x[1].item(),preds_vs_targets)))

    plotting = datetime.datetime.now()

    # Plot the losses
    fig, ax = plt.subplots(nrows=1, sharex=True)
    fig.subplots_adjust(hspace=0.1)
    
    ax.plot(training_loss_mean['edge_level'], label="edges' training loss")
    ax.plot(validation_loss_mean['edge_level'], label="edges' validation loss")
    ax.set_xlabel('epochs')
    ax.set_yscale("log")
    ax.set_title("Losses plots")
    ax.legend()
    # fig.savefig(model_folder + "/losses_" + run_name + ".png")

    # Plot the R^2 across the training
    fig2, ax2 = plt.subplots(nrows=1)
    fig2.subplots_adjust(hspace=0.1)

    ax2.plot(training_r2['edge_level'], label="edges' training loss")
    ax2.plot(validation_r2['edge_level'], label="edges' validation loss")
    ax2.set_xlabel('epochs')
    ax2.set_title("$R^2$ plots")
    ax2.legend()
    # fig2.savefig(model_folder + "/R2_" + run_name + ".png")

    # plot predictions vs targets
    fig3, ax3 = plt.subplots()

    ax3.scatter(targets,preds,c='g')
    ax3.set_title(r"Edge prediction values")
    ax3.set_xlabel(r'Target values')
    ax3.set_ylabel(r'Predicted values')
    #ax3.set_ylim(bottom=0.4,top=0.8) # trained in the AFM part
    #ax3.set_xlim(left=0.4,right=0.8) # trained in the AFM part
    ax3.plot(np.arange(0.4,0.8,200),np.arange(0.4,0.8,200),ls='-',c='k',lw=3)
    # fig3.savefig(model_folder + "edge_prediction_values_" + run_name + ".pdf")

    # Plot the mae across the training
    fig_mae, ax_mae = plt.subplots(nrows=1)
    fig_mae.subplots_adjust(hspace=0.1)

    ax_mae.plot(training_mae['edge_level'], label="edges' mae")
    ax_mae.plot(validation_mae['edge_level'], label="edges' mae")
    ax_mae.set_xlabel('epochs')
    ax_mae.set_title("Mean absolute error")
    ax_mae.legend()
    # fig_mae.savefig(model_folder + "/MAE_" + run_name + ".png")

    # Plot the mape across the training
    fig_mape, ax_mape = plt.subplots(nrows=1)
    fig_mape.subplots_adjust(hspace=0.1)

    ax_mape.plot(training_mape['edge_level'], label="edges' mape")
    ax_mape.plot(validation_mape['edge_level'], label="edges' mape")
    ax_mape.set_xlabel('epochs')
    ax_mape.set_title("Mean absolute percentage error")
    ax_mape.legend()
    # fig_mape.savefig(model_folder + "/MAPE_" + run_name + ".png")

    # plot a target cut in the edge-target plot
    fig4, ax4 = plt.subplots()
    # find all the points whose values lie within a range
    target_value, delta_target = 0.6, 0.01
    indx = np.where((target_value-delta_target <= targets) & (targets <= target_value+delta_target))[0]
    print(indx)
    ax4.scatter(targets[indx],preds[indx],marker='.',label=r'$$')
    ax4.set_xlabel(r'$\# samples$')
    ax4.set_ylabel(r'edge prediction values')
    # fig4.savefig("target_cut_distribution.pdf")

    if not os.path.exists(path_to_save):
        os.makedirs(path_to_save)

    # saving the data into files
    basename_data = path_to_save + '/' + "totsmpls_{:d}_trsmpls_{:d}_valsmpls_{:d}_btchs_{}_sizes_{}_numepochs_{:d}".format(
        total_samples,
        training_samples,
        validation_samples,
        'x'.join(list(map(lambda x: str(x),batch_sizes))),
        sizes,
        num_epochs
        )
    
    iteration = 0
    list_files_h5py = [ff for ff in glob(basename_data+'*') if ff.endswith('.h5py')]
    latest_data_runs = sorted(list_files_h5py, key=lambda x: os.path.getmtime(x))
    print(f"latest_data_runs = {latest_data_runs} and list_files_h5py = {list_files_h5py}")
    if len(latest_data_runs)>0:
        iteration = int(search(r'(?<=_iter_)\d+',latest_data_runs[-1]).group())+1
    
    basename_data += "_iter_{:d}.h5py".format(iteration)

    with h5py.File(basename_data,'w') as ff:

        dataset_edge_level_tr_loss = ff.create_dataset("edge_level_tr_loss",data=training_loss_mean["edge_level"])
        dataset_edge_level_val_loss = ff.create_dataset("edge_level_val_loss",data=validation_loss_mean["edge_level"])
        dataset_tr_r2 = ff.create_dataset("tr_r2", data=training_r2['edge_level'])
        dataset_val_r2 = ff.create_dataset("val_r2", data=validation_r2['edge_level'])

        ff.attrs['Model'] = '2D Transverse Ising, NN' 
        ff.attrs['Path'] = data_folder

    ff.close()

    plt.show()
