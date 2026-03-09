import numpy as np
import pickle
import subprocess as sp
import sys

### if the full array of data is present, and the first data samples have not been removed (they would all be bundled up in the pickled files), set the 
### command variable to be false (0). Otherwise set it to true.
assert len(sys.argv)>2, "Provide the path to the data folder and boolean to settle if first compilation of data."
data_folder = str(sys.argv[1])
frst_start = bool(sys.argv[2])

training_cluster_sizes = True

lengths = ['6x6']
total_samples = 1000

if training_cluster_sizes:
    portion = 0.1
    training_samples = int(total_samples*(1.-2.*portion))
    validation_samples = int(total_samples*portion)
    test_samples = int(total_samples*portion)
else:
    training_samples = 0
    validation_samples = 0
    test_samples = total_samples

for L in lengths:
    if training_cluster_sizes:
        datasets = ["training", "validation", "test"]
    else:
        datasets = ["test"]
    Lx, Ly = L.split('x')
    Lx, Ly = int(Lx), int(Ly)

    start_it = 0
    try: # this assumes that one is compiling the entire set of uncompiled data at a time
        interm_path = "/Lx_{Lx}_Ly_{Ly}/".format(Lx = Lx, Ly = Ly)
        # this command line assumes that one cleans up the compiled data afterwards, i.e, the latest data is heading the sorted list of enumerated files
        if frst_start:
            cmd = "ls {} | grep -oE 'Reg_dict_it_([0-9]+)\.pkl' | grep -oE '[0-9]+' | sort -g | head -n 1".format(data_folder+interm_path+"Reg_dict_it_*.pkl")
        else:
            cmd = "ls {} | grep -oE 'Reg_dict_it_([0-9]+)\.pkl' | grep -oE '[0-9]+' | sort -g | tail -n 1".format(data_folder+interm_path+"Reg_dict_it_*.pkl")
        print(f"cmd = {cmd}")
        output = sp.check_output(cmd, shell=True, text=True)
        start_it = int(output.strip())
        if not frst_start:
            start_it+=1
    except sp.CalledProcessError:
        pass
    print(f"start iteration = {start_it}")
    for dataset in datasets:

        if dataset == 'training':
            realizations = np.arange(0+start_it, training_samples+start_it, dtype=int)
        elif dataset == 'validation':
            realizations = np.arange(training_samples+start_it, training_samples+validation_samples+start_it, dtype=int)
        else:
            realizations = np.arange(training_samples+validation_samples+start_it, training_samples+validation_samples+test_samples+start_it, dtype=int)
        print(realizations)        
        results_dict = {}
        iterator = 0
        # the time-resolved data is included in the files
        for realization in realizations:

            #hf = open(data_folder + "/Lx_{Lx}_Ly_{Ly}/NN_diff_dict_it_{i}.pkl".format(Lx = Lx, Ly = Ly, i = realization), 'rb')
            #Rs = pickle.load(hf)
            #hf = open(data_folder + "/Lx_{Lx}_Ly_{Ly}/NNN_diff_dict_it_{i}.pkl".format(Lx = Lx, Ly = Ly, i = realization), 'rb')
            #Rps = pickle.load(hf)
            hf = open(data_folder + "/Lx_{Lx}_Ly_{Ly}/Mag_dict_it_{i}.pkl".format(Lx = Lx, Ly = Ly, i = realization), 'rb')
            Mg = pickle.load(hf)
            hf = open(data_folder + "/Lx_{Lx}_Ly_{Ly}/CorrFunc_dict_it_{i}.pkl".format(Lx = Lx, Ly = Ly, i = realization), 'rb')
            NN_corrs = pickle.load(hf)
            hf = open(data_folder + "/Lx_{Lx}_Ly_{Ly}/CorrFunc_NNN_dict_it_{i}.pkl".format(Lx = Lx, Ly = Ly, i = realization), 'rb')
            NNN_corrs = pickle.load(hf)
            hf = open(data_folder + "/Lx_{Lx}_Ly_{Ly}/Fidelity_dict_it_{i}.pkl".format(Lx = Lx, Ly = Ly, i = realization), 'rb')
            Fidelity = pickle.load(hf)
            hf = open(data_folder + "/Lx_{Lx}_Ly_{Ly}/Reg_dict_it_{i}.pkl".format(Lx = Lx, Ly = Ly, i = realization), 'rb')
            Reg = pickle.load(hf)
            hf = open(data_folder + "/Lx_{Lx}_Ly_{Ly}/Stats_dict_it_{i}.pkl".format(Lx = Lx, Ly = Ly, i = realization), 'rb')
            Stats = pickle.load(hf)

            #tmp_vals_dict = {"Rs": Rs, "Rps": Rps, "Mg": Mg, "NN_corrs": NN_corrs, 
            #                 "NNN_corrs": NNN_corrs, "Fid": Fidelity, "Reg": Reg, "Stats": Stats}
            tmp_vals_dict = {"Mg": Mg, "NN_corrs": NN_corrs, 
                             "NNN_corrs": NNN_corrs, "Fid": Fidelity, "Reg": Reg, "Stats": Stats}

            results_dict[iterator] = tmp_vals_dict
            iterator += 1
        with open(data_folder + "/Combined_dict_{Lx}x{Ly}_{d}.pkl".format(Lx=Lx, Ly=Ly, d=dataset), "wb") as tf:
            pickle.dump(results_dict, tf)
