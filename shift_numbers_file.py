import os
import re

list_relevant_filenames = [
            "Mag_dict_it_",
            "NN_diff_dict_it_",
            "NNN_diff_dict_it_",
            "Reg_dict_it_",
            "Stats_dict_it_",
            "Fidelity_dict_it_",
            "CorrFunc_dict_it_",
            "CorrFunc_NNN_dict_it_"
            ]

# Directory containing the files (change if needed)
directory = "./data/Plain_U_6.28318531_delta0_-37.69911184_deltaf_6.28318531_trise_500_tfall_1000_dt_10_sweepfct_1_mult_factor_0.010_runs_None_trapw_0.0000_trapd_None_temp_0.0000_relax_r_0.0000_deph_r_0.0000/Lx_6_Ly_6/"

for file_pattrn in list_relevant_filenames:

    # Pattern to match files like: NNN_diff_dict_it_280.pkl
    pattern = re.compile(r"^{}(\d+)\.pkl$".format(file_pattrn))

    # Step 1: Collect matching files with their indices
    files = []
    for filename in os.listdir(directory):
        match = pattern.match(filename)
        if match:
            index = int(match.group(1))
            filepath = os.path.join(directory, filename)
            files.append((index, filepath))

    # Step 2: Sort by index
    files.sort(key=lambda x: x[0])

    # Step 3: Remove empty files (0 bytes)
    valid_files = []
    for index, filepath in files:
        if os.path.getsize(filepath) == 0:
            for f_pttn in list_relevant_filenames:
                filename_tmp = "{}{}.pkl".format(f_pttn, index)
                filepath = os.path.join(directory, filename_tmp)
                #print(f"Removing empty file: {filepath}")
                os.remove(filepath)
        else:
            valid_files.append(filepath)

    # Step 4: Renumber remaining files
    for new_index, old_filepath in enumerate(valid_files):
        new_filename = "{}{}.pkl".format(file_pattrn, new_index)
        new_filepath = os.path.join(directory, new_filename)

        if old_filepath != new_filepath:
            #print(f"Renaming {old_filepath} -> {new_filepath}")
            for f_pttn in list_relevant_filenames:
                filename_tmp = "{}{}.pkl".format(f_pttn, new_index)
                filepath = os.path.join(directory, filename_tmp)
                os.rename(old_filepath, filepath)

print("Done.")
