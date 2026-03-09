import os
import re

list_relevant_filenames = [
    "Mag_dict_it_",
]

directory = "./data/Plain_U_6.28318531_delta0_-37.69911184_deltaf_6.28318531_trise_500_tfall_1000_dt_10_sweepfct_1_mult_factor_0.010_runs_None_trapw_0.0000_trapd_None_temp_0.0000_relax_r_0.0000_deph_r_0.0000/Lx_6_Ly_6/"

for file_pattrn in list_relevant_filenames:

    pattern = re.compile(rf"^{file_pattrn}(\d+)\.pkl$")

    # Collect matching files
    files = []
    for filename in os.listdir(directory):
        match = pattern.match(filename)
        if match:
            index = int(match.group(1))
            filepath = os.path.join(directory, filename)
            files.append((index, filepath))

    # Sort by integer index
    files.sort(key=lambda x: x[0])

    # Step 1: Rename everything to temporary names
    temp_paths = []
    for i, (old_index, old_path) in enumerate(files):
        temp_path = os.path.join(directory, f"__tmp__{file_pattrn}{i}.pkl")
        os.rename(old_path, temp_path)
        temp_paths.append(temp_path)

    # Step 2: Rename from temporary to final names
    for new_index, temp_path in enumerate(temp_paths):
        new_path = os.path.join(directory, f"{file_pattrn}{new_index}.pkl")
        print(f"Renaming {temp_path} -> {new_path}")
        os.rename(temp_path, new_path)

print("Done.")
