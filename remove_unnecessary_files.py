import numpy as np
import os, sys


files_to_eliminate = ["NN_diff_dict_it_",
                      "NNN_diff_dict_it_"]


if __name__=="__main__":
    
    assert len(sys.argv)>1, "You must provide the path to the data !!"
    path_to_data = str(sys.argv[1])

    for root, dirs, files in os.walk(path_to_data):
        for fil in files:
            filename = os.path.join(root,fil)
            for file_eli in files_to_eliminate:
                if file_eli in filename:
                    os.remove(filename)
