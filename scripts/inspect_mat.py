import scipy.io
import os

data_path = "data/raw/松下数据集/Panasonic 18650PF Data/Panasonic 18650PF Data/25degC/Drive cycles/03-18-17_02.17 25degC_Cycle_1_Pan18650PF.mat"
if os.path.exists(data_path):
    mat = scipy.io.loadmat(data_path)
    print(f"Keys in mat file: {mat.keys()}")
    # Usually it contains a struct or dictionary under a specific key
    # Let's find the main key (excluding __header__, etc.)
    main_keys = [k for k in mat.keys() if not k.startswith('__')]
    if main_keys:
        print(f"Main key: {main_keys[0]}")
        data = mat[main_keys[0]]
        # Data is often a numpy void or a complex structure
        print(f"Data type: {type(data)}")
        if hasattr(data, 'dtype'):
            print(f"Dtype names: {data.dtype.names}")
else:
    print(f"File not found: {data_path}")
