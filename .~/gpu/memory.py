from numba import cuda

def move_julia_data_to_gpu(z0, julia_set):
    d_z0 = cuda.to_device(z0)
    d_julia_set = cuda.to_device(julia_set)
    return d_z0, d_julia_set
