from numba import cuda

def report_gpu_limits() -> None:
    device = cuda.get_current_device()
    print("Max Gird Dim x:", device.MAX_GRID_DIM_X)
    print("Max Gird Dim y:", device.MAX_GRID_DIM_Y)
    print("Max Gird Dim z:", device.MAX_GRID_DIM_Z)
    print("max Threads per block:",device.MAX_THREADS_PER_BLOCK)




