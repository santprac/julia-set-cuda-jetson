from numba import cuda
from numpy.typing import NDArray
import numpy as np

#The below kernel is launched per thread. 
#CUDA launches this kernel on many threads.
# Each thread handles one pixel

#Python decorator that tells Numba to compile the function using JIT compiler for executoin on CUDAi
#Instead of running on normal Python interpreter
#with @cuda.jit, nothing is returned. The values are updated in the memory

@cuda.jit
def julia_kernel(
    #define the initial pixel value z_0
    z_0: NDArray[np.complex64],
    #define the julia_set, the set that captures the escape value of all the pixels
    julia_set: NDArray[np.int32],
    #define the constant complex c
    c: complex,
    #define the Radius of escape R
    R: float,
    #define the max number of iteration 
    max_iter: int,
    ) -> None:


    #Since this is a 2x2 image, we need 2x2 threads to compute the julia set for each pixel.
    #thread(x,y)--global thread id for pixel(x,y) is calculated as:
    #x = cuda.threadIdx.x+cuda.blockIdx.x*cuda.blockDim.x
    #y = cuda.threadIdx.y+cuda.blockIdx.y*cuda.blockDim.y
    #The above x,y for global thread(x,y) is given by function cuda.grid(2)
    x,y = cuda.grid(2)


    #bound check. In case the grid launches extra threads beyond the image size
    if y >= z_0.shape[1] or x >= z_0.shape[0]:
        return

    #Start defining the julia fractal algorithm
    #Algorithm
    #Calculate the value of z for a pixel as z = z**2 + C.
    #Calcualte |z| value of z from the radius.
    # if |z| <= R, then keep on iterating until the divergence criterion or the max iteration. if divergence criterion is met, record the iteration. if the max iteration is met then set the julia set for that pixel as 0
    # if |z| > R, then the divergence criterion is met.Record the iteration.
    z = z_0[y,x]

    #Check for the escape condition
    for iteration in range(1, max_iter+1):
        if (abs(z)) > R:
            julia_set[y,x] = iteration
            return

        z = z**2 + c

    julia_set[y,x] = 0
