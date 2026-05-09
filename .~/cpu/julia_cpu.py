import numpy as np

def setup_julia_host_data(width, height,c,max_iter):

    #Create image grid
    a = np.linspace(-1.7,1.7,1200,width)
    b = np.linspace(-1.7,1.7,1200,height)
    A,B = np.meshgrid(a,b)
    #when an existing array  type needs to be changes use astype
    z_0 = (A+1j*B).astype(np.complex64)

    #output
    #use dtype=..., when a new array is created.
    julia_set = np.zeros((height,width), dtype=np.int32)

    #escape radius
    #Z_{n+1} = Z_n^2 + c
    #Takng Magnitude: |z_{n+1}| = |z^2 + c|
    #Taking traingle inequality: |z^2 + c| => | z^2| - |c|
    #|z_{n+1}|>|z| , then the point is moving from the origin.
    #Min value of |z_{n+1}| must be greater than |z| for the z value to escape.
    #|z^2| - |c| > |z|
    # The above simplifies to r^2 - r - |c| >0
    # r = 1 + (1 + 4*|c|)/2

    #np.float32(..) -> convert a single value (scalar), this is faster and takes less memory
    R = np.float32((1 + np.sqrt(1 + 4 * abs(c)))/2)


    #np.complex64, makes it gpu forendly
    #Numba CUDA works smoothly for np.float32, np.int32 and np.complex64
    return z_0, julia_set, np.complex64(c), R, max_iter

