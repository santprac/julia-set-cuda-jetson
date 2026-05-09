import math

#z0.shape = (height, width) -- shape in numpy
#shape[0] -> rows - height - Y
#shape[1] => cols - width - x

#What CUDA uses, threads_per_block = (tx, ty)
#threads_per_block[0] - X direction (cols)
#threads_per_block[1] - Y direction (rows)

#Mappig
#cols (width) - X threads
#rows (height) - Y threads


def get_launch_config(width, height):
    threads_per_block = (16,16)

    blocks_x = math.ceil(width / threads_per_block[0])
    blocks_y = math.ceil(height / threads_per_block[1])

    blocks_per_grid = (blocks_x, blocks_y)

    return blocks_per_grid, threads_per_block
