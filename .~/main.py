import matplotlib.pyplot as plt

# CPU setup
from cpu.julia_cpu import setup_julia_host_data

# GPU execution
from gpu.runner import launch_julia_kernel


def main():
    # parameters
    width = 1200
    height = 1200
    c = -0.8 + 0.156j
    max_iter = 300

    # prepare host data
    z0, julia_set, c, R, max_iter = setup_julia_host_data(
        width, height, c, max_iter
    )

    # run on GPU
    result = launch_julia_kernel(z0, julia_set, c, R, max_iter)

    # visualize
    plt.imshow(result, cmap="inferno")
    plt.title(f"Julia Set (c={c})")
    plt.axis("off")
    plt.show()


if __name__ == "__main__":
    main()
