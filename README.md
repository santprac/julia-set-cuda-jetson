# Julia set escape-time renderer (Numba CUDA)

Escape-time **Julia set** images using **z → z² + c** on the GPU via **Numba CUDA**. Host code builds a complex grid per pixel; a CUDA kernel counts iterations until escape (or max iterations), then results are copied back for visualization with Matplotlib.

## Requirements

- Python 3  
- **NumPy**, **Matplotlib**  
- **Numba** with CUDA enabled (`numba.cuda`) and a supported **NVIDIA GPU** (e.g. desktop CUDA GPU or **NVIDIA Jetson** such as Jetson Orin Nano)

Check CUDA from Python:

```bash
python3 -c "from numba import cuda; print(cuda.gpus)"
```

## Run

From this directory (so `cpu` and `gpu` packages resolve):

```bash
cd chapter_2_self/julia_cuda
python3 main.py
```

Default parameters in `main.py`: resolution **1200×1200**, **c = −0.8 + 0.156i**, **max_iter = 300**.

## Project layout

| Path | Role |
|------|------|
| `main.py` | Entry: host setup, launch kernel, `imshow` |
| `cpu/julia_cpu.py` | Build `z₀` grid, output buffer, escape radius **R**, dtypes |
| `gpu/julia_kernel.py` | `@cuda.jit` kernel: one thread per pixel, escape-time loop |
| `gpu/launch.py` | `get_launch_config`: 16×16 threads per block, grid size from width/height |
| `gpu/memory.py` | `cuda.to_device` for inputs/output |
| `gpu/runner.py` | H2D → launch `julia_kernel[blocks, threads](...)` → D2H |
| `practice/`, `utils/` | Extras / helpers |

## Concepts (short)

1. **Kernel** — one device function launched on many threads.  
2. **Grid** — `cuda.grid(2)` gives each thread a **(x, y)** index → one pixel.  
3. **Launch** — `julia_kernel[blocks_per_grid, threads_per_block](...)`.  
4. **Memory** — kernels use **device** arrays; copies **host → device** before launch and **device → host** after.

## Reference

Companion material for *GPU-Accelerated Computing with Python 3 and CUDA* (chapter 2 self-study).
