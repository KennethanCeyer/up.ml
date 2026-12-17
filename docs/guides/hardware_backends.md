# Native Multi-Backend Hardware Support (CPU, CUDA, MPS, TPU, ROCm, Vulkan, XPU)

`up.ml` exposes a uniform, first-class `Device` abstraction with automatic runtime hardware discovery via `up`'s direct C ABI (`c.hasLib`) and lexical device scoping (`with withDevice(ctx, dev)`).

## Supported Backends

| Backend | Constructor | Runtime Probe | Native Acceleration Stack |
| --- | --- | --- | --- |
| **CPU** | `deviceCpu()` | Always available | LLVM 18 `-O3` auto-vectorized kernels + `up`/`down` M:N thread pool |
| **NVIDIA CUDA** | `deviceCuda(index)` | `libcublas.so` / `libcudart.so` / `/dev/nvidia0` / `nvcuda.dll` | cuBLAS / CUDA Runtime FFI via `@c.extern` |
| **Apple Silicon MPS** | `deviceMps()` | macOS `Metal.framework` & `MetalPerformanceShaders.framework` | Apple Metal / MPSGraph / Accelerate AMX |
| **Google Cloud TPU** | `deviceTpu(index)` | `libtpu.so` / `PJRT_DEVICE=TPU` / `/dev/accel0` | PJRT C-API / XLA HLO lowering |
| **AMD ROCm** | `deviceRocm(index)` | `libhipblas.so` / `/dev/kfd` | hipBLAS / ROCm HIP Runtime |
| **Vulkan Compute** | `deviceVulkan(index)` | `libvulkan.so.1` / `vulkan-1.dll` | Cross-vendor SPIR-V compute shaders |
| **Intel XPU** | `deviceXpu(index)` | `libze_loader.so.1` | oneAPI Level Zero |

## Idiomatic Placement & Lexical Device Scoping

```up
import { AutogradEngine, DeviceContext, deviceAuto, deviceMps, deviceTpu, withDevice } from up.ml

func main() {
    # Automatically select the best available accelerator (CUDA -> MPS -> TPU -> ROCm -> XPU -> Vulkan -> CPU)
    best = deviceAuto()
    print("selected:", best.toStr(), best.name)

    # Explicit lexical device scoping with deterministic restore on block exit
    ctx = DeviceContext()
    with withDevice(ctx, deviceMps()) as dev {
        eng = AutogradEngine(dev.dev, 42)
        x = eng.randnTensor([16, 64], 1.0, false)
        xOnTpu = x.to(deviceTpu(0))
        print("tensor device:", xOnTpu.device.toStr())
    }
}
```

## Portable Fallback Guarantee

When an explicit accelerator device (such as `deviceMps()` or `deviceTpu(0)`) is targeted on a machine without that physical hardware, `up.ml` preserves full device metadata and routes compute transparently through the deterministic native LLVM `-O3` kernels so pipelines remain reproducible across platforms.
