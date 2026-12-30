# Building with the ROCm SDK on Linux

Start with the activated virtual environment from the
[installation guide](../../README.md#installation). This example uses
the ROCm 10.0 SDK and the corresponding PyTorch 2.14 wheels from AMD.
It requires a working AMD GPU driver and access to the GPU devices.

Use `rocminfo` to identify the architecture IDs of the main GPU and every
worker that runs HIP kernels in this process. Enter the distinct IDs,
separated by semicolons. Omit GPUs used only through Vulkan.

```bash
rocminfo | grep -E 'Name: +gfx'
read -r -p 'ROCm architectures, separated by semicolons: ' PYTORCH_ROCM_ARCH
export PYTORCH_ROCM_ARCH
devices="device-${PYTORCH_ROCM_ARCH//;/,device-}"
python -m pip install --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ \
    "rocm[devel,${devices}]==10.0.0" \
    "torch[${devices}]==2.14.0+rocm10.0.0"
```

Continue with the [engine installation and build](../../README.md#installation)
in the same shell. The build script selects the virtual environment's SDK
when `ROCM_HOME` and `ROCM_PATH` are unset. Set `MAX_JOBS` to reduce
parallel compiler jobs on machines with limited RAM.

With the ROCm 10.0.0 wheel SDK, the build selects LLVM's basic vector
register allocator for the `gfx1030` compilation of `igemm_had_rocm`.
The default allocator can spend many minutes on this kernel. Other kernels
and architectures keep their normal compiler settings. An explicit
`PYTORCH_NVCC` overrides the compiler wrapper.

Discovery can list a GPU even if the extension lacks its kernels. If a
worker reports an invalid kernel file, check that its architecture was
included in both the device packages and the extension build. Rebuild
after adding another architecture.
