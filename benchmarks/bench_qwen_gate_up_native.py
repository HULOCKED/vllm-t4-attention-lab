"""Compare CUDA Tensor Core SwiGLU fusion to the original Qwen projection."""

import argparse
import ctypes as C
import json
from pathlib import Path
from statistics import median

import torch
import triton

from bench_lm_head_traffic import GRAPH_CALLS, REPLAYS, ROUNDS, _read_reduce, elapsed_us, graph_for
from bench_qwen_gate_up_swiglu import _activation, capture_activations, weights


def bind(library, name, result, *arguments):
    function = getattr(library, name)
    function.restype = result
    function.argtypes = arguments
    return function


def compile_cuda(source, arch, *, precise_silu=False, mma_chains=1):
    if mma_chains not in (1, 2, 4, 8):
        raise ValueError('MMA chains must be one of 1, 2, 4, 8')
    major = torch.version.cuda.split('.')[0]
    nvidia = Path(torch.__file__).resolve().parents[1] / 'nvidia'
    candidates = sorted(nvidia.rglob(f'libnvrtc.so.{major}*'))
    lib = C.CDLL(str(candidates[0]) if candidates else f'libnvrtc.so.{major}')
    handle = C.c_void_p()
    ptr = C.c_void_p
    get_error = bind(lib, 'nvrtcGetErrorString', C.c_char_p, C.c_int)

    def check(result):
        if result:
            raise RuntimeError(get_error(result).decode())

    def read_blob(kind):
        size = C.c_size_t()
        check(bind(lib, f'nvrtcGet{kind}Size', C.c_int, ptr, C.POINTER(C.c_size_t))(handle, C.byref(size)))
        buffer = C.create_string_buffer(size.value)
        check(bind(lib, f'nvrtcGet{kind}', C.c_int, ptr, ptr)(handle, buffer))
        return buffer.raw

    create = bind(lib, 'nvrtcCreateProgram', C.c_int, C.POINTER(ptr), C.c_char_p, C.c_char_p, C.c_int, ptr, ptr)
    compile_program = bind(lib, 'nvrtcCompileProgram', C.c_int, ptr, C.c_int, C.POINTER(C.c_char_p))
    destroy = bind(lib, 'nvrtcDestroyProgram', C.c_int, C.POINTER(ptr))
    check(create(C.byref(handle), source.read_bytes(), source.name.encode(), 0, None, None))
    try:
        flags = [b'--std=c++17', f'--gpu-architecture={arch}'.encode()]
        if precise_silu:
            flags.append(b'-DQWEN_PRECISE_SILU')
        if mma_chains != 1:
            flags.append(f'-DQWEN_MMA_CHAINS={mma_chains}'.encode())
        options = (C.c_char_p * len(flags))(*flags)
        if compile_program(handle, len(options), options):
            raise RuntimeError(read_blob('ProgramLog').rstrip(b'\0').decode())
        # An sm target can yield PTX and a native cubin from the same program.
        return read_blob('CUBIN'), read_blob('PTX').rstrip(b'\0')
    finally:
        check(destroy(C.byref(handle)))


class NativeKernels:
    def __init__(self, cubin):
        driver = C.CDLL('libcuda.so.1')
        ptr = C.c_void_p
        u32 = C.c_uint
        self.get_error = bind(driver, 'cuGetErrorName', C.c_int, C.c_int, C.POINTER(C.c_char_p))
        self.get_function = bind(driver, 'cuModuleGetFunction', C.c_int, C.POINTER(ptr), ptr, C.c_char_p)
        self.launch_kernel = bind(driver, 'cuLaunchKernel', C.c_int, ptr, *([u32] * 7), ptr, C.POINTER(ptr), ptr)
        self.module = ptr()
        load = bind(driver, 'cuModuleLoadData', C.c_int, C.POINTER(ptr), ptr)
        self.check(load(C.byref(self.module), C.create_string_buffer(cubin)))

    def check(self, result):
        if result:
            error = C.c_char_p()
            self.get_error(result, C.byref(error))
            raise RuntimeError(error.value.decode() if error.value else f'CUDA driver error {result}')

    def operation(self, x, weight, y, warps, splits, layout):
        name = f'swiglu_{x.shape[0]}_{warps}_{splits}_{layout}'
        grid = y.shape[1] // (8 * (warps // splits))
        return self._operation(name, (x, weight, y), grid, warps * 32)

    def projection(self, x, weight, gate_up):
        return self._operation('gate_up_1_8_1_packed', (x, weight, gate_up), 76, 256)

    def epilogue(self, gate_up, y):
        return self._operation('swiglu_epilogue_1', (gate_up, y), 19, 256)

    def _operation(self, name, tensors, grid, threads):
        function = C.c_void_p()
        self.check(self.get_function(C.byref(function), self.module, name.encode()))
        pointers = C.c_void_p * len(tensors)
        values = pointers(*(tensor.data_ptr() for tensor in tensors))

        def run():
            stream = torch.cuda.current_stream().cuda_stream
            slots = pointers(*(C.addressof(values) + C.sizeof(C.c_void_p) * i for i in range(len(values))))
            self.check(self.launch_kernel(function, grid, 1, 1, threads, 1, 1, 0, stream, slots, None))

        return run


def benchmark(kernels, w, packed, rows, inputs, use_native):
    if inputs.ndim != 3 or inputs.shape[1:] != (rows, 896) or inputs.dtype != torch.float16:
        raise ValueError('The CUDA kernel requires FP16 inputs with one or three rows of width 896')
    x = inputs[0].contiguous().clone()
    gu = w.new_empty((rows, 9728))
    y = w.new_empty((rows, 4864))
    w_t = w.t()

    def baseline():
        torch.mm(x, w_t, out=gu)
        if use_native:
            torch.ops._C.silu_and_mul(y, gu)
        else:
            _activation[(rows, triton.cdiv(y.shape[1], 512))](gu, y, y.shape[1], 512)

    operations = {'baseline': baseline}
    for layout, weight in (('original', w), ('packed', packed)):
        for warps, splits in ((4, 1), (4, 2), (4, 4), (8, 1), (8, 2), (8, 4), (8, 8)):
            name = f'{layout}_w{warps}_split{splits}'
            operations[name] = kernels.operation(x, weight, y, warps, splits, layout)
    errors = {name: 0.0 for name in operations}
    for sample in inputs:
        x.copy_(sample)
        baseline()
        expected = y.clone()
        for name, run in operations.items():
            run()
            torch.testing.assert_close(y, expected, atol=0.002, rtol=0.006, msg=lambda msg: f'{name}: {msg}')
            errors[name] = max(errors[name], float((y - expected).abs().max()))

    block = 4096
    read_grid = (triton.cdiv(packed.numel(), block),)
    checksums = torch.empty(read_grid, device=w.device, dtype=torch.float32)

    def read_weight():
        _read_reduce[read_grid](packed, checksums, packed.numel(), block, num_warps=4)

    read_weight()
    torch.testing.assert_close(checksums.sum(), w.sum(dtype=torch.float32), atol=0.15, rtol=1e-4)
    operations['stream_read'] = read_weight
    graphs = {name: graph_for(run) for name, run in operations.items()}
    samples = {name: [] for name in operations}
    for round_id in range(ROUNDS):
        for name in graphs if round_id % 2 == 0 else reversed(graphs):
            samples[name].append(elapsed_us(graphs[name].replay, REPLAYS) / GRAPH_CALLS)
    return {name: dict(median_us=median(times), samples_us=times, max_abs_error=errors.get(name))
            for name, times in samples.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--layers', type=int, nargs='+', default=(0, 12, 23))
    parser.add_argument('--activation-workload', type=Path)
    parser.add_argument('--native-vllm', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    if args.native_vllm:
        import vllm._custom_ops

    torch.empty(1, device='cuda')
    major, minor = torch.cuda.get_device_capability()
    arch = f'sm_{major}{minor}'
    source = Path(__file__).resolve().parents[1] / 'kernels/qwen_swiglu_mma.cu'
    if not source.is_file():
        raise FileNotFoundError(source)
    cubin, ptx = compile_cuda(source, arch)
    args.output.with_suffix(f'.{arch}.ptx').write_bytes(ptx)
    if arch != 'sm_75':
        _, turing_ptx = compile_cuda(source, 'sm_75')
        args.output.with_suffix('.sm_75.ptx').write_bytes(turing_ptx)
    kernels = NativeKernels(cubin)
    captured = capture_activations(args.snapshot, args.activation_workload, args.layers) if args.activation_workload else {}
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__, arch=arch,
                  input_source='teacher_forced_fp16' if captured else 'synthetic', native_vllm=args.native_vllm, layers=[])
    for layer in args.layers:
        w = weights(args.snapshot, layer)
        if w.shape != (9728, 896):
            raise ValueError(f'Expected Qwen2.5-0.5B gate/up weight, got {list(w.shape)} at layer {layer}')
        packed = w.reshape(2, 4864, 112, 8).permute(2, 0, 1, 3).contiguous()
        for rows in (1, 3):
            inputs = captured[layer][:, :rows] if captured else torch.randn((8, rows, 896), device='cuda', dtype=w.dtype)
            result = benchmark(kernels, w, packed, rows, inputs, args.native_vllm)
            report['layers'].append(dict(layer=layer, rows=rows, inputs=len(inputs), results=result))
            print(layer, rows, {name: round(stat['median_us'], 2) for name, stat in result.items()}, flush=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
