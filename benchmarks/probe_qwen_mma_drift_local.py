"""Compare Qwen logits with identical token histories on the local GPU."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from bench_qwen_gate_up_native import NativeKernels, compile_cuda
from qwen_mma_serving import DRIFT_CASES

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--model', type=Path, required=True)
parser.add_argument('--archive', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--precise-silu', action='store_true')
parser.add_argument('--isolate-projection', action='store_true',
                    help='Replay the last step with MMA projection and the baseline PyTorch activation')
args = parser.parse_args()

torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
device = torch.device("cuda")
torch.empty(1, device=device)
major, minor = torch.cuda.get_device_capability()
kernel_source = Path(__file__).resolve().parents[1] / 'kernels/qwen_swiglu_mma.cu'
arch = f"sm_{major}{minor}"
kernels = NativeKernels(compile_cuda(kernel_source, arch, precise_silu=args.precise_silu)[0])
projection = None
if args.isolate_projection:
    source = kernel_source.read_text(encoding="utf-8")
    fused_store = 'if (row0 < Rows) y[row0 * kIntermediate + neuron] = swiglu(acc[0], acc[2]);'
    if source.count(fused_store) != 1:
        raise RuntimeError('Expected exactly one fused store to replace')
    # In the one-row kernel, the first output row holds gate and the second up.
    projection_store = '''if constexpr (Rows == 1) {
        if (row0 == 0) {
            y[neuron] = to_half(acc[0]);
            y[kIntermediate + neuron] = to_half(acc[2]);
        }
    }'''
    with TemporaryDirectory(prefix='qwen_projection_') as directory:
        projection_source = Path(directory) / kernel_source.name
        projection_source.write_text(source.replace(fused_store, projection_store), encoding="utf-8")
        projection = NativeKernels(compile_cuda(projection_source, arch)[0])
model = AutoModelForCausalLM.from_pretrained(
    args.model, local_files_only=True, torch_dtype=torch.float16, attn_implementation="sdpa",
).eval().cuda()
mode = "stock"

def patch(mlp):
    w = torch.cat((mlp.gate_proj.weight, mlp.up_proj.weight))
    packed = w.reshape(2, 4864, 112, 8).permute(2, 0, 1, 3).contiguous()

    def forward(x):
        if mode == "mma" and x.shape == (1, 1, 896):
            x = x.view(1, 896).contiguous()
            y = x.new_empty((1, 4864))
            kernels.operation(x, packed, y, 8, 1, "packed")()
            return mlp.down_proj(y).unsqueeze(0)
        if mode == "projection" and x.shape == (1, 1, 896):
            x = x.view(1, 896).contiguous()
            projected = x.new_full((2, 4864), float('nan'))
            projection.operation(x, packed, projected, 8, 1, "packed")()
            if not torch.isfinite(projected).all():
                raise RuntimeError('Expected every gate and up element to be written and finite')
            gate, up = projected.view(1, 1, 9728).chunk(2, dim=-1)
        else:
            gate, up = F.linear(x, w).chunk(2, dim=-1)
        return mlp.down_proj(F.silu(gate) * up)

    mlp.forward = forward

def run(prompt, seed_tokens, route):
    global mode
    input_ids = lambda seq: torch.tensor([seq], device=device)
    mode = "stock"
    past = model.model(input_ids=input_ids(prompt), use_cache=True).past_key_values
    for index, token in enumerate(seed_tokens):
        last_step = index == len(seed_tokens) - 1
        mode = "stock"
        if route == "mma" or (route == "last_mma" and last_step):
            mode = "mma"
        elif route == "last_mma_projection" and last_step:
            mode = "projection"
        result = model.model(input_ids=input_ids([token]), past_key_values=past, use_cache=True)
        past = result.past_key_values
    return model.lm_head(result.last_hidden_state[0, -1:])[0]

def logits_summary(logits, ids):
    values, indices = logits.float().topk(5)
    return dict(top_ids=indices.tolist(), top_logits=values.tolist(), ab_logits=logits[ids].tolist(),
                top_two_margin=float(values[0] - values[1]))

report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cases=[])
with torch.inference_mode(), ZipFile(args.archive) as zip_file:
    for layer in model.model.layers:
        patch(layer.mlp)
    for group, index, ordinal, a_id, b_id in DRIFT_CASES:
        a,b=(json.loads(zip_file.read(f"{arm}/{group}.json"))["requests"][index] for arm in ("A1","B"))
        ids = [a["output_token_ids"][ordinal-1],b["output_token_ids"][ordinal-1]]
        history = a["output_token_ids"][:ordinal-1]
        assert a["prompt"] == b["prompt"] and history == b["output_token_ids"][:ordinal-1]
        assert ids == [a_id, b_id]
        routes = ["stock", "last_mma", "mma"]
        if args.isolate_projection:
            routes.append("last_mma_projection")
        logits = {route:run(a["prompt"], history, route) for route in routes}
        data = {route:logits_summary(raw, ids) for route,raw in logits.items()}
        errors = {route:float((raw.float()-logits["stock"].float()).abs().max()) for route,raw in logits.items()}
        row=dict(group=group, request=index, ordinal=ordinal, t4_ids=ids, variants=data, max_abs_difference=errors)
        report["cases"].append(row)
        print(json.dumps(row), flush=True)
args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
