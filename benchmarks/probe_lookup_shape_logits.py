"""Compare one and three target rows on the archived n-gram divergences."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import torch
from transformers import AutoModelForCausalLM

from analyze_decode_lookup import propose


@torch.inference_mode()
def probe(snapshot, baseline, speculative):
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, torch_dtype=torch.float16, attn_implementation='sdpa'
    ).eval().cuda()

    def score(prefix, query):
        ids = torch.tensor([prefix], device='cuda')
        cache = model.model(input_ids=ids, use_cache=True).past_key_values
        query_ids = torch.tensor([query], device='cuda')
        hidden = model.model(input_ids=query_ids, past_key_values=cache, use_cache=True).last_hidden_state
        return model.lm_head(hidden[0])

    results = []
    for index, position, emitted in ((1, 18, 17), (7, 10, 7)):
        plain = baseline[index]
        candidate = speculative[index]
        history = candidate['prompt'] + candidate['output_token_ids'][:emitted]
        drafts = propose(history, 2, 5, 2, gpu=True)
        prefix = plain['prompt'] + plain['output_token_ids'][:position - 1]
        offset = position - emitted - 1
        if prefix != history + drafts[:offset]:
            raise ValueError('The selected rows do not have identical visible causal histories')
        ids = [row['output_token_ids'][position - 1] for row in (plain, candidate)]
        one = score(prefix[:-1], prefix[-1:])[0]
        three = score(history[:-1], history[-1:] + drafts)[offset]
        results.append(dict(index=index, first_difference=position, tokens=ids, drafts=drafts,
                            q1_logits=one[ids].tolist(), q3_logits=three[ids].tolist(),
                            q1_winner=int(one.argmax()), q3_winner=int(three.argmax()),
                            max_abs_logit_difference=float((one - three).abs().max())))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with ZipFile(args.archive) as z:
        baseline = json.loads(z.read('A1/general.json'))['requests']
        speculative = json.loads(z.read('B/general.json'))['requests']
    results = probe(args.snapshot, baseline, speculative)
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, results=results)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
