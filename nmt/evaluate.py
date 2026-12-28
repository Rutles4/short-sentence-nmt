"""Evaluate one or more project checkpoints on identical grouped test sources."""

import argparse
from hashlib import sha256
from itertools import zip_longest
import json
from pathlib import Path

from sacrebleu.metrics import CHRF
import torch
from torch.nn.utils.rnn import pad_sequence

from .data import PAD_ID, decode_translation, encode_source, read_split
from .model import resolve_device
from .runtime import load_translator, MODEL_IMPLEMENTATIONS


BINS = ("all", "1-5", "6-7", "8+")
COLORS = ("#2666a5", "#00846c", "#ba5400")


def length_bin(source):
    n = len(source.split())
    return "1-5" if n <= 5 else "6-7" if n <= 7 else "8+"


@torch.inference_mode()
def translate(name, model, tokenizer, rows, args, device):
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start:start + args.batch_size]
        inputs = [torch.tensor(encode_source(tokenizer, r["source"])) for r in batch]
        ids = pad_sequence(inputs, batch_first=True, padding_value=PAD_ID)
        tokens, _ = model.generate(ids.to(device), args.max_new_tokens)
        for row, seq in zip(batch, tokens.tolist(), strict=True):
            row["translations"][name] = decode_translation(tokenizer, seq)


def summarize(rows, names):
    metric = CHRF()
    scores = {}
    for label in BINS:
        group = [r for r in rows if label == "all" or r["bin"] == label]
        streams = [list(stream) for stream in zip_longest(
            *([ref["text"] for ref in r["references"]] for r in group)
        )]
        scores[label] = {"count": len(group), "chrf": {}}
        for name in names:
            predictions = [r["translations"][name] for r in group]
            score = metric.corpus_score(predictions, streams).score if group else None
            scores[label]["chrf"][name] = score
        if label == "all":
            signature = str(metric.get_signature())
    return scores, signature


def chart(scores, names):
    height = 60 + 31 * len(names)
    scale = 520 / max(1, max(v or 0 for s in scores.values() for v in s["chrf"].values()))
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="800" height="{height*4+50}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="sans-serif" font-size="15" fill="#182b42">',
           '<text x="16" y="28" font-weight="bold">Test corpus chrF (0–100) · English words</text>']
    for i, (label, data) in enumerate(scores.items()):
        y = 60 + height*i
        svg.append(f'<text x="16" y="{y}" font-weight="bold">{label} (n={data["count"]})</text>')
        for name in names:
            y += 31
            score = data["chrf"][name]
            color = COLORS[list(MODEL_IMPLEMENTATIONS).index(name)]
            value = "N/A" if score is None else f"{score:.2f}"
            width = (score or 0)*scale
            svg.extend([f'<text x="16" y="{y}">{name}</text>',
                        f'<rect x="160" y="{y-16}" width="{width}" height="20" fill="{color}"/>',
                        f'<text x="{170+width}" y="{y}">{value}</text>'])
    return "\n".join([*svg, "</g></svg>"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, default=Path("runs/evaluation"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if min(args.batch_size, args.max_new_tokens) < 1:
        parser.error("batch size and generation limit must be positive")
    device = resolve_device(args.device)
    manifest = json.loads((args.data_dir / "manifest.json").read_text(encoding="utf8"))
    test = args.data_dir / "test.jsonl"
    digest = sha256(test.read_bytes()).hexdigest()
    if digest != manifest["splits"]["test"]["sha256"]:
        parser.error("test.jsonl differs from manifest")
    rows = read_split(test)
    if not rows or len({r["source"].casefold() for r in rows}) != len(rows):
        parser.error("expected one test row per source group")
    for row in rows:
        row.update(bin=length_bin(row["source"]), translations={})
    models = {}
    for path in args.checkpoint:
        model, tokenizer = load_translator(path, device)
        name = next(k for k, (_, cls) in MODEL_IMPLEMENTATIONS.items()
                    if cls == type(model).__name__)
        if name in models:
            parser.error(f"duplicate architecture: {name}")
        if sha256(tokenizer.serialized_model_proto()).hexdigest() != manifest["tokenizer_sha256"]:
            parser.error(f"{path} uses a different tokenizer")
        models[name] = {"checkpoint_sha256": sha256(path.read_bytes()).hexdigest(),
                        "parameters": sum(p.numel() for p in model.parameters())}
        translate(name, model, tokenizer, rows, args, device)
        del model

    scores, signature = summarize(rows, models)
    summary = dict(models=models, scores=scores, signature=signature, device=str(device),
                   batch_size=args.batch_size, max_new_tokens=args.max_new_tokens,
                   test_sha256=digest, tokenizer_sha256=manifest["tokenizer_sha256"])
    samples = []
    for label in BINS[1:]:
        group = [r for r in rows if r["bin"] == label]
        samples.extend(sorted(group, key=lambda r: sha256(r["source"].encode()).digest())[:5])
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    for filename, items in [("predictions", rows), ("samples", samples)]:
        with (out / f"{filename}.jsonl").open("w", encoding="utf8") as file:
            for item in items:
                print(json.dumps(item, ensure_ascii=False), file=file)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    (out / "comparison.svg").write_text(chart(scores, models), encoding="utf8")
    table = ["| 英文词数 | 源句数 | " + " | ".join(models) + " |",
             "|---|---:|" + "---:|" * len(models)]
    for label, data in scores.items():
        cells = ["—" if v is None else f"{v:.2f}" for v in data["chrf"].values()]
        table.append(f"| {label} | {data['count']} | " + " | ".join(cells) + " |")
    (out / "scores.md").write_text("\n".join(table) + "\n", encoding="utf8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
