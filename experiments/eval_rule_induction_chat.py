import argparse
import json
import random
from pathlib import Path
from typing import List, Tuple

import torch

from neurallm.data.tokenizer import ConversationTokenizer
from neurallm.models.dendritic_llm import DendriticLLM


BASE_SYMBOLS = [
    "dax",
    "wif",
    "lug",
    "zup",
    "blicket",
    "kiki",
    "fep",
    "toma",
    "mip",
    "gan",
    "sprock",
    "zav",
    "wug",
    "dorb",
    "plim",
    "nazz",
    "gost",
    "yem",
]

NOVEL_SYMBOLS = [
    "glorp",
    "vutz",
    "kazzle",
    "marn",
    "prig",
    "thom",
    "zorb",
    "flen",
    "shrum",
    "nib",
    "kesh",
    "drim",
    "jasp",
    "wemp",
    "fral",
    "drev",
    "quop",
    "tiv",
]

MULTI_SYMBOLS = [
    "red fox",
    "blue bird",
    "gold fish",
    "green tree",
    "silver boat",
    "yellow stone",
]


def normalize(text: str) -> str:
    return " ".join(text.strip().lower().split())


def extract_answer(text: str) -> str:
    text = text.strip()
    if not text:
        return ""
    first_line = text.split("\n", 1)[0].strip()
    for sep in [".", "!", "?", ";"]:
        if sep in first_line:
            first_line = first_line.split(sep, 1)[0].strip()
    return first_line


def sample_unique(
    rng: random.Random,
    base: List[str],
    novel: List[str],
    count: int,
    novel_ratio: float,
) -> List[str]:
    out: List[str] = []
    while len(out) < count:
        use_novel = novel and rng.random() < novel_ratio
        pool = novel if use_novel else base
        if not pool:
            pool = base or novel
        candidate = rng.choice(pool)
        if candidate in out:
            continue
        out.append(candidate)
    return out


def build_problem(
    rng: random.Random,
    base: List[str],
    novel: List[str],
    multi: List[str],
    min_pairs: int,
    max_pairs: int,
    novel_ratio: float,
) -> Tuple[str, str]:
    pair_count = rng.randint(min_pairs, max_pairs)
    symbol_pool = base + multi
    novel_pool = novel + multi
    samples = sample_unique(rng, symbol_pool, novel_pool, pair_count * 2, novel_ratio)
    pairs = list(zip(samples[:pair_count], samples[pair_count:]))
    arrow = rng.choice(["->", "=>"])
    sep = rng.choice([" | ", "; ", ". "])
    rule_text = sep.join(f"{src} {arrow} {dst}" for src, dst in pairs)
    query_src, query_dst = rng.choice(pairs)
    prompt = f"Learn the rule: {rule_text}. Apply: {query_src} ="
    return prompt, query_dst


def load_model(
    checkpoint: Path,
    tokenizer: ConversationTokenizer,
    disable_rule_head: bool,
    device: torch.device,
) -> DendriticLLM:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = ckpt.get("config", {})
    state = ckpt.get("model_state", ckpt)
    if disable_rule_head:
        config["use_rule_head"] = False
    if config.get("use_rule_head"):
        if "rule_prompt_suffix_tokens" not in config:
            assistant_prefix = tokenizer.encode("assistant\n", allowed_special=set())
            newline_tokens = tokenizer.encode("\n", allowed_special=set())
            config["rule_prompt_suffix_tokens"] = (
                [tokenizer.im_end_id] + newline_tokens + [tokenizer.im_start_id] + assistant_prefix
            )
        if "rule_arrow_token_ids" not in config:
            arrow_tokens = []
            for text in (" ->", "->", " =>", "=>"):
                ids = tokenizer.encode(text, allowed_special=set())
                if len(ids) == 1:
                    arrow_tokens.append(ids[0])
            config["rule_arrow_token_ids"] = arrow_tokens
        if "rule_sep_token_ids" not in config:
            sep_tokens = []
            for text in (" |", "|", " ;", ";", " .", ".", " ,", ",", " :", ":", "\n"):
                ids = tokenizer.encode(text, allowed_special=set())
                if len(ids) == 1:
                    sep_tokens.append(ids[0])
            sep_tokens.extend([tokenizer.im_start_id, tokenizer.im_end_id])
            config["rule_sep_token_ids"] = sep_tokens
        config.setdefault("rule_force_last_inference", True)
    model = DendriticLLM(**config).to(device)
    if isinstance(state, dict) and "freqs_cis" in state:
        state = dict(state)
        state.pop("freqs_cis", None)
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


def generate_answer(
    model: DendriticLLM,
    tokenizer: ConversationTokenizer,
    prompt: str,
    max_new: int,
) -> str:
    tokens = tokenizer.encode_conversation(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
    )
    input_ids = torch.tensor(tokens, dtype=torch.long).unsqueeze(0).to(next(model.parameters()).device)
    out = model.generate(
        input_ids,
        max_new_tokens=max_new,
        temperature=1.0,
        top_k=1,
        top_p=1.0,
        repetition_penalty=1.0,
        stop_token_id=tokenizer.im_end_id,
        pad_token_id=tokenizer.pad_id,
    )
    gen_tokens = out[0].tolist()[len(tokens):]
    decoded = tokenizer.decode(gen_tokens, skip_special_tokens=True)
    return extract_answer(decoded)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/openassistant_cl100k_chat.pt")
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--min-pairs", type=int, default=2)
    parser.add_argument("--max-pairs", type=int, default=4)
    parser.add_argument("--novel-ratio", type=float, default=0.5)
    parser.add_argument("--max-new", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--disable-rule-head", action="store_true")
    parser.add_argument("--output-json", default="")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = ConversationTokenizer()
    model = load_model(Path(args.checkpoint), tokenizer, args.disable_rule_head, device)

    total = 0
    correct = 0
    results = []
    for _ in range(args.samples):
        prompt, expected = build_problem(
            rng,
            BASE_SYMBOLS,
            NOVEL_SYMBOLS,
            MULTI_SYMBOLS,
            args.min_pairs,
            args.max_pairs,
            args.novel_ratio,
        )
        predicted = generate_answer(model, tokenizer, prompt, args.max_new)
        pred_norm = normalize(predicted)
        exp_norm = normalize(expected)
        ok = pred_norm.startswith(exp_norm)
        results.append({
            "prompt": prompt,
            "expected": expected,
            "predicted": predicted,
            "correct": ok,
        })
        total += 1
        correct += int(ok)

    accuracy = correct / total if total else 0.0
    summary = {
        "samples": total,
        "correct": correct,
        "accuracy": accuracy,
        "disable_rule_head": args.disable_rule_head,
        "novel_ratio": args.novel_ratio,
        "min_pairs": args.min_pairs,
        "max_pairs": args.max_pairs,
    }
    print(json.dumps(summary, indent=2))
    if args.output_json:
        payload = {"summary": summary, "results": results}
        Path(args.output_json).write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
