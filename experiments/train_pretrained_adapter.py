#!/usr/bin/env python3
"""
Train dendritic adapters on top of a pretrained causal LM.
"""

import argparse
import random
import time
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from neurallm.data.tokenizer import ConversationTokenizer
from neurallm.models.pretrained_adapter import PretrainedAdapterLM


def load_conversations(path: Path, max_samples: int) -> List[List[int]]:
    obj = torch.load(path, map_location="cpu")
    conversations = obj.get("conversations", [])
    if max_samples and max_samples < len(conversations):
        conversations = conversations[:max_samples]
    return conversations


def decode_conversations(conversations: List[List[int]]) -> List[str]:
    tokenizer = ConversationTokenizer()
    texts = []
    for seq in conversations:
        text = tokenizer.decode(seq, skip_special_tokens=True)
        text = text.strip()
        if text:
            texts.append(text)
    return texts


def build_batch(
    texts: List[str],
    batch_size: int,
    tokenizer,
    max_len: int,
    rng: random.Random,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_texts = [texts[rng.randrange(len(texts))] for _ in range(batch_size)]
    encoded = tokenizer(
        batch_texts,
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"]
    attn_mask = encoded["attention_mask"]
    if input_ids.shape[1] < 2:
        raise ValueError("Input length too short for training.")
    labels = input_ids[:, 1:].clone()
    labels[input_ids[:, 1:] == tokenizer.pad_token_id] = -100
    inputs = input_ids[:, :-1]
    attn_mask = attn_mask[:, :-1]
    return inputs, labels, attn_mask


def sample_number(rng: random.Random, digits: int) -> int:
    if digits <= 1:
        return rng.randint(0, 9)
    low = 10 ** (digits - 1)
    high = (10 ** digits) - 1
    return rng.randint(low, high)


def build_implicit_math_texts(
    samples: int,
    max_digits: int,
    ops: List[str],
    rng: random.Random,
) -> List[str]:
    add_templates = [
        "What is {a} plus {b}?",
        "Add {a} and {b}.",
        "Compute the sum of {a} and {b}.",
    ]
    sub_templates = [
        "What is {a} minus {b}?",
        "Subtract {b} from {a}.",
        "Compute the difference between {a} and {b}.",
        "If you have {a} and take away {b}, how many remain?",
    ]
    mul_templates = [
        "What is {a} times {b}?",
        "Multiply {a} by {b}.",
        "Compute the product of {a} and {b}.",
    ]

    texts = []
    for _ in range(samples):
        digits = rng.randint(1, max_digits)
        a = sample_number(rng, digits)
        b = sample_number(rng, digits)
        op = rng.choice(ops)
        if op == "sub" and b > a:
            a, b = b, a
        if op == "add":
            prompt = rng.choice(add_templates).format(a=a, b=b)
            answer = a + b
            symbol = "+"
        elif op == "mul":
            prompt = rng.choice(mul_templates).format(a=a, b=b)
            answer = a * b
            symbol = "*"
        else:
            prompt = rng.choice(sub_templates).format(a=a, b=b)
            answer = a - b
            symbol = "-"
        response = f"{a} {symbol} {b} = {answer}"
        texts.append(f"user\n{prompt}\nassistant\n{response}")
    return texts


def build_implicit_grammar_texts(
    samples: int,
    rng: random.Random,
) -> List[str]:
    pronouns = [
        ("I", {"be": "am", "past": "was", "have": "have", "do": "do"}),
        ("You", {"be": "are", "past": "were", "have": "have", "do": "do"}),
        ("He", {"be": "is", "past": "was", "have": "has", "do": "does"}),
        ("She", {"be": "is", "past": "was", "have": "has", "do": "does"}),
        ("It", {"be": "is", "past": "was", "have": "has", "do": "does"}),
        ("We", {"be": "are", "past": "were", "have": "have", "do": "do"}),
        ("They", {"be": "are", "past": "were", "have": "have", "do": "do"}),
    ]
    noun_pairs = [
        ("dog", "dogs"),
        ("cat", "cats"),
        ("boy", "boys"),
        ("girl", "girls"),
        ("bird", "birds"),
        ("car", "cars"),
        ("tree", "trees"),
        ("apple", "apples"),
        ("orange", "oranges"),
        ("idea", "ideas"),
        ("hour", "hours"),
        ("child", "children"),
        ("man", "men"),
        ("woman", "women"),
        ("mouse", "mice"),
        ("goose", "geese"),
        ("tooth", "teeth"),
        ("foot", "feet"),
        ("person", "people"),
        ("ox", "oxen"),
    ]
    prep_pairs = [
        ("interested", "in"),
        ("afraid", "of"),
        ("good", "at"),
        ("different", "from"),
        ("depend", "on"),
        ("listen", "to"),
        ("married", "to"),
        ("famous", "for"),
        ("angry", "with"),
        ("belong", "to"),
        ("apologize", "for"),
        ("arrive", "at"),
    ]
    adj_pairs = [
        ("big", "bigger", "biggest"),
        ("small", "smaller", "smallest"),
        ("fast", "faster", "fastest"),
        ("slow", "slower", "slowest"),
        ("cold", "colder", "coldest"),
        ("warm", "warmer", "warmest"),
        ("high", "higher", "highest"),
        ("low", "lower", "lowest"),
        ("bright", "brighter", "brightest"),
        ("dark", "darker", "darkest"),
        ("happy", "happier", "happiest"),
        ("easy", "easier", "easiest"),
        ("late", "later", "latest"),
        ("early", "earlier", "earliest"),
        ("hard", "harder", "hardest"),
        ("long", "longer", "longest"),
        ("short", "shorter", "shortest"),
        ("good", "better", "best"),
        ("bad", "worse", "worst"),
        ("far", "farther", "farthest"),
    ]
    irregular_verbs = [
        ("go", "went"),
        ("eat", "ate"),
        ("run", "ran"),
        ("come", "came"),
        ("write", "wrote"),
        ("take", "took"),
        ("buy", "bought"),
        ("think", "thought"),
        ("teach", "taught"),
        ("make", "made"),
        ("have", "had"),
        ("do", "did"),
        ("say", "said"),
        ("get", "got"),
        ("give", "gave"),
        ("see", "saw"),
        ("know", "knew"),
        ("find", "found"),
        ("feel", "felt"),
        ("leave", "left"),
        ("keep", "kept"),
    ]

    texts = []
    for _ in range(samples):
        roll = rng.random()
        if roll < 0.45:
            use_pronoun = rng.random() < 0.5
            if use_pronoun:
                subj, forms = rng.choice(pronouns)
                verb_kind = rng.choice(["be", "past", "have", "do"])
                if verb_kind == "be":
                    prompt = f"Complete: {subj} ___ happy."
                    answer = forms["be"]
                elif verb_kind == "past":
                    prompt = f"Complete: Yesterday, {subj} ___ late."
                    answer = forms["past"]
                elif verb_kind == "have":
                    prompt = f"Complete: {subj} ___ a plan."
                    answer = forms["have"]
                else:
                    prompt = f"Complete: {subj} ___ not know."
                    answer = forms["do"]
            else:
                singular, plural = rng.choice(noun_pairs)
                use_plural = rng.random() < 0.5
                noun = plural if use_plural else singular
                prompt = f"Complete: The {noun} ___ happy."
                answer = "are" if use_plural else "is"
        elif roll < 0.6:
            singular, _ = rng.choice(noun_pairs)
            article = "an" if singular[0] in "aeiou" or singular in {"hour"} else "a"
            prompt = f"Complete: ___ {singular} is on the table."
            answer = article
        elif roll < 0.75:
            singular, plural = rng.choice(noun_pairs)
            use_plural = rng.random() < 0.5
            noun = plural if use_plural else singular
            if use_plural:
                options = [("these", "are"), ("those", "are")]
            else:
                options = [("this", "is"), ("that", "is")]
            choice, verb = rng.choice(options)
            prompt = f"Complete: ___ {noun} {verb} here."
            answer = choice
        elif roll < 0.85:
            singular, plural = rng.choice(noun_pairs)
            prompt = f"Write the plural of \"{singular}\"."
            answer = plural
        elif roll < 0.93:
            word, prep = rng.choice(prep_pairs)
            prompt = f"Complete: She is {word} ___ music."
            answer = prep
        elif roll < 0.97:
            base, comp, sup = rng.choice(adj_pairs)
            if rng.random() < 0.5:
                prompt = f"Complete: This is {base} than that."
                answer = comp
            else:
                prompt = f"Complete: This is the {base} option."
                answer = sup
        else:
            base, past = rng.choice(irregular_verbs)
            prompt = f"Complete: Yesterday, I {base} to the store."
            answer = past

        texts.append(f"user\n{prompt}\nassistant\n{answer}")
    return texts


def build_rule_chain_texts(
    samples: int,
    rng: random.Random,
    chain_len: int = 2,
) -> List[str]:
    symbols = [
        "dax", "wif", "lug", "zup", "blicket", "kiki", "fep", "toma",
        "mip", "gan", "sprock", "zav", "wug", "dorb", "plim", "nazz",
    ]
    templates = [
        "Rules: {rules}. Question: {start} =",
        "Given {rules}, what is {start}?",
        "Apply: {start} using {rules}.",
    ]
    texts = []
    for _ in range(samples):
        chain = rng.sample(symbols, k=chain_len + 1)
        rules = [f"{chain[i]} -> {chain[i+1]}" for i in range(chain_len)]
        prompt = rng.choice(templates).format(rules=" | ".join(rules), start=chain[0])
        answer = chain[-1]
        texts.append(f"user\n{prompt}\nassistant\n{answer}")
    return texts


def build_rule_bootstrap_texts(
    samples: int,
    rng: random.Random,
) -> List[str]:
    symbols = [
        "dax", "wif", "lug", "zup", "blicket", "kiki", "fep", "toma",
        "mip", "gan", "sprock", "zav", "wug", "dorb", "plim", "nazz",
    ]
    prompts = [
        "Create a rule A->B and then apply it to A.",
        "Invent a mapping rule and solve it for the first item.",
        "Make a rule X->Y and answer what X becomes.",
    ]
    texts = []
    for _ in range(samples):
        a, b = rng.sample(symbols, k=2)
        prompt = rng.choice(prompts)
        answer = f"Rule: {a} -> {b}. Answer: {b}"
        texts.append(f"user\n{prompt}\nassistant\n{answer}")
    return texts


def build_rule_paraphrase_texts(
    samples: int,
    rng: random.Random,
) -> List[str]:
    symbols = [
        "dax", "wif", "lug", "zup", "blicket", "kiki", "fep", "toma",
        "mip", "gan", "sprock", "zav", "wug", "dorb", "plim", "nazz",
    ]
    paraphrases = [
        "Rules: {rules}. What does {start} become?",
        "Given the mapping {rules}, find {start}.",
        "Use {rules}. Compute {start}.",
        "Apply the rules {rules} to {start}.",
    ]
    texts = []
    for _ in range(samples):
        chain = rng.sample(symbols, k=3)
        rules = [f"{chain[0]} -> {chain[1]}", f"{chain[1]} -> {chain[2]}"]
        start = chain[0]
        answer = chain[2]
        for template in rng.sample(paraphrases, k=min(3, len(paraphrases))):
            prompt = template.format(rules=" | ".join(rules), start=start)
            texts.append(f"user\n{prompt}\nassistant\n{answer}")
    return texts


def build_rule_scratchpad_texts(
    samples: int,
    rng: random.Random,
    chain_len: int = 2,
) -> List[str]:
    symbols = [
        "dax", "wif", "lug", "zup", "blicket", "kiki", "fep", "toma",
        "mip", "gan", "sprock", "zav", "wug", "dorb", "plim", "nazz",
    ]
    texts = []
    for _ in range(samples):
        chain = rng.sample(symbols, k=chain_len + 1)
        rules = [f"{chain[i]} -> {chain[i+1]}" for i in range(chain_len)]
        prompt = f"Rules: {' | '.join(rules)}. Solve {chain[0]} and explain."
        steps = ", then ".join(rules)
        answer = chain[-1]
        response = f"Reasoning: {steps}. Answer: {answer}"
        texts.append(f"user\n{prompt}\nassistant\n{response}")
    return texts


def resolve_head_config(tokenizer) -> Dict:
    def single_token(candidates: List[str]) -> Optional[int]:
        for text in candidates:
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) == 1:
                return ids[0]
        return None

    digit_token_ids = []
    digit_token_map = {}
    for digit in range(10):
        tok_id = single_token([f" {digit}", str(digit)])
        if tok_id is None:
            digit_token_ids = None
            break
        digit_token_ids.append(tok_id)
    if digit_token_ids:
        for digit, tok_id in enumerate(digit_token_ids):
            digit_token_map[tok_id] = digit

    add_token_id = single_token([" +", "+"])
    sub_token_id = single_token([" -", "-"])
    mul_token_id = single_token([" *", "*"])
    eq_token_id = single_token([" =", "="])
    comma_token_id = single_token([",", " ,"])

    return {
        "use_carry_head": True,
        "carry_head_deterministic": True,
        "use_borrow_head": True,
        "borrow_head_deterministic": True,
        "use_mul_head": True,
        "digit_token_ids": digit_token_ids,
        "digit_token_map": digit_token_map or None,
        "add_token_id": add_token_id if add_token_id is not None else 12,
        "sub_token_id": sub_token_id if sub_token_id is not None else 13,
        "mul_token_id": mul_token_id if mul_token_id is not None else 14,
        "eq_token_id": eq_token_id if eq_token_id is not None else 16,
        "comma_token_id": comma_token_id if comma_token_id is not None else 19,
        "use_grammar_head": False,
        "use_rule_head": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="gpt2")
    parser.add_argument("--data-path", default="data/ultrachat_train.pt")
    parser.add_argument("--output", default="checkpoints/pretrained_adapter.pt")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--max-samples", type=int, default=20000)
    parser.add_argument("--add-implicit-math", type=int, default=0)
    parser.add_argument("--add-implicit-grammar", type=int, default=0)
    parser.add_argument("--add-rule-chain", type=int, default=0)
    parser.add_argument("--add-rule-bootstrap", type=int, default=0)
    parser.add_argument("--add-rule-paraphrase", type=int, default=0)
    parser.add_argument("--add-rule-scratchpad", type=int, default=0)
    parser.add_argument("--max-math-digits", type=int, default=6)
    parser.add_argument("--math-ops", default="add,sub,mul")
    parser.add_argument("--adapter-layers", type=int, default=2)
    parser.add_argument("--adapter-scale", type=float, default=0.5)
    parser.add_argument("--adapter-mlp-ratio", type=float, default=2.0)
    parser.add_argument("--adapter-mlp-type", default="stable")
    parser.add_argument("--adapter-dropout", type=float, default=0.0)
    parser.add_argument("--freeze-base", action="store_true", default=True)
    parser.add_argument("--no-freeze-base", dest="freeze_base", action="store_false")
    parser.add_argument("--enable-heads", action="store_true", default=False)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=200)
    args = parser.parse_args()

    try:
        from transformers import AutoTokenizer
    except Exception as exc:
        raise ImportError("transformers is required for this script.") from exc

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_path = Path(args.data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Missing data file: {data_path}")

    conversations = load_conversations(data_path, args.max_samples)
    texts = decode_conversations(conversations)
    if not texts:
        raise ValueError("No training texts found after decoding.")
    if args.add_implicit_math > 0:
        ops = [op.strip() for op in args.math_ops.split(",") if op.strip()]
        if not ops:
            ops = ["add", "sub", "mul"]
        texts.extend(build_implicit_math_texts(
            samples=args.add_implicit_math,
            max_digits=args.max_math_digits,
            ops=ops,
            rng=random.Random(args.seed + 999),
        ))
    if args.add_implicit_grammar > 0:
        texts.extend(build_implicit_grammar_texts(
            samples=args.add_implicit_grammar,
            rng=random.Random(args.seed + 101),
        ))
    if args.add_rule_chain > 0:
        texts.extend(build_rule_chain_texts(
            samples=args.add_rule_chain,
            rng=random.Random(args.seed + 202),
        ))
    if args.add_rule_bootstrap > 0:
        texts.extend(build_rule_bootstrap_texts(
            samples=args.add_rule_bootstrap,
            rng=random.Random(args.seed + 303),
        ))
    if args.add_rule_paraphrase > 0:
        texts.extend(build_rule_paraphrase_texts(
            samples=args.add_rule_paraphrase,
            rng=random.Random(args.seed + 404),
        ))
    if args.add_rule_scratchpad > 0:
        texts.extend(build_rule_scratchpad_texts(
            samples=args.add_rule_scratchpad,
            rng=random.Random(args.seed + 505),
        ))

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    head_config = resolve_head_config(tokenizer) if args.enable_heads else None

    model = PretrainedAdapterLM(
        base_model_name=args.base_model,
        adapter_layers=args.adapter_layers,
        adapter_scale=args.adapter_scale,
        adapter_mlp_ratio=args.adapter_mlp_ratio,
        adapter_mlp_type=args.adapter_mlp_type,
        adapter_dropout=args.adapter_dropout,
        freeze_base=args.freeze_base,
        head_config=head_config,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
    )

    def eval_loss(samples: int = 64) -> float:
        model.eval()
        total = 0.0
        count = 0
        rng = random.Random(args.seed + 123)
        with torch.no_grad():
            for _ in range(samples):
                inputs, labels, attn_mask = build_batch(
                    texts, args.batch_size, tokenizer, args.max_len, rng
                )
                inputs = inputs.to(device)
                labels = labels.to(device)
                attn_mask = attn_mask.to(device)
                logits = model(inputs, attention_mask=attn_mask)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    labels.reshape(-1),
                    ignore_index=-100,
                )
                total += loss.item()
                count += 1
        model.train()
        return total / max(1, count)

    rng = random.Random(args.seed)
    model.train()
    start = time.time()
    for step in range(1, args.steps + 1):
        inputs, labels, attn_mask = build_batch(
            texts, args.batch_size, tokenizer, args.max_len, rng
        )
        inputs = inputs.to(device)
        labels = labels.to(device)
        attn_mask = attn_mask.to(device)

        logits = model(inputs, attention_mask=attn_mask)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            ignore_index=-100,
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step == 1 or step % args.eval_every == 0:
            eval_val = eval_loss(samples=8)
            elapsed = time.time() - start
            print(f"step {step:04d} loss={loss.item():.4f} eval={eval_val:.4f} time={elapsed:.1f}s")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "adapter_state": model.adapter_state(),
            "head_config": head_config,
            "config": {
                "base_model": args.base_model,
                "adapter_layers": args.adapter_layers,
                "adapter_scale": args.adapter_scale,
                "adapter_mlp_ratio": args.adapter_mlp_ratio,
                "adapter_mlp_type": args.adapter_mlp_type,
                "adapter_dropout": args.adapter_dropout,
                "freeze_base": args.freeze_base,
                "max_len": args.max_len,
                "enable_heads": args.enable_heads,
            },
        },
        output_path,
    )
    print(f"Saved adapter checkpoint to {output_path}")


if __name__ == "__main__":
    main()
