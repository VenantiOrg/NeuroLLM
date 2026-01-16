#!/usr/bin/env python3
"""
Chat with a pretrained base model + dendritic adapter.
"""

import argparse
import re
from typing import List, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from neurallm.models.pretrained_adapter import PretrainedAdapterLM

ROUTER_REASON_EXAMPLES = [
    "What is 4821 + 739?",
    "Solve 9042 - 777.",
    "If glorp->tiv and tiv->zan, what does glorp map to?",
    "Convert 'happy' to the comparative form.",
    "Find the product of 13 and 17.",
    "Complete: The plural of 'box' is ____.",
]

ROUTER_CHAT_EXAMPLES = [
    "hi",
    "hello",
    "hey",
    "How are you today?",
    "Tell me a short story about a lost dog.",
    "Explain why sunsets are beautiful.",
    "Write a friendly email apologizing for being late.",
    "What do you think about space exploration?",
    "Give me advice on staying productive.",
]

MATH_INTENT_EXAMPLES = [
    "What is 451 + 29?",
    "Compute 1024 - 97.",
    "Find 12 * 15.",
    "Add 9087 and 334.",
    "Subtract 58 from 102.",
    "Multiply 73 by 6.",
]

NON_MATH_INTENT_EXAMPLES = [
    "Tell me a joke about cats.",
    "Explain how photosynthesis works.",
    "Write a short poem about rain.",
    "What are your hobbies?",
    "Summarize the plot of Hamlet.",
    "Give me advice on studying.",
]


def build_prompt(tokenizer, messages: List[Dict[str, str]]) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    # Fallback simple template.
    parts = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        parts.append(f"<|{role}|>\n{content}")
    parts.append("<|assistant|>\n")
    return "\n".join(parts)


def resolve_head_config(tokenizer) -> Dict[str, int]:
    def single_token(candidates: List[str]) -> int | None:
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

    use_math_heads = digit_token_ids is not None and add_token_id is not None and eq_token_id is not None
    use_mul_head = use_math_heads and mul_token_id is not None
    use_borrow_head = use_math_heads and sub_token_id is not None

    return {
        "use_carry_head": use_math_heads,
        "carry_head_deterministic": True,
        "use_borrow_head": use_borrow_head,
        "borrow_head_deterministic": True,
        "use_mul_head": use_mul_head,
        "digit_token_ids": digit_token_ids,
        "digit_token_map": digit_token_map or None,
        "add_token_id": add_token_id if add_token_id is not None else 12,
        "sub_token_id": sub_token_id if sub_token_id is not None else 13,
        "mul_token_id": mul_token_id if mul_token_id is not None else 14,
        "eq_token_id": eq_token_id if eq_token_id is not None else 16,
        "comma_token_id": comma_token_id if comma_token_id is not None else 19,
        "use_grammar_head": False,
        "use_rule_head": False,
        "digit_parse_mode": "last_run",
    }


def load_model(checkpoint_path: str, local_files_only: bool, enable_heads: bool) -> tuple:
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    config = ckpt["config"]

    tokenizer = AutoTokenizer.from_pretrained(
        config["base_model"],
        use_fast=True,
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    head_config = None
    if enable_heads or config.get("enable_heads", False):
        head_config = ckpt.get("head_config") or resolve_head_config(tokenizer)
        head_config.setdefault("digit_parse_mode", "last_run")

    model = PretrainedAdapterLM(
        base_model_name=config["base_model"],
        adapter_layers=config["adapter_layers"],
        adapter_scale=config["adapter_scale"],
        adapter_mlp_ratio=config["adapter_mlp_ratio"],
        adapter_mlp_type=config["adapter_mlp_type"],
        adapter_dropout=config["adapter_dropout"],
        freeze_base=config["freeze_base"],
        local_files_only=local_files_only,
        head_config=head_config,
    )
    model.adapter_blocks.load_state_dict(ckpt["adapter_state"]["adapter_blocks"], strict=True)
    model.adapter_scale = ckpt["adapter_state"].get("adapter_scale", config["adapter_scale"])
    model.eval()
    model.base_model_name = config["base_model"]
    model.head_config = head_config
    return model, tokenizer


def is_reasoning_prompt(text: str) -> bool:
    text_lower = text.lower()
    if re.search(r"\d+\s*[\+\-\*]\s*\d+", text_lower):
        return True
    if any(op in text_lower for op in [" plus ", " minus ", " times ", " multiply", " product", " sum ", " difference"]):
        return True
    if "->" in text or "=>" in text_lower or "rule" in text_lower or "mapping" in text_lower:
        return True
    if any(tok in text_lower for tok in ["plural", "past tense", "comparative", "superlative", "preposition"]):
        return True
    if "complete:" in text_lower or "fill in" in text_lower:
        return True
    return False


def collect_single_token_ids(tokenizer, candidates: List[str]) -> List[int]:
    ids = []
    for text in candidates:
        encoded = tokenizer.encode(text, add_special_tokens=False)
        if len(encoded) == 1:
            ids.append(encoded[0])
    seen = set()
    unique = []
    for tok_id in ids:
        if tok_id not in seen:
            seen.add(tok_id)
            unique.append(tok_id)
    return unique


def build_operator_token_ids(tokenizer) -> Dict[str, List[int]]:
    return {
        "+": collect_single_token_ids(tokenizer, [" +", "+"]),
        "-": collect_single_token_ids(tokenizer, [" -", "-"]),
        "*": collect_single_token_ids(tokenizer, [" *", "*"]),
        "=": collect_single_token_ids(tokenizer, [" =", "="]),
    }


def extract_math_expression_tokens(
    text: str,
    tokenizer,
    head_config: Optional[Dict[str, int]],
    operator_token_ids: Dict[str, List[int]],
) -> Optional[Dict[str, object]]:
    if head_config is None:
        return None
    digit_map = head_config.get("digit_token_map")
    if not digit_map:
        digit_ids = head_config.get("digit_token_ids")
        if digit_ids and len(digit_ids) == 10:
            digit_map = {tok_id: digit for digit, tok_id in enumerate(digit_ids)}
        else:
            return None

    token_ids = tokenizer.encode(text, add_special_tokens=False)
    op_positions = []
    for idx, tok_id in enumerate(token_ids):
        for symbol, ids in operator_token_ids.items():
            if symbol == "=":
                continue
            if tok_id in ids:
                op_positions.append((idx, symbol))
                break
    if not op_positions:
        return None

    op_idx, op_symbol = op_positions[0]

    def last_digit_run(tokens: List[int]) -> Optional[List[int]]:
        runs = []
        current = []
        for tok_id in tokens:
            digit = digit_map.get(tok_id)
            if digit is None:
                if current:
                    runs.append(current)
                    current = []
            else:
                current.append(digit)
        if current:
            runs.append(current)
        return runs[-1] if runs else None

    def first_digit_run(tokens: List[int]) -> Optional[List[int]]:
        current = []
        for tok_id in tokens:
            digit = digit_map.get(tok_id)
            if digit is None:
                if current:
                    return current
            else:
                current.append(digit)
        return current if current else None

    left_digits = last_digit_run(token_ids[:op_idx])
    right_digits = first_digit_run(token_ids[op_idx + 1:])
    if not left_digits or not right_digits:
        return None

    left_str = "".join(str(d) for d in left_digits)
    right_str = "".join(str(d) for d in right_digits)
    return {
        "expr": f"{left_str} {op_symbol} {right_str} =",
        "left_digits": left_digits,
        "right_digits": right_digits,
        "op": op_symbol,
    }


def max_digits_for_op(left_digits: List[int], right_digits: List[int], op_symbol: str) -> int:
    if op_symbol == "+":
        return max(len(left_digits), len(right_digits)) + 1
    if op_symbol == "-":
        return max(len(left_digits), len(right_digits))
    if op_symbol == "*":
        return len(left_digits) + len(right_digits)
    return max(len(left_digits), len(right_digits))


def generate_math_reply(
    model: PretrainedAdapterLM,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    digit_token_ids: List[int],
    stop_token_id: Optional[int],
) -> str:
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    device = next(model.parameters()).device
    tokens = inputs["input_ids"].to(device)
    allowed = torch.tensor(digit_token_ids, device=device)
    for _ in range(max_new_tokens):
        logits = model(tokens)
        next_logits = logits[:, -1, :]
        masked = torch.full_like(next_logits, float("-inf"))
        masked[:, allowed] = next_logits[:, allowed]
        if stop_token_id is not None:
            masked[:, stop_token_id] = next_logits[:, stop_token_id]
        next_token = torch.argmax(masked, dim=-1, keepdim=True)
        tokens = torch.cat([tokens, next_token], dim=1)
        if stop_token_id is not None and next_token.item() == stop_token_id:
            break
    gen_tokens = tokens[0].tolist()[inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
    if stop_token_id is not None and text.endswith(tokenizer.eos_token or ""):
        text = text[: -len(tokenizer.eos_token)].strip()
    if text:
        text = text.lstrip("0")
        if not text:
            text = "0"
    return text


def run_ttt(
    model: PretrainedAdapterLM,
    tokenizer,
    prompt: str,
    steps: int,
    lr: float,
    max_len: int,
    reset: bool,
) -> Optional[Dict[str, torch.Tensor]]:
    if steps <= 0:
        return None
    params = [p for p in model.adapter_blocks.parameters() if p.requires_grad]
    if not params:
        return None
    adapter_state = None
    if reset:
        adapter_state = {k: v.detach().cpu().clone() for k, v in model.adapter_blocks.state_dict().items()}

    device = next(model.parameters()).device
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_len)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc.get("attention_mask")
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    attention_mask = attention_mask.to(device)

    labels = input_ids[:, 1:].clone()
    labels[input_ids[:, 1:] == tokenizer.pad_token_id] = -100
    inputs = input_ids[:, :-1]
    attn_mask = attention_mask[:, :-1]

    optimizer = torch.optim.AdamW(params, lr=lr)
    model.train()
    model.base_model.eval()
    for _ in range(steps):
        optimizer.zero_grad()
        logits = model(inputs, attention_mask=attn_mask)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            ignore_index=-100,
        )
        loss.backward()
        optimizer.step()
    model.eval()
    return adapter_state


def mean_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).float()
    summed = (hidden * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1.0)
    return summed / denom


def encode_prompt_embedding(
    model: PretrainedAdapterLM,
    tokenizer,
    text: str,
    max_length: int = 256,
) -> torch.Tensor:
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    device = next(model.parameters()).device
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs.get("attention_mask")
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    attention_mask = attention_mask.to(device)
    with torch.no_grad():
        outputs = model.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        hidden = outputs.hidden_states[-1]
        pooled = mean_pool(hidden, attention_mask)
    return F.normalize(pooled, dim=-1)


def build_semantic_router(
    model: PretrainedAdapterLM,
    tokenizer,
    reason_examples: List[str],
    chat_examples: List[str],
    max_length: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor]:
    reason_embeds = [encode_prompt_embedding(model, tokenizer, t, max_length=max_length) for t in reason_examples]
    chat_embeds = [encode_prompt_embedding(model, tokenizer, t, max_length=max_length) for t in chat_examples]
    reason_centroid = torch.stack(reason_embeds, dim=0).mean(dim=0)
    chat_centroid = torch.stack(chat_embeds, dim=0).mean(dim=0)
    return F.normalize(reason_centroid, dim=-1), F.normalize(chat_centroid, dim=-1)


def is_semantic_match(
    model: PretrainedAdapterLM,
    tokenizer,
    text: str,
    positive_centroid: torch.Tensor,
    negative_centroid: torch.Tensor,
    max_length: int,
    margin: float,
) -> bool:
    embed = encode_prompt_embedding(model, tokenizer, text, max_length=max_length)
    pos_score = torch.sum(embed * positive_centroid, dim=-1).item()
    neg_score = torch.sum(embed * negative_centroid, dim=-1).item()
    return pos_score >= neg_score + margin


def generate_reply(model, tokenizer, prompt: str, args) -> str:
    inputs = tokenizer(prompt, return_tensors="pt")
    device = next(model.parameters()).device
    input_ids = inputs["input_ids"].to(device)
    out = model.generate(
        input_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        stop_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    gen_tokens = out[0].tolist()[input_ids.shape[1]:]
    raw_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
    text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL)
    if "<think>" in text:
        text = text.replace("<think>", "").replace("</think>", "")
    if not text.strip():
        text = raw_text.replace("<think>", "").replace("</think>", "")
    for pattern in [r"\n\s*user:", r"\n\s*User:", r"\n\s*<\|user\|>"]:
        match = re.search(pattern, text)
        if match:
            text = text[:match.start()]
            break
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--chat-checkpoint", default="")
    parser.add_argument("--reasoning-checkpoint", default="")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--system", default="")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--local-files-only", action="store_true", default=False)
    parser.add_argument("--interactive", action="store_true", default=False)
    parser.add_argument("--enable-heads", action="store_true", default=False)
    parser.add_argument("--route", choices=["auto", "chat", "reasoning"], default="auto")
    parser.add_argument("--router", choices=["semantic", "heuristic"], default="semantic")
    parser.add_argument("--router-max-length", type=int, default=256)
    parser.add_argument("--router-margin", type=float, default=0.05)
    parser.add_argument("--show-route", action="store_true", default=False)
    parser.add_argument("--chat-adapter-scale", type=float, default=None)
    parser.add_argument("--reasoning-adapter-scale", type=float, default=None)
    parser.add_argument("--math-only", action="store_true", default=True)
    parser.add_argument("--math-intent", choices=["semantic", "token"], default="semantic")
    parser.add_argument("--math-intent-margin", type=float, default=0.05)
    parser.add_argument("--ttt-steps", type=int, default=0)
    parser.add_argument("--ttt-lr", type=float, default=5e-5)
    parser.add_argument("--ttt-max-len", type=int, default=256)
    parser.add_argument("--ttt-reset", action="store_true", default=False)
    parser.add_argument("--ttt-scope", choices=["all", "chat", "reasoning"], default="all")
    args = parser.parse_args()

    chat_ckpt = args.chat_checkpoint or args.checkpoint
    reasoning_ckpt = args.reasoning_checkpoint or args.checkpoint
    if not chat_ckpt:
        raise ValueError("Provide --checkpoint or --chat-checkpoint.")

    chat_model, chat_tokenizer = load_model(chat_ckpt, args.local_files_only, False)
    if args.chat_adapter_scale is not None:
        chat_model.adapter_scale = args.chat_adapter_scale
    reasoning_model, reasoning_tokenizer = (None, None)
    if reasoning_ckpt and reasoning_ckpt != chat_ckpt:
        reasoning_model, reasoning_tokenizer = load_model(
            reasoning_ckpt,
            args.local_files_only,
            args.enable_heads,
        )
        if args.reasoning_adapter_scale is not None:
            reasoning_model.adapter_scale = args.reasoning_adapter_scale
    elif args.enable_heads:
        reasoning_model, reasoning_tokenizer = load_model(
            chat_ckpt,
            args.local_files_only,
            True,
        )
        if args.reasoning_adapter_scale is not None:
            reasoning_model.adapter_scale = args.reasoning_adapter_scale
    else:
        reasoning_model, reasoning_tokenizer = chat_model, chat_tokenizer

    semantic_centroids = None
    if args.route == "auto" and args.router == "semantic":
        if chat_model.base_model_name != reasoning_model.base_model_name:
            if args.show_route:
                print("[router: heuristic (base models differ)]")
        else:
            semantic_centroids = build_semantic_router(
                chat_model,
                chat_tokenizer,
                ROUTER_REASON_EXAMPLES,
                ROUTER_CHAT_EXAMPLES,
                max_length=args.router_max_length,
            )

    math_centroids = None
    if args.math_intent == "semantic":
        if chat_model.base_model_name == reasoning_model.base_model_name:
            math_centroids = build_semantic_router(
                chat_model,
                chat_tokenizer,
                MATH_INTENT_EXAMPLES,
                NON_MATH_INTENT_EXAMPLES,
                max_length=args.router_max_length,
            )
        elif args.show_route:
            print("[math-intent: token (base models differ)]")

    operator_token_ids = build_operator_token_ids(reasoning_tokenizer)

    def route_model(user_text: str) -> Tuple[PretrainedAdapterLM, AutoTokenizer, str]:
        if args.route == "chat":
            return chat_model, chat_tokenizer, "chat"
        if args.route == "reasoning":
            return reasoning_model, reasoning_tokenizer, "reasoning"
        if args.router == "semantic" and semantic_centroids is not None:
            reason_centroid, chat_centroid = semantic_centroids
            embed = encode_prompt_embedding(
                chat_model,
                chat_tokenizer,
                user_text,
                max_length=args.router_max_length,
            )
            reason_score = torch.sum(embed * reason_centroid, dim=-1).item()
            chat_score = torch.sum(embed * chat_centroid, dim=-1).item()
            if reason_score >= chat_score + args.router_margin:
                return reasoning_model, reasoning_tokenizer, "reasoning"
            return chat_model, chat_tokenizer, "chat"
        if is_reasoning_prompt(user_text):
            return reasoning_model, reasoning_tokenizer, "reasoning"
        return chat_model, chat_tokenizer, "chat"

    if args.interactive:
        print("Adapter chat. Type 'quit' to exit.\n")
        while True:
            user = input("You: ").strip()
            if user.lower() in {"quit", "exit"}:
                break
            model, tokenizer, route = route_model(user)
            messages = []
            if args.system:
                messages.append({"role": "system", "content": args.system})
            math_expr = None
            if route == "reasoning":
                if args.math_intent == "semantic" and math_centroids is not None:
                    if is_semantic_match(
                        chat_model,
                        chat_tokenizer,
                        user,
                        math_centroids[0],
                        math_centroids[1],
                        max_length=args.router_max_length,
                        margin=args.math_intent_margin,
                    ):
                        math_expr = extract_math_expression_tokens(
                            user,
                            tokenizer,
                            reasoning_model.head_config,
                            operator_token_ids,
                        )
                else:
                    math_expr = extract_math_expression_tokens(
                        user,
                        tokenizer,
                        reasoning_model.head_config,
                        operator_token_ids,
                    )
            messages.append({"role": "user", "content": user})
            if math_expr and args.math_only:
                prompt = math_expr["expr"]
            else:
                prompt = build_prompt(tokenizer, messages)
            if args.ttt_steps > 0 and (args.ttt_scope in {"all", route}):
                adapter_state = run_ttt(
                    model,
                    tokenizer,
                    prompt,
                    steps=args.ttt_steps,
                    lr=args.ttt_lr,
                    max_len=args.ttt_max_len,
                    reset=args.ttt_reset,
                )
            else:
                adapter_state = None
            if math_expr and args.math_only:
                max_digits = max_digits_for_op(
                    math_expr["left_digits"],
                    math_expr["right_digits"],
                    math_expr["op"],
                )
                digit_ids = reasoning_model.head_config.get("digit_token_ids") if reasoning_model.head_config else None
                if not digit_ids:
                    reply = generate_reply(model, tokenizer, prompt, args)
                else:
                    reply = generate_math_reply(
                        model,
                        tokenizer,
                        prompt,
                        max_new_tokens=max_digits,
                        digit_token_ids=digit_ids,
                        stop_token_id=tokenizer.eos_token_id,
                    )
                if reply.strip():
                    reply = f"{prompt} {reply.strip()}".strip()
            else:
                reply = generate_reply(model, tokenizer, prompt, args)
            if adapter_state is not None and args.ttt_reset:
                model.adapter_blocks.load_state_dict(adapter_state, strict=True)
                model.eval()
            if args.show_route:
                print(f"[route: {route}]")
            print(f"Assistant: {reply.strip()}\n")
    else:
        if not args.prompt:
            raise ValueError("Provide --prompt or use --interactive.")
        model, tokenizer, route = route_model(args.prompt)
        messages = []
        if args.system:
            messages.append({"role": "system", "content": args.system})
        math_expr = None
        if route == "reasoning":
            if args.math_intent == "semantic" and math_centroids is not None:
                if is_semantic_match(
                    chat_model,
                    chat_tokenizer,
                    args.prompt,
                    math_centroids[0],
                    math_centroids[1],
                    max_length=args.router_max_length,
                    margin=args.math_intent_margin,
                ):
                    math_expr = extract_math_expression_tokens(
                        args.prompt,
                        tokenizer,
                        reasoning_model.head_config,
                        operator_token_ids,
                    )
            else:
                math_expr = extract_math_expression_tokens(
                    args.prompt,
                    tokenizer,
                    reasoning_model.head_config,
                    operator_token_ids,
                )
        messages.append({"role": "user", "content": args.prompt})
        if math_expr and args.math_only:
            prompt = math_expr["expr"]
        else:
            prompt = build_prompt(tokenizer, messages)
        if args.ttt_steps > 0 and (args.ttt_scope in {"all", route}):
            adapter_state = run_ttt(
                model,
                tokenizer,
                prompt,
                steps=args.ttt_steps,
                lr=args.ttt_lr,
                max_len=args.ttt_max_len,
                reset=args.ttt_reset,
            )
        else:
            adapter_state = None
        if math_expr and args.math_only:
            max_digits = max_digits_for_op(
                math_expr["left_digits"],
                math_expr["right_digits"],
                math_expr["op"],
            )
            digit_ids = reasoning_model.head_config.get("digit_token_ids") if reasoning_model.head_config else None
            if not digit_ids:
                reply = generate_reply(model, tokenizer, prompt, args)
            else:
                reply = generate_math_reply(
                    model,
                    tokenizer,
                    prompt,
                    max_new_tokens=max_digits,
                    digit_token_ids=digit_ids,
                    stop_token_id=tokenizer.eos_token_id,
                )
            if reply.strip():
                reply = f"{prompt} {reply.strip()}".strip()
        else:
            reply = generate_reply(model, tokenizer, prompt, args)
        if adapter_state is not None and args.ttt_reset:
            model.adapter_blocks.load_state_dict(adapter_state, strict=True)
            model.eval()
        if args.show_route:
            print(f"[route: {route}]")
        print(reply.strip())


if __name__ == "__main__":
    main()
