#!/usr/bin/env python3
"""
Train DendriticLLM on OpenAssistant conversations encoded with cl100k.
"""

import argparse
import random
import sys
import time
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))
from experiments.train_algorithmic import setup_device
from neurallm.data.tokenizer import ConversationTokenizer
from neurallm.models.dendritic_llm import DendriticLLM


def load_openassistant_tokens(path: Path, max_samples: int) -> List[List[int]]:
    obj = torch.load(path, map_location="cpu")
    conversations = obj.get("conversations", [])
    if max_samples and max_samples < len(conversations):
        conversations = conversations[:max_samples]
    return conversations


def sample_number(digits: int) -> int:
    if digits <= 1:
        return random.randint(0, 9)
    low = 10 ** (digits - 1)
    high = (10 ** digits) - 1
    return random.randint(low, high)


def build_math_chats(
    tokenizer: ConversationTokenizer,
    samples: int,
    max_digits: int,
) -> List[List[int]]:
    conversations = []
    for _ in range(samples):
        digits = random.randint(1, max_digits)
        a = sample_number(digits)
        b = sample_number(digits)
        user = f"What is {a}+{b}?"
        assistant = f"{a + b}"
        messages = [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
        conversations.append(tokenizer.encode_conversation(messages))
    return conversations


def resolve_digit_tokens(
    tokenizer: ConversationTokenizer,
) -> Tuple[Optional[List[int]], Optional[Dict[int, int]]]:
    digit_token_ids = []
    digit_token_map = {}
    for digit in range(10):
        candidates = [f" {digit}", str(digit)]
        tok_id = None
        for text in candidates:
            ids = tokenizer.encode(text, allowed_special=set())
            if len(ids) == 1:
                tok_id = ids[0]
                break
        if tok_id is None:
            digit_token_ids = None
            break
        digit_token_ids.append(tok_id)
    for digit in range(10):
        for text in (str(digit), f" {digit}"):
            ids = tokenizer.encode(text, allowed_special=set())
            if len(ids) == 1:
                digit_token_map[ids[0]] = digit
    if digit_token_ids is None or len(digit_token_ids) != 10:
        digit_token_ids = None
    if not digit_token_map:
        digit_token_map = None
    return digit_token_ids, digit_token_map


def resolve_operator_tokens(tokenizer: ConversationTokenizer) -> dict:
    def single_token(candidates: List[str]):
        for text in candidates:
            ids = tokenizer.encode(text, allowed_special=set())
            if len(ids) == 1:
                return ids[0]
        return None

    return {
        "add": single_token([" +", "+"]),
        "sub": single_token([" -", "-"]),
        "mul": single_token([" *", "*"]),
        "eq": single_token([" =", "="]),
        "comma": single_token([",", " ,"]),
    }


def encode_trigger_tokens(tokenizer: ConversationTokenizer, keywords: List[str]) -> List[int]:
    tokens = []
    for word in keywords:
        for text in (f" {word}", word):
            ids = tokenizer.encode(text, allowed_special=set())
            if len(ids) == 1:
                tokens.append(ids[0])
    return list(dict.fromkeys(tokens))


def encode_trigger_sequences(tokenizer: ConversationTokenizer, keywords: List[str]) -> List[List[int]]:
    sequences = []
    seen = set()
    for word in keywords:
        for text in (f" {word}", word):
            ids = tokenizer.encode(text, allowed_special=set())
            if len(ids) <= 1:
                continue
            key = tuple(ids)
            if key in seen:
                continue
            seen.add(key)
            sequences.append(list(ids))
    return sequences


def resolve_single_token(tokenizer: ConversationTokenizer, candidates: List[str]) -> Optional[int]:
    for text in candidates:
        ids = tokenizer.encode(text, allowed_special=set())
        if len(ids) == 1:
            return ids[0]
    return None


def build_grammar_chats(
    tokenizer: ConversationTokenizer,
    samples: int,
) -> List[List[int]]:
    subjects = [
        ("I", {"VERB": "am", "PAST": "was", "HAVE": "have", "DO": "do"}),
        ("You", {"VERB": "are", "PAST": "were", "HAVE": "have", "DO": "do"}),
        ("He", {"VERB": "is", "PAST": "was", "HAVE": "has", "DO": "does"}),
        ("She", {"VERB": "is", "PAST": "was", "HAVE": "has", "DO": "does"}),
        ("It", {"VERB": "is", "PAST": "was", "HAVE": "has", "DO": "does"}),
        ("We", {"VERB": "are", "PAST": "were", "HAVE": "have", "DO": "do"}),
        ("They", {"VERB": "are", "PAST": "were", "HAVE": "have", "DO": "do"}),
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
    valid_nouns = []
    for singular, plural in noun_pairs:
        s_tok = resolve_single_token(tokenizer, [f" {singular}", singular])
        p_tok = resolve_single_token(tokenizer, [f" {plural}", plural])
        if s_tok is not None and p_tok is not None:
            valid_nouns.append((singular, plural))

    pronoun_markers = ["VERB", "PAST", "HAVE", "DO", "OBJ", "POSS"]
    noun_markers = ["PASTN", "HAVEN", "ARTICLE", "THISQ", "THATQ", "PLURAL"]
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
    more_most = [
        "beautiful",
        "interesting",
        "important",
        "careful",
        "expensive",
        "useful",
        "difficult",
        "famous",
        "modern",
        "popular",
        "quiet",
        "honest",
        "colorful",
        "peaceful",
        "dangerous",
    ]
    adj_valid = []
    for base, comp, sup in adj_pairs:
        base_tok = resolve_single_token(tokenizer, [f" {base}", base])
        comp_tok = resolve_single_token(tokenizer, [f" {comp}", comp])
        sup_tok = resolve_single_token(tokenizer, [f" {sup}", sup])
        if base_tok is not None and comp_tok is not None and sup_tok is not None:
            adj_valid.append((base, comp, sup))
    more_most_valid = []
    for base in more_most:
        base_tok = resolve_single_token(tokenizer, [f" {base}", base])
        if base_tok is not None:
            more_most_valid.append(base)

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
    verb_valid = []
    for base, past in irregular_verbs:
        base_tok = resolve_single_token(tokenizer, [f" {base}", base])
        past_tok = resolve_single_token(tokenizer, [f" {past}", past])
        if base_tok is not None and past_tok is not None:
            verb_valid.append((base, past))
    prep_valid = []
    for word, prep in prep_pairs:
        word_tok = resolve_single_token(tokenizer, [f" {word}", word])
        prep_tok = resolve_single_token(tokenizer, [f" {prep}", prep])
        if word_tok is not None and prep_tok is not None:
            prep_valid.append((word, prep))
    conversations = []
    for _ in range(samples):
        use_noun = bool(valid_nouns) and random.random() < 0.5
        use_adj = (bool(adj_valid) or bool(more_most_valid)) and random.random() < 0.35
        use_prep = bool(prep_valid) and random.random() < 0.2
        use_verb = bool(verb_valid) and random.random() < 0.2
        if use_adj:
            use_multi = bool(more_most_valid) and random.random() < 0.4
            marker = random.choice(["COMP", "SUPER"])
            if use_multi:
                base = random.choice(more_most_valid)
                user = f"Fill in the word: {base} {marker} ="
                assistant = f"more {base}" if marker == "COMP" else f"most {base}"
            else:
                base, comp, sup = random.choice(adj_valid)
                user = f"Fill in the word: {base} {marker} ="
                assistant = comp if marker == "COMP" else sup
        elif use_prep:
            word, prep = random.choice(prep_valid)
            user = f"Fill in the word: {word} PREP ="
            assistant = prep
        elif use_verb:
            base, past = random.choice(verb_valid)
            user = f"Fill in the word: {base} PASTV ="
            assistant = past
        elif use_noun:
            singular, plural = random.choice(valid_nouns)
            marker = random.choice(noun_markers)
            if marker == "ARTICLE":
                subject = singular
                user = f"Fill in the word: {subject} {marker} ="
                assistant = "an" if subject[0] in "aeiou" or subject in {"hour"} else "a"
            elif marker == "PLURAL":
                subject = singular
                user = f"Fill in the word: {subject} {marker} ="
                assistant = plural
            else:
                subject = singular if random.random() < 0.5 else plural
                user = f"Fill in the word: {subject} {marker} ="
                if marker == "PASTN":
                    assistant = "was" if subject == singular else "were"
                elif marker == "HAVEN":
                    assistant = "has" if subject == singular else "have"
                elif marker == "THISQ":
                    assistant = "this" if subject == singular else "these"
                else:
                    assistant = "that" if subject == singular else "those"
        else:
            subj, forms = random.choice(subjects)
            marker = random.choice(pronoun_markers)
            if marker in {"OBJ", "POSS"}:
                user = f"Fill in the word: {subj} {marker} ="
                if marker == "OBJ":
                    assistant = {
                        "I": "me",
                        "You": "you",
                        "He": "him",
                        "She": "her",
                        "It": "it",
                        "We": "us",
                        "They": "them",
                    }[subj]
                else:
                    assistant = {
                        "I": "my",
                        "You": "your",
                        "He": "his",
                        "She": "her",
                        "It": "its",
                        "We": "our",
                        "They": "their",
                    }[subj]
            else:
                user = f"Fill in the verb: {subj} {marker} ="
                assistant = forms[marker]
        messages = [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
        conversations.append(tokenizer.encode_conversation(messages))
    return conversations


def build_rule_chats(
    tokenizer: ConversationTokenizer,
    samples: int,
) -> List[List[int]]:
    base_symbols = [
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
    multi_symbols = [
        "red fox",
        "blue bird",
        "gold fish",
        "green tree",
        "silver boat",
        "yellow stone",
    ]
    all_symbols = base_symbols + multi_symbols
    conversations = []
    for _ in range(samples):
        pair_count = random.randint(2, 4)
        if len(all_symbols) < pair_count * 2:
            continue
        pool = random.sample(all_symbols, k=pair_count * 2)
        pairs = list(zip(pool[:pair_count], pool[pair_count:]))
        rule_text = " | ".join(f"{src} -> {dst}" for src, dst in pairs)
        query_src, query_dst = random.choice(pairs)
        user = f"Learn the rule: {rule_text}. Apply: {query_src} ="
        assistant = query_dst
        messages = [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
        conversations.append(tokenizer.encode_conversation(messages))
    return conversations


def build_implicit_grammar_chats(
    tokenizer: ConversationTokenizer,
    samples: int,
) -> List[List[int]]:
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

    conversations = []
    for _ in range(samples):
        roll = random.random()
        if roll < 0.45:
            use_pronoun = random.random() < 0.5
            if use_pronoun:
                subj, forms = random.choice(pronouns)
                verb_kind = random.choice(["be", "past", "have", "do"])
                if verb_kind == "be":
                    user = f"Complete: {subj} ___ happy."
                    assistant = forms["be"]
                elif verb_kind == "past":
                    user = f"Complete: Yesterday, {subj} ___ late."
                    assistant = forms["past"]
                elif verb_kind == "have":
                    user = f"Complete: {subj} ___ a plan."
                    assistant = forms["have"]
                else:
                    user = f"Complete: {subj} ___ not know."
                    assistant = forms["do"]
            else:
                singular, plural = random.choice(noun_pairs)
                use_plural = random.random() < 0.5
                noun = plural if use_plural else singular
                user = f"Complete: The {noun} ___ happy."
                assistant = "are" if use_plural else "is"
        elif roll < 0.6:
            singular, _ = random.choice(noun_pairs)
            article = "an" if singular[0] in "aeiou" or singular in {"hour"} else "a"
            user = f"Complete: ___ {singular} is on the table."
            assistant = article
        elif roll < 0.75:
            singular, plural = random.choice(noun_pairs)
            use_plural = random.random() < 0.5
            noun = plural if use_plural else singular
            if use_plural:
                options = [("these", "are"), ("those", "are")]
            else:
                options = [("this", "is"), ("that", "is")]
            choice, verb = random.choice(options)
            user = f"Complete: ___ {noun} {verb} here."
            assistant = choice
        elif roll < 0.85:
            singular, plural = random.choice(noun_pairs)
            user = f"Write the plural of \"{singular}\"."
            assistant = plural
        elif roll < 0.93:
            word, prep = random.choice(prep_pairs)
            user = f"Complete: She is {word} ___ music."
            assistant = prep
        elif roll < 0.97:
            base, comp, sup = random.choice(adj_pairs)
            if random.random() < 0.5:
                user = f"Complete: This is {base} than that."
                assistant = comp
            else:
                user = f"Complete: This is the {base} option."
                assistant = sup
        else:
            base, past = random.choice(irregular_verbs)
            user = f"Complete: Yesterday, I {base} to the store."
            assistant = past

        messages = [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
        conversations.append(tokenizer.encode_conversation(messages))
    return conversations


def build_mask(
    window: List[int],
    im_start_id: int,
    im_end_id: int,
    assistant_prefix: List[int],
    user_prefix: List[int],
    system_prefix: List[int],
) -> List[bool]:
    mask = [False] * len(window)
    idx = 0
    while idx < len(window):
        if window[idx] == im_start_id:
            end = idx + 1
            while end < len(window) and window[end] != im_end_id:
                end += 1
            segment = window[idx + 1:end]
            if segment[:len(assistant_prefix)] == assistant_prefix:
                content_start = idx + 1 + len(assistant_prefix)
                for pos in range(content_start, end):
                    if pos < len(mask):
                        mask[pos] = True
                if end < len(mask):
                    mask[end] = True
            elif segment[:len(user_prefix)] == user_prefix:
                pass
            elif segment[:len(system_prefix)] == system_prefix:
                pass
            idx = end + 1
        else:
            idx += 1
    return mask


def build_batch(
    sequences: List[List[int]],
    start_positions: List[List[int]],
    batch_size: int,
    max_len: int,
    pad_id: int,
    im_start_id: int,
    im_end_id: int,
    assistant_prefix: List[int],
    user_prefix: List[int],
    system_prefix: List[int],
    assistant_only: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    inputs = []
    labels = []
    total = len(sequences)

    for _ in range(batch_size):
        seq_idx = random.randrange(total)
        seq = sequences[seq_idx]
        starts = start_positions[seq_idx]
        if len(seq) <= max_len:
            window = seq[:]
        else:
            if starts:
                start = random.choice(starts)
                if start > len(seq) - max_len:
                    start = max(0, len(seq) - max_len)
            else:
                start = random.randint(0, len(seq) - max_len)
            window = seq[start:start + max_len]

        if len(window) < max_len:
            window = window + [pad_id] * (max_len - len(window))

        targets = window[1:]
        masked_targets = []
        if assistant_only:
            mask = build_mask(
                window,
                im_start_id,
                im_end_id,
                assistant_prefix,
                user_prefix,
                system_prefix,
            )
            for i, tok in enumerate(targets):
                pos = i + 1
                if tok == pad_id or not mask[pos]:
                    masked_targets.append(-100)
                else:
                    masked_targets.append(tok)
        else:
            for tok in targets:
                if tok == pad_id:
                    masked_targets.append(-100)
                else:
                    masked_targets.append(tok)

        inputs.append(window[:-1])
        labels.append(masked_targets)

    return (
        torch.tensor(inputs, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default="data/openassistant_train.pt")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--output", default="checkpoints/openassistant_cl100k_chat.pt")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--max-samples", type=int, default=20000)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--deliberation-steps", type=int, default=0)
    parser.add_argument("--deliberation-gate-threshold", type=float, default=0.5)
    parser.add_argument("--deliberation-use-gate", action="store_true", default=True)
    parser.add_argument("--no-deliberation-gate", dest="deliberation_use_gate", action="store_false")
    parser.add_argument("--use-scratchpad", action="store_true", default=False)
    parser.add_argument("--scratchpad-detach", action="store_true", default=False)
    parser.add_argument("--scratchpad-scale", type=float, default=0.5)
    parser.add_argument("--scratchpad-output-scale", type=float, default=None)
    parser.add_argument("--eval-frac", type=float, default=0.05)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=5)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--add-math-chats", type=int, default=1000)
    parser.add_argument("--max-math-digits", type=int, default=6)
    parser.add_argument("--add-grammar-chats", type=int, default=2000)
    parser.add_argument("--add-implicit-grammar-chats", type=int, default=0)
    parser.add_argument("--add-rule-chats", type=int, default=1500)
    parser.add_argument("--assistant-only", action="store_true", default=True)
    parser.add_argument("--no-assistant-only", dest="assistant_only", action="store_false")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = setup_device()
    tokenizer = ConversationTokenizer()

    data_path = Path(args.data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Missing data file: {data_path}")

    sequences = load_openassistant_tokens(data_path, args.max_samples)
    if args.add_math_chats > 0:
        sequences.extend(build_math_chats(tokenizer, args.add_math_chats, args.max_math_digits))
    if args.add_grammar_chats > 0:
        sequences.extend(build_grammar_chats(tokenizer, args.add_grammar_chats))
    if args.add_implicit_grammar_chats > 0:
        sequences.extend(build_implicit_grammar_chats(tokenizer, args.add_implicit_grammar_chats))
    if args.add_rule_chats > 0:
        sequences.extend(build_rule_chats(tokenizer, args.add_rule_chats))

    random.shuffle(sequences)
    cut = int(len(sequences) * (1.0 - args.eval_frac))
    train_seqs = sequences[:cut]
    eval_seqs = sequences[cut:]
    train_starts = [
        [i for i, tok in enumerate(seq) if tok == tokenizer.im_start_id]
        for seq in train_seqs
    ]
    eval_starts = [
        [i for i, tok in enumerate(seq) if tok == tokenizer.im_start_id]
        for seq in eval_seqs
    ]

    assistant_prefix = tokenizer.encode("assistant\n", allowed_special=set())
    user_prefix = tokenizer.encode("user\n", allowed_special=set())
    system_prefix = tokenizer.encode("system\n", allowed_special=set())
    newline_tokens = tokenizer.encode("\n", allowed_special=set())
    grammar_prompt_suffix = (
        [tokenizer.im_end_id] + newline_tokens + [tokenizer.im_start_id] + assistant_prefix
    )

    rule_arrow_tokens = []
    for text in (" ->", "->", " =>", "=>"):
        ids = tokenizer.encode(text, allowed_special=set())
        if len(ids) == 1:
            rule_arrow_tokens.append(ids[0])
    rule_sep_tokens = []
    for text in (" |", "|", " ;", ";", " .", ".", " ,", ",", " :", ":", "\n"):
        ids = tokenizer.encode(text, allowed_special=set())
        if len(ids) == 1:
            rule_sep_tokens.append(ids[0])
    rule_sep_tokens.extend([tokenizer.im_start_id, tokenizer.im_end_id])

    digit_token_ids, digit_token_map = resolve_digit_tokens(tokenizer)
    operator_tokens = resolve_operator_tokens(tokenizer)
    marker_verb = tokenizer.encode(" VERB", allowed_special=set())
    if not marker_verb:
        marker_verb = tokenizer.encode("VERB", allowed_special=set())
    marker_past = tokenizer.encode(" PAST", allowed_special=set())
    if not marker_past:
        marker_past = tokenizer.encode("PAST", allowed_special=set())
    marker_have = tokenizer.encode(" HAVE", allowed_special=set())
    if not marker_have:
        marker_have = tokenizer.encode("HAVE", allowed_special=set())
    marker_do = tokenizer.encode(" DO", allowed_special=set())
    if not marker_do:
        marker_do = tokenizer.encode("DO", allowed_special=set())
    marker_pastn = tokenizer.encode(" PASTN", allowed_special=set())
    if not marker_pastn:
        marker_pastn = tokenizer.encode("PASTN", allowed_special=set())
    marker_haven = tokenizer.encode(" HAVEN", allowed_special=set())
    if not marker_haven:
        marker_haven = tokenizer.encode("HAVEN", allowed_special=set())
    marker_article = tokenizer.encode(" ARTICLE", allowed_special=set())
    if not marker_article:
        marker_article = tokenizer.encode("ARTICLE", allowed_special=set())
    marker_thisq = tokenizer.encode(" THISQ", allowed_special=set())
    if not marker_thisq:
        marker_thisq = tokenizer.encode("THISQ", allowed_special=set())
    marker_thatq = tokenizer.encode(" THATQ", allowed_special=set())
    if not marker_thatq:
        marker_thatq = tokenizer.encode("THATQ", allowed_special=set())
    marker_plural = tokenizer.encode(" PLURAL", allowed_special=set())
    if not marker_plural:
        marker_plural = tokenizer.encode("PLURAL", allowed_special=set())
    marker_comp = tokenizer.encode(" COMP", allowed_special=set())
    if not marker_comp:
        marker_comp = tokenizer.encode("COMP", allowed_special=set())
    marker_super = tokenizer.encode(" SUPER", allowed_special=set())
    if not marker_super:
        marker_super = tokenizer.encode("SUPER", allowed_special=set())
    marker_prep = tokenizer.encode(" PREP", allowed_special=set())
    if not marker_prep:
        marker_prep = tokenizer.encode("PREP", allowed_special=set())
    marker_pastv = tokenizer.encode(" PASTV", allowed_special=set())
    if not marker_pastv:
        marker_pastv = tokenizer.encode("PASTV", allowed_special=set())
    marker_obj = tokenizer.encode(" OBJ", allowed_special=set())
    if not marker_obj:
        marker_obj = tokenizer.encode("OBJ", allowed_special=set())
    marker_poss = tokenizer.encode(" POSS", allowed_special=set())
    if not marker_poss:
        marker_poss = tokenizer.encode("POSS", allowed_special=set())

    grammar_is_token = resolve_single_token(tokenizer, [" is", "is"])
    grammar_are_token = resolve_single_token(tokenizer, [" are", "are"])
    grammar_am_token = resolve_single_token(tokenizer, [" am", "am"])
    grammar_was_token = resolve_single_token(tokenizer, [" was", "was"])
    grammar_were_token = resolve_single_token(tokenizer, [" were", "were"])
    grammar_has_token = resolve_single_token(tokenizer, [" has", "has"])
    grammar_have_token = resolve_single_token(tokenizer, [" have", "have"])
    grammar_do_token = resolve_single_token(tokenizer, [" do", "do"])
    grammar_does_token = resolve_single_token(tokenizer, [" does", "does"])
    grammar_a_token = resolve_single_token(tokenizer, [" a", "a"])
    grammar_an_token = resolve_single_token(tokenizer, [" an", "an"])
    grammar_this_token = resolve_single_token(tokenizer, [" this", "this"])
    grammar_these_token = resolve_single_token(tokenizer, [" these", "these"])
    grammar_that_token = resolve_single_token(tokenizer, [" that", "that"])
    grammar_those_token = resolve_single_token(tokenizer, [" those", "those"])
    grammar_me_token = resolve_single_token(tokenizer, [" me", "me"])
    grammar_him_token = resolve_single_token(tokenizer, [" him", "him"])
    grammar_her_token = resolve_single_token(tokenizer, [" her", "her"])
    grammar_us_token = resolve_single_token(tokenizer, [" us", "us"])
    grammar_them_token = resolve_single_token(tokenizer, [" them", "them"])
    grammar_your_token = resolve_single_token(tokenizer, [" your", "your"])
    grammar_my_token = resolve_single_token(tokenizer, [" my", "my"])
    grammar_his_token = resolve_single_token(tokenizer, [" his", "his"])
    grammar_its_token = resolve_single_token(tokenizer, [" its", "its"])
    grammar_our_token = resolve_single_token(tokenizer, [" our", "our"])
    grammar_their_token = resolve_single_token(tokenizer, [" their", "their"])

    subj_map = {}
    subj_override = {}
    subj_singular = []
    subj_plural = []
    for word, is_plural in [
        (" He", 0),
        (" She", 0),
        (" It", 0),
        (" You", 1),
        (" We", 1),
        (" They", 1),
    ]:
        tok_id = resolve_single_token(tokenizer, [word, word.strip()])
        if tok_id is None:
            continue
        subj_map[tok_id] = is_plural
        if is_plural:
            subj_plural.append(tok_id)
        else:
            subj_singular.append(tok_id)
    i_tok = resolve_single_token(tokenizer, [" I", "I"])
    if i_tok is not None and grammar_am_token is not None:
        subj_override[i_tok] = [grammar_am_token]

    pronoun_obj = {}
    pronoun_poss = {}
    if i_tok is not None and grammar_me_token is not None:
        pronoun_obj[i_tok] = [grammar_me_token]
    if i_tok is not None and grammar_my_token is not None:
        pronoun_poss[i_tok] = [grammar_my_token]
    you_tok = resolve_single_token(tokenizer, [" You", "You"])
    if you_tok is not None and grammar_your_token is not None:
        pronoun_poss[you_tok] = [grammar_your_token]
    if you_tok is not None:
        pronoun_obj[you_tok] = [you_tok]
    he_tok = resolve_single_token(tokenizer, [" He", "He"])
    if he_tok is not None and grammar_him_token is not None:
        pronoun_obj[he_tok] = [grammar_him_token]
    if he_tok is not None and grammar_his_token is not None:
        pronoun_poss[he_tok] = [grammar_his_token]
    she_tok = resolve_single_token(tokenizer, [" She", "She"])
    if she_tok is not None and grammar_her_token is not None:
        pronoun_obj[she_tok] = [grammar_her_token]
    if she_tok is not None and grammar_her_token is not None:
        pronoun_poss[she_tok] = [grammar_her_token]
    it_tok = resolve_single_token(tokenizer, [" It", "It"])
    if it_tok is not None:
        pronoun_obj[it_tok] = [it_tok]
    if it_tok is not None and grammar_its_token is not None:
        pronoun_poss[it_tok] = [grammar_its_token]
    we_tok = resolve_single_token(tokenizer, [" We", "We"])
    if we_tok is not None and grammar_us_token is not None:
        pronoun_obj[we_tok] = [grammar_us_token]
    if we_tok is not None and grammar_our_token is not None:
        pronoun_poss[we_tok] = [grammar_our_token]
    they_tok = resolve_single_token(tokenizer, [" They", "They"])
    if they_tok is not None and grammar_them_token is not None:
        pronoun_obj[they_tok] = [grammar_them_token]
    if they_tok is not None and grammar_their_token is not None:
        pronoun_poss[they_tok] = [grammar_their_token]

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
    noun_map = {}
    noun_singular = {}
    noun_plural = {}
    for singular, plural in noun_pairs:
        s_tok = resolve_single_token(tokenizer, [f" {singular}", singular])
        p_tok = resolve_single_token(tokenizer, [f" {plural}", plural])
        if s_tok is None or p_tok is None:
            continue
        noun_map[s_tok] = 0
        noun_map[p_tok] = 1
        noun_singular[s_tok] = singular
        noun_plural[p_tok] = plural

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
    comp_map = {}
    super_map = {}
    for base, comp, sup in adj_pairs:
        base_tok = resolve_single_token(tokenizer, [f" {base}", base])
        comp_tok = resolve_single_token(tokenizer, [f" {comp}", comp])
        sup_tok = resolve_single_token(tokenizer, [f" {sup}", sup])
        if base_tok is None or comp_tok is None or sup_tok is None:
            continue
        comp_map[base_tok] = [comp_tok]
        super_map[base_tok] = [sup_tok]

    more_most = [
        "beautiful",
        "interesting",
        "important",
        "careful",
        "expensive",
        "useful",
        "difficult",
        "famous",
        "modern",
        "popular",
        "quiet",
        "honest",
        "colorful",
        "peaceful",
        "dangerous",
    ]
    for base in more_most:
        base_tok = resolve_single_token(tokenizer, [f" {base}", base])
        if base_tok is None:
            continue
        more_tokens = tokenizer.encode(f" more {base}", allowed_special=set())
        most_tokens = tokenizer.encode(f" most {base}", allowed_special=set())
        if more_tokens:
            comp_map[base_tok] = more_tokens
        if most_tokens:
            super_map[base_tok] = most_tokens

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
    prep_map = {}
    for word, prep in prep_pairs:
        word_tok = resolve_single_token(tokenizer, [f" {word}", word])
        prep_tok = resolve_single_token(tokenizer, [f" {prep}", prep])
        if word_tok is None or prep_tok is None:
            continue
        prep_map[word_tok] = [prep_tok]

    verb_pairs = [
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
    pastv_map = {}
    for base, past in verb_pairs:
        base_tok = resolve_single_token(tokenizer, [f" {base}", base])
        past_tok = resolve_single_token(tokenizer, [f" {past}", past])
        if base_tok is None or past_tok is None:
            continue
        pastv_map[base_tok] = [past_tok]

    trigger_present = encode_trigger_tokens(tokenizer, ["present", "verb"])
    trigger_present_seq = encode_trigger_sequences(tokenizer, ["present", "verb"])
    trigger_past = encode_trigger_tokens(tokenizer, ["past", "past tense"])
    trigger_past_seq = encode_trigger_sequences(tokenizer, ["past", "past tense"])
    trigger_have = encode_trigger_tokens(tokenizer, ["have"])
    trigger_have_seq = encode_trigger_sequences(tokenizer, ["have"])
    trigger_do = encode_trigger_tokens(tokenizer, ["do"])
    trigger_do_seq = encode_trigger_sequences(tokenizer, ["do"])
    trigger_plural = encode_trigger_tokens(tokenizer, ["plural"])
    trigger_plural_seq = encode_trigger_sequences(tokenizer, ["plural"])
    trigger_article = encode_trigger_tokens(tokenizer, ["article", "a", "an"])
    trigger_article_seq = encode_trigger_sequences(tokenizer, ["article", "a", "an"])
    trigger_this = encode_trigger_tokens(tokenizer, ["this", "these"])
    trigger_this_seq = encode_trigger_sequences(tokenizer, ["this", "these"])
    trigger_that = encode_trigger_tokens(tokenizer, ["that", "those"])
    trigger_that_seq = encode_trigger_sequences(tokenizer, ["that", "those"])
    trigger_comp = encode_trigger_tokens(tokenizer, ["comparative", "bigger", "smaller"])
    trigger_comp_seq = encode_trigger_sequences(tokenizer, ["comparative", "bigger", "smaller"])
    trigger_super = encode_trigger_tokens(tokenizer, ["superlative", "biggest", "smallest"])
    trigger_super_seq = encode_trigger_sequences(tokenizer, ["superlative", "biggest", "smallest"])
    trigger_prep = encode_trigger_tokens(tokenizer, ["preposition"])
    trigger_prep_seq = encode_trigger_sequences(tokenizer, ["preposition"])
    trigger_pastv = encode_trigger_tokens(tokenizer, ["past tense", "past"])
    trigger_pastv_seq = encode_trigger_sequences(tokenizer, ["past tense", "past"])
    trigger_obj = encode_trigger_tokens(tokenizer, ["object pronoun", "object"])
    trigger_obj_seq = encode_trigger_sequences(tokenizer, ["object pronoun", "object"])
    trigger_poss = encode_trigger_tokens(tokenizer, ["possessive", "possessive pronoun"])
    trigger_poss_seq = encode_trigger_sequences(tokenizer, ["possessive", "possessive pronoun"])

    grammar_rules = []
    if marker_verb and grammar_is_token is not None and grammar_are_token is not None:
        grammar_rules.append({
            "marker_ids": marker_verb,
            "singular_tokens": [grammar_is_token],
            "plural_tokens": [grammar_are_token],
            "subject_map": subj_map,
            "subject_override": subj_override,
            "trigger_tokens": trigger_present,
            "trigger_sequences": trigger_present_seq,
            "subject_offset": 1,
        })
    if marker_past and grammar_was_token is not None and grammar_were_token is not None:
        past_override = {}
        if i_tok is not None:
            past_override[i_tok] = [grammar_was_token]
        grammar_rules.append({
            "marker_ids": marker_past,
            "singular_tokens": [grammar_was_token],
            "plural_tokens": [grammar_were_token],
            "subject_map": subj_map,
            "subject_override": past_override or None,
            "trigger_tokens": trigger_past,
            "trigger_sequences": trigger_past_seq,
            "subject_offset": 1,
        })
    if marker_have and grammar_has_token is not None and grammar_have_token is not None:
        have_override = {}
        if i_tok is not None:
            have_override[i_tok] = [grammar_have_token]
        grammar_rules.append({
            "marker_ids": marker_have,
            "singular_tokens": [grammar_has_token],
            "plural_tokens": [grammar_have_token],
            "subject_map": subj_map,
            "subject_override": have_override or None,
            "trigger_tokens": trigger_have,
            "trigger_sequences": trigger_have_seq,
            "subject_offset": 1,
        })
    if marker_do and grammar_does_token is not None and grammar_do_token is not None:
        do_override = {}
        if i_tok is not None:
            do_override[i_tok] = [grammar_do_token]
        grammar_rules.append({
            "marker_ids": marker_do,
            "singular_tokens": [grammar_does_token],
            "plural_tokens": [grammar_do_token],
            "subject_map": subj_map,
            "subject_override": do_override or None,
            "trigger_tokens": trigger_do,
            "trigger_sequences": trigger_do_seq,
            "subject_offset": 1,
        })

    if marker_pastn and grammar_was_token is not None and grammar_were_token is not None and noun_map:
        grammar_rules.append({
            "marker_ids": marker_pastn,
            "singular_tokens": [grammar_was_token],
            "plural_tokens": [grammar_were_token],
            "subject_map": noun_map,
            "trigger_tokens": trigger_past,
            "trigger_sequences": trigger_past_seq,
            "subject_offset": 1,
        })

    if marker_haven and grammar_has_token is not None and grammar_have_token is not None and noun_map:
        grammar_rules.append({
            "marker_ids": marker_haven,
            "singular_tokens": [grammar_has_token],
            "plural_tokens": [grammar_have_token],
            "subject_map": noun_map,
            "trigger_tokens": trigger_have,
            "trigger_sequences": trigger_have_seq,
            "subject_offset": 1,
        })

    if marker_article and grammar_a_token is not None and noun_singular:
        article_override = {}
        for tok_id, word in noun_singular.items():
            if word[0] in "aeiou" or word in {"hour"}:
                if grammar_an_token is not None:
                    article_override[tok_id] = [grammar_an_token]
        grammar_rules.append({
            "marker_ids": marker_article,
            "singular_tokens": [grammar_a_token],
            "plural_tokens": [],
            "subject_map": {tok_id: 0 for tok_id in noun_singular},
            "subject_override": article_override or None,
            "trigger_tokens": trigger_article,
            "trigger_sequences": trigger_article_seq,
            "subject_offset": 1,
        })

    if marker_thisq and grammar_this_token is not None and grammar_these_token is not None and noun_map:
        grammar_rules.append({
            "marker_ids": marker_thisq,
            "singular_tokens": [grammar_this_token],
            "plural_tokens": [grammar_these_token],
            "subject_map": noun_map,
            "trigger_tokens": trigger_this,
            "trigger_sequences": trigger_this_seq,
            "subject_offset": 1,
        })

    if marker_thatq and grammar_that_token is not None and grammar_those_token is not None and noun_map:
        grammar_rules.append({
            "marker_ids": marker_thatq,
            "singular_tokens": [grammar_that_token],
            "plural_tokens": [grammar_those_token],
            "subject_map": noun_map,
            "trigger_tokens": trigger_that,
            "trigger_sequences": trigger_that_seq,
            "subject_offset": 1,
        })

    if marker_plural and noun_map:
        plural_override = {}
        for singular, plural in noun_pairs:
            s_tok = resolve_single_token(tokenizer, [f" {singular}", singular])
            p_tok = resolve_single_token(tokenizer, [f" {plural}", plural])
            if s_tok is None or p_tok is None:
                continue
            plural_override[s_tok] = [p_tok]
        if plural_override:
            grammar_rules.append({
                "marker_ids": marker_plural,
            "singular_tokens": [],
            "plural_tokens": [],
            "subject_override": plural_override,
            "trigger_tokens": trigger_plural,
            "trigger_sequences": trigger_plural_seq,
            "subject_offset": 1,
        })

    if marker_comp and comp_map:
        grammar_rules.append({
            "marker_ids": marker_comp,
            "singular_tokens": [],
            "plural_tokens": [],
            "subject_override": comp_map,
            "trigger_tokens": trigger_comp,
            "trigger_sequences": trigger_comp_seq,
            "subject_offset": 1,
        })

    if marker_super and super_map:
        grammar_rules.append({
            "marker_ids": marker_super,
            "singular_tokens": [],
            "plural_tokens": [],
            "subject_override": super_map,
            "trigger_tokens": trigger_super,
            "trigger_sequences": trigger_super_seq,
            "subject_offset": 1,
        })

    if marker_prep and prep_map:
        grammar_rules.append({
            "marker_ids": marker_prep,
            "singular_tokens": [],
            "plural_tokens": [],
            "subject_override": prep_map,
            "trigger_tokens": trigger_prep,
            "trigger_sequences": trigger_prep_seq,
            "subject_offset": 1,
        })

    if marker_pastv and pastv_map:
        grammar_rules.append({
            "marker_ids": marker_pastv,
            "singular_tokens": [],
            "plural_tokens": [],
            "subject_override": pastv_map,
            "trigger_tokens": trigger_pastv,
            "trigger_sequences": trigger_pastv_seq,
            "subject_offset": 1,
        })

    if marker_obj and pronoun_obj:
        grammar_rules.append({
            "marker_ids": marker_obj,
            "singular_tokens": [],
            "plural_tokens": [],
            "subject_override": pronoun_obj,
            "trigger_tokens": trigger_obj,
            "trigger_sequences": trigger_obj_seq,
            "subject_offset": 1,
        })

    if marker_poss and pronoun_poss:
        grammar_rules.append({
            "marker_ids": marker_poss,
            "singular_tokens": [],
            "plural_tokens": [],
            "subject_override": pronoun_poss,
            "trigger_tokens": trigger_poss,
            "trigger_sequences": trigger_poss_seq,
            "subject_offset": 1,
        })

    if args.dim % args.num_heads != 0:
        raise ValueError("dim must be divisible by num_heads.")

    model_config = {
        "vocab_size": tokenizer.vocab_size,
        "max_seq_len": args.max_len,
        "dim": args.dim,
        "num_layers": args.num_layers,
        "num_heads": args.num_heads,
        "dynamic": False,
        "mlp_type": "standard",
        "use_standard_attention": True,
        "use_predictive": False,
        "use_symbolic": False,
        "use_causal": False,
        "deliberation_steps": args.deliberation_steps,
        "deliberation_gate_threshold": args.deliberation_gate_threshold,
        "deliberation_use_gate": args.deliberation_use_gate,
        "use_scratchpad": args.use_scratchpad,
        "scratchpad_detach": args.scratchpad_detach,
        "scratchpad_scale": args.scratchpad_scale,
        "use_carry_head": True,
        "carry_head_deterministic": True,
        "use_borrow_head": True,
        "borrow_head_deterministic": True,
        "use_mul_head": True,
        "reverse_add": False,
        "include_carry": False,
        "reverse_sub": False,
        "include_borrow": False,
        "reverse_mul": False,
        "digit_parse_mode": "last_run",
        "force_eos_after_math": False,
        "eos_token_id": tokenizer.im_end_id,
        "use_grammar_head": True,
        "grammar_force_last_inference": True,
        "grammar_prompt_suffix_tokens": grammar_prompt_suffix,
        "use_rule_head": True,
        "rule_arrow_token_ids": rule_arrow_tokens,
        "rule_sep_token_ids": rule_sep_tokens,
        "rule_force_last_inference": True,
        "rule_prompt_suffix_tokens": grammar_prompt_suffix,
    }

    if args.scratchpad_output_scale is not None:
        model_config["scratchpad_output_scale"] = args.scratchpad_output_scale

    if digit_token_ids is not None:
        model_config["digit_token_ids"] = digit_token_ids
    if digit_token_map is not None:
        model_config["digit_token_map"] = digit_token_map

    if operator_tokens["add"] is not None:
        model_config["add_token_id"] = operator_tokens["add"]
    if operator_tokens["sub"] is not None:
        model_config["sub_token_id"] = operator_tokens["sub"]
    if operator_tokens["mul"] is not None:
        model_config["mul_token_id"] = operator_tokens["mul"]
    if operator_tokens["eq"] is not None:
        model_config["eq_token_id"] = operator_tokens["eq"]
    if operator_tokens["comma"] is not None:
        model_config["comma_token_id"] = operator_tokens["comma"]

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        state = ckpt.get("model_state", ckpt)
        config = ckpt.get("config", {})
        model_config.update(config)
    else:
        state = None

    if args.deliberation_steps != 0:
        model_config["deliberation_steps"] = args.deliberation_steps
        model_config["deliberation_gate_threshold"] = args.deliberation_gate_threshold
        model_config["deliberation_use_gate"] = args.deliberation_use_gate
    elif not args.deliberation_use_gate:
        model_config["deliberation_use_gate"] = False
    if args.use_scratchpad:
        model_config["use_scratchpad"] = True
        model_config["scratchpad_detach"] = args.scratchpad_detach
        model_config["scratchpad_scale"] = args.scratchpad_scale
        if args.scratchpad_output_scale is not None:
            model_config["scratchpad_output_scale"] = args.scratchpad_output_scale

    if grammar_rules:
        model_config["grammar_rules"] = grammar_rules
    elif subj_map:
        model_config["grammar_subject_map"] = subj_map
    elif subj_singular or subj_plural:
        model_config["grammar_subject_singular_ids"] = subj_singular
        model_config["grammar_subject_plural_ids"] = subj_plural
    if subj_override:
        model_config["grammar_subject_override"] = subj_override
    model_config["use_grammar_head"] = True
    model_config["grammar_force_last_inference"] = True
    model_config["grammar_auto"] = True

    model = DendriticLLM(**model_config).to(device)
    if state is not None:
        if isinstance(state, dict) and "freqs_cis" in state:
            state = dict(state)
            state.pop("freqs_cis", None)
        model.load_state_dict(state, strict=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    def eval_loss() -> float:
        model.eval()
        total = 0.0
        count = 0
        with torch.no_grad():
            for _ in range(args.eval_batches):
                inputs, labels = build_batch(
                    eval_seqs,
                    eval_starts,
                    args.batch_size,
                    args.max_len,
                    tokenizer.pad_id,
                    tokenizer.im_start_id,
                    tokenizer.im_end_id,
                    assistant_prefix,
                    user_prefix,
                    system_prefix,
                    args.assistant_only,
                )
                inputs = inputs.to(device)
                labels = labels.to(device)
                if hasattr(model, "reset_state"):
                    model.reset_state()
                logits = model(inputs)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    labels.reshape(-1),
                    ignore_index=-100,
                )
                total += loss.item()
                count += 1
        model.train()
        return total / max(1, count)

    start = time.time()
    model.train()
    for step in range(1, args.steps + 1):
        inputs, labels = build_batch(
            train_seqs,
            train_starts,
            args.batch_size,
            args.max_len,
            tokenizer.pad_id,
            tokenizer.im_start_id,
            tokenizer.im_end_id,
            assistant_prefix,
            user_prefix,
            system_prefix,
            args.assistant_only,
        )
        inputs = inputs.to(device)
        labels = labels.to(device)
        if hasattr(model, "reset_state"):
            model.reset_state()
        logits = model(inputs)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1),
            ignore_index=-100,
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step == 1 or step % args.eval_every == 0:
            elapsed = time.time() - start
            eval_val = eval_loss()
            print(
                f"step {step:04d} loss={loss.item():.4f} "
                f"eval={eval_val:.4f} time={elapsed:.1f}s"
            )

    checkpoint = {
        "model_state": model.state_dict(),
        "config": model_config,
        "tokenizer": {
            "type": "cl100k",
        },
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, out_path)
    print(f"Saved checkpoint to {out_path}")


if __name__ == "__main__":
    main()
