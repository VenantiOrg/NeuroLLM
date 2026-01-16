
import tiktoken

enc = tiktoken.get_encoding("gpt2")

prompts = [
    "Question: What is 2+2?\nAnswer:",
    "Question: What is 2+2?\nAnswer: ",
    "User: hi\nAssistant:",
    "User: hi\nAssistant: "
]

print(f"Vocab size: {enc.n_vocab}")
for p in prompts:
    tokens = enc.encode(p)
    print(f"'{p}' -> {tokens} (last: {tokens[-1]})")

print("\nSpecific checks:")
print(f"'Answer:' -> {enc.encode('Answer:')}")
print(f"'Answer: ' -> {enc.encode('Answer: ')}")
print(f"':' -> {enc.encode(':')}")
print(f"' ' -> {enc.encode(' ')}")
print(f"': ' -> {enc.encode(': ')}")
