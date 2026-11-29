from tokenizer import encode, decode

assert encode("Hi你\n") == [72, 105, 228, 189, 160, 10]
assert decode(encode("你好\nMini GPT 🐱")) == "你好\nMini GPT 🐱"
assert decode([228, 189]) == "\ufffd"