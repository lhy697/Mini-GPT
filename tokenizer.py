def encode(text: str) -> list[int]:
    # 把字符串编码成 UTF-8 字节，每个字节的整数值就是一个 token ID。
    utf8_bytes = text.encode("utf-8")
    return list(utf8_bytes)


def decode(token_ids: list[int]) -> str:
    # 把 token ID 还原成字节，再按 UTF-8 解码。
    utf8_bytes = bytes(token_ids)
    return utf8_bytes.decode("utf-8", errors="replace")