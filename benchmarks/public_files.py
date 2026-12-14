"""Read bounded files from public benchmark sources."""
from urllib.request import urlopen


def read_public_file(url: str, byte_limit: int) -> bytes:
    with urlopen(url, timeout=60) as response:
        data = response.read(byte_limit + 1)
    if len(data) > byte_limit:
        raise ValueError(f"{url}: file exceeded {byte_limit:,} bytes")
    return data
