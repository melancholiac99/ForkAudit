import io
import numpy as np
from archive_io import put, get


def main():
    rng = np.random.default_rng(42)
    stream = io.BytesIO()
    arrays = [rng.integers(0, 1 << 32, n, dtype=np.uint32) for n in (1, 31, 4097)]
    for a in arrays:
        put(stream, a)
    stream.seek(0)
    for a in arrays:
        np.testing.assert_array_equal(get(stream), a)
    assert stream.read() == b""


if __name__ == "__main__":
    main()
