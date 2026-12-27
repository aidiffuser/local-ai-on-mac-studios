"""Several rows through one 8-bit matrix on the GPU, each with the bits it has alone: the launch of rows.metal, and a comparison.

    python3 rows_metal.py      holds every row against MLX's own product of that row alone (needs a Mac's GPU: some seconds, a few MB)

Needs numpy besides MLX. The kernel is MLX's own one for a single row (fp_qmv_fast) written out for several: see the NOTICE.
"""

import os

import mlx.core as mx
import numpy as np

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rows.metal")) as file:
    TEXT = file.read()
CUT = TEXT.index("    const uint o = ")  # in front of it: the three functions, for the header. From it on: the body
HEADER, BODY = TEXT[:CUT], TEXT[CUT:]


def rows_through(x, w, s, body=BODY, name="rows_through"):
    """x: bfloat16 [N, K]. w: uint8 [OUT, K], E4M3 codes. s: uint8 [OUT, K / 32], exponents of two. Gives bfloat16 [N, OUT].
    K: a multiple of 256 (in MLX 0.32.0 and older: of 512), OUT: of 8. There MLX takes the one-row kernel whose order this one copies."""
    rows, (outputs, inputs) = x.shape[0], w.shape
    kernel = mx.fast.metal_kernel(name=f"{name}_{rows}", input_names=["x", "w", "s"], output_names=["y"], header=HEADER, source=body)
    return kernel(
        inputs=[x, w, s],
        template=[("N", rows), ("K", inputs), ("OUT", outputs)],
        grid=(32 * outputs, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows, outputs)],
        output_dtypes=[mx.bfloat16],
    )[0]


def row_alone(x, w, s):
    """MLX's own product of one row, or of several at once."""
    return mx.quantized_matmul(x, w.view(mx.uint32), scales=s, transpose=True, group_size=32, bits=8, mode="mxfp8")


def made_up(rows, outputs, inputs, seed, takes_back):
    """Rows and a matrix. ``takes_back``: the second half of the inputs takes back what the first half gave, in other places. Only the
    rounding errors of the additions are left then, and any other order of adding shows."""
    dice, half = np.random.default_rng(seed), inputs // 2
    w = dice.integers(0, 256, (outputs, inputs)).astype(np.uint8)
    w[(w & 127) == 127] -= 1  # (127 and 255 are no numbers)
    s = dice.integers(115, 128, (outputs, inputs // 32)).astype(np.uint8)
    x = dice.standard_normal((rows, inputs)) * 2.0 ** dice.integers(-8, 9, (rows, inputs))
    if takes_back:
        blocks = dice.permutation(half // 32)
        places = (32 * blocks[:, None] + np.arange(32)).reshape(-1)
        x[:, half:], w[:, half:], s[:, half // 32 :] = -x[:, places], w[:, places], s[:, blocks]
    return mx.array(x.astype(np.float32)).astype(mx.bfloat16), mx.array(w), mx.array(s)


def bits(a):
    mx.eval(a)
    return np.array(a.view(mx.uint16))


def compare(most=8, outputs=640, seeds=3):
    """[results compared, how many differ, how many differ if the blocks are added from the last one, in MLX's own product of all rows]"""
    other = BODY.replace("for (uint k = 8 * lane; k < K; k += 256)", "for (uint k = K - 256 + 8 * lane; k < K; k -= 256)")
    assert other != BODY
    compared = differ = planted = theirs = 0
    for inputs in (512, 2560, 5120):
        for takes_back in (False, True):
            for seed in range(seeds):
                x, w, s = made_up(most, outputs, inputs, seed, takes_back)
                alone = np.concatenate([bits(row_alone(x[n : n + 1], w, s)) for n in range(most)])
                for rows in range(1, most + 1):
                    compared += rows * outputs
                    differ += int((bits(rows_through(x[:rows], w, s)) != alone[:rows]).sum())
                planted += int((bits(rows_through(x, w, s, other, "from_the_last")) != alone).sum())
                theirs += int((bits(row_alone(x, w, s)) != alone).sum())
    return compared, differ, planted, theirs, 6 * seeds * most * outputs


if __name__ == "__main__":
    compared, differ, planted, theirs, whole = compare()
    print(f"MLX {mx.__version__}")
    print(f"  {compared:,} results of 1 to 8 rows, {differ:,} differ from the same row alone (it must be 0)")
    print(f"  the same kernel adding its blocks from the last one: {planted:,} of {whole:,} differ (it must be many, or this test sees nothing)")
    print(f"  MLX's own product of all 8 rows at once: {theirs:,} of {whole:,} differ from its rows alone")
