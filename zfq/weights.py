"""Loading weights: Hugging Face safetensors, and the linear weights out of GGUF files."""

import json
import os
import struct

import numpy as np


GGUF_NAMES = {
    "q_proj": "attn_q",
    "k_proj": "attn_k",
    "v_proj": "attn_v",
    "o_proj": "attn_output",
    "gate_proj": "ffn_gate",
    "up_proj": "ffn_up",
    "down_proj": "ffn_down",
}


def load_hf(model_dir):
    """Read every tensor in a Hugging Face model folder as float32 numpy, plus config.json."""
    tensors = {}
    for filename in [f for f in os.listdir(model_dir) if f.endswith(".safetensors")]:
        path = os.path.join(model_dir, filename)
        with open(path, "rb") as f:
            header_size = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(header_size))
        data = np.memmap(path, np.uint8, "r", 8 + header_size)

        for name, info in header.items():
            if name == "__metadata__":
                continue
            start, end = info["data_offsets"]
            raw = data[start:end]
            if info["dtype"] == "BF16":
                tensors[name] = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(info["shape"])
            elif info["dtype"] == "F32":
                tensors[name] = np.array(raw.view(np.float32).reshape(info["shape"]))
            else:
                tensors[name] = raw.view(np.float16).astype(np.float32).reshape(info["shape"])

    with open(os.path.join(model_dir, "config.json")) as f:
        config = json.load(f)
    config.setdefault("head_dim", config["hidden_size"] // config["num_attention_heads"])
    return tensors, config


def gguf_tensor_name(hf_name):
    parts = hf_name.split(".")
    layer, linear = parts[2], parts[-2]
    return f"blk.{layer}.{GGUF_NAMES[linear]}.weight"


def gguf_linear_weights(path, names, shapes):
    """
    Dequantize the linear weights of a GGUF file with the gguf Python package.
    Returns (weights, bits) where bits is what those tensors take in the file.
    For ik_llama.cpp types the gguf package can't read, first convert the file to F32
    with ik's llama-quantize and pass that here (then take the bits from gguf_tensor_bytes).
    """
    import gguf
    from gguf.quants import dequantize

    reader = gguf.GGUFReader(path)
    by_name = {t.name: t for t in reader.tensors}
    weights, bits = {}, 0
    for name in names:
        tensor = by_name[gguf_tensor_name(name)]
        block_size, type_size = gguf.GGML_QUANT_SIZES[tensor.tensor_type]
        weights[name] = dequantize(tensor.data, tensor.tensor_type).reshape(shapes[name]).astype(np.float32)
        bits += int(np.prod(shapes[name])) * 8 * type_size / block_size
    return weights, bits


def gguf_tensor_bytes(path):
    """Bytes each tensor takes in a GGUF file, read straight from the header (works for any type)."""
    with open(path, "rb") as f:
        def read(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))

        def read_string():
            return f.read(read("Q")[0]).decode()

        value_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def skip_value(value_type):
            if value_type == 8:
                read_string()
            elif value_type == 9:
                element_type, count = read("IQ")
                for _ in range(count):
                    skip_value(element_type)
            else:
                f.read(value_sizes[value_type])

        assert f.read(4) == b"GGUF"
        _version, num_tensors, num_kv = read("IQQ")
        for _ in range(num_kv):
            read_string()
            skip_value(read("I")[0])

        offsets = []
        for _ in range(num_tensors):
            name = read_string()
            num_dims = read("I")[0]
            read("Q" * num_dims)
            _tensor_type, offset = read("IQ")
            offsets.append((offset, name))

        alignment = 32
        data_start = (f.tell() + alignment - 1) // alignment * alignment

    total = os.path.getsize(path)
    offsets.sort()
    sizes = {}
    for i, (offset, name) in enumerate(offsets):
        next_offset = offsets[i + 1][0] if i + 1 < len(offsets) else total - data_start
        sizes[name] = next_offset - offset
    return sizes


def gguf_linear_bits(path, names):
    sizes = gguf_tensor_bytes(path)
    return 8 * sum(sizes[gguf_tensor_name(name)] for name in names)
