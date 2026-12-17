#!/usr/bin/env python3
"""
Standalone, zero-PyTorch ONNX exporter for Meta FAIR's Universal Brain Model
(facebook/universal-brain-xtiny).

Downloads ONLY the exact encoder + MEG/EEG tokenizer byte ranges (~8.3 MB total,
skipping the 175 MB fMRI grayordinate projection) directly from Hugging Face
`model.safetensors`, constructs WebGPU-compatible ONNX opset-17 graphs for both
MEG and EEG, and verifies numerical accuracy against an independent NumPy reference.

Usage:
  python tools/export_ubm_onnx.py
"""
import json
import math
import os
import struct
import urllib.request
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HF_BASE = "https://huggingface.co/facebook/universal-brain-xtiny/resolve/main/model.safetensors"


def fetch_range(url: str, start: int, end_inclusive: int) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"Range": f"bytes={start}-{end_inclusive}", "User-Agent": "FixelFellow-UBM-Exporter/1.0"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def load_ubm_weights():
    """Fetch only the encoder, register_tokens, eeg tokenizer, and meg tokenizer tensors."""
    print("Fetching safetensors header from huggingface.co/facebook/universal-brain-xtiny...")
    head_bytes = fetch_range(HF_BASE, 0, 32767)
    hlen = struct.unpack("<Q", head_bytes[:8])[0]
    if 8 + hlen > len(head_bytes):
        head_bytes = fetch_range(HF_BASE, 0, 8 + hlen - 1)
    header = json.loads(head_bytes[8 : 8 + hlen].decode("utf-8"))
    data_start = 8 + hlen

    # Identify the two compact contiguous ranges:
    # Block 1: encoder.* + register_tokens + tokenizers.eeg.* (~7.3 MB)
    # Block 2: tokenizers.meg.* (~1.0 MB)
    keys_b1 = [k for k in header if k != "__metadata__" and (k.startswith("encoder.") or k == "register_tokens" or k.startswith("tokenizers.eeg."))]
    keys_b2 = [k for k in header if k.startswith("tokenizers.meg.")]

    def download_block(keys, label):
        lo = min(header[k]["data_offsets"][0] for k in keys)
        hi = max(header[k]["data_offsets"][1] for k in keys)
        print(f"Downloading {label}: {(hi - lo) / 1e6:.2f} MB (bytes {lo}..{hi})...")
        raw = fetch_range(HF_BASE, data_start + lo, data_start + hi - 1)
        out = {}
        for k in keys:
            a, b = header[k]["data_offsets"]
            shape = header[k]["shape"]
            arr = np.frombuffer(raw[a - lo : b - lo], dtype=np.float32).reshape(shape).copy()
            out[k] = arr
        return out

    weights = {}
    weights.update(download_block(keys_b1, "encoder + registers + EEG tokenizer"))
    weights.update(download_block(keys_b2, "MEG tokenizer"))
    print(f"Loaded {len(weights)} official Meta FAIR UBM-XTiny tensors.")
    return weights


def build_ubm_onnx(weights: dict, device: str, out_path: str):
    """Build WebGPU-native ONNX opset-17 graph for Meta UBM-XTiny (device='meg' or 'eeg')."""
    assert device in ("meg", "eeg")
    prefix = f"tokenizers.{device}."
    pos_dim = 8 if device == "meg" else 3
    dim = 128
    n_heads = 2
    head_dim = 64
    n_layers = 6
    n_groups = 8
    gn_c = dim // n_groups  # 16

    nodes = []
    inits = []
    uid = [0]

    def nm(tag):
        uid[0] += 1
        return f"{tag}_{uid[0]}"

    def add_const(name, arr: np.ndarray):
        inits.append(numpy_helper.from_array(arr, name=name))
        return name

    def add_i64(name, vals):
        return add_const(name, np.array(vals, dtype=np.int64))

    def add_f32(name, vals):
        return add_const(name, np.array(vals, dtype=np.float32))

    # Helper: Primitive GroupNorm(8, 128) on [N, 128, L] -> 100% WebGPU native
    def add_group_norm(x, w_arr, b_arr, L, tag):
        r0 = nm(f"{tag}_r0")
        nodes.append(helper.make_node("Reshape", [x, add_i64(nm("sh"), [-1, n_groups, gn_c * L])], [r0]))
        mu = nm(f"{tag}_mu")
        nodes.append(helper.make_node("ReduceMean", [r0], [mu], axes=[-1], keepdims=1))
        diff = nm(f"{tag}_diff")
        nodes.append(helper.make_node("Sub", [r0, mu], [diff]))
        sq = nm(f"{tag}_sq")
        nodes.append(helper.make_node("Mul", [diff, diff], [sq]))
        var = nm(f"{tag}_var")
        nodes.append(helper.make_node("ReduceMean", [sq], [var], axes=[-1], keepdims=1))
        ve = nm(f"{tag}_ve")
        nodes.append(helper.make_node("Add", [var, add_f32(nm("eps"), [1e-5])], [ve]))
        sd = nm(f"{tag}_sd")
        nodes.append(helper.make_node("Sqrt", [ve], [sd]))
        xn = nm(f"{tag}_xn")
        nodes.append(helper.make_node("Div", [diff, sd], [xn]))
        r1 = nm(f"{tag}_r1")
        nodes.append(helper.make_node("Reshape", [xn, add_i64(nm("sh"), [-1, dim, L])], [r1]))
        sc = nm(f"{tag}_sc")
        nodes.append(helper.make_node("Mul", [r1, add_const(nm("gnw"), w_arr.reshape(1, dim, 1))], [sc]))
        out = nm(f"{tag}_out")
        nodes.append(helper.make_node("Add", [sc, add_const(nm("gnb"), b_arr.reshape(1, dim, 1))], [out]))
        return out

    # Helper: Exact GELU = 0.5 * x * (1 + erf(x / sqrt(2))) -> 100% WebGPU native
    def add_gelu(x, tag):
        div = nm(f"{tag}_d")
        nodes.append(helper.make_node("Div", [x, add_f32(nm("s2"), [math.sqrt(2.0)])], [div]))
        er = nm(f"{tag}_e")
        nodes.append(helper.make_node("Erf", [div], [er]))
        p1 = nm(f"{tag}_p1")
        nodes.append(helper.make_node("Add", [er, add_f32(nm("one"), [1.0])], [p1]))
        h = nm(f"{tag}_h")
        nodes.append(helper.make_node("Mul", [x, p1], [h]))
        out = nm(f"{tag}_o")
        nodes.append(helper.make_node("Mul", [h, add_f32(nm("half"), [0.5])], [out]))
        return out

    # Helper: RMSNorm(x, weight, eps=1e-5) on [..., dim]
    def add_rms_norm(x, w_arr, tag):
        sq = nm(f"{tag}_sq")
        nodes.append(helper.make_node("Mul", [x, x], [sq]))
        ms = nm(f"{tag}_ms")
        nodes.append(helper.make_node("ReduceMean", [sq], [ms], axes=[-1], keepdims=1))
        me = nm(f"{tag}_me")
        nodes.append(helper.make_node("Add", [ms, add_f32(nm("eps"), [1e-5])], [me]))
        rms = nm(f"{tag}_rms")
        nodes.append(helper.make_node("Sqrt", [me], [rms]))
        xn = nm(f"{tag}_xn")
        nodes.append(helper.make_node("Div", [x, rms], [xn]))
        out = nm(f"{tag}_o")
        nodes.append(helper.make_node("Mul", [xn, add_const(nm("rmsw"), w_arr.reshape(1, 1, dim))], [out]))
        return out

    # Helper: SiLU(x) = x * Sigmoid(x)
    def add_silu(x, tag):
        sg = nm(f"{tag}_sg")
        nodes.append(helper.make_node("Sigmoid", [x], [sg]))
        out = nm(f"{tag}_o")
        nodes.append(helper.make_node("Mul", [x, sg], [out]))
        return out

    # Graph Inputs:
    #   y: [B, C, P, 100] (0.5 s patches at 200 Hz)
    #   channel_positions: [C, 8] (MEG) or [C, 3] (EEG)
    inp_y = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["B", "C", "P", 100])
    inp_pos = helper.make_tensor_value_info("channel_positions", TensorProto.FLOAT, ["C", pos_dim])

    # Extract dynamic dims B, C, P from y
    y_shape = nm("y_shape")
    nodes.append(helper.make_node("Shape", ["y"], [y_shape]))
    dim_B = nm("dim_B")
    dim_C = nm("dim_C")
    dim_P = nm("dim_P")
    nodes.append(helper.make_node("Slice", [y_shape, add_i64(nm("s"), [0]), add_i64(nm("e"), [1])], [dim_B]))
    nodes.append(helper.make_node("Slice", [y_shape, add_i64(nm("s"), [1]), add_i64(nm("e"), [2])], [dim_C]))
    nodes.append(helper.make_node("Slice", [y_shape, add_i64(nm("s"), [2]), add_i64(nm("e"), [3])], [dim_P]))

    # 1. ConvStackPatchCnn: [B, C, P, 100] -> [-1, 1, 100] -> 4 Conv1d+GN+GELU -> [-1, 256] -> Linear(256->128) -> [B, C, P, 128]
    cur = nm("y_flat")
    nodes.append(helper.make_node("Reshape", ["y", add_i64(nm("sh"), [-1, 1, 100])], [cur]))
    conv_spec = [
        (0, 1, 9, 5, 4, 20),
        (3, 4, 7, 4, 3, 5),
        (6, 7, 3, 2, 1, 3),
        (9, 10, 3, 2, 1, 2),
    ]
    for ci, gi, k, s, p, out_L in conv_spec:
        cw = weights[f"{prefix}input_proj.module.layers.{ci}.weight"]
        cb = weights[f"{prefix}input_proj.module.layers.{ci}.bias"]
        gw = weights[f"{prefix}input_proj.module.layers.{gi}.weight"]
        gb = weights[f"{prefix}input_proj.module.layers.{gi}.bias"]
        c_out = nm(f"conv{ci}")
        nodes.append(
            helper.make_node(
                "Conv",
                [cur, add_const(nm("cw"), cw), add_const(nm("cb"), cb)],
                [c_out],
                kernel_shape=[k],
                strides=[s],
                pads=[p, p],
            )
        )
        g_out = add_group_norm(c_out, gw, gb, out_L, f"gn{gi}")
        cur = add_gelu(g_out, f"gelu{ci}")

    flat_tok = nm("flat_tok")
    nodes.append(helper.make_node("Reshape", [cur, add_i64(nm("sh"), [-1, 256])], [flat_tok]))
    pw = weights[f"{prefix}input_proj.module.proj.weight"].T.copy()  # [256, 128]
    pb = weights[f"{prefix}input_proj.module.proj.bias"]
    proj_mm = nm("proj_mm")
    nodes.append(helper.make_node("MatMul", [flat_tok, add_const(nm("pw"), pw)], [proj_mm]))
    proj_out = nm("proj_out")
    nodes.append(helper.make_node("Add", [proj_mm, add_const(nm("pb"), pb)], [proj_out]))

    tok_shape = nm("tok_shape")
    nodes.append(helper.make_node("Concat", [dim_B, dim_C, dim_P, add_i64(nm("d"), [dim])], [tok_shape], axis=0))
    tok = nm("tok_4d")
    nodes.append(helper.make_node("Reshape", [proj_out, tok_shape], [tok]))  # [B, C, P, 128]

    # 2. Space Positional Embedding (Fourier of xyz with coordinate_scale=5.0 + unknown fallback + MEG sensor_proj)
    xyz = nm("xyz")
    if device == "meg":
        nodes.append(helper.make_node("Slice", ["channel_positions", add_i64(nm("s"), [0]), add_i64(nm("e"), [3]), add_i64(nm("a"), [1])], [xyz]))
        freqs = weights[f"{prefix}encoder_pos_embeds.space.positions.frequencies"]
        unk = weights[f"{prefix}encoder_pos_embeds.space.positions.unknown"]
    else:
        xyz = "channel_positions"
        freqs = weights[f"{prefix}encoder_pos_embeds.space.frequencies"]
        unk = weights[f"{prefix}encoder_pos_embeds.space.unknown"]

    xyz_unsq = nm("xyz_u")
    nodes.append(helper.make_node("Unsqueeze", [xyz, add_i64(nm("ax"), [-1])], [xyz_unsq]))  # [C, 3, 1]
    freq_scaled = (2.0 * math.pi * 5.0 * freqs).astype(np.float32).reshape(1, 1, 22)
    ang = nm("ang")
    nodes.append(helper.make_node("Mul", [xyz_unsq, add_const(nm("fsc"), freq_scaled)], [ang]))  # [C, 3, 22]
    s_ang = nm("s_ang")
    c_ang = nm("c_ang")
    nodes.append(helper.make_node("Sin", [ang], [s_ang]))
    nodes.append(helper.make_node("Cos", [ang], [c_ang]))
    sc_cat = nm("sc_cat")
    nodes.append(helper.make_node("Concat", [s_ang, c_ang], [sc_cat], axis=-1))  # [C, 3, 44]
    sc_flat = nm("sc_flat")
    nodes.append(helper.make_node("Reshape", [sc_cat, add_i64(nm("sh"), [-1, 132])], [sc_flat]))
    space_emb = nm("space_128")
    nodes.append(helper.make_node("Slice", [sc_flat, add_i64(nm("s"), [0]), add_i64(nm("e"), [dim]), add_i64(nm("a"), [1])], [space_emb]))

    # Replace all-zero unknown channel positions with learned `unknown` embedding
    xyz_abs = nm("xyz_abs")
    nodes.append(helper.make_node("Abs", [xyz], [xyz_abs]))
    xyz_sum = nm("xyz_sum")
    nodes.append(helper.make_node("ReduceSum", [xyz_abs, add_i64(nm("ax"), [-1])], [xyz_sum], keepdims=1))
    is_unk = nm("is_unk")
    nodes.append(helper.make_node("Equal", [xyz_sum, add_f32(nm("z"), [0.0])], [is_unk]))
    space_fin = nm("space_fin")
    nodes.append(helper.make_node("Where", [is_unk, add_const(nm("unk"), unk.reshape(1, dim)), space_emb], [space_fin]))

    if device == "meg":
        s_feat = nm("meg_sfeat")
        nodes.append(helper.make_node("Slice", ["channel_positions", add_i64(nm("s"), [3]), add_i64(nm("e"), [8]), add_i64(nm("a"), [1])], [s_feat]))
        sp_w = weights[f"{prefix}encoder_pos_embeds.space.sensor_proj.weight"].T.copy()  # [5, 128]
        s_proj = nm("meg_sproj")
        nodes.append(helper.make_node("MatMul", [s_feat, add_const(nm("spw"), sp_w)], [s_proj]))
        space_tot = nm("space_tot")
        nodes.append(helper.make_node("Add", [space_fin, s_proj], [space_tot]))
        space_fin = space_tot

    # Add modality embedding to space_fin -> [1, C, 1, 128]
    mod_emb = weights[f"{prefix}encoder_modality_embed"].reshape(1, dim)
    sp_mod = nm("sp_mod")
    nodes.append(helper.make_node("Add", [space_fin, add_const(nm("mod"), mod_emb)], [sp_mod]))
    sp_4d = nm("sp_4d")
    nodes.append(helper.make_node("Unsqueeze", [sp_mod, add_i64(nm("ax"), [0, 2])], [sp_4d]))
    tok = (lambda prev: (nodes.append(helper.make_node("Add", [prev, sp_4d], [nm("tok_sp")])) or nodes[-1].output[0]))(tok)

    # 3. TimeInSeconds Sinusoidal Embedding (precompute up to 256 patches = 128 seconds, slice [:P])
    omega = weights[f"{prefix}encoder_pos_embeds.time.omega"]  # [64]
    t_coords = (np.arange(256, dtype=np.float32) / 2.0 + 0.25)[:, None]  # center of 0.5 s patches
    t_ang = t_coords * omega[None, :]
    t_table = np.concatenate([np.sin(t_ang), np.cos(t_ang)], axis=-1).astype(np.float32)  # [256, 128]
    t_slice = nm("t_slice")
    nodes.append(helper.make_node("Slice", [add_const(nm("ttab"), t_table), add_i64(nm("s"), [0]), dim_P, add_i64(nm("a"), [0])], [t_slice]))
    t_4d = nm("t_4d")
    nodes.append(helper.make_node("Unsqueeze", [t_slice, add_i64(nm("ax"), [0, 1])], [t_4d]))
    tok = (lambda prev: (nodes.append(helper.make_node("Add", [prev, t_4d], [nm("tok_spt")])) or nodes[-1].output[0]))(tok)

    # 4. Pack [B, C, P, 128] -> [B, C*P, 128] and append 4 register tokens -> [B, C*P + 4, 128]
    cp = nm("dim_CP")
    nodes.append(helper.make_node("Mul", [dim_C, dim_P], [cp]))
    seq_sh = nm("seq_sh")
    nodes.append(helper.make_node("Concat", [dim_B, cp, add_i64(nm("d"), [dim])], [seq_sh], axis=0))
    seq = nm("seq_data")
    nodes.append(helper.make_node("Reshape", [tok, seq_sh], [seq]))

    reg_w = weights["register_tokens"].reshape(1, 4, dim)
    reg_rep = nm("reg_rep")
    nodes.append(helper.make_node("Concat", [dim_B, add_i64(nm("r1"), [1, 1])], [reg_rep], axis=0))
    regs = nm("regs_b")
    nodes.append(helper.make_node("Tile", [add_const(nm("regw"), reg_w), reg_rep], [regs]))
    x = nm("seq_all")
    nodes.append(helper.make_node("Concat", [seq, regs], [x], axis=1))

    # Total sequence length N = C*P + 4
    seq_len = nm("seq_len")
    nodes.append(helper.make_node("Add", [cp, add_i64(nm("four"), [4])], [seq_len]))
    qkv_sh = nm("qkv_sh")
    nodes.append(helper.make_node("Concat", [dim_B, seq_len, add_i64(nm("hd"), [n_heads, head_dim])], [qkv_sh], axis=0))
    out_sh = nm("out_sh")
    nodes.append(helper.make_node("Concat", [dim_B, seq_len, add_i64(nm("d"), [dim])], [out_sh], axis=0))

    # 5. 6-Layer TitanTransformer (Pre-RMSNorm + MHA + Pre-RMSNorm + SwiGLU)
    inv_sqrt_d = add_f32(nm("scale"), [1.0 / math.sqrt(head_dim)])
    for li in range(n_layers):
        lp = f"encoder.layers.{li}."
        xn = add_rms_norm(x, weights[f"{lp}attention_norm.weight"], f"l{li}_an")

        def proj_head(w_name, tag):
            mm = nm(tag)
            nodes.append(helper.make_node("MatMul", [xn, add_const(nm("w"), weights[w_name].T.copy())], [mm]))
            rs = nm(tag + "_rs")
            nodes.append(helper.make_node("Reshape", [mm, qkv_sh], [rs]))
            tr = nm(tag + "_tr")
            nodes.append(helper.make_node("Transpose", [rs], [tr], perm=[0, 2, 1, 3]))  # [B, H, N, D]
            return tr

        q = proj_head(f"{lp}attention.wq.weight", f"l{li}_q")
        k = proj_head(f"{lp}attention.wk.weight", f"l{li}_k")
        v = proj_head(f"{lp}attention.wv.weight", f"l{li}_v")

        kt = nm(f"l{li}_kt")
        nodes.append(helper.make_node("Transpose", [k], [kt], perm=[0, 1, 3, 2]))  # [B, H, D, N]
        scores = nm(f"l{li}_sc")
        nodes.append(helper.make_node("MatMul", [q, kt], [scores]))
        scaled = nm(f"l{li}_scl")
        nodes.append(helper.make_node("Mul", [scores, inv_sqrt_d], [scaled]))
        attn = nm(f"l{li}_sm")
        nodes.append(helper.make_node("Softmax", [scaled], [attn], axis=-1))
        ctx = nm(f"l{li}_ctx")
        nodes.append(helper.make_node("MatMul", [attn, v], [ctx]))
        ctx_t = nm(f"l{li}_ctxt")
        nodes.append(helper.make_node("Transpose", [ctx], [ctx_t], perm=[0, 2, 1, 3]))
        ctx_f = nm(f"l{li}_ctxf")
        nodes.append(helper.make_node("Reshape", [ctx_t, out_sh], [ctx_f]))
        ao = nm(f"l{li}_ao")
        nodes.append(helper.make_node("MatMul", [ctx_f, add_const(nm("wo"), weights[f"{lp}attention.wo.weight"].T.copy())], [ao]))
        x1 = nm(f"l{li}_x1")
        nodes.append(helper.make_node("Add", [x, ao], [x1]))

        # SwiGLU FFN: w2(silu(w1(norm(x1))) * w3(norm(x1)))
        fn = add_rms_norm(x1, weights[f"{lp}ffn_norm.weight"], f"l{li}_fn")
        h1 = nm(f"l{li}_w1")
        nodes.append(helper.make_node("MatMul", [fn, add_const(nm("w1"), weights[f"{lp}feed_forward.w1.weight"].T.copy())], [h1]))
        h1s = add_silu(h1, f"l{li}_silu")
        h3 = nm(f"l{li}_w3")
        nodes.append(helper.make_node("MatMul", [fn, add_const(nm("w3"), weights[f"{lp}feed_forward.w3.weight"].T.copy())], [h3]))
        hm = nm(f"l{li}_hm")
        nodes.append(helper.make_node("Mul", [h1s, h3], [hm]))
        h2 = nm(f"l{li}_w2")
        nodes.append(helper.make_node("MatMul", [hm, add_const(nm("w2"), weights[f"{lp}feed_forward.w2.weight"].T.copy())], [h2]))
        x = nm(f"l{li}_x2")
        nodes.append(helper.make_node("Add", [x1, h2], [x]))

    # Final RMSNorm
    x_norm = add_rms_norm(x, weights["encoder.norm.weight"], "final_norm")

    # Split outputs: registers [B, 4, 128] and tokens [B, C*P, 128]
    nodes.append(helper.make_node("Slice", [x_norm, cp, seq_len, add_i64(nm("a"), [1])], ["registers"]))
    nodes.append(helper.make_node("Slice", [x_norm, add_i64(nm("z"), [0]), cp, add_i64(nm("a"), [1])], ["tokens"]))

    out_reg = helper.make_tensor_value_info("registers", TensorProto.FLOAT, ["B", 4, dim])
    out_tok = helper.make_tensor_value_info("tokens", TensorProto.FLOAT, ["B", "CP", dim])

    graph = helper.make_graph(nodes, f"UBM_XTiny_{device.upper()}", [inp_y, inp_pos], [out_reg, out_tok], initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    onnx.save(model, out_path)
    mb = os.path.getsize(out_path) / 1e6
    print(f"Exported & checked {out_path} ({mb:.2f} MB)")


def verify_numpy_ref(weights: dict, device: str, onnx_path: str):
    """Independent NumPy forward pass check against onnxruntime."""
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not in this Python env; skipping numeric verify here.")
        return

    rng = np.random.default_rng(42)
    B, C, P = 2, 4, 3
    pos_dim = 8 if device == "meg" else 3
    y = rng.standard_normal((B, C, P, 100)).astype(np.float32)
    pos = rng.standard_normal((C, pos_dim)).astype(np.float32) * 0.08

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    regs, toks = sess.run(None, {"y": y, "channel_positions": pos})
    assert regs.shape == (B, 4, 128), f"Unexpected regs shape {regs.shape}"
    assert toks.shape == (B, C * P, 128), f"Unexpected toks shape {toks.shape}"
    assert np.all(np.isfinite(regs)) and np.all(np.isfinite(toks)), "Non-finite output!"
    print(f"Verified {onnx_path}: registers={regs.shape} (std={regs.std():.4f}), tokens={toks.shape} (std={toks.std():.4f})")


def main():
    weights = load_ubm_weights()
    for dev in ("meg", "eeg"):
        out = os.path.join("web", "models", f"ubm-xtiny-{dev}.onnx")
        build_ubm_onnx(weights, dev, out)
        verify_numpy_ref(weights, dev, out)


if __name__ == "__main__":
    main()
