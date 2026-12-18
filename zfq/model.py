"""
A small Qwen3 forward pass in jax, using the Hugging Face weight names.

We use the same forward pass for every method we compare. Only the linear weights
change, so any difference in the scores comes from the quantizer and nothing else.
"""

import jax
import jax.numpy as jnp
import numpy as np


LINEAR_NAMES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def weight_name(layer, linear):
    block = "self_attn." if linear[0] in "qkvo" else "mlp."
    return f"model.layers.{layer}." + block + linear + ".weight"


def all_linear_names(config):
    return [weight_name(layer, linear) for layer in range(config["num_hidden_layers"]) for linear in LINEAR_NAMES]


def rms_norm(x, weight, eps):
    return x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + eps) * weight


def apply_rope(x, theta):
    """Rotary position embedding, neox layout. x is (batch, tokens, heads, head_dim)."""
    num_tokens, head_dim = x.shape[1], x.shape[-1]
    half = head_dim // 2
    angles = jnp.arange(num_tokens)[:, None] * theta ** (-2 * jnp.arange(half) / head_dim)
    cos, sin = jnp.cos(angles)[None, :, None], jnp.sin(angles)[None, :, None]
    first, second = x[..., :half], x[..., half:]
    return jnp.concatenate([first * cos - second * sin, first * sin + second * cos], -1)


def forward(params, config, tokens, capture_inputs=False):
    """
    tokens: (batch, tokens) int array.
    Returns (logits, inputs) where inputs maps each linear's name to the activations
    that went into it (only filled when capture_inputs is True).
    """
    hidden = config["hidden_size"]
    num_layers = config["num_hidden_layers"]
    num_heads = config["num_attention_heads"]
    num_kv_heads = config["num_key_value_heads"]
    head_dim = config["head_dim"]
    eps = config["rms_norm_eps"]
    theta = config.get("rope_theta", 1e6)

    embedding = params["model.embed_tokens.weight"]
    x = embedding[tokens]
    batch, num_tokens = tokens.shape
    inputs = {}
    causal_mask = jnp.tril(jnp.ones((num_tokens, num_tokens), bool))

    def linear(activations, name):
        if capture_inputs:
            inputs[name] = activations
        return activations @ params[name].T

    for layer in range(num_layers):
        prefix = f"model.layers.{layer}."
        normed = rms_norm(x, params[prefix + "input_layernorm.weight"], eps)

        q = linear(normed, weight_name(layer, "q_proj")).reshape(batch, num_tokens, num_heads, head_dim)
        q = apply_rope(rms_norm(q, params[prefix + "self_attn.q_norm.weight"], eps), theta)
        k = linear(normed, weight_name(layer, "k_proj")).reshape(batch, num_tokens, num_kv_heads, head_dim)
        k = apply_rope(rms_norm(k, params[prefix + "self_attn.k_norm.weight"], eps), theta)
        v = linear(normed, weight_name(layer, "v_proj")).reshape(batch, num_tokens, num_kv_heads, head_dim)

        group_size = num_heads // num_kv_heads
        k = jnp.repeat(k, group_size, 2)
        v = jnp.repeat(v, group_size, 2)

        scores = jnp.einsum("bqhd,bkhd->bhqk", q, k) / np.sqrt(head_dim)
        scores = jnp.where(causal_mask, scores, -1e30)
        attention = jax.nn.softmax(scores, -1)
        attended = jnp.einsum("bhqk,bkhd->bqhd", attention, v).reshape(batch, num_tokens, num_heads * head_dim)
        x = x + linear(attended, weight_name(layer, "o_proj"))

        normed = rms_norm(x, params[prefix + "post_attention_layernorm.weight"], eps)
        gated = jax.nn.silu(linear(normed, weight_name(layer, "gate_proj"))) * linear(normed, weight_name(layer, "up_proj"))
        x = x + linear(gated, weight_name(layer, "down_proj"))

    x = rms_norm(x, params["model.norm.weight"], eps)
    return x @ embedding.T, inputs
