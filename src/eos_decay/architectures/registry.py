"""
The architecture registry: name -> builder, name -> PRESETS, and resolve_model.
Each architecture is its own module here (structural kwargs in, a fresh nn.Module
in `dtype` out); tasks.build_bundle looks networks up through this file.

    mlp  fully-connected; defaults are EOS-main's MLP (200-200, swish, zero biases)
    cnn  conv blocks + FC layers; defaults are EOS-main's CNN (32-32, swish, avg pool)
    vit  central flows' SimpleViT
    lstm         LSTM language model (cell written out, double-differentiable)
    transformer  causal minGPT-style transformer for token sequences
    deep_linear  product of bias-free linear layers, small Gaussian init

Each module also defines PRESETS, the named networks the experiments use, so a
config names its network instead of spelling it out:

    {"arch": "cnn", "preset": "cifar"}                    # cnn.PRESETS["cifar"]
    {"arch": "mlp", "preset": "cifar_gelu", "widths": [100, 100]}   # a preset, overridden

A new architecture is one module plus an entry in ARCHITECTURES and PRESETS below.
"""

from eos_decay.architectures import cnn, deep_linear, lstm, mlp, transformer, vit

ARCHITECTURES = {"mlp": mlp.mlp, "cnn": cnn.CNN, "vit": vit.ViT, "lstm": lstm.LSTM,
                 "transformer": transformer.Transformer, "deep_linear": deep_linear.deep_linear}
PRESETS = {"mlp": mlp.PRESETS, "cnn": cnn.PRESETS, "vit": vit.PRESETS, "lstm": lstm.PRESETS,
           "transformer": transformer.PRESETS, "deep_linear": deep_linear.PRESETS}


def resolve_model(block):
    """A config's model block -> (arch, constructor kwargs): the named preset (if
    any), overridden by the block's other keys. Lists become tuples."""
    block = dict(block)
    arch, preset = block.pop("arch"), block.pop("preset", None)
    kwargs = {**(PRESETS[arch][preset] if preset else {}), **block}
    return arch, {k: tuple(v) if isinstance(v, list) else v for k, v in kwargs.items()}
