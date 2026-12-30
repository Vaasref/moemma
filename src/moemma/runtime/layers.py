"""Discover expert layers and snapshot their replaceable callbacks."""


def expert_layers(model):
    from exllamav3.modules.block_sparse_mlp import BlockSparseMLP

    layers = []
    for layer in model:
        if isinstance(layer, BlockSparseMLP):
            layers.append(layer)
    return layers


def snapshot_layers(layers):
    saved = []
    for layer in layers:
        saved.append((layer.routing_fn, layer.cpu_split_submit, layer.cpu_split_combine, layer.bc))
    return saved


def restore_layers(layers, saved):
    for layer, hooks in zip(layers, saved, strict=True):
        layer.routing_fn, layer.cpu_split_submit, layer.cpu_split_combine, layer.bc = hooks
