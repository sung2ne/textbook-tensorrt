def compute_scale_minmax(tensor):
    return tensor.abs().max() / 127.0
