"""
flops_utils.py 
"""

import torch
import torch.nn as nn


def get_model_complexity_info(model, input_res, as_strings=True,
                              print_per_layer_stat=True, verbose=False):
    
    
    def _conv_macs(module, inp, out):
        o = out if not isinstance(out, tuple) else out[0]
        N, C_out, H_out, W_out = o.shape
        kH, kW = module.kernel_size if hasattr(module.kernel_size, '__len__') \
                 else (module.kernel_size, module.kernel_size)
        C_in   = inp[0].shape[1]
        groups = module.groups
        macs   = N * C_out * H_out * W_out * (C_in // groups) * kH * kW
        if module.bias is not None:
            macs += N * C_out * H_out * W_out
        module.__macs__ = int(macs)

    def _linear_macs(module, inp, out):
        o    = out[0] if isinstance(out, tuple) else out
        macs = int(o.numel() * module.in_features)
        if module.bias is not None:
            macs += int(o.numel())
        module.__macs__ = macs

    def _bn_macs(module, inp, out):
        module.__macs__ = int(inp[0].numel())

    def _pool_macs(module, inp, out):
        o = out[0] if isinstance(out, tuple) else out
        module.__macs__ = int(o.numel())

    _HANDLERS = {
        nn.Conv2d:            _conv_macs,
        nn.ConvTranspose2d:   _conv_macs,
        nn.Linear:            _linear_macs,
        nn.BatchNorm2d:       _bn_macs,
        nn.BatchNorm1d:       _bn_macs,
        nn.AvgPool2d:         _pool_macs,
        nn.AdaptiveAvgPool2d: _pool_macs,
        nn.MaxPool2d:         _pool_macs,
    }

    hooks = []

    def _register(m):
        for cls, fn in _HANDLERS.items():
            if isinstance(m, cls):
                hooks.append(m.register_forward_hook(fn))
                break

    training = model.training
    model.eval()
    model.apply(_register)

    device = next(model.parameters()).device
    dummy  = torch.zeros(1, *input_res, device=device)
    with torch.no_grad():
        try:
            model(dummy)
        except Exception:
            pass  

    for h in hooks:
        h.remove()

    macs   = sum(getattr(m, '__macs__', 0) for m in model.modules())
    params = sum(p.numel() for p in model.parameters())

    
    for m in model.modules():
        if hasattr(m, '__macs__'):
            del m.__macs__

    if print_per_layer_stat:
        
        model.apply(_register)
        hooks2 = []
        for cls_type, fn in _HANDLERS.items():
            for m in model.modules():
                if isinstance(m, cls_type):
                    hooks2.append(m.register_forward_hook(fn))
        with torch.no_grad():
            try:
                model(dummy)
            except Exception:
                pass
        for h in hooks2:
            h.remove()

        print(f"{'Layer':<50} {'MACs':>14} {'Params':>10}")
        print('-' * 76)
        for name, m in model.named_modules():
            if hasattr(m, '__macs__'):
                p = sum(x.numel() for x in m.parameters(recurse=False))
                print(f"{name:<50} {m.__macs__:>14,} {p:>10,}")
                del m.__macs__

    if training:
        model.train()

    if as_strings:
        def _fmt(n):
            for unit, div in [('GMac', 1e9), ('MMac', 1e6), ('KMac', 1e3)]:
                if n >= div:
                    return f'{n/div:.2f} {unit}'
            return f'{n} Mac'

        def _fmt_p(n):
            for unit, div in [('M', 1e6), ('k', 1e3)]:
                if n >= div:
                    return f'{n/div:.2f} {unit}'
            return str(n)

        return _fmt(macs), _fmt_p(params)

    return macs, params


def compute_gflops(model, input_res=(3, 300, 300)):
    
    macs, params = get_model_complexity_info(
        model, input_res, as_strings=False,
        print_per_layer_stat=False, verbose=False
    )
    return macs / 1e9
