# Copyright (C) 2026 CERN for the benefit of the ATLAS collaboration
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Quantization-aware training (QAT) and PDP pruning of edge classifiers with PQuantML.

Enabled by a ``quantization:`` and/or a ``pdp:`` block in the stage config::

    quantization:
      weight_bits: 8
      data_bits: 8
      bias_bits: 16
      quantize_nonlinear: false
      calibration_events: 20
      validate_before_fit: true
      eval_bits: epoch_max        # epoch_max | last_batch
      data_ranges: dynamic        # dynamic | fixed
      range_method: absmax        # absmax | percentile | mse
      range_percentile: 99.99
      range_samples: 65536
      round_mode: RND             # RND | RND_CONV
      recalibrate_each_epoch: false
      lean_fake_quant: false
      layer_overrides:
        "edge_encoder.0": {quantize_input: false}

    pdp:
      sparsity: 0.5
      pretraining_epochs: 0
      pruning_epochs: 4
      epsilon: null               # default: 1 / pruning_epochs
      temperature: 1.0e-5
      structured: false
      fp32_reference: false
      layer_overrides:
        "edge_encoder.0": {prune: false}
"""

import copy
import fnmatch
import json
import logging
import os

import torch
import yaml
from pytorch_lightning.callbacks import Callback
from pytorch_lightning.loggers import CSVLogger

os.environ.setdefault("KERAS_BACKEND", "torch")

DEFAULTS = {
    "weight_bits": 8,
    "data_bits": 8,
    "bias_bits": 16,
    "quantize_nonlinear": False,
    "calibration_events": 20,
    "validate_before_fit": True,
    "eval_bits": "epoch_max",
    "data_ranges": "dynamic",
    "range_method": "absmax",
    "range_percentile": 99.99,
    "range_samples": 65536,
    "round_mode": "RND",
    "recalibrate_each_epoch": False,
    "lean_fake_quant": False,
    "layer_overrides": {},
}


PDP_DEFAULTS = {
    "sparsity": 0.5,
    "epsilon": None,
    "temperature": 1.0e-5,
    "structured": False,
    "pretraining_epochs": 0,
    "pruning_epochs": 4,
    "pruning_first": True,
    "fp32_reference": False,
    "layer_overrides": {},
}


def _qcfg(config):
    q = config.get("quantization")
    if not q:
        return None
    out = copy.deepcopy(DEFAULTS)
    out.update(q)
    return out


def _pcfg(config):
    p = config.get("pdp")
    if not p:
        return None
    out = copy.deepcopy(PDP_DEFAULTS)
    out.update(p)
    if out["epsilon"] is None:
        out["epsilon"] = 1.0 / max(1, int(out["pruning_epochs"]))
    return out


def _pquant_config(q, p=None):
    import pquant

    path = os.path.join(os.path.dirname(pquant.__file__), "configs", "config_pdp.yaml")
    with open(path) as f:
        d = yaml.safe_load(f)
    d["pruning_parameters"]["enable_pruning"] = p is not None
    if p is not None:
        d["pruning_parameters"].update({"sparsity": float(p["sparsity"]), "epsilon": float(p["epsilon"]), "temperature": float(p["temperature"]), "structured_pruning": bool(p["structured"])})
        d["training_parameters"]["pruning_first"] = bool(p["pruning_first"])
    qp = d["quantization_parameters"]
    qp.update(
        {
            "enable_quantization": True,
            "use_high_granularity_quantization": False,
            "granularity": "per_channel",
            "dynamic_data_mode": "training",
            "quantize_input": True,
            "quantize_output": False,
            "default_weight_keep_negatives": 1.0,
            "default_weight_integer_bits": 0.0,
            "default_weight_fractional_bits": float(q["weight_bits"] - 1),
            "default_data_keep_negatives": 1.0,
            "default_data_integer_bits": 0.0,
            "default_data_fractional_bits": float(q["data_bits"] - 1),
            "overflow_mode_parameters": "SAT",
            "overflow_mode_data": "SAT",
            "round_mode": q["round_mode"],
        }
    )
    return pquant.load_from_dictionary(d)


def _prune_layer(name, p):
    if p is None:
        return False
    on = True
    for pattern, override in (p.get("layer_overrides") or {}).items():
        if fnmatch.fnmatchcase(name, pattern) and "prune" in override:
            on = bool(override["prune"])
    return on


def _layer_settings(name, q):
    s = {
        "quantize": True,
        "quantize_input": True,
        "weight_bits": q["weight_bits"],
        "data_bits": q["data_bits"],
        "bias_bits": q["bias_bits"],
    }
    for pattern, override in (q.get("layer_overrides") or {}).items():
        if fnmatch.fnmatchcase(name, pattern):
            s.update(override)
    return s


class _FloatLayerNorm(torch.nn.LayerNorm):
    """LayerNorm kept in float by PQuantML."""


class _FloatReLU(torch.nn.ReLU):
    """ReLU kept in float by PQuantML."""


def _protect_float_layers(module, q):
    """Keep LayerNorm/ReLU in float unless quantize_nonlinear."""
    for m in module.modules():
        for name, child in m.named_children():
            if child.__class__ is torch.nn.LayerNorm and (
                not q["quantize_nonlinear"] or not child.elementwise_affine
            ):
                child.__class__ = _FloatLayerNorm
            elif child.__class__ is torch.nn.ReLU and not q["quantize_nonlinear"]:
                child.__class__ = _FloatReLU


def is_quantized(module):
    from pquant.core.torch.layers import PQDense

    return any(isinstance(m, PQDense) for m in module.modules())


def _synthetic_batch(hparams, n_nodes=16, n_edges=48):
    from torch_geometric.data import Data

    g = Data(num_nodes=n_nodes)
    for f in hparams["node_features"]:
        g[f] = torch.randn(n_nodes)
    for f in hparams.get("edge_features") or []:
        g[f] = torch.randn(n_edges)
    g.edge_index = torch.randint(0, n_nodes, (2, n_edges))
    return g


def apply_quantization(stage_module, config):
    """Replace Linear/LayerNorm/ReLU with PQuantML layers."""
    import pquant
    from pquant.core.torch.activations import PQActivation
    from pquant.core.torch.layers import PQDense, PQLayerNorm

    q_user, p = _qcfg(config), _pcfg(config)
    if (q_user is None and p is None) or is_quantized(stage_module):
        return q_user
    q = q_user if q_user is not None else copy.deepcopy(DEFAULTS)
    device = next(stage_module.parameters()).device
    stage_module.cpu()
    _protect_float_layers(stage_module, q)
    pquant.add_compression_layers(stage_module, _pquant_config(q, p))

    for name, m in stage_module.named_modules():
        if isinstance(m, PQDense):
            s = _layer_settings(name, q)
            m.enable_pruning = _prune_layer(name, p)
            m.enable_quantization = bool(s["quantize"]) and q_user is not None
            m.quantize_input = bool(s["quantize_input"])
            m.k_weight, m.i_weight, m.f_weight = 1.0, 0.0, float(s["weight_bits"] - 1)
            m.k_input, m.i_input, m.f_input = 1.0, 0.0, float(s["data_bits"] - 1)
            m.k_bias, m.i_bias, m.f_bias = 1.0, 0.0, float(s["bias_bits"] - 1)
        elif isinstance(m, (PQActivation, PQLayerNorm)):
            on = q_user is not None and bool(q["quantize_nonlinear"]) and bool(_layer_settings(name, q)["quantize"])
            m.quantize_input = on
            m.quantize_output = False

    # build the quantizers with one forward pass
    was_training = stage_module.training
    stage_module.train()
    with torch.no_grad():
        stage_module(_synthetic_batch(stage_module.hparams))
    stage_module.train(was_training)
    stage_module.to(device)
    if q_user is not None and q.get("lean_fake_quant"):
        use_lean_fake_quant(stage_module)

    n_q = sum(isinstance(m, PQDense) and m.enable_quantization for m in stage_module.modules())
    n_all = sum(isinstance(m, PQDense) for m in stage_module.modules())
    logging.info(f"PQuantML: {n_q}/{n_all} Linear layers quantized ({q['weight_bits']}b W / {q['data_bits']}b A)")
    if p is not None:
        n_p = sum(isinstance(m, PQDense) and m.enable_pruning for m in stage_module.modules())
        logging.info(f"PQuantML: {n_p}/{n_all} Linear layers with PDP pruning (target sparsity {p['sparsity']}, {'structured' if p['structured'] else 'unstructured'})")
    return q_user


def _set_total_bits(qz, bits):
    with torch.no_grad():
        b = torch.full_like(qz.b.data, float(bits))
        if torch.equal(b, qz.b.data):
            return False
        i = torch.minimum(qz.i.data, b - qz.k.data)
        qz.b.data = b
        qz.set_quantization_bits(i, b - qz.k.data - i)
    return True


def apply_layer_bits(stage_module, q):
    """Set per-layer bits from ``layer_overrides`` on a model that is already quantized."""
    from pquant.core.torch.layers import PQDense

    changed = 0
    for name, m in stage_module.named_modules():
        if not isinstance(m, PQDense) or not m.built:
            continue
        s = _layer_settings(name, q)
        m.enable_quantization = bool(s["quantize"])
        m.quantize_input = bool(s["quantize_input"])
        if not m.enable_quantization:
            continue
        changed += _set_total_bits(m.weight_quantizer, s["weight_bits"])
        if m.quantize_input and getattr(m, "input_quantizer", None) is not None:
            changed += _set_total_bits(m.input_quantizer, s["data_bits"])
        if m._bias is not None and getattr(m, "bias_quantizer", None) is not None:
            changed += _set_total_bits(m.bias_quantizer, s["bias_bits"])
    logging.info(f"PQuantML: per-layer bits applied to the loaded quantized model ({changed} quantizers changed)")


class _LeanFakeQuantFn(torch.autograd.Function):
    """Memory-efficient fixed-point fake quantization with a straight-through gradient."""

    @staticmethod
    def forward(ctx, x, k, i, f, rnd_conv):
        f_eps = 2.0 ** (-f)
        hi = 2.0 ** i - f_eps
        lo = -(2.0 ** i) * k
        inside = (x <= hi) & (x >= lo)
        scale = 2.0 ** f
        y = torch.clamp(x, lo, hi).mul_(scale)
        if rnd_conv:
            y.round_()
        else:
            y.add_(0.5).floor_()
        y.div_(scale)
        ctx.save_for_backward(inside)
        return y

    @staticmethod
    def backward(ctx, grad):
        (inside,) = ctx.saved_tensors
        return grad * inside, None, None, None, None


class _LeanFixedPoint:

    def __init__(self, round_mode):
        self.round_mode = round_mode
        self.rnd_conv = round_mode == "RND_CONV"

    def __call__(self, x, k, i, f, training=False, seed_gen=None):
        i = torch.maximum(i, -f)
        return _LeanFakeQuantFn.apply(x, k.to(x.dtype), i.to(x.dtype), f.to(x.dtype), self.rnd_conv)


def use_lean_fake_quant(stage_module):
    n = 0
    for qz in data_quantizers(stage_module).values():
        fp = qz.quantizer
        if qz.use_hgq or getattr(fp, "overflow_mode", None) != "SAT" or getattr(fp, "round_mode", None) not in ("RND", "RND_CONV") or getattr(fp, "stochastic", False):
            continue
        qz.quantizer = _LeanFixedPoint(fp.round_mode)
        n += 1
    logging.info(f"PQuantML: lean fake quant on {n} activation quantizers")


def data_quantizers(stage_module):
    from pquant.core.torch.activations import PQActivation
    from pquant.core.torch.layers import PQDense, PQLayerNorm

    out = {}
    for name, m in stage_module.named_modules():
        if isinstance(m, PQDense) and m.enable_quantization and m.quantize_input:
            out[f"{name}.input"] = m.input_quantizer
        elif isinstance(m, (PQActivation, PQLayerNorm)) and m.quantize_input:
            qz = getattr(m, "input_quantizer", None)
            if qz is not None:
                out[f"{name}.input"] = qz
    return out


def weight_quantizers(stage_module):
    from pquant.core.torch.layers import PQDense

    return {
        f"{name}.weight": m.weight_quantizer
        for name, m in stage_module.named_modules()
        if isinstance(m, PQDense) and m.enable_quantization
    }


@torch.no_grad()
def set_bias_ranges(stage_module):
    """Set bias ranges from the bias absmax."""
    from pquant.core.torch.layers import PQDense

    for m in stage_module.modules():
        if isinstance(m, PQDense) and m.enable_quantization and m._bias is not None and m.built:
            qz = m.bias_quantizer
            i, f = qz.calculate_bits_from_abs(m._bias.detach().abs().amax().to(qz.b.device))
            qz.set_quantization_bits(i, f)


def _mse_bits(qz, x, i_max, n_lower=4):
    """Integer bits in [i_max - n_lower, i_max] with the smallest quantization MSE."""
    k = qz.k.detach().float()
    b = qz.b.detach().float()
    best = None
    for d in range(n_lower + 1):
        i = (i_max - d).clamp(min=-8)
        f = (b - k - i).clamp(min=0)
        step = 2.0 ** (-f)
        xq = torch.clamp(torch.floor(x / step + 0.5) * step, max=2.0**i - step)
        err = (xq - x).pow(2).mean()
        if best is None or err < best[0]:
            best = (err, i, f)
    return best[1], best[2]


def set_data_ranges_mode(stage_module, mode):
    for qz in data_quantizers(stage_module).values():
        qz.dynamic_data_mode = mode


class QuantizationMonitor(Callback):
    """Tracks activation ranges and logs qbits/qsat/qerr per layer."""

    def __init__(self, q, stage_dir):
        self.q = q
        self.stage_dir = stage_dir
        self.handles = []
        self.absmax = {}
        self.calibrated_in_setup = False
        self.stats = {}
        self.collect = False
        self.samples = {}

    def attach(self, stage_module):
        self.detach()
        self.qs = data_quantizers(stage_module)
        for name, qz in self.qs.items():
            self.handles.append(qz.register_forward_hook(self._make_hook(name)))

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def _make_hook(self, name):
        def hook(module, inputs, output):
            x = inputs[0].detach()
            if module.training:
                m = x.abs().amax().float()
                prev = self.absmax.get(name)
                self.absmax[name] = m if prev is None else torch.maximum(prev, m)
                if self.collect:
                    flat = x.reshape(-1)
                    n = min(flat.numel(), int(self.q["range_samples"]))
                    idx = torch.randint(0, flat.numel(), (n,), device=flat.device)
                    self.samples.setdefault(name, []).append(flat[idx].abs().float())
            else:
                i = module.i.detach().float()
                f = module.f.detach().float()
                lim = 2.0**i - 2.0 ** (-f)
                xf = x.float()
                sat = (xf.abs() > lim).float().sum()
                err = (output.detach().float() - xf).pow(2).sum()
                ref = xf.pow(2).sum()
                s = self.stats.setdefault(name, torch.zeros(4, device=x.device))
                s += torch.stack([sat, torch.tensor(float(x.numel()), device=x.device), err, ref])

        return hook

    def apply_epoch_ranges(self):
        with torch.no_grad():
            for name, m in self.absmax.items():
                qz = self.qs[name]
                i, f = qz.calculate_bits_from_abs(m.to(qz.b.device))
                qz.set_quantization_bits(i, f)

    @torch.no_grad()
    def apply_calibrated_ranges(self):
        method = self.q["range_method"]
        if method == "absmax" or not self.samples:
            self.apply_epoch_ranges()
            return {}
        chosen = {}
        for name, m in self.absmax.items():
            qz = self.qs[name]
            dev = qz.b.device
            i_max, _ = qz.calculate_bits_from_abs(m.to(dev))
            x = torch.cat(self.samples[name]).to(dev)
            if method == "percentile":
                kth = max(1, int(round(x.numel() * self.q["range_percentile"] / 100.0)))
                i, f = qz.calculate_bits_from_abs(x.kthvalue(kth).values)
            elif method == "mse":
                i, f = _mse_bits(qz, x, i_max)
            else:
                raise ValueError(f"unknown range_method {method!r} (absmax | percentile | mse)")
            qz.set_quantization_bits(i, f)
            chosen[name[: -len(".input")]] = {"i_absmax": float(i_max), "i": float(i), "absmax": float(m)}
        return chosen

    def on_fit_start(self, trainer, pl_module):
        self.attach(pl_module)

    def on_validation_start(self, trainer, pl_module):
        if not self.handles:
            self.attach(pl_module)

    def on_train_epoch_start(self, trainer, pl_module):
        self.absmax = {}
        if self.q["data_ranges"] == "fixed" and self.q["recalibrate_each_epoch"] and (trainer.current_epoch > 0 or not self.calibrated_in_setup):
            calibrate(pl_module, self, self.q["calibration_events"], pl_module.device)
            set_data_ranges_mode(pl_module, "never")
            pl_module.train()
        self.calibrated_in_setup = False

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        set_bias_ranges(pl_module)

    def on_validation_epoch_start(self, trainer, pl_module):
        if self.q["data_ranges"] == "dynamic" and self.q["eval_bits"] == "epoch_max" and self.absmax:
            self.apply_epoch_ranges()
        self.stats = {}

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking or not self.stats:
            return
        log = {}
        for name, s in self.stats.items():
            key = name[: -len(".input")]
            log[f"qbits/{key}"] = float(self.qs[name].i.detach().float().mean())
            log[f"qsat/{key}"] = float(s[0] / s[1].clamp(min=1))
            log[f"qerr/{key}"] = float((s[2] / s[3].clamp(min=1e-30)).sqrt())
        for lg in trainer.loggers:
            lg.log_metrics(log, step=trainer.global_step)
        self.stats = {}


def pdp_layers(module):
    from pquant.core.torch.layers import PQDense

    return [(n, m) for n, m in module.named_modules() if isinstance(m, PQDense) and m.enable_pruning and m.pruning_layer is not None and m.pruning_layer.built]


@torch.no_grad()
def pdp_sparsity(module):
    zero, total = 0, 0
    for _, m in pdp_layers(module):
        pl = m.pruning_layer
        mask = pl.mask if (pl._is_pretraining or pl._is_finetuning) else pl._compute_mask(m._weight)
        mask = torch.broadcast_to(mask, m._weight.shape)
        zero += int((mask < 0.5).sum())
        total += mask.numel()
    return zero / max(total, 1)


def ensure_pdp(stage_module, config):
    """Apply the ``pdp:`` settings to a model loaded already quantized."""
    from pquant.core.torch.layers import PQDense
    from pquant.core.torch.pruning_methods.pdp import PDP

    p = _pcfg(config)
    if p is None or not is_quantized(stage_module):
        return
    pq_cfg = _pquant_config(_qcfg(config) or copy.deepcopy(DEFAULTS), p)
    rebuilt = 0
    for name, m in stage_module.named_modules():
        if not isinstance(m, PQDense):
            continue
        want = _prune_layer(name, p)
        pl = m.pruning_layer
        ok = isinstance(pl, PDP) and pl.built and m.enable_pruning == want and pl._init_r == float(p["sparsity"]) and pl._epsilon == float(p["epsilon"]) and pl.temp == float(p["temperature"]) and bool(pl.config.pruning_parameters.structured_pruning) == bool(p["structured"])
        if ok:
            continue
        new = PDP(pq_cfg, "linear")
        new.build(m._weight.shape)
        m.pruning_layer = new.to(m._weight.device)
        m.enable_pruning = want
        m.pruning_first = bool(p["pruning_first"])
        rebuilt += 1
    if rebuilt:
        logging.info(f"PQuantML: PDP reconfigured on {rebuilt} Linear layers")


class PDPScheduler(Callback):
    """PDP phases per epoch: pretraining, pruning, fine-tuning."""

    def __init__(self, p):
        self.p = p

    def _phase(self, epoch):
        pre, n = int(self.p["pretraining_epochs"]), int(self.p["pruning_epochs"])
        if epoch < pre:
            return "pretrain", epoch
        if epoch < pre + n:
            return "prune", epoch - pre
        return "finetune", epoch - pre - n

    def on_train_epoch_start(self, trainer, pl_module):
        phase, k = self._phase(trainer.current_epoch)
        layers = pdp_layers(pl_module)
        if phase == "pretrain" or not layers:
            return
        for _, m in layers:
            if m.pruning_layer._is_pretraining:
                m.post_pre_train_function()
        if phase == "prune":
            for _, m in layers:
                m.pruning_layer.pre_epoch_function(k, int(self.p["pruning_epochs"]))
        else:
            for _, m in layers:
                if not m.pruning_layer._is_finetuning:
                    m.pruning_layer.pre_finetune_function()
        logging.info(f"PDP: epoch {trainer.current_epoch} phase {phase} (k={k}), target r={float(layers[0][1].pruning_layer.r):.3f}, current sparsity {pdp_sparsity(pl_module):.4f}")

    def on_train_epoch_end(self, trainer, pl_module):
        if self._phase(trainer.current_epoch)[0] == "prune":
            for _, m in pdp_layers(pl_module):
                m.pruning_layer.update_mask(m._weight)

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        layers = pdp_layers(pl_module)
        if self._phase(trainer.current_epoch)[0] == "prune":
            for _, m in layers:
                m.pruning_layer.update_mask(m._weight)
        if layers:
            pl_module.log("pdp_sparsity", pdp_sparsity(pl_module), on_epoch=True, sync_dist=False)
            pl_module.log("pdp_target_r", float(layers[0][1].pruning_layer.r), on_epoch=True, sync_dist=False)


def calibrate(stage_module, monitor, n_events, device):
    """Set activation ranges from a few training events."""
    if stage_module.trainset is None:
        stage_module.setup(stage="fit")
    stage_module.to(device)
    monitor.attach(stage_module)
    monitor.absmax = {}
    monitor.samples = {}
    monitor.collect = monitor.q["range_method"] != "absmax"
    set_data_ranges_mode(stage_module, "training")
    max_size = stage_module.hparams.get("max_training_graph_size")
    stage_module.train()
    used = 0
    with torch.no_grad():
        for idx in range(len(stage_module.trainset)):
            if used >= n_events:
                break
            batch = stage_module.trainset[idx]
            if max_size is not None and batch.edge_index.shape[1] > max_size:
                continue
            stage_module._forward_from_batch(batch.to(device))
            used += 1
    monitor.collect = False
    chosen = monitor.apply_calibrated_ranges()
    monitor.samples = {}
    set_bias_ranges(stage_module)
    logging.info(f"PQuantML: calibrated activation ranges on {used} train events ({monitor.q['range_method']})")
    if chosen:
        lowered = {k: v for k, v in chosen.items() if v["i"] < v["i_absmax"]}
        logging.info(f"PQuantML: {len(lowered)}/{len(chosen)} activation ranges below absmax: " + ", ".join(f"{k}:{v['i_absmax']:.0f}->{v['i']:.0f}" for k, v in lowered.items()))
        with open(os.path.join(monitor.stage_dir, "calibrated_ranges.json"), "w") as fh:
            json.dump(chosen, fh, indent=1)


def setup_quantization(stage_module, trainer, config):
    q, p = _qcfg(config), _pcfg(config)
    if q is None and p is None:
        return
    stage_dir = config["stage_dir"]
    os.makedirs(stage_dir, exist_ok=True)
    trainer.loggers = list(trainer.loggers) + [CSVLogger(save_dir=stage_dir, name="csv")]

    if q is None:
        if p["fp32_reference"] and not is_quantized(stage_module):
            if stage_module.valset is None:
                stage_module.setup(stage="fit")
            res = trainer.validate(stage_module)
            with open(os.path.join(stage_dir, "fp32_metrics.json"), "w") as f:
                json.dump(res[0] if res else {}, f, indent=1)
        apply_quantization(stage_module, config)
        ensure_pdp(stage_module, config)
        trainer.callbacks.append(PDPScheduler(p))
        with open(os.path.join(stage_dir, "pdp_config.yaml"), "w") as f:
            yaml.safe_dump(p, f)
        return

    if q.get("fp32_reference", True) and not is_quantized(stage_module):
        if stage_module.valset is None:
            stage_module.setup(stage="fit")
        res = trainer.validate(stage_module)
        with open(os.path.join(stage_dir, "fp32_metrics.json"), "w") as f:
            json.dump(res[0] if res else {}, f, indent=1)
        logging.info(f"FP32 reference: {res}")

    was_quantized = is_quantized(stage_module)
    apply_quantization(stage_module, config)
    if was_quantized:
        apply_layer_bits(stage_module, q)
    monitor = QuantizationMonitor(q, stage_dir)
    trainer.callbacks.append(monitor)

    with open(os.path.join(stage_dir, "quantization_config.yaml"), "w") as f:
        yaml.safe_dump(q, f)
    if p is not None:
        ensure_pdp(stage_module, config)
        trainer.callbacks.append(PDPScheduler(p))
        with open(os.path.join(stage_dir, "pdp_config.yaml"), "w") as f:
            yaml.safe_dump(p, f)

    if q["calibration_events"] > 0:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        calibrate(stage_module, monitor, q["calibration_events"], device)
        monitor.calibrated_in_setup = True
    if q["data_ranges"] == "fixed":
        set_data_ranges_mode(stage_module, "never")
        logging.info("PQuantML: activation ranges FIXED for QAT (same grid in training and eval)")
    elif q["data_ranges"] != "dynamic":
        raise ValueError(f"unknown data_ranges {q['data_ranges']!r} (dynamic | fixed)")

    if q["validate_before_fit"]:
        if stage_module.valset is None:
            stage_module.setup(stage="fit")
        res = trainer.validate(stage_module)
        with open(os.path.join(stage_dir, "ptq_metrics.json"), "w") as f:
            json.dump(res[0] if res else {}, f, indent=1)
        logging.info(f"PTQ (calibrated, before QAT): {res}")


def maybe_quantize_for_checkpoint(stage_module, checkpoint):
    sd = checkpoint.get("state_dict", {})
    if any(k.endswith("._weight") for k in sd) and not is_quantized(stage_module):
        q, p = stage_module.hparams.get("quantization"), stage_module.hparams.get("pdp")
        if not q and not p:
            q = {"weight_bits": 8, "data_bits": 8}
        apply_quantization(stage_module, {"quantization": q, "pdp": p})
    if is_quantized(stage_module):
        own = set(stage_module.state_dict().keys())
        stale = [k for k in sd if "_quantizer." in k and k not in own]
        for k in stale:
            del sd[k]
        if stale:
            logging.info(f"PQuantML: ignored {len(stale)} unused quantizer entries in the checkpoint")
