"""Variant registry for the substitution study (Phase 3; Table 4 of the paper). Every variant shares the generator, the folded discriminator, the
optimizer, the schedule and the number of updates; only the sequence-domain
signal changes. Architecture substitutes (V2-V5) get the width that matches the
parameter count of the 1-D CNN sequence discriminator (V1) within 10%, and the
capacity control (V11) widens the folded discriminator by the same amount.
"""
from ship_ess.engine_a.models.seq_discriminators import (
    build_seq_discriminator, count_params, match_width,
)

# Chen et al. (2018) layout: no self-attention in the generator or the folded
# discriminator unless a variant asks for it (V13).
BASE = dict(use_attention=False)

VARIANTS = {
    "V0": ("none (F-WGAN)", dict(use_temporal=False)),
    "V1": ("1-D CNN sequence discriminator (WGAN-SD)", dict(seq_disc="cnn")),
    "V2": ("dilated TCN discriminator", dict(seq_disc="tcn", _match=True)),
    "V3": ("GRU discriminator over 24 patches (8 h on H8)",
           dict(seq_disc="gru", _match=True, _seq_kw={"n_tokens": 24})),
    "V4": ("Transformer discriminator", dict(seq_disc="transformer", _match=True)),
    "V5": ("spectral discriminator", dict(seq_disc="spectral", _match=True)),
    "V6": ("label-conditioned 1-D CNN discriminator", dict(seq_disc="cnn_cond")),
    "V7": ("ACF loss", dict(use_temporal=False, stat_losses={"acf": 1.0})),
    "V8": ("PSD loss", dict(use_temporal=False, stat_losses={"psd": 1.0})),
    "V9": ("ramp loss", dict(use_temporal=False, stat_losses={"ramp": 1.0})),
    "V10": ("ACF + PSD + ramp loss",
            dict(use_temporal=False, stat_losses={"acf": 1.0, "psd": 1.0, "ramp": 1.0})),
    "V11": ("wider folded discriminator (capacity control)",
            dict(use_temporal=False, _widen_folded=True)),
    "V12": ("sequence discriminator only", dict(use_folded=False, alpha_temporal=1.0)),
    "V13": ("V1 + generator self-attention on the 64-channel map",
            dict(seq_disc="cnn", use_attention=True, attn_at="feature", d_attention=False)),
    # Exp 2.5 (Phase 2, not in the substitution grid): V12 with the parameter-matched 1-D generator, so no
    # part of the model sees the fold. V14 vs V12 isolates the generator's layout; V14 vs V1 asks whether the
    # fold is needed at all. Same weight as V12 (alpha_temporal = 1.0, not tuned).
    "V14": ("1-D generator + sequence discriminator only (no fold)",
            dict(generator="1d", use_folded=False, alpha_temporal=1.0)),
}


def stat_cfg_for(dt_hours, seq_len):
    """ACF lags up to 48 h and ramp horizons 1, 3, 6 h, converted to steps."""
    max_lag = min(int(round(48.0 / dt_hours)), seq_len - 1)
    ramps = sorted({max(1, int(round(h / dt_hours))) for h in (1.0, 3.0, 6.0)})
    return {"acf_lags": list(range(1, max_lag + 1)), "ramp_horizons": ramps}


def folded_width_for(extra_params, h, w, n_events=5, base_width=1024):
    """fc width of the folded discriminator that adds ~``extra_params``."""
    per_unit = 128 * (h // 4) * (w // 4) + n_events + 4   # fc1 row + bias + LN(2) + fc2 col
    return base_width + int(round(extra_params / per_unit))


def variant_kwargs(vid, seq_len, h, w, dt_hours, weight=None, n_events=5):
    """Constructor kwargs of ``TAWGANGP`` for variant ``vid``. ``weight`` sets
    the variant's tuned weight: the sequence-term weight for discriminator
    variants, the statistic-loss weight for V7-V10."""
    if vid not in VARIANTS:
        raise KeyError(f"unknown variant {vid!r}")
    kw = dict(VARIANTS[vid][1])
    out = dict(BASE)
    out.update(h=h, w=w, seq_len=seq_len, stat_cfg=stat_cfg_for(dt_hours, seq_len))
    target = count_params(build_seq_discriminator("cnn", seq_len))
    seq_kw = kw.pop("_seq_kw", {})
    if kw.pop("_match", False):
        width, _ = match_width(kw["seq_disc"], seq_len, target, **seq_kw)
        out["seq_disc_kwargs"] = {"width": width, **seq_kw}
    if kw.pop("_widen_folded", False):
        out["folded_fc_width"] = folded_width_for(target, h, w, n_events)
    out.update(kw)
    if weight is not None:
        if out.get("stat_losses"):
            out["lambda_stat"] = float(weight)
        elif out.get("use_temporal", True):
            out["alpha_temporal"] = float(weight)
    return out
