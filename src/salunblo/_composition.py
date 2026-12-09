"""Personalized saliency using short-history calibration and extended feature memory."""

import numpy as np
from collections import OrderedDict
from contextlib import contextmanager
import torch
from torch.nn import functional as F
from scipy.ndimage import gaussian_filter

from ._progress import bar
from ._math import warp, calibrated, calibrated_native, make_residual_model


def resize(x, side):
    shape = (side, side) if isinstance(side, int) else side
    return F.interpolate(x[None, None], shape, mode="bilinear", align_corners=False)[
        0, 0
    ]


def lognorm(x):
    return x - x.logsumexp((-2, -1), keepdim=True)


def density_resize(x, side):
    p = resize(lognorm(x).exp(), side)
    return p / p.sum()


def kernel_predict(query, keys, positive, negative, chunk=48):
    """Bound peak VRAM without changing row-wise kernel normalization."""
    output = []
    for q in query.split(chunk):
        score = q @ keys.T
        k = (12.0 * (score - score.max(1, keepdim=True).values)).exp()
        output.append(
            ((k @ positive + 1e-12) / (k @ negative + 1e-12)).log().clamp(-2, 2)
        )
    return torch.cat(output).reshape(24, 24)


def reliability(moments):
    if len(moments) < 2:
        return 0.0
    m = torch.stack(moments)
    # MPS has no float64 tensors. Keep the original double-precision reduction
    # on CPU; only this small matrix moves, not the networks or image features.
    if m.device.type == "mps":
        m = m.cpu()
    m = m.double()
    signal = m.mean(0).square().sum()
    noise = m.var(0, unbiased=True).sum() / len(m)
    return float((1 - noise / (signal + 1e-12)).clamp(0, 1))


class Composition:
    """Provider supplies image-only assets and fold-excluded local D100 maps."""

    def __init__(self, provider, head, centers):
        self.p = provider
        self.device = provider.device
        self.head = (
            make_residual_model(head).to(self.device).eval().requires_grad_(False)
        )
        self.centers = centers

    @contextmanager
    def cached_inputs(self, limit_bytes=128 * 1024**2):
        """Bound temporary tensors/priors to one immutable history fit."""
        previous = getattr(self, "_fit_inputs", None)
        self._fit_inputs = dict(values=OrderedDict(), size=0, limit=limit_bytes)
        try:
            yield
        finally:
            self._fit_inputs = previous

    def _cached_input(self, key, compute):
        cache = getattr(self, "_fit_inputs", None)
        if cache is None:
            return compute()
        values = cache["values"]
        if key in values:
            values.move_to_end(key)
            return values[key][0]
        value = compute()
        tensors = value if isinstance(value, tuple) else (value,)
        size = sum(t.numel() * t.element_size() for t in tensors)
        if size <= cache["limit"]:
            while cache["size"] + size > cache["limit"]:
                _, (_, old_size) = values.popitem(last=False)
                cache["size"] -= old_size
            values[key] = (value, size)
            cache["size"] += size
        return value

    def tensors(self, ids):
        return self._cached_input(("tensors", tuple(ids)), lambda: self._tensors(ids))

    def _tensors(self, ids):
        assets = [self.p.asset(i) for i in ids]
        return (
            torch.stack([a["base"] for a in assets]),
            torch.stack([a["deep"] for a in assets]),
            torch.stack([a["detail"] for a in assets]),
            torch.stack([self.p.target(i, 96) for i in ids]),
        )

    def prior(self, ids, queries=None):
        key = ("prior", tuple(ids), None if queries is None else tuple(queries))
        return self._cached_input(key, lambda: self._prior(ids, queries))

    def _prior(self, ids, queries=None):
        _, z, _, t = self.tensors(ids)
        if queries is None:
            own, expected = t.mean(0), z.exp().mean(0)
            sigma = 7.68
        else:
            mask = torch.tensor(
                [[self.p.group(i) != self.p.group(j) for j in ids] for i in queries],
                dtype=torch.float32,
                device=self.device,
            )
            if not (mask.sum(1) > 0).all():
                raise ValueError("No screen-excluded history for KDE")
            mask /= mask.sum(1, keepdim=True)
            own = torch.einsum("qn,nhw->qhw", mask, t)
            expected = torch.einsum("qn,nhw->qhw", mask, z.exp())
            sigma = (0, 7.68, 7.68)
        a = gaussian_filter(own.cpu().numpy(), sigma)
        b = gaussian_filter(expected.cpu().numpy(), sigma)
        return torch.tensor(
            np.log((a + 1e-8) / (b + 1e-8)).clip(-3, 3), device=self.device
        )

    def fit(self, ids, reg, kind, center, progress_bar=None):
        a, z, x, t = self.tensors(ids)
        w = (
            center.clone()
            if kind == "deep"
            else torch.zeros(6 if kind == "geometry" else 64, device=self.device)
        ).requires_grad_(True)
        opt = torch.optim.Adam([w], lr=0.025)
        pr = self.prior(ids, ids) if kind == "deep" else None
        for _ in range({"deep": 80, "geometry": 120, "detail": 100}[kind]):
            pred = (
                calibrated(z, w, pr)
                if kind == "deep"
                else warp(a, w, "full")
                if kind == "geometry"
                else a + torch.einsum("c,bchw->bhw", w.tanh(), x)
            )
            loss = -(pred.flatten(1).log_softmax(1) * t.flatten(1)).sum(1).mean()
            loss += (
                reg
                * (w.tanh() - (center.tanh() if kind == "deep" else 0)).square().mean()
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite support fit")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if progress_bar is not None:
                progress_bar.update()
        return w.detach()

    def fit_cv(self, ids, kind, center):
        if len(ids) < 4:
            raise ValueError("Three-fold fitting needs at least four distinct screens")
        regs = [0.1, 1.0] if kind == "deep" else [0.1, 1.0, 10.0]
        iterations = {"deep": 80, "geometry": 120, "detail": 100}[kind]
        with bar(
            total=(3 * len(regs) + 1) * iterations,
            desc=f"Fitting {kind} ({len(ids)} images)",
            unit="iteration",
        ) as progress_bar:
            scores = []
            for reg in regs:
                losses = []
                for fold in range(3):
                    train = [i for j, i in enumerate(ids) if j % 3 != fold]
                    valid = ids[fold::3]
                    w = self.fit(train, reg, kind, center, progress_bar)
                    a, z, x, t = self.tensors(valid)
                    with torch.no_grad():
                        pred = (
                            calibrated(z, w, self.prior(train))
                            if kind == "deep"
                            else warp(a, w, "full")
                            if kind == "geometry"
                            else a + torch.einsum("c,bchw->bhw", w.tanh(), x)
                        )
                        losses.extend(
                            (-(pred.flatten(1).log_softmax(1) * t.flatten(1)).sum(1))
                            .cpu()
                            .tolist()
                        )
                scores.append((float(np.mean(losses)), reg))
            reg = min(scores)[1]
            return self.fit(ids, reg, kind, center, progress_bar), dict(
                reg=reg, cv=scores
            )

    def profile(self, short, source):
        with self.cached_inputs():
            return self._profile(short, source)

    def _profile(self, short, source):
        center = torch.tensor(
            self.centers.get(source, self.centers["pooled"]), device=self.device
        )
        result = {}
        audit = {}
        for kind in ("geometry", "deep", "detail"):
            result[kind], audit[kind] = self.fit_cv(short, kind, center)
        with torch.no_grad():
            moments = []
            for i in short:
                a = self.p.asset(i)
                pop = resize(a["base"], 24).flatten().softmax(0).reshape(24, 24)
                moments.append(
                    (a["x"] * (self.p.target(i, 24) - pop)[None]).sum((1, 2))
                )
            result["semantic"] = (
                0.125 * self.head(torch.stack(moments).mean(0)[None]).tanh()[0, :64]
            )
            result["prior"] = self.prior(short)
        result["audit"] = audit
        return result

    def memory(self, ids, dim, expected=None):
        keys, pos, neg = [], [], []
        with torch.no_grad():
            for i in ids:
                a = self.p.asset(i)
                keys.append(F.normalize(a["features"][:dim].flatten(1).T, dim=1))
                pos.append(self.p.target(i, 24).flatten())
                if expected is None:
                    b = resize(a["base"], 24).flatten().softmax(0)
                    d = resize(a["deep"], 24).flatten().softmax(0)
                    neg.append(0.5 * (b + d))
                else:
                    neg.append(density_resize(expected[i], 24).flatten())
        return dict(
            keys=torch.cat(keys),
            positive=torch.cat(pos) / len(ids),
            negative=torch.cat(neg) / len(ids),
            dim=dim,
        )

    @torch.no_grad()
    def predict(self, i, profile, memory, full, excluded=(), native=True, extra=None):
        z = self.p.local(i, full, excluded, native)
        shape = z.shape
        if profile is None:
            dg = self.p.deep_native(i) if native else self.p.asset(i)["deep"]
            return lognorm(
                torch.logaddexp(lognorm(z) + np.log(0.5), lognorm(dg) + np.log(0.5))
            )
        a = self.p.asset(i)
        keys = F.normalize(a["features"][: memory["dim"]].flatten(1).T, dim=1)
        kd = kernel_predict(
            keys, memory["keys"], memory["positive"], memory["negative"]
        )
        semantic = torch.einsum("c,chw->hw", profile["semantic"], a["x"][:64])
        local = warp(z[None], profile["geometry"], "full")[0] + resize(
            semantic + 0.5 * kd, shape
        )
        if native:
            dg = calibrated_native(
                self.p.deep_native(i)[None], profile["deep"], profile["prior"]
            )[0]
        else:
            dg = calibrated(a["deep"][None], profile["deep"], profile["prior"])[0]
        detail = 0.5 * torch.einsum("c,chw->hw", profile["detail"].tanh(), a["detail"])
        pred = torch.logaddexp(
            lognorm(local) + np.log(0.5), lognorm(dg) + np.log(0.5)
        ) + resize(detail, shape)
        if extra is not None:
            q = F.normalize(a["features"][:64].flatten(1).T, dim=1)
            correction = kernel_predict(
                q, extra["keys"], extra["positive"], extra["negative"]
            )
            pred += 0.5 * extra["gate"] * resize(correction, shape)
        return lognorm(pred)

    def calibrate(self, short, extended, full, source):
        """Fit profile corrections using predictions on held-out calibration images."""
        if len(short) < 8:
            # Outer halves each need >=4 screens for the nested three-fold fit.
            return dict(
                profile=None,
                memory=None,
                extra=None,
                fallback="fewer than eight distinct calibration screens",
            )
        if len({self.p.group(i) for i in short}) != len(short):
            raise ValueError("Short history must contain distinct screen groups")
        oof, folds = {}, []
        for fold in bar(range(2), desc="Cross-validating profile", unit="fold"):
            held = short[fold::2]
            training = [i for j, i in enumerate(short) if j % 2 != fold]
            excluded = sorted({self.p.group(i) for i in held})
            reduced = [i for i in full if self.p.group(i) not in excluded]
            p = self.profile(training, source)
            m = self.memory(training, 64)
            for i in held:
                oof[i] = self.predict(i, p, m, reduced, excluded, native=False)
            folds.append(
                dict(training=training, held=held, excluded=excluded, audit=p["audit"])
            )
        p = self.profile(short, source)
        extra = self.memory(short, 64, oof)
        moments = []
        for i in short:
            a = self.p.asset(i)
            mixed = 0.5 * (lognorm(a["base"]).exp() + a["deep"].exp())
            expected = resize(mixed, 24)
            expected /= expected.sum()
            moments.append(
                (a["x"][:64] * (self.p.target(i, 24) - expected)[None]).sum((1, 2))
            )
        extra["gate"] = reliability(moments)
        return dict(
            profile=p,
            memory=self.memory(extended, 256),
            extra=extra,
            fallback=None,
            folds=folds,
            short=short,
            extended=extended,
            full=full,
        )
