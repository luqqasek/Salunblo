"""Feature extraction and local fitting for calibration images."""

import random
import warnings
import numpy as np
import torch
from torch.nn import functional as F
from ._progress import bar
from ._math import BiasParameters, letterbox, target, descriptors, spatial_descriptors
from ._composition import resize, lognorm, density_resize
from ._networks import deep_density


class Provider:
    def __init__(
        self,
        networks,
        pca,
        initializers,
        template,
        config,
        device,
        *,
        pixel_per_dva=35.0,
    ):
        self.population, self.dino, self.deep = networks
        self.pca = {k: v.to(device) for k, v in pca.items()}
        self.initializers = initializers
        self.template, self.config, self.device = template, config, device
        self.pixel_per_dva = pixel_per_dva
        self.scales = config["scales"]
        self.reference = self.scales.index(384)
        self.clear()

    def clear(self):
        self.images, self.points, self.boxes = {}, {}, {}
        self.scales_cache, self.assets, self.deep_cache, self.locals = {}, {}, {}, {}
        self.reference_cache = {}
        self.fixed_local = None

    def add(self, key, image, xy=None):
        self.images[key] = image
        self.boxes[key] = letterbox(image)[1]
        if xy is not None:
            self.points[key] = xy / np.array(image.size)

    def group(self, key):
        return key

    def target(self, key, side):
        return torch.as_tensor(target(self.points[key], side), device=self.device)

    def scale_features(self, key):
        if key not in self.scales_cache:
            self.scales_cache[key] = self.population.features(
                self.images[key], self.scales, self.device
            )
        return self.scales_cache[key]

    def logits(self, keys, params=None, side=96):
        if params is None:
            features = torch.stack([self.reference_features(key) for key in keys])[
                :, None
            ]
            reference = 0
        else:
            features = torch.stack([self.scale_features(key) for key in keys])
            reference = self.reference
        return self.population.logits(
            features.to(self.device),
            [self.boxes[key] for key in keys],
            reference,
            params,
            side,
        )

    def reference_features(self, key):
        """The population readout needs only the reference scale, not all ten."""
        if key in self.scales_cache:
            return self.scales_cache[key][self.reference]
        if key not in self.reference_cache:
            self.reference_cache[key] = self.population.features(
                self.images[key], [self.scales[self.reference]], self.device
            )[0]
        return self.reference_cache[key]

    def _priors(self, keys):
        """Fit grid priors using fixations from calibration images."""
        # pysaliency 0.2.22 imports unused MATLAB integrations at package import.
        # Keep this compatibility warning local; do not suppress other warnings.
        with warnings.catch_warnings():
            # setuptools releases use different categories for this message.
            for category in (DeprecationWarning, UserWarning):
                warnings.filterwarnings(
                    "ignore",
                    message=r"^pkg_resources is deprecated as an API\.",
                    category=category,
                    module=r"^pysaliency\.external_models\.matlab_models$",
                )
            import pysaliency as ps
        from pysaliency.baseline_utils import BaselineModel
        from ._bandwidth import fixation_bandwidth, UNIFORM_WEIGHT

        stimuli = ps.Stimuli([np.asarray(self.images[key]) for key in keys])
        xy = np.concatenate(
            [self.points[key] * np.array(self.images[key].size) for key in keys]
        )
        ns = np.concatenate(
            [np.full(len(self.points[key]), i, dtype=int) for i, key in enumerate(keys)]
        )
        count = len(xy)
        history = np.full((count, 1), np.nan)
        fixations = ps.Fixations(
            xy[:, 0],
            xy[:, 1],
            np.zeros(count),
            history,
            history.copy(),
            history.copy(),
            ns,
            np.ones(count),
        )
        bandwidth = fixation_bandwidth(
            stimuli, fixations, getattr(self, "device", None)
        )

        def density(excluded=None, side=96):
            selected = fixations if excluded is None else fixations[ns != excluded]
            model = BaselineModel(
                stimuli, selected, bandwidth=bandwidth, eps=UNIFORM_WEIGHT
            )
            return np.exp(
                model.log_density(np.zeros((side, side, 3), dtype=np.uint8))
            ).astype(np.float32)

        return [
            density(i)
            for i in bar(
                range(len(keys)),
                desc="Leave-one-image-out KDE maps (CPU)",
                unit="image",
            )
        ], {str(s): density(side=s) for s in (96, 192)}

    def fit_local(self, keys):
        signature = tuple(keys)
        if signature in self.locals:
            return self.locals[signature]
        with bar(
            total=1, desc=f"Fitting fixation prior ({len(keys)} images)", unit="stage"
        ) as prior_progress:
            leave_one_out, final_priors = self._priors(keys)
            prior_progress.update()
        model = BiasParameters("D", len(self.scales), self.reference).to(self.device)
        initial = []
        for state in self.initializers:
            item = BiasParameters("D", len(self.scales), self.reference).to(self.device)
            item.load_state_dict(state)
            initial.append(item)
        model.initialize_from_datasets(initial)
        opt = torch.optim.Adam(model.parameters(), lr=self.config["adapt_lr"])
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            opt, milestones=[6, 20, 24, 25, 27], gamma=0.1
        )
        for epoch in bar(
            range(self.config["adapt_epochs"]),
            desc=f"Fitting local profile ({len(keys)} images)",
            unit="epoch",
        ):
            order = list(range(len(keys)))
            random.Random(self.config["seed"] + epoch).shuffle(order)
            for start in bar(
                range(0, len(order), self.config["profile_batch"]),
                desc=f"Local calibration epoch {epoch + 1}/{self.config['adapt_epochs']}",
                unit="batch",
            ):
                indices = order[start : start + self.config["profile_batch"]]
                batch = [keys[i] for i in indices]
                prior = torch.as_tensor(
                    np.stack([leave_one_out[i] for i in indices]), device=self.device
                )
                gt = torch.stack([self.target(key, 96) for key in batch])
                z = model(self.logits(batch, model), prior)
                loss = -(z.flatten(1).log_softmax(1) * gt.flatten(1)).sum(1).mean()
                loss = loss + self.config["reg"] * model.penalty()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite D100 calibration loss")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            scheduler.step()
        model.requires_grad_(False)
        result = dict(
            weights={k: v.detach().cpu() for k, v in model.state_dict().items()},
            priors={k: torch.from_numpy(v) for k, v in final_priors.items()},
        )
        self.locals[signature] = result
        return result

    @torch.no_grad()
    def local(self, key, full, excluded=(), native=True):
        if set(full) & set(excluded):
            raise ValueError("Held-out calibration image leaked into the local profile")
        state = self.fixed_local
        if full:
            with torch.enable_grad():
                state = self.fit_local(full)
        model = None
        if state is not None:
            model = BiasParameters("D", len(self.scales), self.reference).to(
                self.device
            )
            model.load_state_dict(state["weights"])
        side = 192 if native else 96
        z = self.logits([key], model, side)
        if model is not None:
            prior = state["priors"][str(side)].to(self.device)[None]
            z = model(z, prior)
        image = self.images[key]
        return resize(z[0], (image.height, image.width)) if native else z[0]

    @torch.no_grad()
    def deep_native(self, key):
        if key not in self.deep_cache:
            self.deep_cache[key] = lognorm(
                deep_density(
                    self.deep,
                    self.images[key],
                    self.template,
                    self.device,
                    pixel_per_dva=self.pixel_per_dva,
                )
            ).cpu()
        return self.deep_cache[key].to(self.device)

    @torch.no_grad()
    def semantic_asset(self, key):
        """DINO and population inputs, without DeepGaze or detail descriptors."""
        image = self.images[key]
        x, (left, top, width, height) = letterbox(image)
        x = F.interpolate(
            x[None].to(self.device), (392, 392), mode="bilinear", align_corners=False
        )
        tokens = self.dino.forward_features(x)["x_norm_patchtokens"]
        raw = (
            F.interpolate(
                tokens.transpose(1, 2).reshape(1, 768, 28, 28),
                (24, 24),
                mode="bilinear",
                align_corners=False,
            )[0]
            .half()
            .float()
        )
        reduced = (
            (raw.flatten(1).T - self.pca["mean"]) @ self.pca["projection"]
        ).T.reshape(1, 256, 24, 24)
        yy, xx = torch.meshgrid(
            (torch.arange(24, device=self.device) + 0.5) / 24,
            (torch.arange(24, device=self.device) + 0.5) / 24,
            indexing="ij",
        )
        grid = torch.stack(
            [2 * (left + xx * width) / 384 - 1, 2 * (top + yy * height) / 384 - 1], -1
        )[None]
        features = F.grid_sample(reduced, grid, align_corners=False)[0]
        f = features[:64]
        f = (f - f.mean((1, 2), keepdim=True)) / (f.std((1, 2), keepdim=True) + 0.1)
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, 24, device=self.device),
            torch.linspace(-1, 1, 24, device=self.device),
            indexing="ij",
        )
        spatial = torch.stack(
            [
                torch.exp(-((xx - a) ** 2 + (yy - b) ** 2) / 0.18)
                for b in [-1, -0.5, 0, 0.5, 1]
                for a in [-1, -0.5, 0, 0.5, 1]
            ]
        )
        return dict(
            features=features,
            x=torch.cat([f, spatial]),
            base=self.logits([key], None, 96)[0],
        )

    @torch.no_grad()
    def asset(self, key):
        if key in self.assets:
            return {k: v.to(self.device) for k, v in self.assets[key].items()}
        image = self.images[key]
        value = self.semantic_asset(key)
        value.update(
            deep=density_resize(self.deep_native(key), 96).clamp_min(1e-30).log(),
            detail=torch.as_tensor(
                spatial_descriptors(descriptors(image)), device=self.device
            ),
        )
        self.assets[key] = {k: v.cpu() for k, v in value.items()}
        return value
