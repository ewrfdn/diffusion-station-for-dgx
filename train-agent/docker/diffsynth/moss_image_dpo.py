"""Offline MOSS preferences on the native, non-distilled flow schedule."""
from __future__ import annotations

import json
from functools import partial

from flow_dpo import STRATA, FlowDPOTraining, _seed, backward_pair, timestep_bin
from moss_image import FEATURE_VERSION, validate_features
from moss_image_train import MossImageTraining
from pair_data import PairDataset


def _conditions(sample):
    validate_features(sample)
    shared, text, _ = sample
    return shared["input_latents"], text["prompt_embeds"], [text["prompt_embeds_mask"]]


def draw_timestep(count, cfg, pair_id, epoch, visit):
    """Use six reporting bins, but sample the entire MOSS grid including its tails."""
    import torch

    rng = torch.Generator().manual_seed(_seed("moss_time", cfg["seed"], epoch, pair_id))
    if cfg.get("dpo_timestep_sampling") == "stratified":
        k = timestep_bin(cfg, pair_id, epoch, visit)
        lo, hi = k * count // STRATA, (k + 1) * count // STRATA
        return k, torch.randint(lo, hi, (1,), generator=rng).item()
    index = torch.randint(count, (1,), generator=rng).item()
    return ((index + 1) * STRATA - 1) // count, index


class MossImageDPO(FlowDPOTraining, MossImageTraining):
    objective = "flow_dpo"

    @staticmethod
    def plan_seed(spec):
        return spec["training"]["seed"]

    def pair_dataset(self, cache, preference):
        marker = json.loads((cache / ".precache.json").read_bytes())
        if (marker.get("model_profile_id") != self.spec["model_profile_id"]
                or marker.get("feature_version") != FEATURE_VERSION or self.spec.get("feature_version") != FEATURE_VERSION
                or marker.get("dataset_purpose") != "preference"
                or preference["cache_key"] != self.spec["train_cache_key"]
                or self.spec["train_cache_item_count"] != 2 * preference["pair_count"]):
            raise ValueError("MOSS Flow-DPO requires a matching versioned preference cache")
        return PairDataset(cache, preference, conditions=_conditions)

    @staticmethod
    def pair_tensors(item):
        good, bad = item["chosen"], item["rejected"]
        inputs = good[0]["input_latents"], bad[0]["input_latents"], good[1]
        # The shared mask reader retains a temporal axis for H3. MOSS is BCHW.
        return (*inputs, item["mask"].squeeze(2)) if "mask" in item else inputs

    def after_validation(self, pipe):
        import torch

        super().after_validation(pipe)
        schedule = pipe.scheduler
        if (not schedule.training or schedule.timesteps.shape != (1000,)
                or not torch.allclose(schedule.sigmas.cpu(), torch.linspace(1., 0.001, 1000))
                or not torch.allclose(schedule.timesteps, schedule.sigmas * 1000)):
            raise ValueError("MOSS Flow-DPO requires the original 1000-step training grid")

    @staticmethod
    def pair_backward(pipe, reference, accelerator, tensors, **kwargs):
        return backward_pair(pipe, reference, accelerator, tensors, model_inputs={},
                             draw=partial(draw_timestep, len(pipe.scheduler.timesteps)), **kwargs)
