"""``kernel/env``: the kernel's own knobs for a run (the ``Env`` constructor's)."""

from __future__ import annotations

from ..compose import EnvConfig
from ..registry import plugin


@plugin("kernel", "env", config=EnvConfig)
def env(ctx, cfg: EnvConfig) -> EnvConfig:
    """Episode limits: ``max_ms`` (None: no cap), ``end_idle_ms`` (quiet after the last activity that ends the
    episode), ``log`` (stream patterns kept in the log), ``peek`` (raw frames to the agent: debugging only), ``acoustics`` (the
    room the agent's microphone is in: ``{"room", "device", "user", "noise", "echo_ser_db", "directivity_db"}``, see
    ``interaction_gym.acoustics.scene``; ``room`` may be a sample room, a room as data, or a RealEcho bank spec such as
    ``"procthor:kitchen"``: one of 727 furnished ProcTHOR-10K kitchens, drawn by the episode's seed; None: the dry mix;
    ``task.scenario["acoustics"]`` overrides it per task)."""
    return EnvConfig(cfg.max_ms, cfg.end_idle_ms, tuple(cfg.log), cfg.peek, cfg.acoustics)
