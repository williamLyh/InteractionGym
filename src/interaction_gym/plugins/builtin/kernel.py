"""``kernel/env``: the kernel's own knobs for a run (the ``Env`` constructor's)."""

from __future__ import annotations

from dataclasses import dataclass

from ...core import Node
from ..compose import EnvConfig
from ..registry import plugin


@plugin("kernel", "env", config=EnvConfig)
def env(ctx, cfg: EnvConfig) -> EnvConfig:
    """Episode limits: ``max_ms`` (None: no cap), ``end_idle_ms`` (quiet after the last activity that ends the
    episode), ``log`` (stream patterns kept in the log), ``peek`` (raw frames to the agent: debugging only), ``acoustics`` (the
    room the agent's microphone is in: ``{"room", "device", "user", "noise", "echo_ser_db", "directivity_db", "hardware",
    "ambience"}``: ``hardware`` the device's own chain after the microphone (``smart_speaker`` / ``phone`` / ``laptop``:
    band, gain rider, noise floor, clipping), ``ambience`` the room's steady sources at their places (``{}`` for the
    defaults: a fridge's hum if the room has one, a vent; ``{"outside_db": -45}`` adds the street through the window);
    surrounding noise events come from their own places (the sink, a table, a door, the window; a TV through its own
    speaker, a passer-by walking through), a synthetic noise bed through the room's diffuse response, see
    ``interaction_gym.acoustics.scene``; ``room`` may be a sample room (``car``, ``cafe``, ``concourse`` among them), a
    room as data, a RealEcho bank spec such as ``"procthor:kitchen"``: one of 727 furnished ProcTHOR-10K kitchens, drawn
    by the episode's seed, or ``"auto"``: the room for where the simulated user is calling from (its persona's
    surroundings: a home → a bank living room, kitchen or bedroom, a car → the cabin, a cafe → the cafe ...);
    ``hardware: "random"`` draws a device per episode, ``directivity_db: "voice"`` the per-band cut (darker
    reflections); the scene's draws come from the episode seed and the task id (two tasks with one seed get different
    rooms; ``seed`` in the config fixes them); None: the dry mix; ``task.scenario["acoustics"]`` overrides it per task).
    ``max_wall_s``: an episode that has taken this much real time ends there (a stuck call is still scored and saved,
    ``end_reason: "wall_cap"``)."""
    return EnvConfig(cfg.max_ms, cfg.end_idle_ms, tuple(cfg.log), cfg.peek, cfg.acoustics, cfg.max_wall_s)


@dataclass
class BackgroundConfig:
    spec: dict
    surroundings: str = "home"
    seed: int | None = None
    bank: str = "synthetic"


@plugin("node", "background", config=BackgroundConfig)
def background(ctx, cfg):
    """An independent Soundscape bed for any role combination, including replayed conversations."""
    from ...soundscape import background_spec, render_background

    class Bed(Node):
        def background(self, task, seed, sr):
            spec = background_spec(cfg.spec, cfg.surroundings, cfg.bank)
            track = render_background(spec, sr, seed if cfg.seed is None else cfg.seed, cfg.bank)
            return [spec], [track] if track is not None else []

    return Bed()
