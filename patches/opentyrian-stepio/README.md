# OpenTyrian, driven one frame at a time (for `cua/adapters/tyrian.py`)

A patch to [OpenTyrian](https://github.com/opentyrian/opentyrian) (GPL-2.0) that lets InteractionGym drive the game
frame by frame over pipes. It is not part of the Apache-2.0 package: you build the game yourself; IG only talks to it
as a subprocess. The game data is the freeware Tyrian 2.1 (its `license.doc` forbids distributing it for money); it
is fetched by OpenTyrian's own `get_data.sh` and never redistributed by IG.

Made against commit `26e40a2` (2026-12). With `OPENTYRIAN_STEP=<fd>` set (otherwise the game is unchanged):

- the title screen, logos and the shop between levels are skipped: one-player arcade, episode `OPENTYRIAN_EPISODE`
  (default 1), difficulty `OPENTYRIAN_DIFFICULTY` (1 easy, 2 normal, 3 hard), RNG seed `OPENTYRIAN_SEED`;
- every frame of the level loop waits for a command on stdin: `STEP <frames> <keys> <screen>` holds `keys` (bit 0 up,
  1 down, 2 left, 3 right, 4 fire, 5 change rear mode, 6/7 sidekicks) for `frames` frames and then writes one JSON line
  of state to `<fd>` (player, enemies, enemy shots, boss bars) and, with `screen` 1, `SCREEN 192000` and the 320×200
  RGB screen; `STEP 0 0 1` looks without running; `QUIT` ends;
- real-time delays and "press a key" waits return at once; the game never runs between commands (paused exactly);
- the level's end (done, or shot down: arcade mode has one life) is reported (`"ended": 1 / 2`), then the process exits.

```bash
git clone https://github.com/opentyrian/opentyrian && cd opentyrian && git checkout 26e40a2
git apply /path/to/interaction-gym/patches/opentyrian-stepio/stepio.patch
make            # needs SDL2 (macOS: brew install sdl2 pkg-config; Linux: libsdl2-dev, or SDL2 built from source)
./get_data.sh   # the Tyrian 2.1 data into ./data
export IG_OPENTYRIAN=$PWD/opentyrian IG_TYRIAN_DATA=$PWD/data
```

Run it with `-s -j -x` (no sound, no joystick, no Christmas prompt) and `SDL_VIDEODRIVER=dummy`; the adapter does.
