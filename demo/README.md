# InteractionGym project site

[The project page](https://interaction-symphonyai.github.io/InteractionGym/) is served from this directory. The bilingual overview links to each viewer. The viewers share a tab bar.

After merging site changes to `main`, run [Publish InteractionGym](https://github.com/Interaction-SymphonyAI/InteractionGym/actions/workflows/pages.yml) with `gh workflow run pages.yml --repo Interaction-SymphonyAI/InteractionGym`. It publishes this directory directly from the project. The Pages workflow in the code repository keeps the original URLs working and forwards the old homepage to the new site, including video chapter links.

- **Overview** (`index.html`, `home.css`, `home.js`) includes the showcase, its chapter links and the timing comparison. The times in the comparison come from the two `minimal` runs in [the quick start](../README.md#quick-start-no-gpu). The clock covers the first 11 seconds. The two-track player (`episode.js` and `episode.css`) plays the English technology news call or the Mandarin banking call, depending on the language selected.
- **Interactive G1 illustration** (`#motion`) uses 54 projected poses from 8.56 to 10.72 seconds of the juggling simulation. Each 40 ms sample includes the three ball centres and a matching halftone rendering. The loop plays at 0.4×, with the elapsed simulation time on the dial. Dragging the dial pauses it. Reduced motion starts paused. The five waveforms below show the relative audio levels of the five video chapters, each scaled to the same width.
- **Showcase** (`media/showcase.mp4`) is a single 1080p H.264 file with embedded chapters and English captions. The page also serves a WebVTT track. Use `#showcase`, `#computer`, `#phone`, `#game`, `#arm` and `#g1` to open the player at a chapter. If you replace the cut, align the chapter timestamps in `index.html`, the WebVTT file, the stills and the [README](../README.md#demos) with the new file. The GIF lives in `docs/media/demos/`.
- **Demo** (`demo/index.html`): the interactive demo. It plays back six recorded episodes (A–F) against the simulated user: MiniCPM-o 4.5 full duplex (A in English, C in Mandarin, E in English with a real far-field recording as the first turn) and a cascaded agent with tools (B on an FD-Bench v3 task, D a Mandarin parcel call with three tools, F a Mandarin bank call with four tools opened by a real 8 kHz telephone recording); in E and F the simulator's later turns are cloned from the recording (Fun-CosyVoice3) into its channel and the recording's own noise floor is continued (`interaction_gym.realuser`); `scripts/inline_demo.py` puts new takes in. The page is self-contained, with audio and episode data embedded.
- **Co-browsing: OpenApps / AutoWebWorld** (`openapps/`, `autowebworld/`): a caller asks, by voice, for things done on a screen both sides see, and speaks up when it shows something wrong; from `examples/openapps_demo.py` and `examples/autowebworld_demo.py` (`python scripts/build_site.py --examples runs/<run> --tab openapps`).
- **Example episodes** (`examples/`): synthetic episodes from `examples/minicpmo_suite.py` (MiniCPM-o 4.5 against the simulated user, seven scenarios). They are shown in the trajectory viewer and the agent-server token-trace pages. Audio is transcoded to MP3.

### Data synthesis

The [alarm example](https://interaction-symphonyai.github.io/InteractionGym/#synthesis) runs a scripted user and assistant on the IG event loop. The two-second and one-second decision intervals are illustrative. The [computer example](https://interaction-symphonyai.github.io/InteractionGym/#synthesis-cua) uses the first 50 simulated seconds of the staged VS Code session in the [technical report](../docs/InteractionGym.pdf). Its desktop frames and speech levels come from the OSWorld recording. Labels paraphrase the dialogue and playback slows at selected events.

Keep each looping GIF and its static SVG together in `media/synthesis/`. The page starts in still view when the browser requests reduced motion. Switching examples preserves this preference.

### Local preview

Preview from the repository root with `python -m http.server 8000 --directory demo`. Use a server with HTTP byte-range support to test media seeking. The build script refreshes the viewer navigation only.

```bash
python scripts/build_site.py --examples runs/<run>     # copy a run written by viewer.export_run into examples/
python scripts/build_site.py                           # only refresh the tab bar
```

## Licences

This directory is **not** covered by the repository's Apache-2.0 licence. The interactive demo also lists its sources under “Data and licences”.

- **G1 illustration** uses [Unitree G1](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1) as the model for the printed poses. The two WebP sheets are rendered projections. The simulation model is not bundled.
- **Showcase and previews** use an edited screen replay from OSWorld (Calc, Writer and GIMP), a scripted Android session, OpenTyrian gameplay, a LIBERO robot-arm simulation and a simulated Unitree G1. The Qwen4 OSWorld run lasted 138.2 seconds and used 85 tool calls. Its two file checks concern the original run. The showcase has adapted dialogue and timing. Its other four chapters illustrate scripted interactions. The MP4 contains rendered views and screen recordings.
- **Showcase audio** uses synthetic speech with [LibriCSS](https://github.com/chenzhuo1011/libri_css) recordings as caller voice references. IG Soundscape and [RealEcho](https://github.com/williamLyh/RealEcho) mix in room effects and excerpts of OOFFICE and DKITCHEN from [DEMAND](https://doi.org/10.5281/zenodo.1227121) (Thiemann, Ito & Vincent, 2013). The adapted audio is shared under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
- **Overview player** uses the calls described below under demo episodes E and F. The two tracks previously embedded in the page are now loaded on demand.
- **Demo episode B** uses a recording, task, tool schemas, mock APIs and agent instructions from Full-Duplex-Bench v3, licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). It is for non-commercial use only.
- **Demo episodes A, C and D** mix in DEMAND ambience (Thiemann, Ito & Vincent 2013, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)): DLIVING under A and C, OOFFICE under D. Their user audio is shared under the same licence. The noises in the four takes are synthetic.
- **Demo episode C's first user turn** is from the Easy Turn test set (Apache-2.0).
- **Demo episode E's first user turn** is a [SLURP](https://github.com/pswietojanski/slurp) recording (speaker ME-144; CC BY 4.0, Bastianelli et al. 2020); the later user turns are voice clones of it. **Demo episode F's first user turn** is a [MInDS-14](https://huggingface.co/datasets/PolyAI/minds14) zh-CN recording (CC BY 4.0, Gerz et al. 2021); the later user turns are voice clones of it. Neither episode mixes in DEMAND ambience: the recording's own noise floor is continued.
- **Co-browsing: OpenApps** (`openapps/`): the apps on screen and the tasks are from [OpenApps](https://github.com/facebookresearch/OpenApps) (Meta FAIR), licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/); these episodes are for non-commercial use only. Changed: the tasks are asked by voice, some one part at a time or with one value misspoken.
- **Co-browsing: AutoWebWorld** (`autowebworld/`): the sites on screen are built from [AutoWebWorld](https://github.com/Evanwu1125/AutoWebWorld) (MIT). The tasks are ours.
- **Example episodes**: episodes whose caller is not in a quiet place mix in DEMAND ambience (Thiemann, Ito & Vincent 2013, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)); each trajectory's `background` field names the recording, and that user audio is shared under the same licence. The other example audio was generated by the simulator and the agents.
- **SOPBench example episodes** use test cases (user goal and information, initial database) and the assistant prompt and SOP from [SOPBench](https://github.com/Leezekun/SOPBench) (Li et al. 2025): data [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), code MIT. Changed: the user speaks and gives its information only when asked, and a phone-call note is added to the agent's prompt.
- All other speech was generated by the simulator (Qwen3-TTS) or by the agents under test.
