# Stage

<img src="crates/stage-gui/assets/icon.png" width="112" alt="Stage logo">

Stage turns Minecraft Flashback recordings into cinematic timelapses. It stitches replay clips, renders them with Minecraft assets, and lets you edit cameras, playback speed, and lighting before exporting a video.

## Run Stage

Download and extract your platform's ZIP from [GitHub Releases](https://github.com/GermanCGArtist/Stage/releases). Run `stage.exe` on Windows, open `Stage.app` on macOS, or run `./stage` on Linux. The macOS application is ad-hoc signed and may require approval in System Settings on first launch.

Release builds include FFmpeg for video export. Stage prepares a private copy in your user cache the first time it needs it. You can still select a different FFmpeg executable in **Export Video**. The bundled FFmpeg includes GPL-licensed encoders and runs as a standalone program. Its license, exact source archives, and build recipe are in `ThirdParty/FFmpeg` in the release ZIP. [FFmpeg licensing](https://ffmpeg.org/legal.html)

Install the corresponding Minecraft client version through your launcher to give Stage access to vanilla textures. FFmpeg is needed for video export. The demo can run without either.

## Use Stage in DaVinci Resolve Studio

Stage for DaVinci Resolve puts Flashback replays, Minecraft worlds, and Stage projects on the Resolve Edit timeline as a generator, with Stage's looks, lighting, and camera controls in the Inspector. Download `Install-Stage-for-Resolve.exe` from the newest **Stage for DaVinci Resolve** release and run it. See [the Resolve guide](integrations/resolve/README.md).

## Let agents and scripts edit

Claude Code, other MCP clients, and Python scripts can edit the open project, look at frames, and queue exports. See [the automation guide](integrations/python/README.md).

## Workspace

The panels make room for the viewport. When the window gets small they fold into icon strips, and they return with their last size when there is space again. Drag their edges to resize them. Fold them with the toolbar buttons or **Ctrl+1**, **Ctrl+2**, and **Ctrl+3**. Right-click a button and choose **Keep open** to stop a panel from folding on its own.

Open **Preferences** with **Ctrl+,** to choose a theme. Graphite is the default. Synth Terminal, Gruvbox Pixel, Tokyo Night, and Drafting Paper are available too.

A project opens as soon as its cameras and timeline are read. You can edit while clips, textures, and terrain load. If the scene cannot be loaded, choose **Try again** or **Return to the previous project**.

## Edit a timelapse

1. Click **New** and browse for a Flashback replay ZIP or a folder of clips. Use **Ctrl+S** (Command+S on macOS) to save the resulting `.stage.json` project. Keep the replay files available at their original paths.
2. Scrub or drag the timeline ruler. Use **Space** to play or pause and the transport buttons to step by one frame. Zoom around the playhead with **+** and **−**, then use **Pan** to move through the timeline.
3. Position the viewport and click **New camera**. Stage captures the current pose as the camera's first keyframe. Scrub to a different time, position the viewport again, and press **K** or **Keyframe**.
4. Click a camera lane to preview that camera. Drag its diamonds to change keyframe times. Select a keyframe to edit its transform, lens, or easing in the inspector.
5. To switch cameras in the exported video, select the camera, move the playhead, and use **Cut here** or **C**. Drag the boundary between two shots to retime it. Click **Director** to preview the sequence that will export. Use **Undo** and **Redo** to revert timeline edits.

Hover the timeline to use **I** to capture a key, **G** to move the selected key, cut boundary, remap point, or sky cue, and **Shift+D** to duplicate and move a camera key. Click or press **Enter** to place it, or press **Esc** to cancel. **X** or **Delete** removes the selected timeline item. **Home** fits the timeline, **Numpad 0** centers the playhead, and the left and right arrows step frames.

Hover over the viewport and use WASD to move, Q/E to descend or rise, and right-drag to look. Middle-drag orbits, Shift + middle-drag pans, and the wheel zooms. Shift + backtick starts free navigation with Enter to keep the view and Escape to restore it. Numpad 0 switches between viewport navigation and the director camera.

### Camera moves and following a player

Select a camera and use **Add move** in the inspector for an orbit, dolly, crane, or slide. It starts at the playhead with the current view and replaces the keyframes in that time.

**Follow a player** reads the recordings and lets the camera travel with that player. **Smoothing** evens out quick steps, and the camera can keep the player in the middle or turn along. Cameras do not avoid terrain, so check paths near walls and hills.

### Skip idle time

The speed button in the timeline has **Skip idle time**. It hurries through parts of the recordings in which little happens. The result is a normal time remap curve that you can edit.

### Titles

Open **Titles** in the left panel (**5**) and click **Add title**. Set the text, time, place, size, color, and fade, and choose the Minecraft font, a plain one, or your own font file. The timeline shows titles in a row of their own, where you can drag them.

### Your own looks and camera paths

Save the current look under **My looks** in **Looks**, and the path of the selected camera under **My camera paths** in **Cameras**. They are kept for all projects. A look leaves the renderer and the clock of the project alone. A camera path is added as a new camera that starts with the current view.

## Open a Minecraft world

- For a project without recordings, choose **World → Open world as new project…** and select a Minecraft Java Edition save folder. You can animate cameras and export video using the regular timeline.
- To extend a replay, open the replay first and choose **World → Attach saved terrain…**. Stage streams the saved chunks around the camera. Recorded chunks take priority at matching coordinates, so choose a save and dimension that match the recording. Keep the world folder available at the same path when reopening the project.

Choose the save root for the Overworld, or its `DIM-1` or `DIM1` folder for the Nether or End. Stage reads existing Java Anvil chunks with block palettes and gzip, zlib, or uncompressed data. The available terrain comes from the save. The **World** distance and memory settings control how much is shown at once.

### World loading and GPU meshing

The viewport streams terrain on a background scheduler. It prioritizes nearby chunks and pauses when too much geometry is waiting for upload. Low CPU usage can be normal when the GPU or the OptiX acceleration builder is busy. The chunk progress bar tracks decoded terrain. Mesh generation and uploads can continue after that count reaches its target.

Choose **World → Whole Saved World** in the inspector to request every generated region of the attached dimension. This sets the full-detail distance to 16 chunks and enables LODs. Change the render distance to return to a smaller view. With those settings, Stage retains a one-chunk transition ring, uses 2–4 block surface cells through 64 chunks and meshes exposed 8–16 block voxels through 256 chunks. Beyond that, complete groups of chunks merge into progressively larger surface cells. Sparse edges retain finer cells. Distant meshes approximate materials, lighting and shape. Small features and caves can disappear. All selected meshes must fit on the GPU.

Stage caches compressed terrain samples under `%LOCALAPPDATA%\Stage\terrain` on Windows. Set `STAGE_TERRAIN_CACHE` to choose another folder. Cache files are disposable and have no automatic size limit. Stage checks region headers, size, modification time and block mappings when loading. Reopen the save after editing it externally.

On compute-capable devices Stage batches full-detail cube faces and ambient occlusion on the GPU. CPU workers merge faces, process custom models and lighting, and generate distant LODs. They also take over when the compute queue fills. Set `STAGE_CPU_MESHING=1` before launch to compare CPU-only meshing. Unset the variable to restore automatic GPU selection. Offline export uses the synchronous CPU mesher.

To measure loading at radius 64 with a local Java save, run the following in PowerShell with `STAGE_CPU_MESHING` unset.

```powershell
$env:STAGE_BENCH_WORLD = 'C:\path\to\save'
cargo test --locked --release -p stage-session --lib saved_world_throughput -- --ignored --nocapture
```

The benchmark runs CPU, hybrid, hybrid, CPU with a simulated 16 ms consumer. Compare the loaded chunk and geometry counts along with the elapsed times. Timings include region reads, decoding, scheduling, and meshing. They exclude asset loading, viewport uploads, acceleration structure builds, and drawing.

For an end-to-end OptiX measurement, use the native viewport benchmark on Windows.

```powershell
cargo run --locked --release -p stage-gui --features optix-cuda -- --world "$env:STAGE_BENCH_WORLD" --benchmark-radius 256 --benchmark-viewport target/viewport.json
```

This opens a real window at radius 256 with a 16-chunk full-detail ring. Omitting `--benchmark-radius` selects 64 chunks. For a populated test radius, run `python scripts/viewport_stress.py` once and use `--world target/viewport-stress`. This creates about 1.3 GiB of synthetic Anvil data. Use a fresh cache folder for a cold run and reuse it for a warm run. Timing starts when the save opens, after graphics initialization. The report records the first path-traced preview, when streaming drains, and when the viewport displays the final scene revision. The window closes after a framebuffer readback. Only timings and counters are saved. Compare runs with `success=true`, matching chunk counts and matching viewport sizes. The final frame is the first sample of the loaded scene, before progressive refinement. Worker and UI timings overlap. `--benchmark-vram <MB>` sets the VRAM limit of the run, and `terrain_mb` reports what the terrain used.

The viewport keeps terrain geometry on the active rendering backend. Switching between path tracing and raster or hybrid ray tracing rebuilds meshes from resident columns in the background. The version badge and `stage --version --verbose` include a Git revision when built from a checkout.

## Preview

The viewport and the export have separate settings. The **Preview renderer** menu in the viewport and **Look** in the inspector offer three ways to work:

- **Automatic** draws in raster while the camera moves or the timeline plays, and path traces when it stops. This is the default. Without OptiX it stays in raster.
- **Always path trace** keeps the path tracer on.
- **Manual** keeps the renderer you choose.

**Final preview** (**P**) renders the current frame like the export does, at full size. It leaves the preview settings alone. In projects with many clips it collects terrain from up to 12 earlier clips, so distant parts can differ slightly from the video. Press **Esc** to return to the viewport.

Projects from earlier versions start with the same settings for both.

## Export videos

Choose the settings in **Export** and click **Add to render queue**. The queue keeps a copy of the project, so you can go on editing or add more exports. They render one after the other. Open the queue with **Ctrl+R** to follow, cancel, restart, or remove them.

The queue is kept when Stage closes. Waiting exports come back paused. An export that was rendering is marked as interrupted and can be restarted from its first frame. Stage writes to a temporary file next to the destination and never replaces an existing video.

**Export** has two quality settings besides the codec and bitrate:

- **Anti-aliasing** renders each frame several times and averages the results, which smooths edges and stops distant terrain from flickering. The default is 8 samples. The viewport uses a faster filter in raster.
- **Motion blur** is a shutter angle for the movement of the camera, players, and mobs. 180° looks like film and 0° is off. Shadows of players and mobs are not blurred.

Choose **PNG sequence** or **EXR sequence** to get a folder with one picture per frame. Both can include the **Depth** and **Masks of players and mobs** for compositing. EXR keeps linear light. Depth ignores water.

## Lighting and visibility

In **Look**, select **Vibrant Visuals** or **Vanilla**. Choose **Manual clock** to set the time and rain directly, **Replay clock** to follow the recording, or **Sky cues** to animate the sky. To add or update a cue, set the time and rain and click **Set Sky Cue** at the playhead.

Open **Block lights** in **Look** to adjust torch, lantern, sea lantern, and other block light levels independently. **Full-detail distance** in **World** sets the radius in chunks before Stage switches to lower-detail meshes.

**Ray tracing** needs a GPU backend with hardware ray queries. Stage rasterizes the replay materials and traces nearby opaque terrain for additional sunlight shadows and contact shading. Choose it for the viewport under **Preview** and for videos under **Export → Lighting**. Both use the same block light levels. **Raster** is used automatically on unsupported devices.

**Shadow detail** in **World** sets the sharpness of sun shadows. Higher values need more GPU memory.

Vibrant Visuals includes adjustable bloom, directional light streaks, lens flares, vignette, and chromatic fringing. Use **Visibility** to hide players, mobs, or items and vehicles. Both the look and visibility apply to the viewport and video exports.

**Color table (LUT)** in **Look** applies a `.cube` file to the finished picture. HDR and EXR exports leave it out.

**Names of players** and **Names of mobs** in **World** show names above their heads, also in exports. Names behind solid blocks are hidden.

Item frames and dropped items use the models of the game. Filled maps appear as the map item, and a few items without a simple model, such as chests and beds, appear as small boxes.

## Update Stage

Stage checks GitHub Releases on startup. Open **Updates** to check again or install an available build. The updater verifies the download against GitHub's SHA-256 digest and replaces the running executable for the next launch. Save your project and restart Stage after installation. Set `STAGE_GITHUB_TOKEN` (or `GITHUB_TOKEN`) if you hit GitHub's unauthenticated rate limit.

## Architecture

Stage is organized as 18 Rust crates in one workspace.

- **Core libraries** include `stage-types`, `stage-edit` (shared editing commands and undo), `stage-replay`, `stage-assets`, `stage-world`, `stage-render`, `stage-nvidia`, `stage-encode`, `stage-session`, and `stage-automation`.
- **UI libraries (`version = "0.0.0"`):** `stage-ui` (theme & shared widgets), `stage-ui-timeline`, `stage-ui-viewport`, `stage-ui-inspector`, `stage-ui-left-rail`, `stage-ui-modals`.
- **Binaries (`version.workspace = true`):** `stage-gui` (`stage`) and `stage-resolve-worker`. `stage-automation` also builds `stage-mcp`.

### GPU memory limit

The VRAM setting in the world inspector limits the terrain on the GPU. The path tracer also keeps 512 MB of the device free for render targets and the denoiser. When the loaded world does not fit, Stage lowers its detail: distant terrain becomes coarser first and the full-detail ring shrinks toward the camera. With LODs turned off it shortens the view instead. Detail returns in the viewport when the limit grows or the camera reaches lighter terrain. An export only ever lowers detail, so it cannot flicker between two levels.

### Path tracing backends

The path tracer has one shared core in `crates/stage-render/native/pt`. It holds the sampling, materials, sky, water, fog and bounce loop. `stage-nvidia` (OptiX) and `stage-metal` include it and add only ray tracing calls, memory and denoising. Change the look in the core, so every backend gets it.

To check that a core change leaves the picture alone, save reference frames before it and compare afterwards on the same NVIDIA GPU.

```powershell
$env:STAGE_PT_DUMP = "$PWD/target/pt-reference"
cargo test --locked -p stage-nvidia --features optix-cuda --test pt_reference -- --nocapture
```

Then make the change, unset `STAGE_PT_DUMP`, set `STAGE_PT_COMPARE` to the same folder and run the test again.

## Build from source

Install stable Rust, then run:

```sh
cargo build --locked --release -p stage-gui
```

For the NVIDIA path tracer on Windows, install the CUDA Toolkit and OptiX SDK, then run `cargo run --locked --release -p stage-gui --features optix-cuda`. Close any running copy of the target executable before rebuilding it.

The CPU path tracer needs no particular graphics card. Unpack [Embree 4](https://github.com/RenderKit/embree/releases), set `EMBREE_ROOT` to its folder, and build with `--features embree-cpu`. It has no denoiser, so use more samples than with OptiX. Stage uses it when no other path tracer is available. In a build with both, set `STAGE_PATH_TRACER=cpu` to choose it. The light pattern under water differs from OptiX because its random numbers depend on the processor. Keep `embree4.dll` and `tbb12.dll` next to the executable.

On Windows, run `target\release\stage.exe`. Windows release builds statically link the MSVC CRT (`.cargo/config.toml`). A regular Cargo build uses an FFmpeg already installed on your system. To reproduce the bundled build, run `bash scripts/build_ffmpeg.sh target/bundled-ffmpeg` with the native compiler, CMake, Ninja, GNU Make, NASM, and pkg-config, then set `STAGE_BUNDLED_FFMPEG` to the absolute path of the resulting executable and pass `--features stage-session/bundled-ffmpeg` to Cargo.

CI checks (`fmt`, strict Clippy with `-D warnings`, and locked workspace tests) live in [ci.yml](.github/workflows/ci.yml). Tag releases reuse warmed dependency caches from [release-cache.yml](.github/workflows/release-cache.yml) and cached FFmpeg bundles in [release.yml](.github/workflows/release.yml).

The binary is in `target/release/`. On Linux, install the desktop build dependencies used by [the release workflow](.github/workflows/release.yml).
