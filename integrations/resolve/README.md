# Stage for DaVinci Resolve Studio

The Stage OpenFX generator renders a Flashback replay ZIP or a saved Stage project as a standalone clip on the Edit page. The plugin targets Windows x64, Resolve Studio 20.2.3, and SDR Rec.709 timelines.

## Install on Windows

Close DaVinci Resolve Studio, double-click `Install-Stage-for-Resolve.exe`, and approve the Windows administrator prompt. Then open Resolve. On the **Edit** page, open **Effects Library → Open FX → Generators**. Clear any active library search or filter, then look for **Stage**.

## Build from source

Install Rust, Visual Studio C++ x64 build tools, and Resolve Studio with its Developer SDK. From the Stage repository, run `scripts\build_resolve_plugin.ps1` in PowerShell. The script uses the OpenFX headers that ship with Resolve and builds `target\resolve-plugin\Stage.ofx.bundle` with its Stage worker inside. Keep that folder intact.

Run `scripts\build_resolve_plugin.ps1 -Package` to create the installer and the manual-install ZIP in `target\resolve-plugin`.

For manual installation, copy the bundle into `C:\Program Files\Common Files\OFX\Plugins` and restart Resolve. For a test session, you can launch Resolve from PowerShell with `OFX_PLUGIN_PATH` set to the absolute path of `target\resolve-plugin`. That setting applies only to processes launched from that PowerShell session.

## Edit and deliver

1. Drag **Stage** from **Effects Library → Open FX → Generators** onto the Edit timeline.
2. Select the clip and open **Inspector → Video → Generator**. Click **Import Flashback Replay** and choose a Flashback ZIP. Each Stage clip can open its own ZIP. Use **Browse Stage Project** to bring in an already edited `.stage.json` project. Keep the source files accessible and install the matching Minecraft client for its vanilla assets.
3. Trim or extend the clip. Directly imported replays play at their recorded speed. **Source Offset (s)** moves the point where Stage starts sampling. Moving the clip on the timeline preserves its source timing. Requests outside the source hold the nearest endpoint.
4. Drag the numeric sliders in the Inspector to adjust camera offsets, FOV, exposure, or timing. Enter a value directly for larger offsets. Enable the time-of-day or rain switches to override the source sky. **Reload Stage Source** rereads the file while retaining Resolve keyframes.
5. Render from Resolve’s Deliver page. Use Resolve’s render cache for playback on heavier scenes.

## Fly the camera in the viewer

Select the Stage clip and switch the timeline viewer to **Open FX Overlay**. Click the center reticle to activate camera controls. Drag in the viewer to look around, use **W/A/S/D** to move, and use **Q/E** to descend or rise. Press **Esc** or **Enter**, or click outside the viewer, to leave camera mode and keep your changes.

Viewer navigation updates the same position and rotation offsets as the Inspector. If an offset is already animated, navigation edits that offset at the current frame. The reticle and instructions appear in the viewer overlay only.

## Loading a source

The replay and project pickers show a cancellable progress window for the first frame. The five stages cover opening the source, starting graphics, loading Minecraft assets, preparing replay and terrain, and rendering. With **Open FX Overlay** visible, Stage can also show the current loading stage over the viewer during a cold load. Loading feedback stays out of the exported frames.

## Verify the host

Run the build script with `-Probe` to build `target\resolve-probe\StageGeneratorProbe.ofx.bundle`. Use its **Stage Generator Probe** clip to verify that Resolve passes source-relative frame numbers after trims and moves. The brightness control is keyframeable. This probe uses synthetic frames and runs without Minecraft assets.
