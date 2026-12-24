# Stage for DaVinci Resolve Studio

The Stage OpenFX generator puts Flashback replays, Minecraft worlds, and Stage projects on the Resolve Edit timeline. It renders with the same engine as the Stage app, including Vibrant Visuals, ray tracing, lens effects, block lights, and HDR output. The plugin targets Windows x64 and DaVinci Resolve Studio 20.

## Install or update

1. Download `Install-Stage-for-Resolve.exe` from the newest **Stage for DaVinci Resolve** release on [GitHub Releases](https://github.com/GermanCGArtist/Stage/releases).
2. Double-click it, click **Install**, and approve the Windows administrator prompt. If Resolve is open, setup waits until you quit it.

Setup installs the generator and, unless you clear the checkbox, the Stage editor with a Start menu entry. It also adds **Stage for DaVinci Resolve** to **Settings → Apps** so you can remove it there.

To update later, click **Check for Updates** in the Inspector under **About and Updates**. Stage downloads the new installer, verifies its checksum against GitHub, and starts it. Save your project and quit Resolve, and the update finishes on its own. Running a newer installer by hand works too.

## Add Stage to a timeline

1. On the **Edit** page, open **Effects → Open FX → Generators** and drag **Stage** onto the timeline. Clear any search in the Effects library if you don't see it.
2. Select the clip and open the **Inspector**. Under **Source**, click **Import Flashback Replay…**, **Open Minecraft World…**, or **Open Stage Project…**. A loading window shows each step and can be cancelled. The **Loaded** line then names the source, its length, its Minecraft version, and its cameras.
3. Trim or extend the clip. Replays play at their recorded speed and Stage projects at their authored timing. Worlds can run as long as you like.

Until a source is chosen, the clip shows a card that explains these steps.

## Inspector sections

- **Source** chooses and reloads the source. **Edit in Stage** opens it in the full Stage editor (see below). **Update After Saving in Stage** refreshes the clip when its project file changes.
- **Camera** follows the director cuts or locks to one camera with **Camera**. The offsets move, turn, and zoom the camera, and they can be keyframed. **Fly Speed** sets how far each key press moves in the viewer. **Reset Camera Offsets** clears them.
- **Timing** sets the **Start Offset** into the source and the **Playback Speed**.
- **Look** applies one of Stage's look presets, switches between Vibrant Visuals and Vanilla, changes the tonemapper, and adjusts exposure, contrast, saturation, vibrance, and bloom.
- **Sky and Weather** overrides the time of day, rain, and sun direction, and scales clouds, fog, and water reflections. **Sky Preset** shows a whole sky at once, such as an aurora, a blood moon, or a thunderstorm, with the time and weather it needs.
- **Sky Effects** sets stars, the Milky Way, shooting stars, the moon and its phase, the aurora, eclipses, halos, rainbows, lightning, and high clouds one by one. Turn on **Override Sky Effects** first.
- **Depth of Field** sets the focus distance and aperture. Use at least 32 anti-aliasing samples for a smooth blur.
- **Lens Effects** overrides light streaks, flares, vignette, and chromatic fringing.
- **Block Lights** scales torches, lanterns, glowstone, and the other light sources one by one.
- **Visibility** hides recorded players, mobs, or items and vehicles.
- **Render and Output** chooses the output (8-bit or 16-bit SDR Rec.709, HDR10 PQ, or HLG), the renderer (raster or ray tracing), and the draw distance. **Anti-Aliasing** sets the samples per pixel. Choose **Fast** or **Off** while editing on a slow GPU. **Motion Blur** is a shutter angle for camera movement, including your keyframed camera offsets. 180 looks like film and 0 is off.

Every number and checkbox can be animated with Resolve keyframes. The defaults keep the look stored in the source.

## Edit cameras, cuts, and looks in Stage

Click **Edit in Stage**. For a replay or world, Stage first saves a `.stage.json` project next to it (or in **Documents\Stage Projects** if that folder is read-only) and points the clip at that project. The Stage editor opens with it. Add cameras, cut between them, retime the replay, place sky cues, stack resource packs, or attach saved terrain. Then press **Ctrl+S**. When you return to Resolve, the clip reloads with your changes. Click **Reload Source** if a frame looks stale.

## Fly the camera in the viewer

Select the Stage clip and switch the timeline viewer to **Open FX Overlay**. Click the reticle in the center. Drag to look around, use **W/A/S/D** to move and **Q/E** to go down or up, and hold **Shift** to move four times as far. Press **Esc** or **Enter**, or click outside the viewer, to finish. Your moves land in the camera offsets, and if an offset is keyframed, they edit the key at the current frame.

A clip that has not been needed for 15 minutes frees its memory. It loads again the next time you view it.

While a source loads, the viewer overlay shows its loading step. Loading feedback never appears in renders.

## Remove

Open **Settings → Apps → Installed apps**, find **Stage for DaVinci Resolve**, and choose **Uninstall**. Your projects and replays are not touched.

## Build from source

Install Rust, the Visual Studio C++ x64 build tools, and Resolve Studio with its Developer SDK. From the Stage repository, run `scripts\build_resolve_plugin.ps1` in PowerShell. It uses the OpenFX headers that ship with Resolve and builds `target\resolve-plugin\Stage.ofx.bundle` with its render worker inside. Keep that folder intact. The plugin version comes from `integrations\resolve\VERSION`.

Run `scripts\build_resolve_plugin.ps1 -Package` to also build `Install-Stage-for-Resolve.exe` and the manual-install ZIP in `target\resolve-plugin`. The installer bundles the newest Stage Windows release as the editor. Pass `-EditorZip` to use a different Stage ZIP.

For a manual install, copy the bundle into `C:\Program Files\Common Files\OFX\Plugins` and restart Resolve. For a test session, launch Resolve from PowerShell with `OFX_PLUGIN_PATH` set to the absolute path of `target\resolve-plugin`.

Setup also accepts `/S` for a silent install, `/S /pluginonly` to skip the editor, and `/uninstall`.

## Verify the host

Run the build script with `-Probe` to build `target\resolve-probe\StageGeneratorProbe.ofx.bundle`. Its **Stage Generator Probe** clip checks that Resolve passes source-relative frame numbers after trims and moves. It uses synthetic frames and needs no Minecraft assets.
