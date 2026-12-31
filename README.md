<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo-light.svg" width="320" alt="Deglare">
  </picture>
</p>

<p align="center">
  Reduce screen reflections on glasses in photos, videos and webcam feeds.<br>
  Runs locally on Linux. Use the terminal controls or call it from a script.
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#commands">Commands</a> ·
  <a href="#webcam-monitor">Webcam</a> ·
  <a href="#samples">Samples</a> ·
  <a href="#terminal-controls">Controls</a> ·
  <a href="#performance">Performance</a> ·
  <a href="#virtual-camera">Virtual camera</a> ·
  <a href="#how-it-works">How it works</a>
</p>

<p align="center">
  <img src="assets/terminal.png" width="700" alt="Deglare in Mono with a video selected and correction set to 85 percent">
</p>

## Install

Run these commands with [uv](https://docs.astral.sh/uv/) installed.

```sh
git clone https://github.com/idanfath/deglare
cd deglare
uv tool install --python 3.12 '.[gui]'
deglare
```

Webcam features need Linux, and the [virtual camera](#virtual-camera) setup needs systemd. Omit `[gui]` for the smaller OpenCV-only installation. Use `uv run --python 3.12 --extra gui deglare` to try the local checkout without installing the command. Python 3.11–3.13 is supported. Video needs FFmpeg and ffprobe on your PATH, with libx264 and AAC encoding. HDR input also uses zscale and tonemap. On Linux, OpenCV needs the system OpenGL and GLib runtime libraries.

## Commands

```sh
deglare list
deglare start
deglare live --device 0 --mirror
deglare photo portrait.jpg --compare -o check.png
deglare video interview.mov --eco --fps 15 -o review.mp4
```

<p align="center">
  <img src="assets/command.png" width="700" alt="Processing a clip from the shell with the Eco profile at 15 fps">
</p>

Run `deglare start` to open the webcam with your saved settings or the defaults. You can bind it to a desktop shortcut without a terminal. The `live`, `photo` and `video` commands ignore saved settings and leave them unchanged.

File commands run without a display unless you add `--preview`. Omit `-o` to save beside the input as `portrait-deglare.png` or `interview-deglare.mp4`. Existing files are protected. Choose PNG, JPEG or WebP for photos and MP4, MOV or MKV for videos. Video output uses H.264 and includes the first audio track as AAC when available.

**Side by side** (`--compare`) puts the original on the left and the correction on the right. It doubles the width of the saved file or camera feed. Turn it off for a single corrected image. Try `--strength 0.5` if the lenses look too dark or too warm.

## Webcam monitor

Run `deglare live --device 0` or select **Webcam** and press **F5**. The native monitor opens in **Split** view. Drag the divider across your glasses to compare the original on the left with the corrected feed on the right. Choose a different camera at the top. Use the slider to adjust correction or the reset button to return to 85%.

| Key | Action |
| --- | --- |
| B | Cycle Original, Split and Corrected |
| Z | Inspect lenses while a face is tracked, or return to full frame |
| M | Mirror the camera feed |
| F | Toggle fullscreen |
| S | Save a full-resolution corrected PNG in your Pictures/Deglare folder |
| Esc | Leave fullscreen, then close the monitor |
| Q | Close the monitor and release the camera |

Inspection zoom and the divider only affect your monitor. The virtual camera receives the corrected feed with your current mirror and strength settings. Starting with `--compare` adds **Pair** view and sends both images to the virtual camera. Snapshots always save the entire corrected frame without controls.

Use `--basic` for a simple preview window. It is also the fallback when PySide6 is absent. File processing, terminal samples and `--virtual --no-preview` do not load PySide6.

**Noisy webcams:** Deglare may not suit a webcam with a lot of noise, which is common in dim rooms. The lenses can flicker and faint reflection shapes can remain. More light on your face helps. Clean footage, such as a phone recording, gives better results.

## Samples

Choose **Video** and press **P** for one frame or **V** for a looping clip. Enter a start time in seconds, `MM:SS` or `HH:MM:SS.sss`. Clips default to five seconds in the menu and can be up to 30 seconds long.

```sh
deglare video interview.mov --sample 00:30
deglare video interview.mov --sample 00:30 --duration 5
deglare video interview.mov --sample 30 --duration 5 --preview
deglare video interview.mov --sample 30 --compare -o frame.png
deglare video interview.mov --sample 30 --duration 5 --save-sample
```

Kitty displays images inline. Other terminals use Chafa if installed, or coloured half blocks. Use `--preview` for a separate window. Playback is silent and uses an in-memory preview up to 960 × 720 per side at up to 15 fps. No preview files remain on disk.

| During review | Action |
| --- | --- |
| B | Cycle comparison, corrected and original |
| + or − | Adjust correction by five percentage points |
| Space | Pause or resume |
| ← or → | Pause and step one preview frame |
| S | Save the sample and exit |
| Esc or Q | Return with the selected strength |

The review starts side by side. The **Side by side** setting or `--compare` determines the saved layout. **S** saves only the sampled range beside the input. **F5** in the main menu still processes the entire file. Saved clips use your output settings and include audio when available. For scripts, `--save-sample` or `-o` skips playback unless you add `--preview`.

## Terminal controls

Run `deglare`, choose a source, select a camera or enter a file path, then press **F5**. Open **Advanced** for tracking, output and preview settings.

| Key | Action |
| --- | --- |
| ↑ ↓ or Tab | Move between settings |
| ← → | Change a value |
| Enter | Edit a path or cycle a setting |
| Tab while editing | Complete a path |
| F5 or Ctrl+R | Start |
| r | Refresh cameras |
| t | Cycle Mono, Amber and Mint |
| q or Esc | Close the preview or exit the menu |
| Ctrl+C | Stop processing or close the webcam monitor |

The mouse works too. Click a label to select it, click its value to change it, or drag the correction bar. Scroll to move between settings. The theme name and the shortcuts at the bottom are clickable. Most terminals need Shift held down to select text while the menu is open.

The menu remembers your camera by name and saves settings in `~/.config/deglare/settings.json` or under `$XDG_CONFIG_HOME`. It opens on Webcam when available and forgets file paths on exit. **Advanced** has a **Reset settings** action that keeps your selected files and theme. The theme defaults to Mono and is saved separately in `theme`.

## Performance

Keep a 1080p feed while running face detection on smaller frames.

```sh
deglare live --device 0 --resolution 1920x1080 --fps 30 \
  --process-resolution 640x360 --process-fps 15
```

| Profile | Tracking size limit | Detections per second |
| --- | --- | ---: |
| `--eco` | 640 × 360 | 10 |
| `--balanced` (default) | 960 × 540 | 15 |
| `--quality` | 1280 × 720 | 30 |

Tracking flags override the profile. Deglare reuses the last eye positions between detections and corrects each output frame. Lower `--process-fps` to reduce detection work. Lower `--fps` to process fewer frames. A higher tracking rate helps when you move quickly.

The default video frame rate is the source average. Output uses a constant frame rate. Changing resolution preserves aspect ratio with padding. Live capture requests the selected size and frame rate from the camera. Actual throughput depends on the camera, CPU and scene.

## Virtual camera

Deglare adds a camera named **Deglare** while it runs and removes it when it stops. It never touches the virtual cameras of other apps. This needs [v4l2loopback](https://github.com/v4l2loopback/v4l2loopback) 0.13 or newer and a one-time setup, which loads the module at boot and lets the logged-in user add cameras. It also adds an **OBS Virtual Camera**, because OBS cannot add its own once the module is loaded:

```sh
sudo sh deglare/data/setup-camera.sh
```

```sh
deglare live --device 0 --virtual
```

Select **Deglare** in your call app. If the app still has it open when Deglare stops, the camera stays and the next start uses it again. Keep your usual microphone selected. Add `--no-preview` to run without a local window, or turn off **Preview** under **Advanced** in the menu once **Virtual camera** is on. If the camera list is empty, check for readable capture devices under `/dev/video*` and refresh with **r**.

With preview off in a terminal, use **←** and **→** to change correction by five percentage points, **M** to mirror and **Q** or **Ctrl+C** to stop. The status line shows correction and frame rate. Changes made during a menu or `deglare start` session carry over to the next run.

If another app holds the webcam, Deglare names it when possible. Turn off that app’s camera, start Deglare, then select **Deglare** in the app.

## How it works

The bundled [MediaPipe Face Landmarker](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) locates one face. OpenCV aligns a small region around both eyes. For each lens, Deglare measures your skin colour and the colour of the reflection, then removes the green or yellow light that no mix of skin and white can explain. White haze, clear frames and the whites of your eyes stay as they are. The measurements follow the exposure and white balance of the current video. In video, camera noise is averaged out before the correction and mostly added back afterwards, so the lenses match the skin around them. Movement shows at once. No face images are sent to a service.

Reflections that hide pupil detail cannot be reliably reversed. Strong glare, tinted lenses, rapid movement or looking away can leave artifacts. White reflections are left alone because they look like haze, the frame or a highlight. Faint outlines can remain around strong reflections. Check a short sample before processing a long recording.

## License

Deglare is available under the [MIT License](LICENSE).

`face_landmarker.task` is the MediaPipe Face Landmarker by Google, included unchanged under the [Apache License 2.0](deglare/data/face_landmarker.LICENSE). Google's model cards describe its [face detector](https://storage.googleapis.com/mediapipe-assets/MediaPipe%20BlazeFace%20Model%20Card%20%28Short%20Range%29.pdf), [face landmarks](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf) and [blendshapes](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Blendshape%20V2.pdf).
