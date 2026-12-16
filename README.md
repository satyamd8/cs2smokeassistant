# CS2 Smoke Assistant

CS2 Smoke Assistant recognizes a map and spawn by comparing a screenshot with
local reference screenshots. It supports OBS WebSocket source capture for
hotkey-triggered recognition, a small local viewer for manually supplied smoke
lineups, and file-based screenshot testing. Recognition uses two experimental approaches:

- **pHash** compares perceptual hashes using Hamming distance (lower scores are
  closer).
- **ORB** matches local image features with OpenCV's BFMatcher and a ratio test
  (higher normalized match scores are closer).

Both approaches rank every spawn, aggregate multiple reference scores using
the median, and report the strongest individual reference. A result is labeled
unknown when the best spawn does not pass its algorithm's confidence threshold.
Real-game accuracy depends on the screenshots and must be tuned against your
own collected dataset; the defaults are starting points, not guarantees.

## Scope

OBS mode captures only the configured OBS source. It does not read or control
the CS2 process, read game memory, inject code, or automate game input. The app
has no frontend or browser functionality.

## Setup

Use Python 3.10 or later. From this project directory, create and activate a
virtual environment, then install the dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The dependencies include OpenCV, Pillow, imagehash, NumPy, `obsws-python`,
`pynput`, and `python-dotenv`. Run the tests with:

```powershell
python -m unittest discover -s tests -v
```

## Configure OBS WebSocket

OBS Studio 28 and later includes the WebSocket server. In OBS, open
**Tools > WebSocket Server Settings**, enable the server, and note the port
(default `4455`). Keep authentication enabled and set a password. For earlier
OBS releases, install the compatible obs-websocket 5.x plugin.

Add or select the OBS source that captures CS2, then create a `.env` file in
the project root (beside `requirements.txt`) by copying the example:

```powershell
Copy-Item .env.example .env
```

Edit `.env` with your local settings:

```dotenv
OBS_HOST=host-ip
OBS_PORT=port-number
OBS_PASSWORD=your-local-OBS-password
OBS_SOURCE=source-name
CS2SA_HOTKEY=<ctrl>+<alt>+z
CS2SA_PREVIOUS_HOTKEY=<alt>+<f6>
CS2SA_NEXT_HOTKEY=<alt>+<f7>
# OBS_SAVE_DIR=./captures
```

Set `OBS_SOURCE` to the exact, case-sensitive source name in OBS.
`OBS_HOST` and `OBS_PORT` default to `127.0.0.1` and `4455`. `OBS_PASSWORD`
defaults to an empty string; only leave it unset if OBS authentication is
disabled. The hotkey defaults to Ctrl+Alt+S; pynput formats such as `<f8>` or
`<ctrl>+<shift>+s` can be used to change it. Global lineup navigation defaults
to Alt+F6 for Previous and Alt+F7 for Next. Configure these with
`CS2SA_PREVIOUS_HOTKEY` and `CS2SA_NEXT_HOTKEY`; navigation hotkeys cannot use
Ctrl, Space, WASD, or arrow/navigation keys. To save captures for debugging,
uncomment and configure `OBS_SAVE_DIR`.

The application loads `.env` when starting either OBS mode, with `.env` values
taking precedence over matching system environment variables. Keep your
password private: `.env` is ignored by git. Do not commit it.

## Test OBS capture and listen for the hotkey

Start OBS with its WebSocket server enabled, then test a single source capture
without running recognition:

```powershell
python -m cs2_smoke_assistant --obs-test
```

The test prints the captured source and image dimensions. If `OBS_SAVE_DIR` is
set, it also saves the screenshot there. If OBS is unavailable or the source
name is invalid, the command prints an actionable error.

Start the global hotkey listener to capture and recognize on Ctrl+Alt+S:

```powershell
python -m cs2_smoke_assistant --listen
```

`--listen` opens a movable Tkinter lineup viewer. Move it to a second monitor
if desired. The configured hotkey captures from OBS, then the existing
recognizers look up lineups by matching the recognized map and spawn IDs. Use
Alt+F6 and Alt+F7 to browse previous/next lineups even while the game has focus.
The viewer's Previous/Next buttons or left/right arrow keys also work when the
viewer has focus. A confident result is required; if recognition is uncertain
or the algorithms disagree, no lineup lookup occurs and the viewer reports that
status. If the spawn has no registered images, the viewer says so instead of
closing. Missing or corrupt lineup images are skipped during database loading
or reported by the viewer if they become unavailable later.

The listener processes one capture at a time; close the viewer or press Ctrl+C
in the terminal to stop it. Capture or recognition errors are printed, and the
listener remains available for another attempt. The reference and lineup paths
can be changed with `--references`, `--lineups`, and `--lineup-database`.
`--listen` uses the same preprocessing options, algorithm selection, and
thresholds as file mode. `--obs-test` and file-based screenshot testing remain
available without opening the viewer.

The existing screenshot-testing command is unchanged:

```powershell
python -m cs2_smoke_assistant path\to\screenshot.png
```

## Collecting reference images

Add your own screenshots under `database/references/<map>/<spawn>/`. The map
and spawn directory names become the returned map and spawn identifiers. Keep
multiple screenshots of the same spawn in its directory to make matching more
robust:

```text
database/
    references/
        dust2/
            ct_spawn_1/
                reference_01.png
                reference_02.png
            t_spawn_1/
                reference_01.jpg
        mirage/
            ct_spawn_1/
                reference_01.png
```

Use screenshots collected from the same game/map conditions as your test
screenshots. Include different views only when they still clearly correspond
to the same spawn. Do not mix unrelated locations in a spawn directory.
Supported image extensions are BMP, JPEG, PNG, TIFF, and WebP. The repository
contains no generated reference screenshots; the empty reference folder is
valid and results in a clear CLI message.

## Smoke lineup database

Spawn reference images and lineup images are kept separately. Existing files
under `database/references/` are not moved or changed. Add lineups under
`database/lineups/<map>/<spawn>/`; the starter `database/lineups.json` is empty
and contains no example lineup data. A lineup record connects to a spawn using
the exact map and spawn directory identifiers:

```text
database/
    references/
        mirage/
            t_spawn_1/
                1.png
    lineups/
        mirage/
            t_spawn_1/
                a_site_smoke.png
    lineups.json
```

Use the importer to register an existing image. It validates the image, copies
it to the matching lineup directory without overwriting existing files, creates
a unique ID from the name, and updates `database/lineups.json`:

```powershell
python -m cs2_smoke_assistant --import-lineup `
  --map mirage `
  --spawn t_spawn_1 `
  --name "A Site Smoke" `
  --image "C:\path\to\my\a_site_smoke.png" `
  --instructions "Stand at the marked spot, aim at the reference point, and throw."
```

`--instructions` is optional. Map and spawn IDs must be safe directory names
using letters, numbers, dots, underscores, or hyphens. The JSON image path is
stored relative to `database/lineups/` with forward slashes so it remains
portable across operating systems. Existing lineup IDs are unique across the
database; importing a second lineup with the same name automatically adds a
numeric suffix. The importer does not download or generate lineup images.

The database has this shape; the importer adds the actual records:

```json
{
  "mirage": {
    "t_spawn_1": {
      "lineups": []
    }
  }
}
```

## Run recognition

Compare both algorithms (default) on the same screenshot:

```powershell
python -m cs2_smoke_assistant path\to\screenshot.png
```

Run one algorithm at a time:

```powershell
python -m cs2_smoke_assistant path\to\screenshot.png --algorithm phash
python -m cs2_smoke_assistant path\to\screenshot.png --algorithm orb
```

The output includes each algorithm's score direction, the identified spawn or
unknown, the top three spawn candidates, aggregated and best-reference scores,
and the reference path selected for each candidate.

## Preprocessing and confidence tuning

Reference and query images use the same operations: convert to 8-bit BGR,
optionally crop in original-image pixel coordinates, resize to a consistent
size, and optionally convert to grayscale. The default resize is `640x360`;
use a common resolution/aspect ratio for collected screenshots where possible.
Cropping can remove HUD areas from both sides of the comparison:

```powershell
python -m cs2_smoke_assistant path\to\screenshot.png --crop 0 40 1920 1000
```

Adjust output dimensions or thresholds to suit your data:

```powershell
python -m cs2_smoke_assistant path\to\screenshot.png `
  --resize 640 360 `
  --phash-max-distance 10 `
  --phash-min-margin 3 `
  --orb-min-score 0.08 `
  --orb-min-margin 0.03 `
  --top 5
```

The pHash threshold is a maximum Hamming distance from 0 to 64; lower is
stricter. The ORB threshold is a minimum normalized good-match score from 0 to
1; higher is stricter. A separate minimum score gap from the runner-up prevents
accepting two nearly tied spawn candidates. Lower the gap only if close-ranked
spawns are reliably distinguishable in your collection. Compare candidate
listings against held-out screenshots and adjust thresholds based on correct
and incorrect matches.
Matching is not guaranteed to identify a spawn if the reference set is too
small, the view differs substantially, or multiple spawns look alike.

Use another reference root with `--references path\to\references`. The expected
directory layout remains `<root>/<map>/<spawn>/<image>`.
