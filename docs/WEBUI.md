# TagGUI WebUI

The WebUI runs on the Windows desktop and uses the same image formats,
tag separator, and captioning models as TagGUI. It edits UTF-8 caption files
with the same basename as each image. The Qt launcher is still `run.bat`.

## Start on Windows

1. Open PowerShell in the TagGUI checkout. With the TagGUI venv in place,
   install the WebUI dependencies.

   ```powershell
   .\venv\Scripts\python.exe -m pip install -r requirements-webui.txt
   ```

2. Run the launcher. The config file is optional.

   ```powershell
   .\start_webui.bat
   ```

3. Open [http://127.0.0.1:7870](http://127.0.0.1:7870) on the desktop.
   Use the token printed at startup or set `auth_token` in the config.

The config defaults are `0.0.0.0` and `7870`. Use `--host` and `--port`
to override them or `--config` to load another config file. Press Ctrl+C
in the launcher console to stop the server.

### Optional config

Copy `webui_config.example.json` to `webui_config.json` to set these options.

| Setting | Default | Behavior |
| --- | --- | --- |
| `allowed_roots` | `[]` | An empty or omitted list exposes local fixed Windows drives. A non-empty list permits only those roots and their subfolders. Example `"allowed_roots": ["D:/path/to/images"]`. Configure explicit roots on other platforms. |
| `hf_home` | `null` | Set the Hugging Face cache directory. With `null`, the launcher uses `HF_HOME` if set, then `D:\hf_cache` if it exists, then the Hugging Face default. |
| `offline` | `false` | Set `HF_HUB_OFFLINE=1` when `true`. The default preserves any setting inherited from the environment. |

Relative values for `allowed_roots` and `hf_home` use the config file's directory.

## Token and data access

Enter the token on the Sign In screen. You can also open `/?token=YOUR_TOKEN`
on first visit to set the cookie and redirect to a clean URL.
API clients can send `Authorization: Bearer YOUR_TOKEN`.
Set `TAGGUI_WEBUI_TOKEN` to override the config token. A blank setting
generates a new token on every server start. Use a persistent random token
if you want existing sessions to survive restarts.

The token grants read and write access within the allowed roots. Set
`allowed_roots` to limit access to specific folders. Directory
symlinks, junctions, and linked files below a root are excluded. The desktop
and the WebUI work on the same sidecar files. Finish a pending edit in one
app before you edit the same image in the other.

## Install over Tailscale

1. Start TagGUI on loopback.

   ```powershell
   .\start_webui.bat --host 127.0.0.1
   ```

2. From another terminal, configure private Tailscale Serve on port `8444`.
   Port `443` is already in use on this host. Enable HTTPS for the tailnet
   if Serve prompts you. Use Serve only. Never use Funnel. [Tailscale Serve reference](https://tailscale.com/docs/reference/tailscale-cli/serve)

   ```powershell
   tailscale serve --bg --https=8444 http://127.0.0.1:7870
   ```

3. From a device connected to the tailnet, open the WebUI and sign in.
   [https://noble-zsix90.tail4b30fe.ts.net:8444](https://noble-zsix90.tail4b30fe.ts.net:8444)
4. On iPhone, open the HTTPS URL in Safari. Tap **Share**, then
   **Add to Home Screen**. Enable **Open as Web App**, if shown. Tap **Add**.
   If the installed app asks, enter the token again. [Apple's installation steps](https://support.apple.com/en-az/guide/iphone/iphea86e5236/26/ios/26)

The service worker keeps the app shell available offline. Browsing images,
editing captions, and running jobs require a server connection.

### Direct Tailscale IP

Use this option for direct HTTP access over the tailnet. Use the HTTPS Serve
URL for PWA installation on your phone.

```powershell
$tagguiTailscaleIp = (tailscale ip -4).Trim()
.\start_webui.bat --host $tagguiTailscaleIp
```

Open `http://TAILSCALE_IP:7870`. If Windows Firewall blocks the direct
connection, run the following in an elevated PowerShell. The loopback Serve
setup does not require an inbound rule for `7870`.

```powershell
$tagguiTailscaleIp = (tailscale ip -4).Trim()
New-NetFirewallRule -DisplayName 'TagGUI WebUI over Tailscale' -Direction Inbound -Action Allow -Protocol TCP -LocalAddress $tagguiTailscaleIp -LocalPort 7870 -RemoteAddress '100.64.0.0/10'
```

## Browse and caption

- Select **Browse Folders**. Start from a drive or paste an absolute path into
  **Folder Path** and select **Go**. Use the breadcrumbs, **Back**, or **Up**
  to navigate. Row counts cover images directly in each folder. A `+` marks a
  partial count. Select **Open This Folder** to load the grid. Enable
  **Subfolders** to include nested images.
- Select **Pin** to save a shortcut. Tap a pinned or recent folder to
  open it directly. The WebUI shares pins and the last 10 recent folders across
  devices in `.webui-state.json` and restores the last opened folder on launch.
  **Clear Recent** clears the shortcuts and keeps the last opened folder.
- The grid has two to six columns and loads thumbnails as needed.
  Thumbnails stay in the local `.webui-cache/` directory on the desktop.
- Filter by text or exact tag. Select a tag in **Tag Counts** to filter by it.
  Open an image to view its preview and edit its caption. Previews are
  limited to 2,048 pixels on the longest edge. The editor displays the
  current tag separator, including any trailing space.
- Open **Caption Job**. Pick a model, caption position, and device. Choose
  **Run Selected** or **Run Entire Folder**. The latter includes images
  hidden by the filter. **Do not add to tags** shows captions in **Job Log**.
- Captioning checks TagGUI's configured models directory and the Hugging Face
  cache. With offline mode enabled, a model missing from local storage causes
  a load error. Only one job runs at a time. **Cancel Job**
  takes effect when the current model call returns. Captions already saved
  remain on disk. **Job Log** lists image errors and the job continues.

### Krea character presets

In **Caption Job**, select a **Krea Character** preset to load the model,
prompt, and generation settings used by the desktop app. The three presets
set different hair policies. They start with **Overwrite all tags** as the
caption position. You can edit the settings before you run the job.

Changing **Hair** or **Glasses** rebuilds the prompt while a Krea preset is
selected. Select **Custom** to keep the current settings and turn off prompt
rebuilding. Enter a **Trigger Word** to prefix each generated caption once.
**Identity Leak Cleanup** uses the local LoRA Dataset Studio (LDS) cleanup
rules. If LDS is unavailable, captioning continues without cleanup.

Run the synthetic WebUI and desktop tests with
`venv\Scripts\python.exe -m pytest -q` after installing
`requirements-dev.txt`.
