# TagGUI WebUI

The WebUI runs on the Windows desktop and uses the same image formats,
tag separator, and captioning models as TagGUI. It edits UTF-8 caption files
with the same basename as each image. The Qt launcher is still `run.bat`.

## Start on Windows

1. Open PowerShell in the TagGUI checkout. With the TagGUI venv in place,
   install the WebUI dependencies and copy the config example.

   ```powershell
   .\venv\Scripts\python.exe -m pip install -r requirements-webui.txt
   Copy-Item .\webui_config.example.json .\webui_config.json
   ```

2. Edit `webui_config.json` and set `allowed_roots` to the directories you
   want to browse and edit. Use forward slashes in Windows JSON paths, as in
   `"allowed_roots": ["D:/path/to/images"]`. Paths relative to the config
   file also work. Keep the config outside the allowed roots.
3. Run the launcher.

   ```powershell
   .\start_webui.bat
   ```

4. Open [http://127.0.0.1:7870](http://127.0.0.1:7870) on the desktop.
   Use the token printed at startup or set `auth_token` in the config.

The config defaults are `0.0.0.0` and `7870`. Use `--host` and `--port`
to override them or `--config` to load another config file. Press Ctrl+C
in the launcher console to stop the server.

## Token and data access

Enter the token on the Sign In screen. You can also open `/?token=YOUR_TOKEN`
on first visit to set the cookie and redirect to a clean URL.
API clients can send `Authorization: Bearer YOUR_TOKEN`.
Set `TAGGUI_WEBUI_TOKEN` to override the config token. A blank setting
generates a new token on every server start. Use a persistent random token
if you want existing sessions to survive restarts.

The token grants read and write access to all configured roots. Directory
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

- Pick a root and open a folder. Enable **Subfolders** to include nested
  images. The grid has two to six columns and loads thumbnails as needed.
  Thumbnails stay in the local `.webui-cache/` directory on the desktop.
- Filter by text or exact tag. Select a tag in **Tag Counts** to filter by it.
  Open an image to view its preview and edit its caption. Previews are
  limited to 2,048 pixels on the longest edge. The editor displays the
  current tag separator, including any trailing space.
- Open **Caption Job**. Pick a model, caption position, and device. Choose
  **Run Selected** or **Run Entire Folder**. The latter includes images
  hidden by the filter. **Do not add to tags** shows captions in **Job Log**.
- Captioning uses models already in TagGUI's configured models directory
  or the local Hugging Face cache. If a model is unavailable locally, the
  job reports a load error. Only one job runs at a time. **Cancel Job**
  takes effect when the current model call returns. Captions already saved
  remain on disk. **Job Log** lists image errors and the job continues.

Run the synthetic WebUI and desktop tests with
`venv\Scripts\python.exe -m pytest -q` after installing
`requirements-dev.txt`.
