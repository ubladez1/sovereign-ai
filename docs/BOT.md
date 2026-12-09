# Sovereign AI Bot Mode (optional add-on)

Sovereign AI Bot Mode is an optional add-on in the same Sovereign AI repo. It turns Sovereign into a bot that runs entirely on your PC. It has lasting memory, a morning brief, a watched Inbox folder, read-only mail and calendar, Home Assistant device control, and a sandboxed Python runner. You open it from your phone in Open WebUI over Tailscale. None of it needs a cloud assistant. The jobs inbox lets an outside assistant or script hand SAI jobs through a folder. The base Sovereign AI install does not turn any of this on: you add Bot Mode as a separate step with `scripts\windows\install-bot.ps1`, and each feature has its own on/off switch in `config\sai_bot.json`.

## On/off switches

All Bot Mode features are **off by default**, even after `install-bot.ps1` runs. Turn on only what you want in `Documents\Sovereign AI\config\sai_bot.json`. If that file does not exist, everything is off.

| Feature | Switch in `sai_bot.json` | Default | Where it is honored |
|---|---|---|---|
| Morning brief | `routines.morning_brief` | off | `sai_bot.py brief` (task `SovereignAI-MorningBrief`) skips when off |
| Inbox watch | `routines.inbox_watch` | off | `sai_bot.py inbox` (task `SovereignAI-InboxWatch`) skips when off |
| Jobs inbox | `routines.jobs_inbox` | off | `sai_bot.py jobs` (task `SovereignAI-JobsWatch`) skips when off |
| Mail (read-only) | `mail.enabled` | off | Agent tools and the morning brief |
| Calendar (read-only) | `calendar.enabled` | off | Agent tools and the morning brief |
| Code runner | `code_runner.enabled` | off | `run_python` agent tool (each run still asks you first) |
| MCP files tools | `mcp_servers.files.enabled` | off | Tool bridge in chat |
| Home Assistant | `mcp_servers.home.enabled` | off | Tool bridge in chat (each device action still asks you first) |

A switched-off routine writes one line to `_work\bot-logs\sai_bot.log` and exits. `sai_bot.py check` lists every switch. Open WebUI Memory is an Open WebUI setting, not a Bot Mode switch.

Nothing here uses extra GPU memory. The routines load the chat model only when they run, the same way a chat does, and fall back to Ollama when llama-server can't start.

## How it fits together

| Phase | What it does | How it is triggered |
|---|---|---|
| 1. Memory | Facts you enter in Open WebUI Memory are added to every Sovereign chat (up to 2,000 characters). | Every chat. |
| 1. Morning brief | Reads today's calendar, mail headers from the last 24 hours, new Inbox summaries and job results, and `Notes\brief_notes.md`. Writes `Summaries\Morning_Brief_<date>.md`. | Task Scheduler `SovereignAI-MorningBrief`, daily (default 06:30). |
| 1. Inbox watch | Each new or changed file in `Inbox\` (txt, md, csv, json, html, docx, pdf) gets a summary in `Summaries\Inbox\<name>_summary.md`. Large files are summarized in parts. | `SovereignAI-InboxWatch`, every 5 minutes. A file is skipped until it has been unchanged for 30 seconds. |
| 2. Tool bridge | A small MCP client inside the agent (`lib/tool_bridge.py`). Tools from local MCP servers show up as `mcp_<server>_<tool>`. The template includes the official filesystem server, read-only and limited to the Sovereign AI subfolders. | Chat, on the agent, chat, web and files routes. |
| 3. Jobs inbox | A job file dropped into `Jobs\inbox\` runs through Sovereign. The result goes to `Jobs\done\<id>.result.md`, plus `<id>.summary.txt` (at most 3 sentences) and `<id>.status.json`. | `SovereignAI-JobsWatch`, every 2 minutes. |
| 4. Mail and calendar | `read_mail`, `read_mail_message` and `read_calendar` agent tools, all read-only. | Chat, and the morning brief. |
| 4. Home Assistant | Home Assistant's own MCP server through the bridge, limited to the devices you expose to Assist. Every device action asks you first. | Chat only. |
| 5. Code runner | The `run_python` tool runs one `.py` file from the Sovereign AI folder in a fresh `Scratch\run_<time>_<name>\` folder. | Chat only, after you approve each run. |

Open WebUI Automations could also run the brief, but it is not verified that an Automation runs the Sovereign agent loop. Task Scheduler is used instead because it is predictable.

## Security model

- Everything listens on `127.0.0.1` only. The routines refuse any model address that isn't `127.0.0.1` or `localhost`. Your phone reaches Open WebUI only through `tailscale serve`.
- Read-only is the default. There is no mail-sending code at all. The mailbox is opened with IMAP EXAMINE and messages are fetched with `BODY.PEEK`, so nothing is marked read. The calendar client can only GET a feed, or REPORT and PROPFIND on CalDAV.
- Sends, deletes, device actions and code runs are gated. The agent asks through Open WebUI's confirmation dialog (`__event_call__`) and goes ahead only if you click Confirm. If you decline, close the dialog, or let it time out (5 minutes), the action is refused.
- Unattended runs never act. Routine requests carry `sai_unattended` and have no browser session, so the pipe refuses every gated tool. The Ollama routine backend has no tools at all.
- The agent's file tools cannot read or write `config\`, and cannot write in `Jobs\`. So the agent can't change its own allowlists or queue jobs for itself.
- Secrets live in `%USERPROFILE%\.sovereign-ai\secrets\`, one value per file, outside the Sovereign AI folder. No agent tool, MCP files server or code run can read them. You can use the environment variable `SAI_SECRET_<NAME>` instead. Nothing is stored in the repo or in `sai_bot.json`.
- Each MCP server needs an explicit `allow` list, and tools that aren't on it are hidden. Only tools on `read_tools` run without approval. Path arguments must stay inside the Sovereign AI folder and out of `config\`. `deny_arg_values` blocks things like the `lock` domain.
- Email text, documents and job files are treated as untrusted data. They are fenced in `<data>` tags, and the model is told never to follow instructions inside them.
- The code runner uses `python -I -B` with a minimal environment (no tokens), a timeout (default 60 s, maximum 300 s), no shell, and output caps. It also installs an audit hook that blocks starting processes, network sockets, ctypes, winreg and `_winapi` (raw Windows file and process handles, which would otherwise bypass the file checks or end other programs). The same hook blocks writes, deletes and renames outside the run folder, and reads outside the run folder and the Python install. This is defense in depth on top of your approval. It is not a virtual machine.
- Models stay US or allied only. The default chat model is `gemma4:26b-a4b-it-qat`.

## Install on the PC

Run these in PowerShell as your normal user, from the repo folder.

1. Update the engine files and set up Sovereign AI Bot Mode (optional, separate from the base install):

   ```powershell
   git pull
   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\install-bot.ps1 -BriefTime 06:30
   ```

   This does the following:
   - Creates `Inbox`, `Scratch`, `Notes`, `Summaries\Inbox`, `Jobs\{inbox,working,done,failed}`, `config\state` and `_work\bot-logs` under `Documents\Sovereign AI`.
   - Creates the secrets folder, readable only by your Windows user.
   - Copies `config\sai_bot.example.json` to `Documents\Sovereign AI\config\sai_bot.json`. An existing file is never overwritten.
   - Copies `lib\` into `open-webui-data\lib`.
   - Makes a small Python 3.11 environment at `%LOCALAPPDATA%\AIStack\sai-bot-venv` with `pypdf` and `tzdata`.
   - Registers the three scheduled tasks. They run hidden, with limited rights, one instance at a time.
   The MCP files tools (`mcp_servers.files`) start the official filesystem server with `npx`, so they also need Node.js LTS (`winget install OpenJS.NodeJS.LTS`). Without it the bridge reports "'npx' was not found on PATH" and the rest of Bot Mode works as before.
2. Re-import or paste `openwebui\functions\sovereign_pipe.py` in **Admin > Functions**, then restart Open WebUI. The pipe now passes the approval dialog to the agent.
3. In Open WebUI, set up Memory:
   - In **Settings > Personalization**, turn Memory on and add the facts you want remembered.
   - Leave any automatic or background memory review off. Sovereign only uses memories you entered yourself.
4. Create the API key the routines use:
   1. In **Admin Settings > Authentication**, turn **API Keys** on.
   2. Turn **API Key Endpoint Restrictions** on, with the allowed endpoints `/api/chat/completions,/api/v1/chat/completions`. This applies to every key, so a leaked key can only chat.
   3. In **Settings > Account > API keys**, create a key and save it as the file `%USERPROFILE%\.sovereign-ai\secrets\owui_api_key`.

   Use your own account's key so the brief sees your memories. Without a key, the routines call Ollama directly. That still works, but without memory or the Sovereign pipe.
5. Phone access, if you haven't already set it up: `tailscale serve --bg 8080`. Open WebUI keeps listening on `127.0.0.1:8080`, and Tailscale serves it only to your tailnet.
6. Check the setup. This prints which features are on and which secrets are set, never their values:

   ```powershell
   & "$env:LOCALAPPDATA\AIStack\sai-bot-venv\Scripts\python.exe" "$env:USERPROFILE\open-webui-data\lib\sai_bot.py" check
   ```

7. Try each routine by hand. Logs go to `Documents\Sovereign AI\_work\bot-logs\sai_bot.log`.

   ```powershell
   $py  = "$env:LOCALAPPDATA\AIStack\sai-bot-venv\Scripts\python.exe"
   $bot = "$env:USERPROFILE\open-webui-data\lib\sai_bot.py"
   & $py $bot brief
   & $py $bot inbox
   & $py $bot jobs
   ```

To undo: unregister the `SovereignAI-*` scheduled tasks, delete `config\sai_bot.json` (which turns every Bot Mode feature off), and re-import the previous pipe.

## Phase 4 credentials and values

Turn on `mail.enabled`, `calendar.enabled` or `mcp_servers.home.enabled` in `sai_bot.json` only after you've added that feature's values.

| Feature | Where | What to put there |
|---|---|---|
| Mail | `sai_bot.json` → `mail.host`, `mail.port`, `mail.username` | IMAP server, port 993, and your full email address. Gmail: `imap.gmail.com`. |
| Mail | secret file `imap_password` | An **app password**, not your normal password. Gmail: Google Account > Security > 2-Step Verification > App passwords. IMAP access must be on. |
| Calendar (simplest) | secret file `calendar_ics_url` | The calendar's **secret iCal address**. Google Calendar: Settings > your calendar > Integrate calendar > "Secret address in iCal format". This feed is read-only. |
| Calendar (CalDAV instead) | `calendar.caldav_url`, `calendar.caldav_username` + secret `caldav_password` | For iCloud, Fastmail or Nextcloud. Google CalDAV needs OAuth, so use the iCal address for Google. |
| Calendar | `calendar.timezone` | Optional, for example `America/New_York`. Empty means the PC's time zone. |
| Home Assistant | `mcp_servers.home.url` | `http://<your-HA-address>:8123/api/mcp` |
| Home Assistant | secret file `home_assistant_token` | A long-lived access token (HA profile > Security > Long-lived access tokens). |
| Routines | secret file `owui_api_key` | The Open WebUI API key from step 4 above. |

Home Assistant setup:
1. In **Settings > Devices & services > Add integration**, add **Model Context Protocol Server** and pick the **Assist** API.
2. In **Settings > Voice assistants > Expose**, expose only the devices Sovereign may control, for example lights, fans or a robot vacuum.
3. Don't expose locks, alarms, garage doors or cameras. The template also refuses the `lock`, `alarm_control_panel` and `camera` domains, and any call that says "unlock" or "disarm".

The bridge itself never listens on a port. It only connects out to Home Assistant.

### Why a self-written mail/calendar client instead of pim-mcp

`pim-mcp` is a capable single binary with a `--read-only` mode, but its README calls it early-stage. Using it means trusting and re-reviewing a third-party Go codebase on every update, and read-only is just a flag. `lib/pim_readonly.py` is a few hundred lines of standard-library Python with no send or write code at all. A proxy refuses every IMAP command except LOGIN, EXAMINE, UID SEARCH, UID FETCH (PEEK only) and LOGOUT. The tests check all of this.

## Jobs inbox (jobs from an outside assistant or script)

A job is either:

- a `.json` file: `{"instruction": "Summarize the attached report in 5 bullets", "files": ["Inbox/report.pdf"]}`. The files must be inside the Sovereign AI folder, at most 10, and never in `config\`.
- a `.md` or `.txt` file whose whole text is the instruction.

An outside assistant or a script (or you) drops the file into `Documents\Sovereign AI\Jobs\inbox\`. Within 2 minutes the watcher does the following:
1. Moves the file to `Jobs\working\`.
2. Runs it through Sovereign, unattended: no sends, no device actions, no code.
3. Writes `Jobs\done\<id>.result.md`, `<id>.summary.txt` and `<id>.status.json`, and moves the job file to `Jobs\done\<id>.job.json`.

A failed job ends up in `Jobs\failed\` with its error in the status file. The sender only needs to read the summary file.

## Code runner

1. Ask Sovereign to write a script, for example `Scratch/analyze.py`, and then run it. You can attach input files from the Sovereign AI folder, such as `Inbox/data.csv`.
2. Open WebUI shows a confirmation with the script's first 1,500 characters and the input files.
3. When you approve, the script and its inputs are copied into a new `Scratch\run_<time>_<name>\` folder and run there. The script opens inputs by bare file name and writes outputs next to itself.

The Python used is the one running Open WebUI, unless `code_runner.python` is set.

## Files

```
lib/bot_config.py            Settings + secrets (env or %USERPROFILE%\.sovereign-ai\secrets)
lib/bot_tools.py             Agent tools for mail, calendar, run_python, MCP; approval helpers
lib/tool_bridge.py           MCP client (stdio + Streamable HTTP), allowlists, guards
lib/pim_readonly.py          Read-only IMAP, iCal and CalDAV
lib/code_runner.py           Sandboxed run_python
lib/sai_bot.py               Scheduled routines: brief, inbox, jobs, check
config/sai_bot.example.json  Config template (no secrets)
scripts/windows/install-bot.ps1
tests/test_bot_phase*.py
```

## Not yet verified on the PC

- The approval dialog in Open WebUI 0.13.5: whether `__event_call__` returns `True` or `False` for the `confirmation` event type, and whether `session_id` is in the pipe metadata for browser chats. If `session_id` is missing, the pipe treats the chat as unattended and gated tools are refused, so it fails safe.
- Whether Open WebUI passes the extra `sai_unattended` body field to the pipe. API calls have no session either way, so they count as unattended.
- Home Assistant's MCP tool names and its Streamable HTTP replies on your HA version.
- The Windows behavior of the code-runner audit hook and of `npx` launching through the bridge. The tests ran on Linux.
- The persistent Open WebUI settings for API keys (set them in the UI as described above).
