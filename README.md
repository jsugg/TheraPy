# TheraPy

An AI companion you talk to, out loud or in writing, to get to know yourself
better: your moods, your thought patterns, your energy and routines. It
remembers your conversations, and over time it points out patterns you might
not see on your own. It was designed with autistic adults in mind, and suits
anyone who prefers plain, direct conversation.

It runs on your own computer and works from your desktop browser or your
phone, in Spanish, English or Portuguese.

By default, Anthropic's Claude writes the replies, so Anthropic receives the
text of your conversations; voice recordings stay on your computer. You can
switch to OpenRouter, which passes your conversations to the company hosting
the model you pick, or to Ollama, which writes the replies on your own
computer so no conversation text leaves it. TheraPy is
early software, built and maintained by one person.

> [!IMPORTANT]
> **Not therapy.** TheraPy is not a therapist and does not diagnose. It draws
> on cognitive-behavioral therapy, occupational therapy and coaching, without
> claiming to be any of them. If you are in crisis, contact local emergency
> services or someone you trust, or find a helpline at
> [findahelpline.com](https://findahelpline.com).

<p align="center">
  <a href="#before-you-start">Set&nbsp;up&nbsp;TheraPy</a> ·
  <a href="#on-your-phone">On&nbsp;your&nbsp;phone</a> ·
  <a href="#your-data">Your&nbsp;data</a>
</p>

<p align="center">
  <img src="docs/images/hero.webp" width="560" alt="Development preview of TheraPy on two phones. Left: a conversation with Luna, who reflects back that an unanswered email takes energy all day and asks what happens when you think about opening it. Right: Alder, warm and grounded, ready to talk">
</p>

The image shows a development preview. This version offers Rowan and Luna;
the interface and companion choices differ from the preview.

## How it talks with you

- **It listens first.** It's designed to reflect back what it heard before
  offering anything. Once something is understood, it may question a thought
  pattern or hold you to a goal you set. If you seem overwhelmed, it grounds
  you first.
- **It keeps things plain.** It aims for short replies, one question at a
  time, no hidden meanings and no pressure to make small talk.
- **You pick an avatar.** Choose Rowan or Luna. This changes the portrait
  and colors; both use the same conversation policy, voices and memory.
- **It doesn't chase you.** No streaks, no guilt nudges. It only reaches out
  if you ask it to.
- **It can point you to help.** If you mention self-harm or acute crisis,
  it's designed to stop coaching and show crisis contacts: yours, if you add
  them during setup, or emergency services.

The aim: after a month of regular use, you know at least one true thing about
yourself that you hadn't noticed before.

## What it does

- **Voice and text together.** Talk or type in the same conversation, switch
  whenever you like, and interrupt a reply by speaking. Push-to-talk or
  hands-free.
- **Your language.** It follows the language you're speaking, even
  mid-conversation, or you can pin one.
- **Memory across conversations.** When a conversation ends, it's summarized
  in the background, and later conversations start with what it learned. You can browse, rename,
  continue or delete past conversations.
- **Memory you can correct.** Review what it has learned about you, confirm or
  reject each item, and name topics it must never learn about you or never
  bring up first. Conversations themselves are kept as they were.
- **Reflections and check-ins (early).** It suggests observations for you to
  confirm or dismiss, and can check in on a schedule you choose.
- **Your own reading (early).** Import articles or notes (PDFs, scanned pages)
  for it to draw on.

Planned: noticing how you sound, not only what you say, through speech
emotion recognition, in development as a separate project,
[ser](https://github.com/jsugg/ser).

## Before you start

TheraPy is built for one person, running it on a computer they control.

> [!WARNING]
> **No login.** Anyone who can reach TheraPy can read and listen to everything
> in it. Docker publishes port 8000 on all host interfaces, so other devices
> may be able to reach it. Before starting, restrict access to your own
> devices, or change the app's port mapping in `compose.yaml` to
> `127.0.0.1:8000:8000` for local access and Tailscale Serve. The optional
> voice relay publishes port 3478 over UDP and TCP. It uses the public
> fallback password `therapy-local` unless you set `THERAPY_TURN_PASSWORD`
> in `.env`; `make up` does not generate one. Never forward ports 8000 or
> 3478 on your router. See [deployment guidance](docs/deploy.md) for proxy
> configuration and relay access.

You need:

- Linux or macOS with `git`, `make` and
  [Docker](https://docs.docker.com/get-docker/) with Compose. On macOS,
  `xcode-select --install` provides `git` and `make`. Windows hasn't been
  tested.
- A microphone. The browser asks for it even if you only type.
- About 5 GB of free RAM and 10 GB of disk space.
- One of:
  - an [Anthropic API key](https://console.anthropic.com/) (paid per use,
    separate from a Claude.ai subscription),
  - an [OpenRouter](https://openrouter.ai/) API key, or
  - [Ollama](https://ollama.com/), to keep everything on your computer.
- [Tailscale](https://tailscale.com/download), if you want to use it from your
  phone.

## Run it

1. Get the code and create your settings file:

   ```sh
   git clone \
     https://github.com/jsugg/TheraPy
   cd TheraPy
   cp .env.example .env
   ```

2. Open `.env` in a text editor and choose who writes the replies:
   - **Anthropic, the default:** add your key.

     ```dotenv
     ANTHROPIC_API_KEY=sk-ant-...
     ```

   - **OpenRouter:**

     ```dotenv
     THERAPY_LLM=openrouter
     OPENROUTER_API_KEY=sk-or-...
     ```

   - **Ollama:** follow [Keep everything on your
     computer](#keep-everything-on-your-computer), then come back to step 3.

3. Recommended: in `.env`, add the crisis contacts TheraPy shows if you're in
   crisis. This example adds the US crisis line, 988; use your own:

   ```dotenv
   THERAPY_CRISIS_CONTACTS=[{"label":"Crisis line","value":"988"}]
   ```

   Add more contacts inside the brackets, separated by commas, up to 20, all on
   one line. Each contact must contain only `label` and `value`, with non-empty
   strings of at most 100 and 300 characters respectively. Without valid
   contacts, the crisis response uses `THERAPY_CRISIS_RESOURCES` if set,
   otherwise it points to local emergency services, listing 911 / 112 / 190,
   or a trusted person. It does not choose a number for your location.
   You'll check the configuration in step 5.

4. With Docker running, start the app in the background:

   ```sh
   make up
   ```

   The first start downloads speech and search models and can take several
   minutes. Run `make status`. It's ready when `therapy` shows
   `healthy`, and the first reply can take a little longer while models finish
   loading. If it doesn't get there, open **If it doesn't start, or replies
   fail** below.

5. If you added crisis contacts in step 3, open
   <http://localhost:8000/api/crisis-resources>. It's a short JSON page, and
   the labels you entered should appear in `contacts`. Malformed settings
   return HTTP 503 with an error in `detail`; an empty `contacts` list means
   no structured contacts were loaded. Fix `.env` and run `make up` again
   after changes. The crisis response retains its fallback even if this
   configuration check returns an error.

   Then open <http://localhost:8000>. Allow microphone access when the browser
   asks; TheraPy needs it to connect, even if you only type. Type or talk to
   start; telling it how today went is enough. Only what you say aloud is kept
   as audio, on your computer (see [Your data](#your-data)).

For the phone relay, follow [On your phone](#on-your-phone). For unattended
operation and reverse proxies, see [deployment guidance](docs/deploy.md).

To stop TheraPy, run `make down`; your data stays. To update it, run
`git pull`, then `make up`. Other settings are described in
[`.env.example`](.env.example).

<details>
<summary>If it doesn't start, or replies fail</summary>

- `make logs` shows what the server is doing and why it failed.
- If replies fail, check `make logs` for provider errors. With Anthropic or
  OpenRouter, check the API key in `.env` and that the account has credit. With Ollama, check that it's running and the model
  is downloaded. Then run `make up` again.
- If port 8000 is taken, stop whatever is using it and run `make up` again.

</details>

### Keep everything on your computer

With [Ollama](https://ollama.com/), replies are generated on
your computer and no conversation text leaves it. Start Ollama (the macOS
app, or the `ollama` service that the Linux installer sets up), then download
TheraPy's default local model, `pedrolucas/smollm3:3b-q4_k_m`, a small one
that speaks all three languages and runs without a GPU:

```sh
ollama pull pedrolucas/smollm3:3b-q4_k_m
```

In `.env`:

```dotenv
THERAPY_LLM=ollama
OLLAMA_BASE_URL=http://host.docker.internal:11434/v1
```

With `THERAPY_LLM=ollama` and no `THERAPY_LLM_MODEL`, TheraPy uses that model.
To use another model you've pulled, add `THERAPY_LLM_MODEL=<its name>`.

TheraPy's Docker setup points `host.docker.internal` at your computer, on
Linux too. But on Linux, Ollama only listens on the computer itself by
default, so Docker can't reach it. The fix below makes it listen on all addresses, which lets
other devices on your network use Ollama too; only do this on a network you
trust:

```sh
sudo mkdir -p /etc/systemd/system/ollama.service.d
sudo tee /etc/systemd/system/ollama.service.d/host.conf <<'EOF'
[Service]
Environment="OLLAMA_HOST=0.0.0.0:11434"
EOF
sudo systemctl daemon-reload
sudo systemctl restart ollama
```

If you run `ollama serve` yourself instead, start it with
`OLLAMA_HOST=0.0.0.0:11434 ollama serve`.

Then continue from step 3 of [Run it](#run-it).

Expect replies to take several seconds without a GPU. Small local models also
follow TheraPy's conversation style less closely: replies can run long and ask
several questions at once.

## On your phone

TheraPy is tested on Android with Chrome; iPhone hasn't been tested yet.
You need TheraPy running on your computer, and Tailscale on both the computer
and the phone, signed into the same account.

Phones only allow the microphone and app installs over HTTPS.
Tailscale gives your computer an HTTPS address that only devices on your
Tailscale network can reach.

Before connecting from the phone, set a private relay password in `.env`,
for example the output of `openssl rand -hex 32`:

```dotenv
THERAPY_TURN_PASSWORD=<your-generated-password>
```

Keep the default relay username `therapy`, which the Compose service uses.
Apply the password to the app and start the single TURN relay:

```sh
make up
docker compose up -d turn
```

`make up` starts only the app. Allow the phone to reach port 3478 over UDP
and TCP through Tailscale, and restrict that port to your own devices.

1. On the computer, run `tailscale up`. In the Tailscale admin console's
   [DNS page](https://console.tailscale.com/admin/dns), turn on MagicDNS and
   HTTPS certificates.
2. Serve TheraPy on its own port, so it doesn't clash with anything else on
   the computer:

   ```sh
   tailscale serve --bg --https=8001 \
     http://127.0.0.1:8000
   ```

   `tailscale serve status` shows the address, ending in `.ts.net:8001`.
   Set `THERAPY_TRUSTED_PROXIES` to the actual app-facing proxy IP as
   described in [Reverse-proxy deployments](docs/deploy.md#reverse-proxy-deployments),
   then run `make up` to apply the setting.
3. On the phone, open that address in Chrome, allow microphone access, and
   type or talk to start. To add TheraPy to your home screen, open Chrome's menu (⋮) and choose
   **Install app**.

<details>
<summary>If the phone setup doesn't work</summary>

- **The phone can't connect, or voice doesn't work:** the phone reaches
  TheraPy through the relay on port 3478 over UDP and TCP. Check that
  `docker compose ps` shows `turn` running, that the app and relay use the
  same password, and that the computer's firewall lets the phone reach that
  port over Tailscale. See the [relay check](docs/deploy.md#phone-voice-relay).
- **Chrome doesn't offer to install:** after you uninstall the app, Chrome
  stops prompting for a while; use **Install app** in its menu. If the menu
  doesn't have it either, use TheraPy in a Chrome tab; it works the same.
  DuckDuckGo can't install apps like this one.

</details>

## Your data

- **Kept on your computer:** in Docker's `therapy-data` volume, your
  conversations, recordings of what you said, what it has learned about you,
  and documents you import. Recordings are kept
  so planned emotion recognition can look back at past conversations. There's
  no setting to turn recording off yet; deleting a conversation deletes its
  recordings.
- **Sent out:** with Anthropic, Anthropic receives each conversation, what
  TheraPy remembers that is relevant, and any document passages it uses. With
  OpenRouter, OpenRouter and the company hosting the model you pick receive
  them. With Ollama, your conversations aren't sent to any AI provider. Speech
  recognition, the spoken replies and document reading always run on your
  computer. Phone notifications never
  include what was said.
- **Yours to take or erase:** in the app, **Your data** exports your
  conversations, recordings, what it has learned and your imported documents
  to one file, restores such a file, or erases them from your computer.

## Contributing

Questions and bug reports go in
[issues](https://github.com/jsugg/TheraPy/issues). To work on TheraPy, see the
[developer guide](docs/dev-quick-start.md).

## License

[MIT](LICENSE)
