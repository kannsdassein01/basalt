# CPU backends

A `backends` entry relays requests to an OpenAI-compatible server outside Basalt. It has two shapes: a pure
relay names the servers already running (`urls`); a supervised backend adds a `process` block, and Basalt starts
that llama-server itself, watches it and ends it with the server. Matching comes first: a request whose route —
or whose `model` name — matches a backend is relayed verbatim, before model resolution, and takes no turn, holds
no slot and touches no VRAM state.

```json
{
  "version": 2,
  "backends": [
    { "name": "decider", "urls": ["http://127.0.0.1:8093"], "models": ["decider-test"],
      "process": { "binary": "<pfad>/llama-server", "model": "<pfad>/<gguf>", "host": "127.0.0.1", "port": 8093,
                   "threads": 16, "ctx": 32768, "np": 4, "nice": 10,
                   "cores": [16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27],
                   "env": { "CUDA_VISIBLE_DEVICES": "" } } },
    { "name": "relay-lan", "urls": ["http://<host>:8000"], "models": ["qwen-32b"], "timeout_s": 60 }
  ]
}
```

Backends are config-file only: there is no command-line flag for them, and an entry without `--config` simply
does not exist.

- `name` names the backend; it must be unique, and it is what `POST /cpu-engine`, `/metrics` and the stats page
  show.
- `urls`: a non-empty list of http(s) URLs, tried in order. A 4xx answer passes through verbatim; a 5xx or an
  unreachable url moves to the next one; when every url failed, the last status (or `502` when none was seen)
  comes back in Basalt's error shape. A single url is never retried.
- `routes`: exact request paths relayed to this backend; each must start with `/`.
- `models`: model names in the request body that route here.
- `timeout_s`: the per-url timeout in seconds (default 30).
- `body_limit`: the response cap in bytes (default: the server's payload ceiling, `--max-payload-mib`, 256 MiB).
  An answer larger than it is a `413`. The request cap is the server's global ceiling plus a check against this
  value after the match.
- `process`: the supervised block below. `name` and `urls` are the only required keys.

## The `process` block

Basalt starts the child as `<binary> -m <model> --port P --host H -ngl 0 -t T -c C -np N -b B -ub U --no-webui`
and waits for its `/health`. The health url comes from this block, not from `urls`; a child bound to `0.0.0.0`
is reached at loopback.

- `binary`, `model`: the llama-server executable and the model file, both non-empty paths.
- `host` (default `127.0.0.1`) and `port` (default `8093`, a whole number 1..65535): where the child listens.
  `urls[0]` must name that host and port, or the start refuses the entry.
- `threads` (default 16), `ctx` (32768), `np` (4), `batch` and `ubatch` (8192): llama-server's own settings,
  each a positive whole number.
- `nice` (a whole number -20..19): the child's scheduling priority; a positive value keeps interactive work
  ahead of it.
- `cores`: the CPU ids the child may run on, a non-empty list of whole numbers 0 or more.
- `env`: string values merged over the server's environment — see [secrets](#secrets-never-in-config-or-docs).

`-ngl 0` keeps the child off the cards; `"env": { "CUDA_VISIBLE_DEVICES": "" }` is the belt-and-braces pattern
for a machine whose cards serve Basalt's own models.

## Matching and relaying

- A POST matches when its path is in `routes` or its body's `model` is in `models`. The first matching backend
  in config order takes it, before any model resolution; the router's own models never see a relayed request.
- A relayed request takes no turn, holds no slot and touches no VRAM state.
- `stream: true` is a `501` naming the backend's first url: relay streams are not implemented.
- The body is read once and relayed as raw bytes, query string included. Only these client headers are
  forwarded: `Content-Type`, `Accept`, `Anthropic-Version` and `Anthropic-Beta`.
- A request body larger than the backend's `body_limit` is a `413` after the match — the model name lives in the
  body, so no per-backend request cap is possible before it.

## What supervision does

Basalt listens first, then starts every engine in its own thread; a sidecar that cannot start never kills the
server. One supervisor thread per backend polls the child's `/health` every 2 s: a crash or an unhealthy child
is restarted with a 5 s backoff, the state reads `starting`, `running`, `restarting`, `stopped` or `failed`, and
`engine_restarts` counts the restarts. The child runs in its own process group under a death signal, so a
Basalt crash ends it kernel-side; the server ends every child as it stops. Without the `process` block the entry
stays a pure relay: Basalt never starts or ends the server it names.

Steering and figures live in [running the server](../running.md#steering-a-cpu-backend-post-cpu-engine):
`POST /cpu-engine` changes `cores`, `nice` and `threads` of a running engine, `GET /cpu-engine` and `/metrics`
(`backends`) report every backend's state, and the stats page shows the same in its Backends tab.

## Planning resources

- One port per backend: every `process.port` must differ, and `urls[0]` must reach its own child and nothing
  else.
- Give two supervised backends `cores` sets that do not overlap — children pinned to the same ids contend for
  them. On a 32-core box, for instance, the decider can take cores 16–27 and leave the rest to everything else.
- `nice` keeps a child out of the way of interactive work: the higher the value, the later it runs.
- RAM: the child is CPU-side (`-ngl 0`), so what it needs is the model file plus its KV cache (`ctx` slots of
  `np` conversations each). Size the box for the sum of every backend beside Basalt's own models.

## Adding another backend

Copy-paste template, placeholders and all (`<pfad>`, `<gguf>`, `<host>`, `<port>`, `<name>`, `<model-name>`):

```json
{ "name": "<name>", "urls": ["http://<host>:<port>"], "routes": ["/v1/chat/completions"],
  "models": ["<model-name>"], "timeout_s": 30,
  "process": { "binary": "<pfad>/llama-server", "model": "<pfad>/<gguf>", "host": "127.0.0.1", "port": <port>,
               "threads": 16, "ctx": 32768, "np": 4, "nice": 10, "cores": [0, 1, 2, 3] } }
```

Two worked examples:

1. A supervised GGUF, the shape the inference box runs as `decider-test`: llama-server on loopback at the default
   port 8093, pinned to cores 16–27 at `nice` 10, hidden from the cards, serving the model name `decider-test`.
2. A pure relay to a LAN endpoint (any OpenAI-compatible server, vLLM included): no `process` block, just the
   urls and what matches them —

```json
{ "name": "relay-lan", "urls": ["http://<host>:8000"], "models": ["<model-name>"], "timeout_s": 60 }
```

## Secrets: never in config or docs

The `process.env` block reaches the child's environment as written, which makes it a vector for secrets. Keep
credentials out of the config file and out of every example here: the file and its samples travel with the repo
and the box. Basalt's own API key is set on the command line only (`--api-key`); the config file refuses an
`api-key` key in its `server`, `engine` and `models` sections.