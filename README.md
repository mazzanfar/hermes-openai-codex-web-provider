# Hermes OpenAI Codex Web Provider

Standalone, search-only web provider for [Hermes Agent](https://github.com/NousResearch/hermes-agent). It calls OpenAI's native Responses `web_search` tool using the ChatGPT/Codex OAuth credentials already managed by Hermes. It does not require the Codex CLI or a separate search API key.

## Requirements

- Python 3.14
- Hermes Agent 1.0.8 or newer in the 1.0 series
- A ChatGPT account with Codex access
- A Codex model ID accepted for that account

## Install

Use the Hermes plugin installer to install from GitHub and enable the plugin:

```bash
hermes plugins install mazzanfar/hermes-openai-codex-web-provider --enable
```

This is the only supported installation method. Hermes checks the running
release against `plugin.yaml`. Both Hermes v1.0.7 and v1.0.8 report version
1.0.6 to pip, so the wheel does not register a plugin.

Authenticate with the existing Hermes Codex provider:

```bash
hermes auth add openai-codex --type oauth
```

## Configure

Add the plugin settings and select its explicit backend ID in `~/.hermes/config.yaml`:

```yaml
plugins:
  entries:
    openai-codex-web:
      settings:
        model: gpt-5.6-terra
        timeout: 90

web:
  search_backend: openai-codex-web
```

`model` is required and intentionally has no default because accepted model IDs
depend on the ChatGPT account. `timeout` defaults to 90 seconds.

The provider supports search only. Configure a separate `web.extract_backend`
if you also use `web_extract`.

## Development

With pytest and Hatchling installed, run the native plugin validator and tests:

```bash
hermes plugins doctor . --ci
python -m pytest
```

