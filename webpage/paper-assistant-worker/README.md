# OmniQEC paper assistant

This directory contains the paper-grounded assistant behind the "Ask OmniQEC" panel
on the project page. The default development command is fully local: it performs the
same deterministic lexical retrieval as the production Worker but does not log
in to Cloudflare or call a model.

## Local mock

```bash
npm install
npm run types
npm test
npm run dev
```

The service listens on `http://127.0.0.1:8787`:

- `GET /health`
- `POST /chat` with `{ "message": "...", "history": [...] }`

Only `http://localhost:8000` and `http://127.0.0.1:8000` are accepted browser
origins by the mock configuration.

## Production

`wrangler.jsonc` uses the Workers AI binding `AI` with the model
`@cf/zai-org/glm-4.7-flash`. GLM sometimes never answers a call, so each call
has a time limit (12 s, then 14 s) and a hung or failed first call is answered
by `FALLBACK_MODEL` (`@cf/meta/llama-3.3-70b-instruct-fp8-fast`); both limits
together stay under the page's 30 s timeout. Allowed browser origins are the two local `:8000`
origins and `https://grahamyan.github.io` (the project page).

Deploy once from this directory with your own Cloudflare account:

```bash
npx wrangler login
npx wrangler deploy
```

Wrangler prints the Worker URL (`https://omniqec-paper-assistant.<subdomain>.workers.dev`).
Put `<that URL>/chat` into `data-production-endpoint` on the `<aside class="assistant">`
element in `webpage/index.html`. Until that attribute is set, the public page shows
"Ask OmniQEC is coming soon." instead of opening the assistant.

The knowledge base in `src/knowledge.ts` is a set of short excerpts of the current
manuscript; update it when the paper changes. No model credential is stored in the
front end or this directory.
