# Security policy

## Reporting a vulnerability

Email **security@feyn.ai** with a description, the steps to reproduce it and the
`feyn-sdk` version. Please don't open a public issue for a security problem.

We reply within two business days and keep you updated until it's fixed. We credit
reporters in the release notes unless you ask us not to.

## Supported versions

Security fixes go into the latest minor release.

## Handling API keys

- The SDK reads your key from `FEYN_API_KEY` or `api_key=`. It sends it only to
  `FEYN_BASE_URL` (default `https://api.feyn.ai`).
- Never commit a key. If one leaks, revoke it in the dashboard and create a new one.
