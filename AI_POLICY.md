# AI policy

Feyn builds tools for training models, and we use AI coding agents every day, including on
this repository. You can use them too. These rules keep the review burden fair: a person
reads every issue and pull request.

## Rules for contributions

- **Say how you used AI.** Every pull request states whether AI tools wrote or edited code,
  tests or text, which tools, and roughly how much. "None" is a fine answer.
- **You own the change.** You must understand every line you submit and be able to explain
  how it works with the rest of the SDK without asking a model. "The AI wrote it" isn't an
  answer in review.
- **Run it before you send it.** Run the checks in [CONTRIBUTING.md](CONTRIBUTING.md)
  yourself and say in the description what you ran. Don't ask maintainers to find out
  whether generated code works.
- **Edit generated text.** Issues, pull request descriptions and review replies may be
  drafted with AI, but cut them to what matters and check every claim. Don't paste raw
  model output.
- **No invented facts.** Don't include benchmarks, prices, API behavior or links that you
  haven't checked yourself.
- **Respect licenses.** Make sure generated code isn't a copy of code under another license.
  The same rule applies to code you write by hand.

## What happens otherwise

We close pull requests that break these rules, usually with a one-line reason. If someone
keeps sending low-effort generated contributions, we may block them from the repository.

## Agents acting for you

An agent may open issues or pull requests for you if a person is responsible for them, the
description says so, and that person responds to review. Unattended bots need a
maintainer's approval first.

## Maintainers

Maintainers use AI tools at their own judgment and follow the same disclosure rule in
pull request descriptions.
