# With and without the skill

| Test | Model | With the skill | Without | Out of |
|---|---|---|---|---|
| [three-candidate-features](three-candidate-features/) | Sonnet 5.6 | 12.0 | 12.0 | 12 |
| [three-candidate-features](three-candidate-features/) | Opus 5.6 | 12.0 | 11.7 | 12 |
| [client-field-list](client-field-list/) | Sonnet 5.6 | 20.0 | 20.0 | 20 |
| [client-field-list](client-field-list/) | Opus 5.6 | 20.0 | 20.0 | 20 |

Each score is the average of three runs, each marked by two markers. With three runs a side, a gap under a point can be chance.

## How it was run

- 24 December 2026, in Claude Code subagents that do not load the author's own settings.
- Both sides got the same task and files. The only difference: one side was first told to read the skill files as of commit `312e1bb`, as "a guide for this kind of work, use what helps".
- The scoring sheet was written before any run. It was written by an agent that had read the skill, so it may favour what the skill looks for.
- Two Opus 5.6 agents marked the answers without being told which side wrote them. They got the answers in opposite orders.
- Every run is published here, whichever way it went. An earlier round on a smaller model is left out, because it is no longer the kind of model people use for this.
- All data is invented.
- `client-field-list` tests `client-signal-triage`; `three-candidate-features` tests `ml-feature-evaluator`.

## What is in each folder

- `task/`: what both sides were given
- `scoring-sheet.md`: the sheet the markers used
- `answers/`: all answers, named by model, side and run
- `marks.csv`: every score from both markers
