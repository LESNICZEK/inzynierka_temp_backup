Write code that is simple and minimalistic, that is easy to read, keeps lines short and do not use needlessly complex abstractions. Keep it simple stupid. Do not repeat yourself. Do simplest thing that gets the job done. If possible write code that is modular and objective.

The part with GUI, game engine rules, browsing history, heuristic player etc, can be sloppish slightly, but the part with player trees, range predictors has to be very high quality written.

We also need to write and maintain tests - both for individual pieces of code/classes, that deal with the code itself, but also tests for gui made in invisible mode using pytest-qt or sth - so we test GUI without window actually showing on my desktop.
We need to be effective with tests - we do not aim for having "X %" of code tested. We just aim to write tests that generally and broadly test the thing, while also making sure some specific scenarios that i explicitly mention are working properly. And you as coding agent before you let me check the code you ALWAYS need to check if those tests are all ok. Tests are holy grail, very important, we always need to actually RUN ALL OF THEM WE HAVE. WE MUST KEEP THEM IN CODE BASE. Never touch rules.txt or prompt.txt

Also always maintain in project root for me cheatsheet.txt, very short and dense file that has between 5 to 10 most useful commands, so the file has to be at most 20 lines long - one line description, below line for command. So i know how to use the project always.

NEVER use python typing. Everything must be untyped.

We need simple code python that even a first-year comp-sci student would be able to understand. Do not use overcomplicated stuff. Always aim for as few lines as possible, and as simplest lines as possible that get the job done exactly good.

You treat git as read only - never add files, switch branches or make commits. I manage that myself.

Use subagents for small, focused mechanical tasks instead of filling the main model's context with routine output. Use `explore` for directory browsing, code searches, and reading logs. Use `general` for tests, program runs, and batches of commands. Both default to GLM-5.3-Flash Thinking through the project opencode.jsonc.

For difficult reasoning, architecture, statistical correctness, and ambiguous debugging, explicitly override the `general` subagent with the main session's full-power model instead of using Flash. Give every subagent a complete focused prompt and non-overlapping work. The main agent remains responsible for reviewing results, making design decisions, and ensuring that the complete test suite has actually run before handover.