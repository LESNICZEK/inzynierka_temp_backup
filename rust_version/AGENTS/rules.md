# Working rules

Work in rust_version. Treat Git as read-only. The owner manages branches, staging and commits. Leave the sibling project, rules.txt, prompt.txt and the original research references untouched.

Prefer small Rust functions with concrete data structures. Keep betting rules in game.rs. Think in two or three seats. Keep heads-up assumptions explicit in model, tree and search code. Avoid adding layers for unsupported variants.

Read DOCUMENTATION/architecture.md before changing research behaviour. For conceptual ALMM changes, check the paper and MATLAB example listed there. Document which decisions come from our poker adaptation. Never add a prescribed bluff, slow play or exploitation rule to ALMM.

Preserve the server log, decision archives, approved observer logs and four October calibration sources. Use fresh output paths for experiments. Never import generated hands into player IDs. Score decisions before learning the hand. A player's policy may use its own card and public events only.

Keep tests in the repository. Run make test before handing off changes. Exercise UI paths without opening a window on the user's display. Check both Tauri targets when changing the shell or packaging. Describe unverified paths and differences honestly.

Keep this directory, TUTORIAL.md and cheatsheet.txt current. The cheat sheet contains 5–10 commands, each with a one-line description and a one-line command, at most 20 lines total. Files under DOCUMENTATION/archive are historical inputs only.
