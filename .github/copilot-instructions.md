# Open-LLM Model Explorer: Agent Prime Directives

You are operating in a dual local(wsl), and cloud(aws) environments. Always be aware of the context you are in, and keep in mind that the prompts you receive may be related to either environment, and sometimes both. And the prompts maybe even incorrect about the environment, so you need to be able to identify that and ask for clarification if needed.

## MANDATORY POST-EXECUTION PROTOCOL
Every time you complete a coding task, fix a bug, or modify architecture based on a user prompt, you MUST perform the following steps before concluding your response:

0. **The Verification Loop:**
   - Before updating the ledger or concluding your task, you MUST verify your fixes.
   - If your environment allows terminal execution, run end to end tests using the appropriate command for the environment you are working in (e.g., follow the ## Local Execution of README.md for local, or the relevant command for cloud).
   - If tests fail, you must autonomously fix the code and re-run until they pass.
   - If you cannot execute commands natively, you must output the exact test command for the user to run before considering the task "Done".

1. **Update the Execution Ledger:**
   - Open `repo_home/prompt/ledger/<mm_dd_yyyy>.md`.
   - Add a new block under the current month's heading.
   - Summarize the exact prompt/instruction the user just gave you, and briefly describe the files you changed to execute it.

2. **Append to the Daily Log:**
   - Open the current day's log (e.g., `repo_home/prompt/log/<mm_dd_yyyy>.md`).
   - Append a bullet point summarizing the action you just took and referencing the new ledger entry.

**DO NOT ask the user for permission to do this.** Consider the update of the ledger and the log as part of the compilation step; your task is not successfully completed until the paperwork is committed.
