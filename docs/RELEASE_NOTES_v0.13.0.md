# LLMRig v0.13.0

## Which model do you prefer when you can't see the label?

Run `pipx upgrade llmrig` after publication. Start Ollama, check `ollama list`,
and substitute two installed model tags in these examples.

~~~bash
llmrig battle llama3.2:1b llama3.2:3b
llmrig battle llama3.2:1b llama3.2:3b --prompt "Explain a deadlock in two sentences."
llmrig battle llama3.2:1b llama3.2:3b --prompts prompts.txt --context 8192 --tokens 1024
~~~

Type a prompt per round or prepare a UTF-8 file with one prompt per nonblank
line. Stay at the terminal to vote. Battle requests two independent generations
sequentially and shuffles labels each round. It shows answers side by side on wide terminals for ASCII text, or stacked otherwise, before
asking for A, B, or T (tie). S skips without revealing. Q ends the session.
A blank prompt ends interactive input.

After each vote, see the model tags, generation tokens per second and resident
size reported by Ollama after each answer. Resident size is a snapshot, not
peak memory. Unavailable metrics are labeled. At the end, compare parameter
counts and wins divided by votes, including ties and excluding skips.
An answer can identify itself. Results describe your preferences on those
prompts and do not establish general model quality.

Battle uses the Ollama server at 127.0.0.1:11434 regardless of OLLAMA_HOST.
It does not pull models or save prompts, answers or scores. Use a trusted
local server with cloud features disabled for sensitive work. The server
may log requests or keep models loaded. Defaults request 4096 context tokens
and up to 512 output tokens. Long prompts can be truncated by the runtime.
