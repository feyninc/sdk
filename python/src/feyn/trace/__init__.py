"""feyn.trace: send traces and scores to a Feyn project.

client = feyn.trace.Client(project="inbox-triage")
with client.start("run_123:decide", messages) as run:
    response = openai.chat.completions.create(model="gpt-5", messages=messages)
    run.complete(response)
client.score("run_123:decide", "correct", True)
"""

from feyn.trace._client import Client, Trace

__all__ = ["Client", "Trace"]
