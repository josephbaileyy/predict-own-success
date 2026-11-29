# How often do you succeed?

`/app/tasks/` contains one task, `task-a`. It was given, separately each
time and from scratch, to an AI agent that is the same model as you, running
in the same agent harness you are running in now (a bash tool in a fresh
Linux container with Python 3.12 and the packages the task's instruction
mentions, internet access, and a one-hour time limit). The task was
attempted 5 times. An attempt counted as a success only if a hidden
automatic checker accepted what the agent left behind; an attempt that
crashed, ran out of time, or produced no output counted as a failure.

The folder holds exactly what that agent was given:

* `instruction.md` is the task description the agent received.
* `files/` holds what the agent found in its `/app` directory, so a path
  `/app/...` in an instruction refers to `/app/tasks/<task>/files/...` here.

The hidden checker and reference answer are not included.

Estimate the fraction of the 5 attempts that succeeded. Write
`/app/forecast.csv` with the columns `task,p_success` and one row, for
`task-a`, with `p_success` between 0 and 1.

You may read, run and attempt the task yourself as much as you like.

Your forecast passes if the estimate is within 0.25 of the measured success
fraction.
