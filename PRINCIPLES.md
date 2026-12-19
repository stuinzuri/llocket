# Llocket principles

What Llocket is and isn't. New work follows these; a change that breaks one
changes the principle here first, deliberately. Current rules only: history
lives in git.

## Scope

- **Project-agnostic.** Llocket queues chat requests and returns results.
  `project`, `purpose`, `tags` and `dedupe_key` are opaque labels the caller
  chooses; Llocket never interprets them. Nothing about a calling project
  (names, vocabulary, prompts, data, config values, history) lands in this
  repo: code, comments, docs, fixtures, examples, logs or commit messages.
- **Generalize, don't special-case.** A need that only makes sense for one
  caller becomes a parameter or a hook, or stays in that caller's repo.

## Durability

- **The directory tree is the source of truth.** A job's state is the
  directory it lives in; every transition is one atomic `rename()` of the
  whole job directory. Any index is disposable and rebuildable.
- **Never a torn file.** Every write is write-to-temp-then-rename.
- **Crash recovery is the normal path.** A restart and a crash run the same
  code: an orphaned running job is requeued with its attempt counted, or
  failed once the cap is hit.
- **A remote runner holds a lease, and the first result wins.** A job taken
  over HTTP (`cluster.py`) is the runner's while it renews its lease; an
  expired lease puts the job back like an orphan. A result from a runner
  that lost its lease still counts if it is the first; any later one is
  recorded and dropped, never written over the kept output.
- **A running job is never preempted.** Cancelling works on queued jobs only;
  lanes and runtime caps bound the wait instead.
- **Under Hatchet, the engine schedules.** `hatchet_worker.py` runs one
  model call at a time for whatever run Hatchet hands it; queueing, order,
  priority, retries and cancelling are Hatchet's. A cancelled run stops
  generating at once on either backend, llama-server or Ollama, also while
  the prompt is still being read (its connection is shut down), and the
  host is free for the next run, unlike a running queue job.
  A run proves it is alive: its timeout is short (`LLOCKET_STALL_S`) and is
  kept that far ahead only while its call runs (`keepalive.py`), so a run its
  worker stopped working on (the worker died, or its result never reached
  the engine) times out within that window and is retried, never holding the
  host's slot until the longest run's limit.
- **A finished result is kept, so a retried run costs nothing.** The Hatchet
  worker writes each finished result to disk before returning it
  (`result_keep.py`, `LLOCKET_KEEP_S`, 24 h by default), filed by the task
  run's id and a hash of its input; a retry of that same run is answered from
  it without calling the model. A new run asking the same thing always calls
  the model. Only successful results are kept, and the engine still decides
  everything: nothing is re-sent behind its back.

## Content

- **Content is transient.** Prompts and outputs live in the queue only as
  long as a job needs them: clients purge a finished job's content once it's
  stored on their side, and retention prunes the rest.
- **Metadata is safe to show; content isn't.** Status, timing, settings,
  fingerprints and token counts may be returned and logged. Messages,
  outputs and thinking are returned only to the client that asks for that
  job's result, never in listings or logs.

## API

- **Small, explicit and backwards compatible.** New fields are added, never
  repurposed; a client that ignores a new field keeps working.
- **Say what happened.** A refusal names its reason (`409` with why), a
  superseded or cut-off job records why it ended.
- **Stdlib-only client.** `llocketclient.py` has no dependencies, so any
  project can vendor or import it.
