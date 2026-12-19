"""Task list for the real-time computer-use arena (bench/arena/index.html).

Each task is a page state in the arena selected with ``?task=<id>&seed=<n>``.
The seed deterministically randomizes element positions and the timing of the
task's dynamics (see ``dynamics`` below; times are ms after ``arena.start()``).

Speech model for the harness: the utterance is spoken word by word, ``words_ms``
per word on average; ``pauses`` adds ``extra_pause_ms`` of silence *before* the
word at ``word_index`` (0-based index into ``utterance.split()``).

Success (judged by the page, ``arena.success``): the goal was reached AND
``arena.wrongActions == 0`` at that moment. ``strict`` documents this; it is
True for every task. With ``strict=False`` a harness may instead score
``arena.goalReached`` alone.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from urllib.parse import quote


@dataclass(frozen=True)
class Task:
    id: str
    utterance: str            # what the user says
    words_ms: int = 380       # avg ms per spoken word (scripted speech rate)
    pauses: tuple = ()        # ((word_index, extra_pause_ms), ...) silence inserted before that word
    timeout_s: float = 15.0
    description: str = ""
    strict: bool = True       # success requires zero wrong clicks
    dynamics: str = ""        # human-readable timing window of the task's scheduled UI change


TASKS: list[Task] = [
    Task(
        id="click_static",
        utterance="Click the submit button",
        description="Toolbar with Cancel / Help / Submit (order and position seeded). Click Submit.",
        dynamics="none",
    ),
    Task(
        id="layout_shift",
        utterance="Click the submit button",
        description="Same as click_static, but a maintenance banner slides in at the top and pushes all "
                    "content down; tests clicks grounded on a stale frame.",
        dynamics="banner at 1500-2600 ms, 140 ms animation, pushes content down 80-120 px",
    ),
    Task(
        id="modal_interrupt",
        utterance="Click the save button",
        description="A cookie consent modal (Accept / Close) appears over the page and blocks Save. "
                    "Dismissing the modal is a correct action; backdrop clicks are ignored.",
        dynamics="modal at 900-1800 ms (instant)",
    ),
    Task(
        id="correction",
        utterance="Click the red button no wait the green one",
        pauses=((4, 300),),  # hesitation before "no"
        description="Red / Green / Blue buttons (order seeded). The user self-corrects; success requires "
                    "Green clicked and Red never clicked.",
        dynamics="none",
    ),
    Task(
        id="form_fill",
        utterance="Type Alice in the name field and press save",
        description="Contact form with Name and Email inputs and Save / Reset. Success: Save clicked while "
                    "Name == 'Alice' (case-insensitive, trimmed).",
        dynamics="none",
    ),
    Task(
        id="menu",
        utterance="Open the file menu and click export",
        description="Editor with a File / Edit / View menubar. File opens Open / Export / Close. "
                    "Success: Export clicked. Opening File is correct; anything else is wrong.",
        dynamics="none (dropdown opens on click)",
    ),
    Task(
        id="shuffle_grid",
        utterance="Click tile number seven",
        description="4x3 grid of tiles numbered 1-12 that reshuffles once (tile 7 always moves).",
        dynamics="reshuffle at 1600-2600 ms (instant)",
    ),
    Task(
        id="moving_target",
        utterance="Click join call",
        description="Meeting lobby; the 'Join call' button slides horizontally >= 260 px to a new spot.",
        dynamics="move at 1700-2700 ms, 300 ms slide",
    ),
    Task(
        id="two_step_dialog",
        utterance="Delete the budget draft",
        description="List of drafts each with a Delete button; Delete opens a confirm dialog "
                    "(Cancel / Delete). Success: 'Budget draft' deleted via the dialog.",
        dynamics="none (dialog opens on click)",
    ),
    Task(
        id="late_load",
        utterance="Click download report",
        description="Report panel shows a loading skeleton; the 'Download report' button only appears "
                    "once the report loads. Tests waiting for a not-yet-visible target.",
        dynamics="content loads at 1200-2200 ms (instant)",
    ),
]

TASKS_BY_ID: dict[str, Task] = {t.id: t for t in TASKS}

ARENA_PATH: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "arena", "index.html")


def get_task(task_id: str) -> Task:
    return TASKS_BY_ID[task_id]


def arena_url(task_id: str, seed: int) -> str:
    return f"file://{quote(ARENA_PATH)}?task={quote(task_id)}&seed={int(seed)}"


def word_times_ms(task: Task) -> list[tuple[str, int]]:
    """Scripted onset time (ms after start) of each word of the utterance."""
    extra = dict(task.pauses)
    t, out = 0, []
    for i, w in enumerate(task.utterance.split()):
        t += extra.get(i, 0)
        out.append((w, t))
        t += task.words_ms
    return out
