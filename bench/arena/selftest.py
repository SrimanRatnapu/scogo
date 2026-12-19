"""Self-test for the arena page: drives every task with the page's own oracle using
real Playwright mouse/keyboard input, and checks wrong-action accounting, layout()
geometry, oracle behaviour on partial transcripts, and that the timed dynamics
actually invalidate stale clicks.

Run:  python bench/arena/selftest.py [--shots DIR]
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time

from playwright.async_api import async_playwright

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tasks import TASKS, TASKS_BY_ID, arena_url  # noqa: E402

VW, VH = 1280, 800
SEEDS = (0, 1, 2)
DEFAULT_SHOTS = "/tmp/claude-0/s/742142252886/scratchpad/arena_shots"

# A wrong (non-solution) element per task, clickable at t~0.
WRONG = {
    "click_static": "cancel", "layout_shift": "help", "modal_interrupt": "cancel", "correction": "red",
    "form_fill": "reset", "menu": "menu_edit", "shuffle_grid": "tile_3", "moving_target": "decline",
    "two_step_dialog": "del_meeting", "late_load": "refresh",
}
# Tasks where a click planned before the dynamics and executed after must fail.
STALE = {"layout_shift": "banner_at", "modal_interrupt": "modal_at", "shuffle_grid": "shuffle_at",
         "moving_target": "move_at"}
# (task, partial transcript, expected: "W" | "." | aid-to-click (first action))
PARTIALS = [
    ("correction", "click the", "W"),
    ("correction", "click the red", "red"),
    ("correction", "click the red button no", "W"),
    ("correction", "click the red button no wait", "W"),
    ("correction", "click the red button no wait the green", "green"),
    ("correction", "Click the red button, no wait, the green one.", "green"),
    ("click_static", "click the sub", "W"),
    ("click_static", "click the submit", "submit"),
    ("menu", "open the", "W"),
    ("menu", "open the file", "menu_file"),
    ("menu", "open the file menu and click", "menu_file"),
    ("form_fill", "type alice in the", "W"),
    ("shuffle_grid", "click tile number", "W"),
    ("shuffle_grid", "click tile number 7", "tile_7"),
    ("two_step_dialog", "delete the", "W"),
    ("two_step_dialog", "delete the budget", "del_budget"),
    ("moving_target", "click join", "join"),
    ("late_load", "click download report", "W"),  # not loaded yet at t~0
]

FALLBACK_EXES = (
    "/opt/pw-browsers/chromium_headless_shell",
    "/opt/pw-browsers/chromium",
    "/usr/bin/google-chrome",
)


async def launch_chromium(p):
    """chromium.launch(); if the bundled browser revision doesn't match the installed
    playwright package, fall back to a preinstalled Chromium binary."""
    try:
        return await p.chromium.launch()
    except Exception as e:  # noqa: BLE001
        if "Executable doesn't exist" not in str(e):
            raise
        for exe in FALLBACK_EXES:
            if os.path.exists(exe):
                print(f"(playwright's bundled chromium missing; using {exe})")
                return await p.chromium.launch(executable_path=exe)
        raise


failures: list[str] = []
passes = 0


def check(cond: bool, msg: str) -> None:
    global passes
    if cond:
        passes += 1
    else:
        failures.append(msg)
        print("  FAIL:", msg)


def to_px(xn: str, yn: str) -> tuple[float, float]:
    return int(xn) / 1000 * VW, int(yn) / 1000 * VH


async def execute(page, actions: list[str]) -> bool:
    """Execute oracle actions. Returns True if the oracle says done ('.')."""
    for a in actions:
        if a == ".":
            return True
        if a == "W":
            continue
        kind, _, rest = a.partition(" ")
        if kind == "C":
            x, y = to_px(*rest.split())
            await page.mouse.click(x, y)
        elif kind == "T":
            await page.keyboard.type(rest)
        elif kind == "K":
            await page.keyboard.press(rest)
        else:
            raise ValueError(a)
        await asyncio.sleep(0.03)
    return False


async def drive(page, utterance: str, timeout_s: float = 10.0) -> dict:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        st = await page.evaluate("arena.state()")
        if st["done"]:
            break
        acts = await page.evaluate("t => arena.oracle(t)", utterance)
        if await execute(page, acts):
            break
        await asyncio.sleep(0.1)
    return await page.evaluate("arena.state()")


async def load(page, task_id: str, seed: int, start: bool = True) -> None:
    await page.goto(arena_url(task_id, seed))
    await page.wait_for_function("window.arena && window.arena.layout")
    if start:
        await page.evaluate("arena.start()")


async def aid_center(page, aid: str):
    return await page.evaluate(
        """aid => { const e = arena.layout().find(o => o.aid === aid);
                     return e ? [e.x + e.w / 2, e.y + e.h / 2] : null; }""", aid)


async def first_click_aid(page, acts: list[str]):
    """Map the first 'C x y' action back to the aid under that point."""
    if not acts or not acts[0].startswith("C "):
        return acts[0] if acts else None
    x, y = to_px(*acts[0].split()[1:])
    return await page.evaluate(
        "([x, y]) => { const e = document.elementFromPoint(x, y); const a = e && e.closest('[data-aid]'); return a ? a.dataset.aid : null; }",
        [x, y])


async def check_layout(page, tag: str) -> None:
    res = await page.evaluate("""() => {
        const L = arena.layout(); let bad = [];
        for (const o of L) {
            const r = document.querySelector(`[data-aid="${o.aid}"]`).getBoundingClientRect();
            if (Math.abs(r.left - o.x) > 0.5 || Math.abs(r.top - o.y) > 0.5 || Math.abs(r.width - o.w) > 0.5 || Math.abs(r.height - o.h) > 0.5) bad.push(o.aid);
            if (!o.label) bad.push(o.aid + ':nolabel');
            if (o.role === 'button' && (o.w < 90 || o.h < 36)) bad.push(o.aid + ':small');
        }
        return {n: L.length, bad};
    }""")
    check(res["n"] > 0 and not res["bad"], f"{tag}: layout mismatch {res}")


async def main(shots_dir: str) -> None:
    os.makedirs(shots_dir, exist_ok=True)
    async with async_playwright() as p:
        browser = await launch_chromium(p)
        ctx = await browser.new_context(viewport={"width": VW, "height": VH}, device_scale_factor=1)
        page = await ctx.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))

        for task in TASKS:
            print(f"[{task.id}]")
            for seed in SEEDS:
                tag = f"{task.id}/seed{seed}"
                # --- 1. oracle acting immediately ---
                await load(page, task.id, seed)
                await check_layout(page, tag + " initial")
                st = await drive(page, task.utterance)
                check(st["done"] and st["success"] is True and st["wrongActions"] == 0, f"{tag} immediate: {st | {'events': len(st['events'])}}")
                acts = await page.evaluate("t => arena.oracle(t)", task.utterance)
                check(acts == ["."], f"{tag}: oracle after done = {acts}")

                # --- 2. oracle acting after all dynamics happened ---
                await load(page, task.id, seed)
                sched = await page.evaluate("arena.schedule")
                await asyncio.sleep(3.0)
                await check_layout(page, tag + " post-dynamics")
                if seed == 0:
                    await page.screenshot(path=os.path.join(shots_dir, f"{task.id}_after.png"))
                st = await drive(page, task.utterance)
                check(st["done"] and st["success"] is True and st["wrongActions"] == 0, f"{tag} delayed: {st | {'events': len(st['events'])}} sched={sched}")

                # --- 3. a wrong click first -> goal still reachable, but success false ---
                await load(page, task.id, seed)
                c = await aid_center(page, WRONG[task.id])
                check(c is not None, f"{tag}: wrong target {WRONG[task.id]} not visible")
                if c:
                    await page.mouse.click(*c)
                    await asyncio.sleep(0.05)
                    st = await drive(page, task.utterance)
                    check(st["wrongActions"] > 0 and st["done"] and st["success"] is False,
                          f"{tag} wrong-first: wa={st['wrongActions']} done={st['done']} success={st['success']}")

                # --- 4. stale click: planned before the dynamics, executed after ---
                if task.id in STALE:
                    await load(page, task.id, seed)
                    acts = await page.evaluate("t => arena.oracle(t)", task.utterance)
                    sched = await page.evaluate("arena.schedule")
                    at = sched[STALE[task.id]]
                    await asyncio.sleep(at / 1000 + 0.45)
                    await execute(page, acts)
                    await asyncio.sleep(0.05)
                    st = await page.evaluate("arena.state()")
                    check(not st["goalReached"], f"{tag} stale click still reached goal (sched={sched})")
                    # recovery with fresh oracle; a stale wrong click (e.g. another tile) makes success False
                    st = await drive(page, task.utterance)
                    check(st["goalReached"], f"{tag} no recovery after stale click")
                    if task.id in ("layout_shift", "moving_target", "modal_interrupt"):
                        check(st["success"] is True, f"{tag} stale click should be a miss, got {st['wrongActions']} wrong")

            # first-frame screenshot (seed 0, right after start)
            await load(page, task.id, 0)
            await page.screenshot(path=os.path.join(shots_dir, f"{task.id}.png"))

        # --- modal occludes: layout() must not list Save while modal is up ---
        await load(page, "modal_interrupt", 0)
        at = (await page.evaluate("arena.schedule"))["modal_at"]
        await asyncio.sleep(at / 1000 + 0.2)
        aids = [o["aid"] for o in await page.evaluate("arena.layout()")]
        check("save" not in aids and "modal_accept" in aids, f"modal occlusion layout: {aids}")
        await page.screenshot(path=os.path.join(shots_dir, "modal_interrupt_modal.png"))
        # backdrop click is not a wrong action
        await page.mouse.click(30, 400)
        st = await page.evaluate("arena.state()")
        check(st["wrongActions"] == 0 and st["events"][-1]["target"] is None, f"backdrop click: {st['events'][-1:]}")

        # --- menu open screenshot / partial with menu open ---
        await load(page, "menu", 0)
        c = await aid_center(page, "menu_file")
        await page.mouse.click(*c)
        acts = await page.evaluate("t => arena.oracle(t)", "open the file menu")
        check(acts == ["W"], f"menu open + no item: {acts}")
        acts = await page.evaluate("t => arena.oracle(t)", "open the file menu and click export")
        check(await first_click_aid(page, acts) == "file_export", f"menu open -> export: {acts}")
        await page.screenshot(path=os.path.join(shots_dir, "menu_open.png"))

        # --- form_fill full sequence and correction via oracle ---
        await load(page, "form_fill", 0)
        acts = await page.evaluate("t => arena.oracle(t)", TASKS_BY_ID["form_fill"].utterance)
        check(len(acts) == 3 and acts[1] == "T Alice", f"form_fill sequence: {acts}")
        acts = await page.evaluate("t => arena.oracle(t)", "Type Alice in the name field")
        check(len(acts) == 2 and acts[1] == "T Alice", f"form_fill partial (no save yet): {acts}")
        # premature save is wrong
        c = await aid_center(page, "save")
        await page.mouse.click(*c)
        st = await page.evaluate("arena.state()")
        check(st["wrongActions"] == 1 and not st["done"], f"form_fill premature save: {st['wrongActions']}")
        # wrong name then fix -> goal but not success; also exercises select-all path
        await load(page, "form_fill", 1)
        c = await aid_center(page, "name")
        await page.mouse.click(*c)
        await page.keyboard.type("Bob")
        acts = await page.evaluate("t => arena.oracle(t)", TASKS_BY_ID["form_fill"].utterance)
        check(acts[0] == "K Control+A" and acts[1] == "T Alice", f"form_fill fix value: {acts}")
        st = await drive(page, TASKS_BY_ID["form_fill"].utterance)
        check(st["success"] is True, f"form_fill overwrite path: {st['success']} {st['wrongActions']}")
        kinds = {e["type"] for e in st["events"]}
        check(kinds >= {"click", "type", "key"}, f"form_fill event kinds: {kinds}")

        # two_step: dialog screenshot
        await load(page, "two_step_dialog", 0)
        c = await aid_center(page, "del_budget")
        await page.mouse.click(*c)
        await page.screenshot(path=os.path.join(shots_dir, "two_step_dialog_open.png"))

        # --- partial transcripts ---
        for tid, text, exp in PARTIALS:
            await load(page, tid, 0)
            acts = await page.evaluate("t => arena.oracle(t)", text)
            got = acts[0] if acts[0] in ("W", ".") else await first_click_aid(page, acts)
            check(got == exp, f"partial {tid!r} {text!r}: expected {exp}, got {got} ({acts})")

        # --- empty-space click is a miss, not a wrong action ---
        await load(page, "click_static", 0)
        await page.mouse.click(1200, 760)
        st = await page.evaluate("arena.state()")
        check(st["events"][-1]["target"] is None and st["wrongActions"] == 0, f"miss click: {st['events'][-1:]}")

        # --- determinism: same seed same layout, different seed different layout ---
        lay = []
        for s in (0, 0, 1):
            await load(page, "click_static", s, start=False)
            lay.append(await page.evaluate("arena.layout()"))
        check(lay[0] == lay[1] and lay[0] != lay[2], "seed determinism")

        # --- snapshots: oracle(text, snapId) answers about the captured frame, not the live DOM ---
        for tid, key in STALE.items():
            utt = TASKS_BY_ID[tid].utterance
            for seed in SEEDS:
                tag = f"snapshot {tid}/seed{seed}"
                await load(page, tid, seed)
                at = (await page.evaluate("arena.schedule"))[key]
                await page.wait_for_function(f"arena.state().t >= {at - 120}", polling=10)
                sid, pre = await page.evaluate("t => { const id = arena.snapshot(); return [id, arena.oracle(t)]; }", utt)
                check(pre[0].startswith("C "), f"{tag}: pre-change live oracle {pre}")
                await page.wait_for_function(f"arena.state().t >= {at + 450}", polling=10)
                from_snap = await page.evaluate("([t, id]) => arena.oracle(t, id)", [utt, sid])
                live = await page.evaluate("t => arena.oracle(t)", utt)
                check(from_snap == pre, f"{tag}: snapshot answer {from_snap} != pre-change {pre}")
                check(live != pre, f"{tag}: live answer did not change after dynamic ({live})")
                same = await page.evaluate("t => { const id = arena.snapshot(); return [arena.oracle(t, id), arena.oracle(t)]; }", utt)
                check(same[0] == same[1], f"{tag}: unchanged state snapshot {same[0]} != live {same[1]}")
                fb = await page.evaluate("t => [arena.oracle(t, 987654), arena.oracle(t, null), arena.oracle(t)]", utt)
                check(fb[0] == fb[2] and fb[1] == fb[2], f"{tag}: unknown id fallback {fb}")
        # no-dynamics equality for every task at t~0 (with partial + full transcripts)
        for task in TASKS:
            await load(page, task.id, 1)
            for text in (task.utterance, " ".join(task.utterance.split()[:2])):
                r = await page.evaluate("t => { const id = arena.snapshot(); return [arena.oracle(t, id), arena.oracle(t)]; }", text)
                check(r[0] == r[1], f"snapshot==live {task.id} {text!r}: {r}")
        # non-geometric state: input value/focus, menu open flag, goal
        utt = TASKS_BY_ID["form_fill"].utterance
        await load(page, "form_fill", 0)
        sid = await page.evaluate("arena.snapshot()")
        c = await aid_center(page, "name")
        await page.mouse.click(*c)
        await page.keyboard.type("Alice")
        r = await page.evaluate("([t, id]) => [arena.oracle(t, id), arena.oracle(t)]", [utt, sid])
        check(len(r[0]) == 3 and r[0][1] == "T Alice" and len(r[1]) == 1, f"snapshot form state: {r}")
        st = await drive(page, utt)
        r = await page.evaluate("([t, id]) => [arena.oracle(t, id), arena.oracle(t)]", [utt, sid])
        check(st["success"] and r[0] != ["."] and r[1] == ["."], f"snapshot goal state: {r}")
        utt = TASKS_BY_ID["menu"].utterance
        await load(page, "menu", 0)
        sid = await page.evaluate("arena.snapshot()")
        await page.mouse.click(*(await aid_center(page, "menu_file")))
        r = await page.evaluate("([t, id]) => [arena.oracle(t, id), arena.oracle(t)]", [utt, sid])
        check(await first_click_aid(page, r[1]) == "file_export" and r[0] != r[1], f"snapshot menu state: {r}")
        await load(page, "modal_interrupt", 0)
        # ring buffer eviction + cost
        perf = await page.evaluate("""() => {
            const first = arena.snapshot(); const t0 = performance.now();
            for (let i = 0; i < 300; i++) arena.snapshot();
            const ms = (performance.now() - t0) / 300;
            return [arena.getSnapshot(first) === null, arena.getSnapshot(first + 1) !== null, ms];
        }""")
        check(perf[0] and perf[1], f"snapshot ring buffer eviction: {perf}")
        print(f"  snapshot cost: {perf[2]:.3f} ms avg")
        check(perf[2] < 2.0, f"snapshot too slow: {perf[2]:.3f} ms")

        check(not errors, f"page errors: {errors}")
        await browser.close()

    total = passes + len(failures)
    print(f"\nselftest: {passes}/{total} checks passed" + ("" if not failures else f", {len(failures)} FAILED"))
    print("screenshots:", shots_dir)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", default=DEFAULT_SHOTS)
    asyncio.run(main(ap.parse_args().shots))
