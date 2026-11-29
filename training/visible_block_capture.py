"""Capture or resume the deterministic visible-block-training-v1 corpus."""
import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from itertools import count
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from threading import Event, Lock
from time import monotonic, sleep
from zipfile import ZipFile

from benchmark.camera_fixture import VERSION
from engine.atlas import digest, discover
from runtime.mode import require_game_runtime
from training.front_labels import FILES, read
from training.visible_block_native import DATASET, PROFILE, RESOLUTION, finalize, retry_file_access, stage, write


REPO = Path(__file__).resolve().parents[1]


def default_root(suite):
    return REPO / "runs" / DATASET / suite


def recipe_layouts():
    from training.visible_block_recipes import iter_layouts
    return {layout.id: layout for layout in iter_layouts()}


def make_plan(suite, layouts, resolution, client_sha256, batch_layouts, *, ready_settle=False):
    recipe_files = ["visible-block-recipes-v1.json", "visible_block_recipes.py"]
    recipe_hashes = {name: digest(REPO / "training" / name) for name in recipe_files}
    smoke = read(REPO / "training" / recipe_files[0])["smoke"]
    batches = []
    count = 0
    ids = set()
    ordered = list(layouts.values())
    if suite == "full":
        # Include one train and validation family per archetype with different
        # lighting pairs before the remaining seeds and the sealed test split.
        initial = {}
        archetypes = dict.fromkeys(layout.archetype for layout in ordered)
        seed_by_archetype = {name: 12 + number % 3 for number, name in enumerate(archetypes)}
        for layout in ordered:
            if layout.seed == seed_by_archetype[layout.archetype] and layout.split in ("train", "validation"):
                initial.setdefault((layout.archetype, layout.split), layout.id)
        rank = {layout_id: order for order, layout_id in enumerate(initial.values())}
        ordered.sort(key=lambda item: (item.split == "test", rank.get(item.id, len(rank)), item.seed))
    for layout in ordered:
        if suite == "smoke" and (layout.family not in smoke["families"] or layout.seed != smoke["seed"]):
            continue
        frames = list(layout.frames())
        if suite == "smoke":
            frames = [row for row in frames if row["palette"] in smoke["palettes"] and row["angle"] in smoke["angles"]]
        if count % batch_layouts == 0:
            batches.append([])
        parents = {(r["member"], r["palette"], r["angle"]): r["id"] for r in frames if r["lighting"] == "noon"}
        for row in sorted(frames, key=lambda r: (r["member"], r["palette"], r["angle"], r["lighting"] != "noon")):
            fid = row["id"]
            if fid in ids or not re.fullmatch(r"[a-zA-Z0-9_-]+", fid):
                raise ValueError(f"Invalid or duplicate frame ID {fid}")
            ids.add(fid)
            planned = dict(row, parent_id=parents[row["member"], row["palette"], row["angle"]])
            if ready_settle:
                planned["settle_policy"] = "ready"
            batches[-1].append(planned)
        count += 1
    if not count or (suite == "smoke" and count != len(smoke["families"])):
        raise ValueError("The recipe is missing smoke or full layouts")
    plan = dict(dataset=DATASET, suite=suite, version=VERSION, client_sha256=client_sha256, profile=PROFILE,
                resolution=list(resolution), batch_layouts=batch_layouts, recipe_sha256=recipe_hashes,
                layout_count=count, frame_count=len(ids), batches=batches)
    if ready_settle:
        plan["settle_policy"] = "ready"
    return plan


@contextmanager
def writer_lock(root):
    """Only one runner can write an artifact root. Status readers remain available."""
    with (root / "writer.lock").open("a+b") as handle:
        handle.seek(0)
        if sys.platform == "win32":
            import msvcrt
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(f"Capture already running in {root}") from exc
        else:
            import fcntl
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Capture already running in {root}") from exc
        yield


def is_complete(frame, view, client_sha256):
    def check():
        receipt = read(frame / "frame.json")
        return (all(receipt.get(key) == value for key, value in view.items())
                and receipt["client_sha256"] == client_sha256 and receipt.get("profile") == PROFILE
                and receipt["framing"]["accepted"] and set(receipt["files"]) == set(FILES)
                and all(digest(frame / name) == sha for name, sha in receipt["files"].items()))
    try:
        return retry_file_access(check)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def recover(root, plan, pinned=None):
    complete = set()
    pinned = pinned or {}
    for view in (v for batch in plan["batches"] for v in batch):
        fid = view["id"]
        previous = root / "frames" / fid
        if fid in pinned:
            if (not is_complete(previous, view, plan["client_sha256"]) or
                retry_file_access(lambda: digest(previous/"frame.json")) != pinned[fid]):
                raise ValueError(f"Frozen admitted frame needs repair before resume: {fid}")
            complete.add(fid)
            continue
        if not previous.exists():
            continue
        if is_complete(previous, view, plan["client_sha256"]):
            complete.add(fid)
        else:
            quarantine = root / "quarantine"
            quarantine.mkdir(exist_ok=True)
            destination = next(path for index in count(1) if not (path := quarantine / f"{fid}.{index}").exists())
            previous.rename(destination)
    return complete


def bytes_under(path):
    total = 0
    pending = [path]
    while pending:
        try:
            with os.scandir(pending.pop()) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        pending.append(entry.path)
                    else:
                        total += entry.stat(follow_symlinks=False).st_size
        except (FileNotFoundError, PermissionError):
            pass  # Native temporary files and saves are moved asynchronously.
    return total


def archive_recipe(root, plan):
    folder = root / "recipe"
    folder.mkdir(exist_ok=True)
    for name, expected in plan["recipe_sha256"].items():
        source = REPO / "training" / name
        saved = folder / name
        if not saved.exists():
            if digest(source) != expected:
                raise ValueError(f"Recipe changed before it could be archived: {source}")
            provisional = folder / (name + ".tmp")
            shutil.copyfile(source, provisional)
            provisional.replace(saved)
        if digest(saved) != expected:
            raise ValueError(f"Archived recipe does not match the frozen plan: {saved}")


def admit_frame(root, attempt, view, expected, jar, resolution, client_sha256):
    def admit():
        frame = root / "frames" / view["id"]
        if frame.is_dir() and is_complete(frame, view, client_sha256):
            return
        finalize(root, attempt, view, expected, jar, resolution, client_sha256)
    retry_file_access(admit)


def report(root, plan, complete, failures, accounting, active_attempts):
    planned = [view for batch in plan["batches"] for view in batch]
    failures = {fid: text for fid, text in failures.items() if fid not in complete}
    captured = Counter(view["split"] for view in planned if view["id"] in complete)
    storage = bytes_under(root)
    accounting["peak_bytes"] = max(accounting["peak_bytes"], storage)
    result = dict(dataset=DATASET, suite=plan["suite"], plan_sha256=digest(root / "plan.json"),
                  expected_frames=plan["frame_count"],
                  independent_layouts=plan["layout_count"], captured_frames=len(complete),
                  captured_by_split=dict(captured), pending_frames=plan["frame_count"] - len(complete),
                  failed_frames=failures, active_attempt=next(iter(active_attempts), None),
                  active_attempts=active_attempts, storage_bytes=storage,
                  peak_bytes=accounting["peak_bytes"], free_bytes=shutil.disk_usage(root).free,
                  elapsed_capture_seconds=round(accounting["seconds"], 2),
                  frames_per_hour=round(3600 * len(complete) / accounting["seconds"], 1) if accounting["seconds"] else None)
    write(root / "report.json", result)
    return result


class CaptureProgress:
    """Serialize the status and accounting for all private clients sharing one root."""

    def __init__(self, root, plan, complete, old):
        self.root = root
        self.plan = plan
        self.complete = complete
        self.failures = old.get("failed_frames", {})
        self.prior_seconds = old.get("elapsed_capture_seconds", 0.)
        self.accounting = dict(seconds=self.prior_seconds, peak_bytes=old.get("peak_bytes", 0))
        self.active = set()
        self.lock = Lock()
        self.stop = Event()
        self.started = None
        self.last_sample = 0.

    def publish(self, *, force=False):
        with self.lock:
            now = monotonic()
            if not force and now - self.last_sample < 30:
                return None
            self.last_sample = now
            if self.started is not None:
                self.accounting["seconds"] = self.prior_seconds + now - self.started
            return report(self.root, self.plan, self.complete, self.failures,
                          self.accounting, sorted(self.active))


def run_batch(root, number, batch, layouts, progress, plan, args, *, original_batch=None):
    with progress.lock:
        pending = [view for view in batch if view["id"] not in progress.complete]
    if not pending or progress.stop.is_set():
        return False
    prefix = f"batch-{number:04d}-attempt-"
    parent = root / "batches"
    attempt = next(path for index in count(1) if not (path := parent / f"{prefix}{index:03d}").exists())
    attempt.mkdir()
    resolution = tuple(plan["resolution"])
    with ZipFile(args.jar) as archive:
        metadata = json.loads(archive.read("version.json"))
    metadata["client_sha256"] = plan["client_sha256"]
    staged, pages = stage(attempt, layouts, pending, original_batch or batch, metadata, resolution)
    if progress.stop.is_set():
        return True
    runtime_options = []
    if plan.get("settle_policy") == "ready":
        runtime_options.append("--ready-settle")
    for option in ("minecraft_dir", "gradle_home", "manifest", "java_home"):
        value = getattr(args, option)
        if value is not None:
            runtime_options.extend(("--" + option.replace("_", "-"), str(value.resolve())))
    command = [sys.executable, "-m", "runtime.capture", "capture", "--version", VERSION,
               "--run", str(attempt), "--jar", str(args.jar), "--base-texel-cutouts", "--reconcile-neighbor-shapes",
               "--resolution", *map(str, resolution),
               *runtime_options]
    started = monotonic()
    processed = set()
    with (attempt / "runtime.log").open("w", encoding="utf-8") as log:
        isolated = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32" else {"start_new_session": True}
        client = subprocess.Popen(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, **isolated)
        try:
            write(attempt / "process.json", dict(runner_pid=os.getpid(), runtime_pid=client.pid))
            with progress.lock:
                progress.active.add(attempt.name)
            progress.publish(force=True)
            while True:
                finished = client.poll() is not None
                if progress.stop.is_set():
                    (attempt / "stop-capture").touch()
                for view in staged:
                    fid = view["id"]
                    if fid in processed or not (attempt / "captures" / f"{fid}.json").is_file():
                        continue
                    try:
                        admit_frame(root, attempt, view, pages[view["page"]], args.jar, resolution, plan["client_sha256"])
                    except (OSError, ValueError, KeyError, RuntimeError) as exc:
                        with progress.lock:
                            progress.failures[fid] = str(exc)
                        print(f"Failed {fid}: {exc}", flush=True)
                    else:
                        with progress.lock:
                            progress.complete.add(fid)
                            print(f"Captured {len(progress.complete)}/{plan['frame_count']} {fid}", flush=True)
                    processed.add(fid)
                if finished:
                    break
                progress.publish()
                sleep(.25)
        except BaseException:
            (attempt / "stop-capture").touch()
            raise
        finally:
            # Ask the internal driver to close its own world after finishing the in-flight frame.
            try:
                client.wait(timeout=110)
            except subprocess.TimeoutExpired:
                client.terminate()
                client.wait(timeout=10)
            stopped = (attempt / "stop-capture").is_file()
            with progress.lock:
                for view in staged:
                    fid = view["id"]
                    if fid not in processed and not stopped:
                        progress.failures[fid] = f"Native capture did not finish in {attempt.name}; see runtime.log and client-run.log"
                admitted = [view["id"] for view in staged if view["id"] in progress.complete]
                failures = {view["id"]: progress.failures[view["id"]] for view in staged
                            if view["id"] in progress.failures and view["id"] not in progress.complete}
                progress.active.discard(attempt.name)
            write(attempt / "result.json", dict(exit_code=client.returncode, elapsed_seconds=monotonic()-started,
                  interrupted=stopped, admitted=admitted, failures=failures))
            progress.publish(force=True)
    # Preserve the staged fixture, native logs and hashes in admitted frames.
    # Large mutable save/output directories are disposable after successful admission.
    if len(admitted) == len(staged) and not args.keep_client:
        for name in ("client", "captures"):
            path = (attempt / name).resolve()
            if path.parent != attempt.resolve():
                raise ValueError(f"Refusing to remove a path outside the attempt: {path}")
            if path.is_dir():
                retry_file_access(lambda: shutil.rmtree(path))
    return stopped


def run_batches(root, jobs, layouts, progress, plan, args):
    def run_retries(number, batch):
        for _ in range(args.max_attempts):
            if progress.stop.is_set():
                return
            if run_batch(root, number, batch, layouts, progress, plan, args):
                progress.stop.set()
                return
            with progress.lock:
                if all(view["id"] in progress.complete for view in batch):
                    return

    if not jobs:
        return
    marker = root / "stop-capture"
    if marker.is_file():
        progress.stop.set()
    progress.started = monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_retries, number, batch) for number, batch in jobs}
        try:
            while futures:
                if marker.is_file():
                    progress.stop.set()
                done, futures = wait(futures, timeout=1., return_when=FIRST_COMPLETED)
                for future in done:
                    future.result()
        except KeyboardInterrupt:
            progress.stop.set()
        except BaseException:
            progress.stop.set()
            raise
    if marker.is_file():
        marker.unlink()


def execute(args):
    suite = "smoke" if args.action == "smoke" else args.suite
    root = (args.out or default_root(suite)).resolve()
    if args.action == "status":
        print(json.dumps(read(root / "report.json"), indent=2))
        return 0
    require_game_runtime("capture")
    from training.visible_block_lighting_continuation import ALLOWED, ARCHIVE, fresh_plan, verified_plan
    from training.visible_block_dusk_replacement import ARCHIVE as DUSK_ARCHIVE

    root.mkdir(parents=True, exist_ok=True)
    with writer_lock(root):
        plan_path = root / "plan.json"
        prior_plan = read(plan_path) if plan_path.is_file() else None
        if args.action == "resume" and not prior_plan:
            raise FileNotFoundError(f"No capture plan in {root}")
        if prior_plan and "dusk_replacement" not in prior_plan and (root/DUSK_ARCHIVE).exists():
            raise ValueError("Finish the prepared dusk replacement before resuming capture")
        if prior_plan:
            suite = prior_plan["suite"]
        args.jar = (args.jar or discover(VERSION)).resolve()
        layouts = recipe_layouts()
        resolution = args.resolution or (prior_plan["resolution"] if prior_plan else RESOLUTION)
        batch_layouts = args.batch_layouts or (prior_plan["batch_layouts"] if prior_plan else 8)
        ready_settle = args.ready_settle or bool(prior_plan and prior_plan.get("settle_policy") == "ready")
        plan = make_plan(suite, layouts, resolution, digest(args.jar), batch_layouts, ready_settle=ready_settle)
        pinned = {}
        if prior_plan is None:
            plan = fresh_plan(root,plan)
        elif "lighting_continuation" in prior_plan:
            pinned = verified_plan(root,prior_plan,plan)
            plan = prior_plan
        elif (root/ARCHIVE).exists():
            raise ValueError("Finish the prepared lighting continuation before resuming capture")
        elif plan != prior_plan:
            raise ValueError("Capture settings, recipe or game assets differ from the frozen plan. Use a fresh --out.")
        archive_recipe(root, plan)
        for name in ("frames", "batches"):
            (root / name).mkdir(exist_ok=True)
        complete = recover(root, plan, pinned)
        old = read(root / "report.json") if (root / "report.json").is_file() else {}
        progress = CaptureProgress(root, plan, complete, old)
        progress.publish(force=True)
        jobs = [(number, batch) for number, batch in enumerate(plan["batches"], 1)
                if any(view["id"] not in complete for view in batch)]
        if "dusk_replacement" in plan:
            replacements = set(read(root/DUSK_ARCHIVE/"id-mapping.json").values())
            jobs.sort(key=lambda item: not any(
                view["id"] not in complete and view["id"] not in replacements for view in item[1]))
        if any(
            view["lighting"] not in ALLOWED for _,batch in jobs for view in batch if view["id"] not in complete
        ):
            raise ValueError("Activate the frozen lighting continuation before capturing retired conditions")
        run_batches(root, jobs[:args.limit_batches], layouts, progress, plan, args)
        summary = progress.publish(force=True)
        print(json.dumps(summary, indent=2))
        if progress.stop.is_set():
            print("Native capture stopped. Resume the frozen plan to capture pending frames.", flush=True)
            return 130
        return int(bool(summary["failed_frames"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("action", choices=("smoke", "capture", "resume", "status"))
    parser.add_argument("--out", type=Path, help="Artifact root. Defaults to runs/visible-block-training-v1/{smoke,full}.")
    parser.add_argument("--suite", choices=("smoke", "full"), default="full", help="Default root for resume/status. Capture defaults to full.")
    parser.add_argument("--jar", type=Path, help="Installed Java 26.3 client JAR")
    parser.add_argument("--minecraft-dir", type=Path, help="Existing launcher or vanilla capture installation")
    parser.add_argument("--gradle-home", type=Path, help="Existing Gradle cache")
    parser.add_argument("--manifest", type=Path, help="Installed vanilla launch manifest")
    parser.add_argument("--java-home", type=Path, help="JDK 25 installation")
    parser.add_argument("--resolution", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"), help="Native framebuffer, default 1440 900")
    parser.add_argument("--batch-layouts", type=int, help="Independent layouts per private client world, default 8")
    parser.add_argument("--limit-batches", type=int, help="Process up to this many incomplete batches in this invocation")
    parser.add_argument("--max-attempts", type=int, default=2, help="Maximum new attempts per incomplete batch")
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=1, help="Concurrent isolated batch clients")
    parser.add_argument("--keep-client", action="store_true", help="Keep private saves and raw capture copies after successful admission")
    parser.add_argument("--ready-settle", action="store_true", help="Use the opt-in mesh, clock and camera readiness gate instead of fixed waits")
    args = parser.parse_args(argv)
    if args.resolution and min(args.resolution) < 64:
        parser.error("Native resolution must be at least 64 pixels on each axis")
    if any(value is not None and value < 1 for value in (args.batch_layouts, args.limit_batches, args.max_attempts)):
        parser.error("Batch and attempt counts must be positive")
    return execute(args)


if __name__ == "__main__":
    raise SystemExit(main())
