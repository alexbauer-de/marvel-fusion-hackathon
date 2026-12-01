"""Carry E-final-polish's files between the clusters, from the laptop, every `--every` seconds until `--until`:
the picks from Warpdrive, where the picker reads E-design-search's rescores, to Google Cloud, where the polishes run;
and the polished designs back, their input paths rewritten, into `~/e-design-search/polish/` on Warpdrive, where
E-design-search's finalists read `<case>/polished.json`. Files move as tar streams over ssh; each polished.json lands
by an atomic rename.

    uv run python experiments/E-final-polish/relay.py --until 2026-12-01T15:37:00+01:00
"""

import argparse
import io
import json
import subprocess
import tarfile
import time
from datetime import datetime

CASES = ("351nm", "527nm", "1053nm")


def ssh(host: str, command: str, data: bytes | None = None) -> bytes:
    return subprocess.run(["ssh", "-o", "ConnectTimeout=15", host, command], input=data, capture_output=True,
                          check=True, timeout=120).stdout


def home(host: str) -> str:
    return ssh(host, "echo $HOME").decode("utf-8").strip()


def relay_once(source: str, source_dir: str, target: str, target_dir: str, last_picks: bytes | None,
               merge: str | None = None) -> bytes | None:
    # Picks: Warpdrive (target) -> Google Cloud (source).
    picks = ssh(target, f"cat {target_dir}/picks.json 2>/dev/null || true")
    if picks and picks != last_picks:
        ssh(source, f"mkdir -p {source_dir} && cat > {source_dir}/picks.json.partial && "
                    f"mv {source_dir}/picks.json.partial {source_dir}/picks.json", picks)
        print(f"{datetime.now():%H:%M:%S} picks version {json.loads(picks)['version']} copied", flush=True)
        last_picks = picks
    # Polished designs: Google Cloud -> Warpdrive, inputs first, polished.json last by rename.
    stream = ssh(source, f"cd {source_dir} 2>/dev/null && tar cf - --exclude=picks.json "
                         f"$(ls -d {' '.join(CASES)} 2>/dev/null) 2>/dev/null || true")
    if not stream:
        return last_picks
    out = io.BytesIO()
    count = 0
    with tarfile.open(fileobj=io.BytesIO(stream)) as archive, tarfile.open(fileobj=out, mode="w") as rewritten:
        for member in archive.getmembers():
            data = archive.extractfile(member).read() if member.isfile() else None
            if data is not None and member.name.endswith(".json"):
                text = data.decode("utf-8").replace(source_dir, target_dir)
                data = text.encode("utf-8")
                if member.name.endswith("polished.json"):
                    count += len(json.loads(text))
                    if merge:  # the target merges every run's file itself, its own runs' included
                        continue
                    member.name += ".relay"
            if data is not None:
                member.size = len(data)
                rewritten.addfile(member, io.BytesIO(data))
            else:
                rewritten.addfile(member)
    renames = " ; ".join(f"[ -f {c}/polished.json.relay ] && mv {c}/polished.json.relay {c}/polished.json"
                         for c in CASES)
    finish = merge if merge else f"{{ {renames} ; true; }}"
    ssh(target, f"mkdir -p {target_dir} && cd {target_dir} && tar xf - && {finish}", out.getvalue())
    print(f"{datetime.now():%H:%M:%S} relayed {count} polished designs", flush=True)
    return last_picks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--until", required=True, help="ISO 8601 with its offset")
    parser.add_argument("--every", type=float, default=30.0)
    parser.add_argument("--source", default="gcp")
    parser.add_argument("--target", default="warpdrive")
    parser.add_argument("--source-dir", help="default ~/e-final-polish/polish on the source")
    parser.add_argument("--target-dir", help="default ~/e-design-search/polish on the target")
    parser.add_argument("--target-checkout", help="the project's checkout on the target, whose polish.py merge then "
                                                  "rebuilds polished.json from every run's file there")
    arguments = parser.parse_args()
    until = datetime.fromisoformat(arguments.until).timestamp()
    source_dir = arguments.source_dir or f"{home(arguments.source)}/e-final-polish/polish"
    target_dir = arguments.target_dir or f"{home(arguments.target)}/e-design-search/polish"
    last_picks = None
    while True:
        try:
            merge = (f"cd {arguments.target_checkout} && .venv/bin/python experiments/E-final-polish/polish.py merge"
                     if arguments.target_checkout else None)
            last_picks = relay_once(arguments.source, source_dir, arguments.target, target_dir, last_picks, merge)
        except (subprocess.SubprocessError, OSError, ValueError, tarfile.TarError) as error:
            print(f"{datetime.now():%H:%M:%S} relay failed, retrying: {error}", flush=True)
        if time.time() >= until:
            break
        time.sleep(arguments.every)


if __name__ == "__main__":
    main()
