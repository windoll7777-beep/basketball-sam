"""Pull SAM3 results from AutoDL to local Mac + render overlay MP4.

Usage:
  AUTODL_SSHPASS=... python3 -m courtstate.consumers.sam3_pull \
      --remote-dir /root/autodl-tmp/sam3_out \
      --local-dir /tmp/sam3_results \
      --render-overlay
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

DEFAULT_VIDEO = "/Users/d0ng/Desktop/Summer project/X2 Courtstat v1/Test1.mov"


def sshpass_pw() -> str:
    pw = os.environ.get("AUTODL_SSHPASS")
    if not pw:
        raise SystemExit("set AUTODL_SSHPASS env var (do NOT hardcode)")
    return pw


def ssh_base(host: str, port: int, user: str) -> list[str]:
    return ["sshpass", "-p", sshpass_pw(), "ssh",
            "-p", str(port), "-o", "StrictHostKeyChecking=no",
            f"{user}@{host}"]


def scp_base(host: str, port: int, user: str) -> list[str]:
    return ["sshpass", "-p", sshpass_pw(), "scp",
            "-P", str(port), "-o", "StrictHostKeyChecking=no"]


def remote_list(remote_dir: str, host: str, port: int, user: str) -> list[str]:
    cmd = ssh_base(host, port, user) + [f"ls -1 {shlex.quote(remote_dir)}"]
    out = subprocess.check_output(cmd, text=True)
    return [x.strip() for x in out.splitlines() if x.strip()]


def pull_dir(remote_dir: str, local_dir: Path, host: str, port: int, user: str) -> list[Path]:
    local_dir.mkdir(parents=True, exist_ok=True)
    src = f"{user}@{host}:{remote_dir}/"
    dst = str(local_dir) + "/"
    cmd = scp_base(host, port, user) + ["-r", src, dst]
    subprocess.check_call(cmd)
    return sorted(p for p in local_dir.rglob("*") if p.is_file())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--remote-dir", required=True)
    ap.add_argument("--local-dir", required=True, type=Path)
    ap.add_argument("--ssh-host", default="connect.westb.seetacloud.com")
    ap.add_argument("--ssh-port", type=int, default=21240)
    ap.add_argument("--ssh-user", default="root")
    ap.add_argument("--video", type=Path, default=Path(DEFAULT_VIDEO))
    ap.add_argument("--render-overlay", action="store_true")
    args = ap.parse_args()

    print(f"listing remote {args.remote_dir} ...", flush=True)
    entries = remote_list(args.remote_dir, args.ssh_host, args.ssh_port, args.ssh_user)
    print(f"remote entries: {entries}", flush=True)

    pulled = pull_dir(args.remote_dir, args.local_dir,
                      args.ssh_host, args.ssh_port, args.ssh_user)
    print(f"pulled {len(pulled)} files -> {args.local_dir}", flush=True)
    for p in pulled:
        print(f"  {p}", flush=True)

    if args.render_overlay:
        from courtstate.consumers.sam3_overlay import render
        for entry in entries:
            tracks_file = args.local_dir / entry / "tracks.jsonl"
            if not tracks_file.exists():
                continue
            out_mp4 = args.local_dir / f"overlay_{entry}.mp4"
            print(f"rendering overlay {out_mp4} ...", flush=True)
            with tracks_file.open() as f:
                tracks = [json.loads(line) for line in f if line.strip()]
            render(args.video, tracks, out_mp4)
    return 0


if __name__ == "__main__":
    sys.exit(main())