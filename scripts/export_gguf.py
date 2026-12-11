"""M5: S2 adapter -> merged fp16 model -> GGUF f16 -> Ollama Q4_K_M (runs on the laptop).

Steps (each skipped if its output exists, unless --force):
  1. adapter  the S2 checkpoint chosen on dev (results/train/<checkpoints>_selection.json,
              where `checkpoints` comes from configs/systems/S2.yaml), pulled from the
              private runs repo (ckpt/<checkpoints>/<name>), or --adapter <dir>
  2. merge    base model (pinned revision) in float16 on the CPU + adapter, merged and saved
              to exports/S2-merged (same precision as the fp16 HF eval on Kaggle)
  3. convert  llama.cpp's convert_hf_to_gguf.py -> exports/S2-f16.gguf
  4. ollama   `ollama create toolcall-s2:q4_k_m --quantize q4_K_M` from that GGUF
              (and toolcall-s2:f16 with --also-f16, an optional control)
Writes results/export/S2_export.json: hashes and sizes of every artifact, the llama.cpp
commit, the Ollama version and the model digests. Big files stay in exports/ (gitignored).

Needs: a llama.cpp checkout (only its Python converter is used; nothing is compiled):
  git clone https://github.com/ggml-org/llama.cpp ../llama.cpp
and Ollama installed and running. Then:
  uv run scripts/export_gguf.py --llama-cpp ../llama.cpp
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toolcall.runlog import git_sha, package_versions, utc_now, write_json  # noqa: E402

Q4_TAG = "toolcall-s2:q4_k_m"
F16_TAG = "toolcall-s2:f16"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def files_info(folder: Path, pattern: str) -> dict:
    files = sorted(folder.glob(pattern))
    return {
        "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in files},
        "total_bytes": sum(p.stat().st_size for p in files),
    }


def run(cmd: list[str], cwd: Path | None = None) -> str:
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True).stdout


def ollama_get(path: str, url: str) -> dict:
    with urllib.request.urlopen(url.rstrip("/") + path, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def ollama_model(tag: str, url: str) -> dict:
    for m in ollama_get("/api/tags", url).get("models", []):
        if m.get("name") == tag or m.get("model") == tag:
            return {
                "tag": tag,
                "digest": m.get("digest"),
                "size_bytes": m.get("size"),
                "details": m.get("details"),
            }
    return {"tag": tag, "missing": True}


def blob_path(tag: str) -> str | None:
    """The GGUF file Ollama stores for `tag` (the FROM line of its Modelfile)."""
    out = run(["ollama", "show", "--modelfile", tag])
    for line in out.splitlines():
        if line.startswith("FROM ") and ("blobs" in line or line.endswith(".gguf")):
            return line[5:].strip()
    return None


def resolve_adapter(args, out_dir: Path) -> tuple[Path, dict]:
    if args.adapter:
        return Path(args.adapter), {"source": "local", "path": args.adapter}
    s2 = yaml.safe_load((ROOT / "configs/systems/S2.yaml").read_text(encoding="utf-8"))
    ckpts = s2.get("checkpoints", "S2")
    sel_path = ROOT / f"results/train/{ckpts}_selection.json"
    if not sel_path.exists():
        raise SystemExit(f"{sel_path} not found: pass --adapter <dir>")
    selection = json.loads(sel_path.read_text(encoding="utf-8"))
    sel = selection["selected"]
    name = Path(sel["adapter"]).name  # checkpoint-N or final
    remote = f"{selection.get('ckpt_remote', f'ckpt/{ckpts}')}/{name}"
    local = out_dir / "S2-adapter"
    if (local / "source.json").exists() and not args.force:
        prev = json.loads((local / "source.json").read_text(encoding="utf-8"))
        if prev.get("remote") != remote:
            raise SystemExit(f"{local} holds {prev.get('remote')}, not {remote}: use --force")
    info = {
        "source": "hub",
        "selection": sel_path.relative_to(ROOT).as_posix(),
        "remote": remote,
        "candidate": sel["candidate"],
        "dev_run_id": sel["dev_run_id"],
    }
    if args.force or not (local / "adapter_model.safetensors").exists():
        from toolcall import hub

        repo = hub.runs_repo()
        if local.exists():
            shutil.rmtree(local)
        n = hub.pull(remote, local, repo)
        if not n:
            raise SystemExit(f"{remote} not found in {repo}")
        (local / "source.json").write_text(json.dumps({"remote": remote}), encoding="utf-8")
        info["repo"] = repo
    return local, info


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(__doc__.splitlines()[2:]),
    )
    ap.add_argument("--adapter", help="local adapter dir (default: S2's choice, from the Hub)")
    ap.add_argument("--llama-cpp", help="llama.cpp checkout (for convert_hf_to_gguf.py)")
    ap.add_argument("--out-dir", default="exports")
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--quant", default="q4_K_M")
    ap.add_argument("--also-f16", action="store_true", help=f"also create {F16_TAG} (control)")
    ap.add_argument("--force", action="store_true", help="redo steps whose output exists")
    ap.add_argument("--record", default="results/export/S2_export.json")
    args = ap.parse_args()
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    model_cfg = yaml.safe_load((ROOT / "configs/models.yaml").read_text(encoding="utf-8"))["base"]
    record: dict = {"system_id": "S2-q4", "started_at": utc_now(), "git_sha": git_sha(ROOT)}

    # 1. adapter
    adapter, record["adapter"] = resolve_adapter(args, out_dir)
    record["adapter"].update(files_info(adapter, "adapter_model.safetensors"))

    # 2. merge (CPU, float16: the precision the S2 HF eval used)
    merged = out_dir / "S2-merged"
    if args.force or not any(merged.glob("*.safetensors")):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print("merging adapter into the base model (CPU, float16)...", flush=True)
        base = AutoModelForCausalLM.from_pretrained(
            model_cfg["hf_id"],
            revision=model_cfg["hf_revision"],
            dtype=torch.float16,
            low_cpu_mem_usage=True,
        )
        model = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload()
        if merged.exists():
            shutil.rmtree(merged)
        model.save_pretrained(merged, safe_serialization=True)
        AutoTokenizer.from_pretrained(
            model_cfg["hf_id"], revision=model_cfg["hf_revision"]
        ).save_pretrained(merged)
    record["merged"] = {
        "dir": merged.relative_to(ROOT).as_posix(),
        "base": {"hf_id": model_cfg["hf_id"], "hf_revision": model_cfg["hf_revision"]},
        "dtype": "float16",
        **files_info(merged, "*.safetensors"),
    }

    # 3. convert to GGUF f16 with llama.cpp's converter
    gguf = out_dir / "S2-f16.gguf"
    if args.force or not gguf.exists():
        if not args.llama_cpp:
            raise SystemExit("pass --llama-cpp <llama.cpp checkout> to convert to GGUF")
        conv = Path(args.llama_cpp) / "convert_hf_to_gguf.py"
        run([sys.executable, str(conv), str(merged), "--outtype", "f16", "--outfile", str(gguf)])
    llama_commit = None
    if args.llama_cpp:
        llama_commit = run(["git", "-C", args.llama_cpp, "rev-parse", "HEAD"]).strip()
    record["gguf_f16"] = {
        "file": gguf.relative_to(ROOT).as_posix(),
        "bytes": gguf.stat().st_size,
        "sha256": sha256(gguf),
        "llama_cpp_commit": llama_commit,
        "converter": "convert_hf_to_gguf.py --outtype f16",
    }

    # 4. Ollama: quantize to Q4_K_M (and optionally keep an f16 copy as a control)
    modelfile = out_dir / "Modelfile.s2"
    modelfile.write_text(
        f"FROM {gguf.resolve().as_posix()}\n"
        # The eval and the demo send prompts raw (rendered by the HF chat template), so this
        # template only matters for `ollama run`; it passes the prompt through unchanged.
        'TEMPLATE """{{ .Prompt }}"""\n'
        'PARAMETER stop "<|im_end|>"\n'
        'PARAMETER stop "<|endoftext|>"\n'
        "PARAMETER temperature 0\n",
        encoding="utf-8",
    )
    tags = [(Q4_TAG, ["--quantize", args.quant])]
    if args.also_f16:
        tags.append((F16_TAG, []))
    existing = {m.get("name") for m in ollama_get("/api/tags", args.ollama_url).get("models", [])}
    for tag, extra in tags:
        if args.force or tag not in existing:
            run(["ollama", "create", tag, "-f", str(modelfile), *extra])
    record["ollama"] = {
        "version": ollama_get("/api/version", args.ollama_url).get("version"),
        "quantization": args.quant,
        "models": [ollama_model(tag, args.ollama_url) for tag, _ in tags],
        "q4_blob": blob_path(Q4_TAG),
    }
    record["packages"] = package_versions(["transformers", "torch", "peft"])
    record["finished_at"] = utc_now()
    write_json(ROOT / args.record, record)
    q4 = record["ollama"]["models"][0]
    print(
        f"wrote {args.record}\n  merged {record['merged']['total_bytes'] / 1e9:.2f} GB, "
        f"GGUF f16 {record['gguf_f16']['bytes'] / 1e9:.2f} GB, "
        f"{Q4_TAG} {(q4.get('size_bytes') or 0) / 1e9:.2f} GB (digest {q4.get('digest')})\n"
        f"next: uv run scripts/run_eval.py --system configs/systems/S2-q4.yaml --limit 50"
    )


if __name__ == "__main__":
    main()
