"""Clean Windows NVIDIA package gate. See docs/windows-release-gate.md.
Standard-library only. Run on the Windows CUDA build host, never in a user's
dirty checkout. No installer execution, no model download, no remote Git writes.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

SIDECARS = ("vidu_generate.exe", "vidu_worker.dll", "vidu-tokenizer.exe")

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def validate_output(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    build = root / "build-win"
    if output == build or build not in output.parents or output.exists():
        raise ValueError("Output must be a NEW directory below this checkout's build-win")

def only_installer(folder):
    files = list(Path(folder).glob("*.exe"))
    if len(files) != 1 or files[0].stat().st_size == 0:
        raise ValueError("Expected exactly one nonempty NSIS installer, not stale artifacts")
    return files[0]

def verify_sidecars(native, packaged):
    records = {}
    for name in SIDECARS:
        a, b = Path(native)/name, Path(packaged)/name
        if not a.is_file() or not b.is_file() or sha256(a) != sha256(b):
            raise ValueError("Missing or stale packaged native binary: " + name)
        records[name] = sha256(b)
    return records

def run(command, cwd, env, log, timeout=3600):
    """Capture evidence without PowerShell interpreting stderr as an exception."""
    print("RUN", Path(log).name, flush=True)
    with Path(log).open("wb") as f:
        f.write((subprocess.list2cmdline([str(x) for x in command])+"\n").encode("utf-8"))
        f.flush()
        result = subprocess.run([str(x) for x in command], cwd=cwd, env=env,
                                stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"{Path(log).name}: exit {result.returncode}; see {log}")

def smoke_receipt(log):
    text = Path(log).read_text(encoding="utf-8", errors="replace")
    rows = []
    for line in text.splitlines():
        try: rows.append(json.loads(line))
        except ValueError: pass
    ready = next((r for r in rows if isinstance(r,dict) and r.get("event")=="ready"),None)
    turns = [r for r in rows if isinstance(r,dict) and r.get("turn") in ("idle","speech")]
    if (not ready or ready.get("fps") != 24 or len(turns) != 2
        or {r["turn"] for r in turns} != {"idle","speech"}
        or any(r.get("frames",0) <= 0 or r.get("unique_frames",0) < 2 for r in turns)
        or "PASS: idle and speech in one native worker" not in text):
        raise ValueError("Incomplete real worker smoke evidence: "+str(log))
    return {"ready":ready,"turns":turns}

def git(root, *args):
    return subprocess.check_output(["git","-C",str(root),*args],text=True).strip()

def ps_command(script, *args):
    return ["powershell.exe","-NoLogo","-NoProfile","-NonInteractive",
            "-ExecutionPolicy","Bypass","-File",str(script),*map(str,args)]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("libtorch-root","cudnn-root","ffmpeg-root","cuda-root","model-root",
                 "ort-lib","sevenzip","vsdevcmd","output"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--cuda-allow-unsupported-compiler",action="store_true",
                   help="Explicit lab opt-in only for CUDA 12.4 + newer VS toolset")
    p.add_argument("--require-nanovsr",action="store_true")
    a=p.parse_args()
    if os.name != "nt": p.error("Run on the Windows build host")
    root=Path(__file__).resolve().parents[1]
    validate_output(root,a.output)
    if git(root,"status","--porcelain"):
        p.error("Commit or isolate all changes first; gate requires a clean source revision")
    if subprocess.run(["git","-C",str(root),"check-ignore","--quiet",str(a.output)]).returncode:
        p.error("Output must be git-ignored")
    for name in ("libtorch_root","cudnn_root","ffmpeg_root","cuda_root","model_root","ort_lib"):
        if not getattr(a,name).is_dir(): p.error("Missing "+name)
    for name in ("sevenzip","vsdevcmd"):
        if not getattr(a,name).is_file(): p.error("Missing "+name)
    nano=a.model_root/"upscale_models/nanovsr_644k_x4.safetensors"
    if a.require_nanovsr and not nano.is_file(): p.error("Required NanoVSR is missing")
    out=a.output.resolve();out.mkdir(parents=True)
    evidence={"status":"running","source_commit":git(root,"rev-parse","HEAD"),
              "started_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "scope":"clean-build + actual NSIS payload + native RTX idle/speech",
              "excluded":["interactive GUI acceptance","NSIS install/upgrade/uninstall",
                          "physical microphone","all resolutions","visual jitter/lip quality",
                          "GUI MP4 export","RTX5090/AMD","distribution licensing approval"]}
    manifest=out/"release-manifest.json"
    def save():manifest.write_text(json.dumps(evidence,indent=2,ensure_ascii=False),encoding="utf-8")
    save()
    try:
        # Import only toolchain environment, retaining the user environment outside this process.
        setup=out/"vs-env.cmd"
        setup.write_text('@echo off\ncall "'+str(a.vsdevcmd)+'" -arch=x64 -host_arch=x64 >nul\nif errorlevel 1 exit /b 1\nset\n',encoding="ascii")
        raw=subprocess.check_output([os.environ["COMSPEC"],"/d","/c",str(setup)],text=True)
        env=os.environ.copy()
        for line in raw.splitlines():
            if "=" in line and not line.startswith("="):
                k,v=line.split("=",1);env[k.upper()]=v
        env["ORT_LIB_LOCATION"]=str(a.ort_lib.resolve())
        env["CARGO_NET_OFFLINE"]="true"
        env["CARGO_TARGET_DIR"]=str(out/"cargo")
        env["LOCAVATAR_TEST_MOSS_DIR"]=str(a.model_root/"tts/moss-tts-nano-onnx")
        # Never race another user's live avatar process.
        run(["powershell.exe","-NoProfile","-Command",
             "if(Get-Process locavatar-desktop,vidu_generate -ErrorAction SilentlyContinue){exit 3}"],
            root,env,out/"00-process-guard.log",30)
        run([sys.executable,root/"scripts/test-windows-release-gate.py"],
            root,env,out/"01-gate-tests.log",60)
        native=out/"native"
        cmake=shutil.which("cmake",path=env["PATH"])
        if not cmake:raise ValueError("CMake missing from VS environment")
        configure=[cmake,"-S",root,"-B",native,"-G","Ninja","-DCMAKE_BUILD_TYPE=Release",
                   "-DLOCAVATAR_BACKEND=nvidia","-DCMAKE_CUDA_ARCHITECTURES=89",
                   "-DCMAKE_CUDA_COMPILER="+str(a.cuda_root/"bin/nvcc.exe"),
                   "-DLOCAVATAR_LIBTORCH_ROOT="+str(a.libtorch_root),
                   "-DLOCAVATAR_CUDNN_ROOT="+str(a.cudnn_root)]
        if a.cuda_allow_unsupported_compiler:configure+=["-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler"]
        run(configure,root,env,out/"02-cmake.log")
        run([cmake,"--build",native,"--target","vidu_generate","-j","6"],root,env,out/"03-native.log")
        desktop=root/"apps/desktop"
        npm=shutil.which("npm.cmd",path=env["PATH"])
        if not npm:raise ValueError("npm.cmd missing from PATH")
        run([env["COMSPEC"],"/d","/c",npm,"ci","--offline","--no-audit","--no-fund"],
            desktop,env,out/"04-npm-ci.log")
        run(["node","--test","tests/startup-preview.test.mjs"],desktop,env,out/"05-frontend-tests.log")
        cargo=shutil.which("cargo",path=env["PATH"])
        if not cargo:raise ValueError("Cargo missing from PATH")
        base=[cargo,"test","--manifest-path",desktop/"src-tauri/Cargo.toml","--release","--locked","--offline","--lib"]
        run(base,root,env,out/"06-rust-tests.log")
        run(base+["native_selected_moss_voice_matches_pcm_even_with_different_engine_default","--","--ignored","--nocapture"],
            root,env,out/"07-real-moss-voice.log")
        run(ps_command(root/"scripts/test-windows-nvidia-runtime.ps1"),root,env,out/"08-runtime-tests.log")
        run(ps_command(root/"scripts/build-windows-nvidia-installer.ps1",
                       "-EngineDirectory",native/"bin","-CargoTargetDirectory",out/"cargo"),
            root,env,out/"09-installer.log")
        setup=only_installer(out/"cargo/release/bundle/nsis")
        artifacts=out/"artifacts";artifacts.mkdir()
        shutil.copy2(setup,artifacts/setup.name)
        run(ps_command(root/"scripts/build-windows-nvidia-runtime.ps1",
                       "-LibTorchRoot",a.libtorch_root,"-FFmpegRoot",a.ffmpeg_root,
                       "-OutputDirectory",artifacts),root,env,out/"10-runtime-zip.log")
        archive=artifacts/"LocAvatar-NVIDIA-Runtime-cu124.zip"
        payload=out/"payload"
        run([a.sevenzip,"x",setup,"-o"+str(payload),"-y"],root,env,out/"11-extract.log")
        evidence["sidecar_sha256"]=verify_sidecars(native/"bin",payload/"resources/win-nvidia")
        if sha256(payload/"locavatar-desktop.exe")!=sha256(out/"cargo/release/locavatar-desktop.exe"):
            raise ValueError("Extracted desktop executable does not match this build")
        run(ps_command(root/"scripts/Install-LocAvatar-NVIDIA-Runtime.ps1",
                       "-InstallDirectory",payload,"-Archive",archive,"-ArchiveSha256",sha256(archive)),
            root,env,out/"12-runtime-install.log")
        clean=env.copy()
        clean["PATH"]=str(payload/"resources/win-nvidia")+";"+os.environ["SystemRoot"]+r"\System32;"+os.environ["SystemRoot"]
        for key in list(clean):
            if key.startswith("LOCAVATAR_"):clean.pop(key)
        smoke=[sys.executable,root/"scripts/smoke-live-worker.py",
               "--engine",payload/"resources/win-nvidia/vidu_generate.exe","--model-root",a.model_root,
               "--image",payload/"resources/portrait.png","--avatar-size","288","512",
               "--duration","1","--timeout","600"]
        run(smoke+["--capture",out/"capture-native"],root,clean,out/"13-packaged-native.log",660)
        evidence["native_smoke"]=smoke_receipt(out/"13-packaged-native.log")
        if nano.is_file():
            run(smoke+["--nanovsr",nano],root,clean,out/"14-packaged-nanovsr.log",660)
            evidence["nanovsr_smoke"]=smoke_receipt(out/"14-packaged-nanovsr.log")
        else:evidence["nanovsr_smoke"]="not tested: optional local weights absent"
        evidence["artifacts"]=[{"file":str(x.relative_to(out)),"bytes":x.stat().st_size,"sha256":sha256(x)}
                               for x in (artifacts/setup.name,archive,payload/"locavatar-desktop.exe")]
        for name in ("Install-LocAvatar-NVIDIA.ps1","Install-LocAvatar-NVIDIA-Runtime.ps1",
                     "Remove-LocAvatar-NVIDIA-Runtime.ps1","Verify-LocAvatar-Models.ps1"):
            shutil.copy2(root/"scripts"/name,artifacts/name)
        if git(root,"rev-parse","HEAD")!=evidence["source_commit"] or git(root,"status","--porcelain"):
            raise ValueError("Source revision changed during release gate")
        evidence["status"]="passed"
        evidence["finished_utc"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
        save()
        print("PASS: packaging/native gate only; see excluded acceptance items in",manifest)
        return 0
    except Exception as exc:
        evidence["status"]="failed";evidence["error"]=str(exc);save()
        print("FAIL:",exc,file=sys.stderr)
        return 1

if __name__=="__main__":
    sys.exit(main())
