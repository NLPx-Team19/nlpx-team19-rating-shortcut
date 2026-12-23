"""Builds the root of the final image: Python, our packages, and only the system libraries they load.
No shell, no package manager. The Debian record of each library's package is kept (as distroless
does it), so vulnerability scanners still see them.

    python collect.py /rootfs"""
import os, re, shutil, subprocess, sys, sysconfig
from pathlib import Path

root = Path(sys.argv[1])
run = lambda *a: subprocess.run(a, capture_output=True, text=True).stdout
stdlib = Path(sysconfig.get_path("stdlib"))
SKIP = {"test", "idlelib", "tkinter", "turtledemo", "ensurepip", "pydoc_data", "__pycache__", "lib2to3"}


def skip(folder, names):
    folder = str(folder)
    top = SKIP if Path(folder) == stdlib else {"__pycache__"}
    dev = Path(folder) == stdlib and {n for n in names if n.startswith("config-")} or set()
    if folder.endswith("/torch"):
        dev |= {"include", "test"} & set(names)  # headers and tests: only for building extensions
    if folder.endswith("/torch/bin"):
        dev |= set(names) - {"torch_shm_manager"}  # the rest are PyTorch's own test programs
    return {n for n in names if n in top} | dev


shutil.copytree(stdlib, root / stdlib.relative_to("/"), symlinks=True, ignore=skip)
(root / "usr/local/bin").mkdir(parents=True)
shutil.copy2(os.path.realpath(sys.executable), root / "usr/local/bin/python3")
for lib in Path("/usr/local/lib").glob("libpython3.*.so*"):
    shutil.copy2(lib, root / "usr/local/lib", follow_symlinks=False)

for link, to in (("lib", "usr/lib"), ("lib64", "usr/lib64")):  # as in Debian
    (root / to).mkdir(parents=True, exist_ok=True)
    (root / link).symlink_to(to)
elf = [p for p in root.rglob("*") if p.is_file() and not p.is_symlink() and open(p, "rb").read(4) == b"\x7fELF"]
needed = set()
for p in elf:
    out = run("ldd", "/" + str(p.relative_to(root)))
    needed |= {m for m in re.findall(r"(/\S+)(?= \(0x)", out) if not m.startswith("/usr/local/")}
packages = set()
for lib in sorted(needed):
    real = Path(os.path.realpath(lib))
    (root / real.relative_to("/")).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(real, root / real.relative_to("/"))
    name = Path(os.path.realpath(os.path.dirname(lib))) / Path(lib).name  # the name programs ask for
    if name != real:
        (root / name.relative_to("/")).symlink_to(os.path.relpath(real, name.parent))
    owner = next((o for f in (str(real), str(real).removeprefix("/usr")) if (o := run("dpkg", "-S", f))), "")
    if not owner:
        sys.exit(f"no package owns {real}")
    packages.add(owner.split(":")[0])
records = root / "var/lib/dpkg/status.d"
records.mkdir(parents=True)
for p in sorted(packages):
    (records / p).write_text(run("dpkg-query", "-s", p))
    shutil.copytree(f"/usr/share/doc/{p}", root / f"usr/share/doc/{p}", symlinks=True, dirs_exist_ok=True)  # licenses
(root / "etc").mkdir(exist_ok=True)
shutil.copy2("/usr/lib/os-release", root / "etc/os-release")
(root / "etc/passwd").write_text("nobody:x:65532:65532:nobody:/nonexistent:/none\n")
(root / "tmp").mkdir(mode=0o1777)
subprocess.run(["ldconfig", "-r", root], check=True)
print("system packages:", *sorted(packages))
