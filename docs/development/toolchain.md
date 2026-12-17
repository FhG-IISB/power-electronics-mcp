# External solver toolchain (user-space, no sudo)

How to install every external solver the tools call — verified end-to-end on a
Rocky Linux 8.10 login node (glibc 2.28, GCC 8.5) with **no root** access.
Everything lands under `$PEM_ROOT` (default `$HOME/pem-solvers`) and the project
checkout; nothing writes outside those.

The ground rules this follows:

- Rocky 8's system Python (3.6) and GCC 8.5 are too old, so the base comes from a
  **conda-forge environment** (`compilers`, OpenBLAS, cmake, ngspice) and Elmer /
  FastHenry / FastCap are **built from source** into `$PEM_ROOT`.
- `kicad-cli` only exists as a container (no conda-forge package; EL8 packages
  predate `kicad-cli`), so it runs from an **Apptainer** image behind a wrapper.
- Nothing is required: a missing solver makes only that step degrade (`ok: false`
  with a reason). This page is only for getting the full toolset working.

## 0. Layout

```bash
export PEM_ROOT="${PEM_ROOT:-$HOME/pem-solvers}"   # ~6 GB (most of it KiCad)
mkdir -p "$PEM_ROOT"/{bin,src}
df -h "$PEM_ROOT"        # check space first
```

Create the env (miniforge; use `mamba` if present):

```bash
mamba create -y -p "$PEM_ROOT/env" -c conda-forge \
    python=3.11 pip git make cmake compilers openblas ngspice libglu apptainer
```

`pixi` works instead of miniforge (same packages, environment kept in its own
workspace). The project's `requires-python` is `>=3.11`, so 3.11 is right.

Write `$PEM_ROOT/env.sh` and source it in every shell that runs the tools:

```bash
export PEM_ROOT="${PEM_ROOT:-$HOME/pem-solvers}"
eval "$(conda shell.bash hook)"
conda activate "$PEM_ROOT/env"
export ELMER_HOME="$PEM_ROOT/elmer"
export PATH="$PEM_ROOT/bin:$ELMER_HOME/bin:$PATH"
export APPTAINER_CACHEDIR="$PEM_ROOT/.cache/apptainer"
export APPTAINER_TMPDIR="$PEM_ROOT/.tmp/apptainer"
```

Verify: `echo "$CONDA_PREFIX" "$CC" "$FC"` — note `$CC`/`$FC` may be empty after
activation; point cmake at the env compilers explicitly (section 3).

## 1. ngspice

Installed by the env (`conda-forge` builds ngspice 36+). Check:

```bash
ngspice --version
```

Fallback if the conda build is too old for the netlists: build the source
tarball with `./configure --prefix="$PEM_ROOT/ngspice" --with-x=no
--enable-xspice --enable-cider --disable-debug && make -j && make install`,
then put `$PEM_ROOT/ngspice/bin` ahead of the env on `PATH`.

## 2. gmsh / meshio (the `[field]` extra)

From the project checkout, inside the activated env (or the repo venv):

```bash
pip install -e ".[field]"
python -c "import gmsh, meshio; gmsh.initialize(); print(gmsh.__version__); gmsh.finalize()"
```

If `pip` is preferred over `uv` here it is because the gmsh wheel loads system
X11/OpenGL at import time. On a headless node the import may fail with
`libGLU.so.1` / `libXcursor.so.1` / ... — fix without root by installing the
named libs into the env: `mamba install -y -p "$PEM_ROOT/env" -c conda-forge
libglu xorg-libxcursor xorg-libxft xorg-libxinerama xorg-libxrender
xorg-libxfixes`, and only if still missing add
`export LD_LIBRARY_PATH="$CONDA_PREFIX/lib"` to `env.sh`.

## 3. Elmer FEM (ElmerSolver, ElmerGrid)

Serial build, no GUI, no MPI. The tools default to `ranks=1` and call
`ElmerSolver_mpi` only for `ranks > 1` (via `kb/tools/_setup/elmer_mpi`, which
is not shipped in this checkout), so `-DWITH_MPI=FALSE` is correct.

```bash
source "$PEM_ROOT/env.sh"
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-cc" \
       CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-c++" \
       FC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gfortran"
cd "$PEM_ROOT/src"
git clone --depth 1 --branch release-26.2.1 https://github.com/ElmerCSC/elmerfem.git
cmake -S elmerfem -B elmer-build \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PEM_ROOT/elmer" \
    -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" \
    -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" -DCMAKE_Fortran_COMPILER="$FC" \
    -DBLAS_LIBRARIES="$CONDA_PREFIX/lib/libopenblas.so" \
    -DLAPACK_LIBRARIES="$CONDA_PREFIX/lib/libopenblas.so" \
    -DWITH_MPI=FALSE -DWITH_OpenMP=TRUE \
    -DWITH_ELMERGUI=FALSE -DWITH_ElmerIce=FALSE
cmake --build elmer-build -j "$(nproc)"     # 15-40 min
cmake --install elmer-build
```

Notes:

- **Use the env compilers** (`$CC`/`$FC` above) — a bare `cmake` run picks
  `/usr/bin/f95`/`gcc` 8.5, which is too old. CMake must see the `x86_64-conda-…`
  toolchain.
- If CMake still can't find BLAS/LAPACK, pass the two `-DBLAS_LIBRARIES` /
  `-DLAPACK_LIBRARIES` lines above.
- On a shared login node lower `-j` or build inside a batch job.

Check: `ElmerGrid` prints usage; `cd $(mktemp -d) && ElmerSolver` prints the
version banner then stops (no case file). A `cannot open shared object file`
loader error means the env is not active (the binaries link the env's libs).

## 4. FastHenry and FastCap

Both are small K&R C codebases. Prefer `/usr/bin/gcc` (8.5 accepts the code with
the flags below); pass `-std=gnu89 -fcommon -w`. Override only `CC` on the make
line — the Makefiles carry required `-D` defines in `CFLAGS`.

Two fixes are needed on modern glibc, both on the compiler command line (no
source edits):

1. **`stime` conflict** — `resusage.h` declares its own `stime`, which glibc's
   `time.h` also declares under `_DEFAULT_SOURCE`. Define `_POSIX_C_SOURCE`
   (e.g. `-D_POSIX_C_SOURCE=200112L`) so glibc hides `stime`; `getrusage` stays
   available.
2. **`static ... follows non-static declaration`** — several K&R functions
   (`placeq`, `indexkid`, `getnbrs`, `linkcubes`, `setMaxq`, `getAllInter`,
   `set_vector_masks` in `mulSetup.c`) are called before their `static`
   definition. Inject an old-style forward-declaration header via `-include`
   (shipped as `fastcap_forward.h` next to the source):

```bash
git clone --depth 1 https://github.com/ediloren/FastHenry2.git
git clone --depth 1 https://github.com/ediloren/FastCap2.git

# FastHenry
cd FastHenry2 && sh ./config x64 && make all CC="/usr/bin/gcc -std=gnu89 -fcommon -w"
cp bin/fasthenry bin/zbuf "$PEM_ROOT/bin/"

# FastCap
cd ../FastCap2
cat > fastcap_forward.h <<'EOF'
static int placeq();    static int indexkid();
static int getnbrs();   static int linkcubes();
static int setMaxq();   static int getAllInter();
static int set_vector_masks();
EOF
make all CC="/usr/bin/gcc -std=gnu89 -fcommon -w -D_POSIX_C_SOURCE=200112L \
             -include $PWD/fastcap_forward.h"
cp bin/fastcap bin/cubegen bin/capgen bin/busgen "$PEM_ROOT/bin/"
```

Use the `master` branches (the `WinMSVS` branch is the Windows GUI port).

Check: `fasthenry msm.inp` (from `FastHenry2/examples/`) writes `Zc.mat`;
`fastcap sphere2.neu` (from `FastCap2/examples/`) prints a capacitance matrix.
Both exit non-zero after printing results — that is their normal completion.

## 5. kicad-cli (Apptainer container)

`kicad-cli` exists only in KiCad 7+; KiCad 9 provides both `pcb drc` and
`pcb render`. Container route (needs unprivileged user namespaces:
`cat /proc/sys/user/max_user_namespaces` must be > 0):

```bash
apptainer pull "$PEM_ROOT/images/kicad.sif" docker://kicad/kicad:9.0

cat > "$PEM_ROOT/bin/kicad-cli" <<'EOF'
#!/bin/sh
exec apptainer exec "$PEM_ROOT/images/kicad.sif" kicad-cli "$@"
EOF
chmod +x "$PEM_ROOT/bin/kicad-cli"
```

Apptainer binds `$HOME`, `/tmp` and the cwd by default; add `--bind /path` to
the wrapper for boards written elsewhere. The image is ~1.2 GB; set
`APPTAINER_CACHEDIR`/`APPTAINER_TMPDIR` under `$PEM_ROOT` (already in `env.sh`).

Check: `kicad-cli version` prints 9.x, then run `kicad-cli pcb drc` on a board
file from the tests or fixtures.

## 6. Wiring: `.env` and `opencode.json`

The MCP server (launched by opencode) inherits its environment from the
`environment` block of `opencode.json` and from the project-root `.env`
(opencode loads it automatically). Point every `PEM_*_PREFIX` at the install —
`check_env.py` probes `<prefix>/bin/<name>` then `<prefix>/<name>`:

```
# .env (gitignored)
PEM_ROOT=$HOME/pem-solvers
PEM_ELMER_PREFIX=$HOME/pem-solvers/elmer
PEM_NGSPICE_PREFIX=$HOME/pem-solvers/env
PEM_KICAD_CLI_PREFIX=$HOME/pem-solvers
PEM_FASTHENRY_PREFIX=$HOME/pem-solvers
PEM_FASTCAP_PREFIX=$HOME/pem-solvers
```

Regenerating `opencode.json` with the Elmer prefix picked up:

```bash
PEM_ELMER_PREFIX="$PEM_ROOT/elmer" .venv/bin/python scripts/setup.py --no-sync
```

## 7. Final verification

```bash
source "$PEM_ROOT/env.sh"
cd <project checkout>
.venv/bin/python scripts/check_env.py
```

Every row found: `elmer`, `ngspice`, `kicad-cli`, `fasthenry`, `fastcap`,
`gmsh`, `meshio`, `kiutils` (the remaining `pyvista`/`pdfplumber`/`tables` are
optional Python extras that degrade cleanly). For any solver that could not be
installed, leave it missing — the tools return `ok: false` with a reason by
design. Do not substitute a different program or stub a binary to fake the
check.
