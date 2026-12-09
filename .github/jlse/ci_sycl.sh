#!/bin/bash
# SYCL CI on a GitLab `batch`-runner GPU node (Jacamar). The actual device is
# printed at the top of every job log (dpctl device list / sycl-ls --verbose).
# Single GPU per process (level_zero:0 via ZE_AFFINITY_MASK).
#
#   ci_sycl.sh build              build the SYCL backend, publish the built tree
#                                 to $CI_ROOT/builds/$CI_PIPELINE_ID
#   ci_sycl.sh test <path>...     run pytest on that built tree
#
# Optional environment (GitLab CI/CD variables):
#   CI_ROOT        shared dir for envs, caches, builds  (default $HOME/gitlab-sycl-ci)
#   SYCL_ARCHITECTURES  generic | pvc                   (default generic)
#   SYCL_TILES     GPU tiles to shard the tests over    (default: all visible)
#   Invariant: never more than ONE test process on a tile at any time
#   (several processes sharing a tile caused GPU page faults and wrong results),
#   so pytest never runs with xdist (-n) here.
#   PR_NUMBER, PR_REPO   set by the PR poller: build that GitHub PR's merge
#                        ref (or head, on conflicts) instead of this checkout.
#                        This script, env.yml and .gitlab-ci.yml always come
#                        from the trusted checkout, never from the PR.
set -uo pipefail

MODE="${1:-}"; shift || true
SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TRUSTED_DIR="$SRC_DIR"   # CI config; SRC_DIR becomes the PR worktree for PR builds
CI_ROOT="${CI_ROOT:-$HOME/gitlab-sycl-ci}"
LOG_DIR="${LOG_DIR:-$TRUSTED_DIR/ci-logs/$MODE}"
# Keyed by pipeline: PR pipelines all run from the same trusted commit.
BUILD_DIR="$CI_ROOT/builds/${CI_PIPELINE_ID:-local}"
# One fresh conda env per pipeline, like the GitHub CPU CI (which re-solves on
# every run and caches only downloaded packages): the nightly dpnp / newest
# dpctl are picked up automatically. Test jobs reuse the env their build used.
ENV_PREFIX="$CI_ROOT/envs/${CI_PIPELINE_ID:-local}"
mkdir -p "$CI_ROOT" "$LOG_DIR"

# The build and test jobs execute untrusted PR code (setup.py, pytest). The
# reporting tokens are project variables, so they are in this job's environment;
# drop them now, because only the report jobs need them. Scrubbing the published
# logs is best-effort and cannot catch a token a PR re-encodes (base64, split).
unset GITHUB_GIST_TOKEN GITHUB_STATUS_TOKEN GITHUB_COMMENT_TOKEN \
  GITHUB_READ_TOKEN GITLAB_TRIGGER_TOKEN

# Record why this job failed so report_pr.py can show it on the PR: the job trace
# is not an artifact (and gitlab.jlse is private), ci-logs/ is.
fail() {
  local stage="$1"; shift
  echo "$*"
  printf 'stage: %s\nreason: %s\n' "$stage" "$*" >> "$LOG_DIR/00_failure.log"
  exit 1
}

# Everything that mutates the shared micromamba root ($CI_ROOT/mroot) runs under
# one lock: the PR poller starts up to PR_MAX_TRIGGERS (2) pipelines at once, and
# one job's cache cleanup under another job's running download truncates repodata
# exactly like a dropped connection. /home (Lustre) is mounted -o flock.
with_mroot_lock() {
  (
    flock -w "${MROOT_LOCK_TIMEOUT:-3600}" 9 ||
      { echo "timed out after ${MROOT_LOCK_TIMEOUT:-3600}s waiting for $CI_ROOT/mroot.lock"; exit 1; }
    "$@"
  ) 9>"$CI_ROOT/mroot.lock"
}

# Fail early and clearly instead of with a half-written env / cache.
check_disk() {
  local need_gb="${1:-${CI_MIN_FREE_GB:-40}}" avail_gb
  avail_gb=$(df -Pk "$CI_ROOT" 2>/dev/null | awk 'NR==2 {print int($4/1048576)}')
  echo "free space on $CI_ROOT: ${avail_gb:-?} GB (need >= $need_gb GB)"
  command -v lfs >/dev/null 2>&1 && lfs quota -h -u "$(id -un)" "$CI_ROOT" 2>/dev/null | tail -n +2 | head -3
  if [ -n "$avail_gb" ] && [ "$avail_gb" -lt "$need_gb" ]; then
    echo "ERROR: only $avail_gb GB free on $CI_ROOT; clean up $CI_ROOT/{envs,builds,ccache,sycl_cache,mroot/pkgs}"
    return 1
  fi
}

# BDFs of the Intel GPUs in the order level-zero enumerates them (PCI order).
# xpu-smi lists exactly the cards level-zero can use, which is what matters here:
# an unusable card (dead, driver wedged) is still in lspci, and counting it would
# shift every tile -> node mapping. lspci is the fallback when xpu-smi is absent.
gpu_bdfs() {
  local bdf
  if command -v xpu-smi >/dev/null 2>&1; then
    bdf=$(xpu-smi discovery 2>/dev/null |
      sed -n 's/.*PCI BDF Address: *\([0-9a-fA-F:.]*\).*/\1/p' | tr 'A-F' 'a-f')
    if [ -n "$bdf" ]; then printf '%s\n' "$bdf"; return 0; fi
  fi
  lspci -Dn 2>/dev/null | awk '/8086:0bd5/ {print $1}' | sort
}

# Count the CPUs in a sysfs cpulist such as "0-31,64-95" (prints 0 when empty).
count_cpulist() {
  local list="$1" part a b total=0
  local -a parts=()
  [ -n "$list" ] || { echo 0; return; }
  IFS=, read -r -a parts <<< "$list"
  for part in "${parts[@]}"; do
    if [[ $part == *-* ]]; then
      a="${part%-*}"; b="${part#*-}"
      [ "$b" -ge "$a" ] 2>/dev/null && total=$((total + b - a + 1))
    else
      total=$((total + 1))
    fi
  done
  echo "$total"
}

fetch_micromamba() {
  local MM="$1" url
  "$MM" --version >/dev/null 2>&1 && return 0
  # micro.mamba.pm returns 503 through the JLSE proxy; the GitHub release works.
  url="https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64"
  [ -n "${MICROMAMBA_VERSION:-}" ] &&
    url="https://github.com/mamba-org/micromamba-releases/releases/download/$MICROMAMBA_VERSION/micromamba-linux-64"
  mkdir -p "$(dirname "$MM")"
  # Download to a temp name, rename only once it runs: a partial binary must
  # never sit at $MM, where every later job would reuse it.
  if curl -fsSL --retry 3 --retry-delay 10 -o "$MM.tmp.$$" "$url" && chmod +x "$MM.tmp.$$" &&
     "$MM.tmp.$$" --version; then
    mv -f "$MM.tmp.$$" "$MM"
  else
    rm -f "$MM.tmp.$$"; return 1
  fi
}

# One `micromamba create` attempt; runs under with_mroot_lock.
mm_create_attempt() {
  local MM="$1" env_file="$2" attempt="$3" rc_args=()
  if [ "$attempt" -eq 1 ]; then
    # Repodata (+ .solv and state.json, which caches the has_zst verdict) is a
    # few MB: drop it every time so an interrupted earlier download cannot
    # poison this solve. Downloaded packages are kept.
    rm -rf "$MAMBA_ROOT_PREFIX/pkgs/cache"
  else
    # "ZSTD decompression error: Unknown frame descriptor" + curl error 23 is
    # the streaming zstd decoder rejecting the body it was SERVED (proxy error
    # page / truncated transfer) -- it reproduces with an empty cache. Retry
    # with plain repodata.json (only an rc file can set this; the env var is
    # ignored), clean index cache + stale locks, and on the last try unused
    # packages and tarballs too.
    if [ "$attempt" -ge 3 ]; then "$MM" clean -y --all >/dev/null 2>&1
    else "$MM" clean -y --index-cache --locks >/dev/null 2>&1; fi
    rm -rf "$MAMBA_ROOT_PREFIX/pkgs/cache"
    printf 'repodata_use_zst: false\n' > "$CI_ROOT/mambarc-nozst.yml"
    rc_args=(--rc-file "$CI_ROOT/mambarc-nozst.yml")
  fi
  rm -rf "$ENV_PREFIX"
  "$MM" create -y ${rc_args[@]+"${rc_args[@]}"} -p "$ENV_PREFIX" -f "$env_file" || return 1
  # env.yml: nightly dpnp/dpctl WITHOUT their dependencies, so conda
  # does not pull in mkl / intel-sycl-rt / tbb / onemkl-sycl-* / opencl-rt: the
  # oneAPI runtime comes from the system modules (and the level-zero stack from the image).
  if [ "$(basename "$env_file")" = env.yml ]; then
    "$MM" install -y --no-deps ${rc_args[@]+"${rc_args[@]}"} -p "$ENV_PREFIX" \
      -c dppy/label/dev -c conda-forge dppy/label/dev::dpnp dppy/label/dev::dpctl || return 1
  fi
}

# Fail fast with a clear log if the solved env cannot run the port.
env_sanity() {
  "$ENV_PREFIX/bin/python" - <<'EOF' 2>&1 | tee "$LOG_DIR/06_env_sanity.log"
import sys, numpy, scipy, pyscf, dpctl, dpnp
import dpctl.compiler  # gpu4pyscf/cupy/rawkernel.py needs dpctl >= 0.23
print("python", sys.version.split()[0], "| dpctl", dpctl.__version__, "| dpnp", dpnp.__version__,
      "| numpy", numpy.__version__, "| scipy", scipy.__version__, "| pyscf", pyscf.__version__)
EOF
  return "${PIPESTATUS[0]}"
}

create_env() {
  local MM="$CI_ROOT/bin/micromamba" tries="${ENV_CREATE_TRIES:-3}" attempt rc=1
  check_disk || return 1
  # Shared package cache: re-solving per pipeline only re-downloads what changed.
  export MAMBA_ROOT_PREFIX="$CI_ROOT/mroot"
  mkdir -p "$MAMBA_ROOT_PREFIX"
  with_mroot_lock fetch_micromamba "$MM" || { echo "could not install micromamba"; return 1; }
  # The toolchain comes from the node's system modules (setup_env), so the conda
  # env carries only python + nightly dpnp/dpctl + pip test deps (env.yml).
  # Override the file with SYCL_CI_ENV_FILE.
  local env_file="${SYCL_CI_ENV_FILE:-$TRUSTED_DIR/.github/jlse/env.yml}"
  echo "conda env file: $env_file" | tee "$LOG_DIR/04_env_file.log"
  for attempt in $(seq 1 "$tries"); do
    echo "=== micromamba create: attempt $attempt/$tries ==="
    with_mroot_lock mm_create_attempt "$MM" "$env_file" "$attempt" 2>&1 |
      tee "$LOG_DIR/05_env_create_$attempt.log"
    rc="${PIPESTATUS[0]}"
    [ "$rc" -eq 0 ] && break
    echo "micromamba create failed (rc=$rc, attempt $attempt/$tries)"
    [ "$attempt" -lt "$tries" ] && sleep $((attempt * 60))   # backoff, lock released
  done
  if [ "$rc" -ne 0 ]; then rm -rf "$ENV_PREFIX"; check_disk; return 1; fi
  "$MM" list -p "$ENV_PREFIX" 2>&1 | grep -E 'dpnp|dpctl|dpcpp|intel-sycl-rt|mkl ' | tee "$LOG_DIR/05_env_versions.log"
  # Exact solve of the moving nightly label, for reproducing a past pipeline.
  "$MM" env export -p "$ENV_PREFIX" --explicit > "$LOG_DIR/05_env_explicit.txt" 2>&1 || true
  # The import check is NOT run here: with --no-deps (env.yml) the env deliberately
  # carries no oneAPI runtime, so dpctl only imports after setup_env has loaded the
  # node modules. do_build runs env_sanity right after setup_env and only then marks
  # the env usable (.ci_env_ok), so a test job never picks up an unverified env.

  # Drop envs of old pipelines.
  find "$CI_ROOT/envs" -mindepth 1 -maxdepth 1 -type d -mtime +3 -exec rm -rf {} + 2>/dev/null
}

setup_env() {
  export PATH="$ENV_PREFIX/bin:$PATH"
  # Toolchain from the node's system modules — icx/icpx/ifx, MKL, TBB, cmake,
  # IGC/ocloc; patchelf and ccache from the spack modules; the level-zero loader +
  # GPU driver from the node image (/usr/lib64). The conda env provides only python,
  # nightly dpnp/dpctl and the test deps.
  if ! command -v module >/dev/null 2>&1 && [ -f /etc/profile.d/modules.sh ]; then
    . /etc/profile.d/modules.sh
  fi
  module use "${SYCL_MODULE_PATH:-/soft/modulefiles}"
  # shellcheck disable=SC2086
  module load ${SYCL_MODULES:-intel/oneapi/release/2026.2.0 compiler mkl cmake}
  module load spack
  module load patchelf
  module load ccache
  # Modules prepend to PATH: keep the conda env's python/pytest first.
  export PATH="$ENV_PREFIX/bin:$PATH"
  command -v patchelf >/dev/null 2>&1 || { echo "ERROR: patchelf not found after 'module load spack patchelf'"; return 1; }
  command -v ccache >/dev/null 2>&1 || { echo "ERROR: ccache not found after 'module load spack ccache'"; return 1; }
  export CC=icx CXX=icpx FC=ifx
  # MKLROOT/TBBROOT are set by the mkl/compiler modules.
  if ! command -v ocloc >/dev/null 2>&1 && [ -e "$ENV_PREFIX"/bin/ocloc-* ]; then
    ln -sf "$(basename "$ENV_PREFIX"/bin/ocloc-*)" "$ENV_PREFIX/bin/ocloc"
  fi
  # Level-zero (libze_loader + libze_intel_gpu) comes from the node image in
  # /usr/lib64 and is found by the dynamic linker: add NOTHING for it here. The
  # old /soft/libraries/intel-gpu-umd/*/lib64 dirs (loader <= 1.17) must not be on
  # LD_LIBRARY_PATH: the oneAPI 2026.2 UR adapter needs a newer loader, otherwise
  # dpctl sees zero GPUs and `import gpu4pyscf` aborts (toolchain_check catches it).
  export LD_LIBRARY_PATH="$ENV_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export CCACHE_DIR="$CI_ROOT/ccache" CCACHE_MAXSIZE=10G
  export SYCL_CACHE_PERSISTENT=1 SYCL_CACHE_DIR="$CI_ROOT/sycl_cache"
  # chiatta nodes have 8 two-tile Max 1550 cards. Single-GPU CI: with the FLAT
  # hierarchy every tile is a device, and mask 0 leaves exactly one (tile 0).
  # All overridable from the job environment.
  export ZE_ENABLE_SYSMAN="${ZE_ENABLE_SYSMAN:-1}"
  export ZE_FLAT_DEVICE_HIERARCHY="${ZE_FLAT_DEVICE_HIERARCHY:-FLAT}"
  export ZE_AFFINITY_MASK="${ZE_AFFINITY_MASK:-0}"
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
  export ONEAPI_DEVICE_SELECTOR="${ONEAPI_DEVICE_SELECTOR:-level_zero:gpu}"
}

toolchain_check() {
  # The group's exit status is that of its LAST command, so the GPU check's status
  # is kept in gpu_rc and re-raised at the end (before, a trailing
  # `sycl-ls | head || true` made this check always succeed and a node without a
  # usable GPU only failed after the full build, at the import smoke test).
  {
    hostname; date
    env | grep -E '^(ZE_|ONEAPI_DEVICE_SELECTOR|OMP_NUM_THREADS)' | sort || true
    { icpx --version | head -1; } || true
    python -c "import dpctl, dpnp; print('dpctl', dpctl.__version__, '| dpnp', dpnp.__version__); dpctl.lsplatform()"
    # Identify the actual device running this CI at the top of the log, show which
    # level-zero loader was really loaded, and run one real kernel (JIT + launch).
    python - <<'PYEOF'
import sys
import dpctl
d = dpctl.get_devices(device_type='gpu')   # loads the level-zero loader lazily
loaders = sorted({l.split()[-1] for l in open('/proc/self/maps') if 'libze_loader' in l})
drivers = sorted({l.split()[-1] for l in open('/proc/self/maps') if 'libze_intel_gpu' in l})
print('level-zero loader:', *(loaders or ['<not loaded>']))
print('level-zero driver:', *(drivers or ['<not loaded>']))
# The loader and driver MUST be the ones installed in the node image.
stray = [p for p in loaders + drivers if not p.startswith('/usr/lib64/')]
if stray:
    sys.exit('ERROR: level-zero must come from the node image (/usr/lib64), but loaded: '
             + ' '.join(stray) + ' (check LD_LIBRARY_PATH and the conda env for libze_*)')
print('GPU devices:', *d, sep='\n  ')
if not d:
    sys.exit('ERROR: no SYCL GPU device visible. Check the level-zero loader above: it '
             'must be the image one (/usr/lib64/libze_loader.so.1, >= 1.24); the old '
             '/soft/libraries/intel-gpu-umd loaders are too old for the 2026.2 runtime.')
import dpnp
s = float(dpnp.arange(8.0).sum())
assert s == 28.0, f'GPU kernel returned {s}, expected 28.0'
print('GPU kernel OK')
PYEOF
    gpu_rc=$?
    { sycl-ls --verbose 2>/dev/null | head -20; } || true
    exit "$gpu_rc"
  } 2>&1 | tee "$LOG_DIR/10_toolchain.log"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then
    echo "toolchain check failed; diagnostics:"
    ls -l /usr/lib64/libze_* 2>&1 | head
    ldd /usr/lib64/libze_intel_gpu.so.1 2>&1 | grep -i "not found"
    ls /dev/dri 2>&1 | head -3
    SYCL_UR_TRACE=-1 ZE_ENABLE_LOADER_DEBUG_TRACE=1 \
      python -c "import dpctl; print(dpctl.get_devices())" 2>&1 | head -40
    sycl-ls 2>&1 | head
    return 1
  fi
}

checkout_pr() {
  [ -n "${PR_NUMBER:-}" ] || return 0
  local repo="${PR_REPO:-pyscf/gpu4pyscf}" dir="$CI_ROOT/pr-src/${CI_PIPELINE_ID:-local}"
  mkdir -p "$CI_ROOT/pr-src"
  cd "$TRUSTED_DIR" && git worktree prune
  find "$CI_ROOT/pr-src" -mindepth 1 -maxdepth 1 -type d -mtime +3 -exec rm -rf {} + 2>/dev/null
  rm -rf "$dir"
  # GitHub's merge ref is the PR merged into its base, like actions/checkout.
  if ! git fetch --depth=1 --no-tags "https://github.com/$repo.git" "pull/$PR_NUMBER/merge"; then
    echo "no merge ref (conflicts?): testing the PR head instead"
    git fetch --depth=1 --no-tags "https://github.com/$repo.git" "pull/$PR_NUMBER/head" || return 1
  fi
  git worktree add --detach "$dir" FETCH_HEAD || return 1
  SRC_DIR="$dir"
  echo "testing $repo PR #$PR_NUMBER at $(git -C "$dir" rev-parse HEAD) (head when triggered: ${PR_SHA:-unknown})" |
    tee "$LOG_DIR/03_pr.log"
}

# The port's CMake links libxc.so and libgdft.so against libexchcxx.so by absolute
# path, i.e. into the build job's checkout, which the runner deletes when the job
# ends. Make the published tree self-contained: relative NEEDED + $ORIGIN rpath.
relocate_libs() {
  local root="$1" f n bad=0
  for f in $(find "$root/gpu4pyscf/lib" -name '*.so'); do
    for n in $(readelf -d "$f" | sed -n 's/.*NEEDED.*\[\(\/.*\)\]/\1/p'); do
      patchelf --replace-needed "$n" "$(basename "$n")" "$f" &&
        patchelf --add-rpath '$ORIGIN:$ORIGIN/deps/lib' "$f" || bad=1
      echo "relocated $(basename "$f") -> $(basename "$n")"
    done
  done
  # Nothing may still point at an absolute path.
  for f in $(find "$root/gpu4pyscf/lib" -name '*.so'); do
    if readelf -d "$f" | grep -E 'NEEDED.*\[/' ; then echo "absolute dependency left in $f"; bad=1; fi
  done
  return $bad
}

do_build() {
  mkdir -p "$CI_ROOT/envs"
  create_env || fail env "conda environment creation failed (see 05_env_create_*.log / 06_env_sanity.log)"
  setup_env || fail env "environment setup (modules / PATH) failed"
  env_sanity || fail env "env $ENV_PREFIX cannot import the port's dependencies (see 06_env_sanity.log)"
  touch "$ENV_PREFIX/.ci_env_ok"   # marked usable only after the import check passed
  checkout_pr || fail checkout "could not fetch PR $PR_NUMBER from GitHub (see 03_pr.log)"
  cd "$SRC_DIR"
  # A CMake cache left by an earlier job would point at that job's conda env.
  rm -rf "$SRC_DIR/build"
  export PYTHONPATH="$SRC_DIR"
  toolchain_check || fail toolchain "toolchain / GPU device check failed (see 10_toolchain.log)"

  export GPU4PYSCF_BACKEND=sycl
  # Set SYCL_ARCHITECTURES=pvc for AOT compilation targeting PVC GPUs.
  # Otherwise, use generic spir64 JIT so device code is compiled at runtime.
  export SYCL_ARCHITECTURES="${SYCL_ARCHITECTURES:-generic}"
  echo "SYCL_ARCHITECTURES=$SYCL_ARCHITECTURES" | tee "$LOG_DIR/20_architecture.log"

  # ccache only if available (conda env or module); otherwise build without it.
  local launchers=""
  if command -v ccache >/dev/null 2>&1; then
    launchers="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache"
  fi
  local cfg
  cfg="-DCMAKE_CXX_COMPILER=icpx -DCMAKE_C_COMPILER=icx"
  cfg="$cfg -DCMAKE_Fortran_COMPILER=ifx -DCMAKE_BUILD_TYPE=Release"
  cfg="$cfg${launchers:+ $launchers}"
  # Keep a caller's CMAKE_* overrides; the flags this CI needs come last so
  # they cannot be disabled by accident.
  export CMAKE_CONFIGURE_ARGS="${CMAKE_CONFIGURE_ARGS:+$CMAKE_CONFIGURE_ARGS }$cfg"
  # setup.py hardcodes `cmake --build ... -j 8`; on a 64-core chiatta node that
  # leaves most of the node idle. A second -j later on the command line wins
  # (checked with cmake 4.5), and setup.py appends CMAKE_BUILD_ARGS after its
  # own, so override it here. Cap the default to leave headroom for the 128
  # hardware threads and for icpx memory use; CI_BUILD_JOBS=N overrides.
  export CMAKE_BUILD_ARGS="${CMAKE_BUILD_ARGS:--j ${CI_BUILD_JOBS:-32}}"
  python setup.py build 2>&1 | tee "$LOG_DIR/40_build.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || fail build "gpu4pyscf build failed (see 40_build.log)"
  ccache -s || true

  python -c "import gpu4pyscf; print('gpu4pyscf import OK')" 2>&1 | tee "$LOG_DIR/50_smoke.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || fail smoke "built tree does not import (see 50_smoke.log)"

  # Publish the built tree for the test jobs of this pipeline (shared filesystem).
  mkdir -p "$BUILD_DIR"
  rsync -a --delete --exclude=.git --exclude=build --exclude=ci-logs "$SRC_DIR"/ "$BUILD_DIR"/ || fail publish "could not publish the build to $BUILD_DIR"
  relocate_libs "$BUILD_DIR" || fail publish "could not relocate libraries"
  echo "$ENV_PREFIX" > "$BUILD_DIR/.env_prefix"
  touch "$BUILD_DIR/.build_ok"
  find "$CI_ROOT/builds" -mindepth 1 -maxdepth 1 -type d -mtime +7 -exec rm -rf {} + 2>/dev/null
  echo "published build to $BUILD_DIR"
}

do_test() {
  [ $# -gt 0 ] || { echo "usage: $0 test <pytest paths...>"; exit 2; }
  [ -e "$BUILD_DIR/.build_ok" ] || fail test-setup "no build for pipeline ${CI_PIPELINE_ID:-local} at $BUILD_DIR (did the build job run?)"
  ENV_PREFIX="$(cat "$BUILD_DIR/.env_prefix")"
  # .env_prefix is absolute; if CI_ROOT was moved since the build, look for the
  # env under the current root (same pipeline id) before giving up.
  if [ ! -d "$ENV_PREFIX" ] && [ -d "$CI_ROOT/envs/$(basename "$ENV_PREFIX")" ]; then
    echo "env $ENV_PREFIX moved; using $CI_ROOT/envs/$(basename "$ENV_PREFIX") (CI_ROOT relocated)"
    ENV_PREFIX="$CI_ROOT/envs/$(basename "$ENV_PREFIX")"
  fi
  [ -d "$ENV_PREFIX" ] || fail test-setup "env $ENV_PREFIX from the build is gone (re-run the whole pipeline, not just the test job)"
  [ -e "$ENV_PREFIX/.ci_env_ok" ] || fail test-setup "env $ENV_PREFIX is incomplete (no .ci_env_ok): re-run the build job"
  # Keep the 3-day env / 7-day build reapers off a pipeline whose tests are re-run.
  touch "$ENV_PREFIX" "$BUILD_DIR"
  check_disk "${CI_MIN_FREE_GB_TEST:-10}" || fail test-setup "not enough free disk on $CI_ROOT"

  setup_env || fail test-setup "environment setup (modules / PATH) failed"
  env_sanity || fail test-setup "env $ENV_PREFIX cannot import the port's dependencies (see 06_env_sanity.log)"
  cd "$BUILD_DIR"
  export PYTHONPATH="$BUILD_DIR"
  toolchain_check || fail test-setup "toolchain / GPU device check failed (see 10_toolchain.log)"

  # How many GPU tiles to spread the tests over. Must run AFTER setup_env:
  # dpctl lives in the CI env, not in the system python3 (detecting earlier
  # silently fell back to 1 tile). Detected with the affinity mask removed
  # (setup_env defaults it to 0 = single tile). Each test process gets exactly
  # one tile via ZE_AFFINITY_MASK, so this stays on the supported
  # single-device-per-process code path; the parallelism is across processes.
  local tiles="${SYCL_TILES:-}"
  if [ -z "$tiles" ]; then
    tiles=$(env -u ZE_AFFINITY_MASK ONEAPI_DEVICE_SELECTOR=level_zero:gpu \
      "$ENV_PREFIX/bin/python" -c 'import dpctl; print(len(dpctl.get_devices(device_type="gpu")))' 2>&1 | tail -1)
  fi
  if ! [ "$tiles" -ge 1 ] 2>/dev/null; then
    echo "WARNING: GPU tile detection failed ('$tiles'); falling back to 1 tile"
    tiles=1
  fi
  echo "GPU tiles detected/used: $tiles"

  # Same test selection as upstream unittest.yml (.github/workflows/unittest.yml),
  # including -k 'not _high_cost': the *_high_cost tests carry CUDA-tuned bounds
  # (e.g. GDM cycle counts) and are excluded from upstream CI.
  # Unlike the CUDA CI there is NO xdist (-n): never more than one test process
  # on a tile at any time -- several processes sharing a tile caused GPU page
  # faults and wrong results. Parallelism comes from sharding across tiles.
  local pytest_args=(-m 'not slow and not benchmark and not special' -k 'not _high_cost'
    --cov="$BUILD_DIR" --durations=50)

  if [ "$tiles" -le 1 ]; then
    pytest "${pytest_args[@]}" "$@" 2>&1 | tee "$LOG_DIR/60_pytest.log"
    status="${PIPESTATUS[0]}"
    rm -rf .pytest_cache
    [ "$status" -eq 0 ] || fail tests "pytest failed (rc=$status, single tile; see 60_pytest.log)"
    exit 0
  fi

  # Multi-tile: shard the test files round-robin over the tiles and run one
  # pytest process per tile. One process per tile means one test at a time per
  # tile (there is no -n/xdist), while tests run concurrently across tiles.
  #
  # CPU/memory pinning: tile t is the t%2 half of card t/2, and each card's NUMA
  # node comes from that card's PCI BDF (sysfs), NOT from t/2. The topology is
  # not uniform: chiatta01 has 8 cards on 6 nodes (0,1,2,4,5,6 -- nodes 3 and 7
  # do not exist, and two cards share nodes 2 and 6), chiatta02 has 7 cards on
  # only nodes 0 and 1. Binding to a missing node makes numactl exit 1 before
  # pytest starts, so a shard silently never runs; that is why the node is
  # looked up per card and left unbound when it cannot be resolved.
  echo "running tests on $tiles GPU tiles (ZE_FLAT_DEVICE_HIERARCHY=FLAT)" | tee "$LOG_DIR/60_pytest.log"
  local shard_dir="$LOG_DIR/shards"
  rm -rf "$shard_dir"; mkdir -p "$shard_dir"
  : > "$shard_dir/all.txt"
  for p in "$@"; do
    if [ -d "$p" ]; then find "$p" -name 'test_*.py' -type f | sort >> "$shard_dir/all.txt"
    else echo "$p" >> "$shard_dir/all.txt"; fi
  done
  split -n "r/$tiles" -d "$shard_dir/all.txt" "$shard_dir/shard_"
  if [ ! -s "$shard_dir/all.txt" ]; then
    echo "no test files found under: $* -- failing instead of passing vacuously" | tee -a "$LOG_DIR/60_pytest.log"
    fail tests "no test files found under: $*"
  fi
  # One OpenMP thread per tile process by default: tiles already run concurrently
  # across the node, and threads from neighbouring tile processes oversubscribe
  # the same cores (they are pinned to the card's NUMA node). SYCL_TILE_OMP=N
  # raises it when a single test needs host threads.
  local tile_omp="${SYCL_TILE_OMP:-1}"
  local tile_timeout="${SYCL_TILE_TIMEOUT:-6300}"   # < 2h job timeout: logs survive a hang

  # Tile -> card -> NUMA node. The number of tiles is whatever is visible at
  # runtime (16 on a full node, 14 while a card is missing -- never assume 01 vs
  # 02 or a fixed count). level-zero enumerates in PCI order, so card t/2 is the
  # (t/2)-th GPU BDF; take its node from sysfs. If the tile count is not 2 per
  # usable card, the mapping is unknown: do not pin at all rather than pin a
  # shard to the wrong node (the tests still run, just unpinned).
  local bdfs=() bdf c n
  while read -r bdf; do [ -n "$bdf" ] && bdfs+=("$bdf"); done < <(gpu_bdfs)
  local have_bind=0
  if [ "${#bdfs[@]}" -gt 0 ] && [ $((2 * ${#bdfs[@]})) -eq "$tiles" ]; then
    have_bind=1
  else
    echo "WARNING: $tiles tiles but ${#bdfs[@]} usable Intel GPU cards;" \
      "cannot map tile -> NUMA node, running without CPU/memory pinning" |
      tee -a "$LOG_DIR/60_pytest.log"
  fi

  local tile_node=() node_tiles=() ncpu
  for t in $(seq 0 $((tiles - 1))); do
    tile_node[$t]=-1
    [ "$have_bind" -eq 1 ] || continue
    bdf="${bdfs[$((t / 2))]}"
    n=$(cat "/sys/bus/pci/devices/$bdf/numa_node" 2>/dev/null)
    [ -n "$n" ] && [ -d "/sys/devices/system/node/node$n" ] || continue
    tile_node[$t]=$n
    node_tiles[$n]=$(( ${node_tiles[$n]:-0} + 1 ))
  done

  local pids=() launched=() t i trc status=0 shard
  for t in $(seq 0 $((tiles - 1))); do
    shard="$shard_dir/shard_$(printf '%02d' "$t")"
    [ -s "$shard" ] || continue
    bdf=""; c=$(( t / 2 ))
    [ "$c" -lt "${#bdfs[@]}" ] && bdf="${bdfs[$c]}"
    local node="${tile_node[$t]:--1}" bind="" omp="$tile_omp" cpus=""
    if [ "$node" -ge 0 ]; then
      cpus=$(cat "/sys/devices/system/node/node$node/cpulist" 2>/dev/null)
      # Split the node's CPUs over the tiles bound to it (chiatta01 puts two
      # cards on one node, chiatta02 puts four), never above SYCL_TILE_OMP.
      ncpu=$(count_cpulist "$cpus")
      if [ "$ncpu" -gt 0 ]; then
        omp=$(( ncpu / node_tiles[$node] ))
        [ "$omp" -lt 1 ] && omp=1
        [ "$omp" -gt "$tile_omp" ] && omp="$tile_omp"
      fi
      if command -v numactl >/dev/null 2>&1; then
        bind="numactl --cpunodebind=$node --membind=$node"
      elif [ -n "$cpus" ]; then
        bind="taskset -c $cpus"
      fi
    fi
    (
      export ZE_AFFINITY_MASK="$t"
      {
        # Identify the actual device (tile) running this shard at the top of its log.
        echo "tile=$t host=$(hostname) card=${bdf:-?} numa_node=$node omp=$omp bind=${bind:-none}"
        [ "$node" -ge 0 ] || echo "WARNING: no NUMA node for this tile; not pinning CPU/memory"
        python -c "import dpctl; print('device:', dpctl.get_devices(device_type='gpu'))" 2>/dev/null || true
        $bind env OMP_NUM_THREADS="$omp" timeout -k 120 "$tile_timeout" \
          pytest -m 'not slow and not benchmark and not special' -k 'not _high_cost' \
          --durations=50 $(cat "$shard")
      } > "$LOG_DIR/60_pytest_tile$t.log" 2>&1
      trc=$?
      echo "$trc" > "$shard_dir/rc_$t"
      exit "$trc"
    ) &
    pids+=($!); launched+=("$t")
  done
  for i in "${!pids[@]}"; do
    t="${launched[$i]}"
    wait "${pids[$i]}"; trc=$?
    if [ ! -s "$shard_dir/rc_$t" ]; then
      # Subshell killed before it could record a status: never count as a pass.
      echo "tile $t: no exit status recorded (wait rc=$trc) -> FAILED" | tee -a "$LOG_DIR/60_pytest.log"
      status=1
    elif [ "$(cat "$shard_dir/rc_$t")" != "0" ] || [ "$trc" -ne 0 ]; then
      [ "$(cat "$shard_dir/rc_$t")" = "124" ] &&
        echo "tile $t: TIMEOUT after ${tile_timeout}s" | tee -a "$LOG_DIR/60_pytest.log"
      status=1
    fi
  done
  for t in "${launched[@]}"; do
    printf 'tile %2d (rc=%s): %s\n' "$t" "$(cat "$shard_dir/rc_$t" 2>/dev/null || echo '?')" \
      "$(grep -E '^=+ .*(passed|failed|error|no tests ran)' "$LOG_DIR/60_pytest_tile$t.log" | tail -1)"
  done | tee -a "$LOG_DIR/60_pytest.log"
  rm -rf .pytest_cache
  if [ "$status" -eq 0 ]; then
    echo "ALL TILES PASSED" | tee -a "$LOG_DIR/60_pytest.log"
    exit 0
  fi
  echo "SOME TILES FAILED (see $LOG_DIR/60_pytest_tile*.log)" | tee -a "$LOG_DIR/60_pytest.log"
  local bad=""
  for t in "${launched[@]}"; do
    [ "$(cat "$shard_dir/rc_$t" 2>/dev/null || echo missing)" = "0" ] || bad="$bad $t"
  done
  fail tests "tests failed on tile(s):$bad (see 60_pytest_tile<N>.log)"
}

case "$MODE" in
  build) do_build ;;
  test)  do_test "$@" ;;
  *) echo "usage: $0 build | test <paths...>"; exit 2 ;;
esac
