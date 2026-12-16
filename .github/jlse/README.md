# SYCL CI on JLSE chiatta (Intel PVC)

Driven by `/.gitlab-ci.yml` on gitlab.jlse.anl.gov (Jacamar `batch` runner, queue `chiatta`).

This is the SYCL CI. It replaces the former GitHub-hosted CPU/OpenCL workflow
(`sycl-cpu-ci.yml`, removed) with real PVC GPU runs.

| File | Role |
|---|---|
| `ci_sycl.sh` | `build` (fresh conda env per pipeline, PVC AOT build, tile 0) and `test <paths>` sharded over all tiles |
| `env.yml` | conda env: **only** python + nightly dpnp/dpctl + pip test deps; the toolchain comes from the node's system modules |
| `poll_prs.py` | scheduled job: finds new/updated upstream PRs and starts a pipeline for each |
| `report_pr.py` | end of a PR pipeline: publishes the full logs to a public gist and a commit status on the PR |

## Toolchain: system modules

The compiler toolchain comes from the node's system modules, loaded in
`ci_sycl.sh setup_env`: `module use $SYCL_MODULE_PATH` (default
`/soft/modulefiles`) then `module load $SYCL_MODULES` (default
`intel/oneapi/release/2026.2.0 compiler mkl cmake`), which provides icx/icpx/ifx,
MKL, TBB, cmake and ocloc; `patchelf` and `ccache` come from the spack modules
(`module load spack`, then `module load patchelf`, `module load ccache`). The conda env
(`env.yml`) then only carries python 3.13, nightly dpnp/dpctl (`dppy/label/dev` +
conda-forge) and the test dependencies.

The whole level-zero stack (`libze_loader` and the GPU driver `libze_intel_gpu`) comes
from the node image in `/usr/lib64`, found by the dynamic linker; the CI adds nothing
for it to `LD_LIBRARY_PATH`. Do not put the loaders under
`/soft/libraries/intel-gpu-umd` (<= 1.17) on the path: they are too old for the oneAPI
2026.2 Level-Zero adapter, which then sees zero GPUs and `import gpu4pyscf` aborts with
`sycl_set_device: no queue registered for device 0`. `toolchain_check` prints the loader
actually loaded and fails the job early if no GPU is visible or a trivial kernel cannot
run. Override the env file with `SYCL_CI_ENV_FILE`.

## Multi-tile testing

A full chiatta node has 8 Max 1550 cards = 16 GPU tiles (`ONEAPI_DEVICE_SELECTOR=level_zero:gpu`
+ `ZE_FLAT_DEVICE_HIERARCHY=FLAT` expose all 16 as devices; a node with a missing card
exposes 14). Nothing is keyed to a hostname or a fixed tile count: the test job uses however
many tiles are visible (`SYCL_TILES` overrides), so chiatta01 and chiatta02, repaired or not,
run the same code. The build runs on one tile; `ci_sycl.sh test` shards the test files
round-robin over all of them and runs one pytest process per tile with
`ZE_AFFINITY_MASK=<tile>`, so every process stays on the supported single-device code path.
Each tile process is bound to its card's NUMA node with `numactl --cpunodebind --membind`
(taskset fallback), which also keeps the oneTBB/MKL thread arenas node-sized. The node is
looked up from the card's PCI BDF in sysfs, never assumed to be `tile/2`: the topology is
not uniform (chiatta01: 8 cards on nodes 0,1,2,4,5,6 -- nodes 3 and 7 do not exist and two
cards share node 2/6; chiatta02: 7 cards on nodes 0 and 1 only). A hard-coded node makes
`numactl` exit 1 before pytest starts, so that shard silently never runs. When the tile
count is not two per card the mapping is unknown and pinning is skipped. OpenMP threads per
tile = node CPUs / tiles on that node, capped by `SYCL_TILE_OMP` (default 1 — tiles already
run concurrently, so extra host threads just oversubscribe the card's node).
**Never more than one test process on a tile at any time:** each tile runs a single
sequential pytest (no pytest-xdist `-n`), because several processes sharing a tile caused
GPU page faults and wrong results. Per-tile logs land in
`ci-logs/test/60_pytest_tile<N>.log`; the job fails if any tile fails. Test selection is
identical to the upstream single-GPU CUDA CI (`-m 'not slow and not benchmark and not
special' -k 'not _high_cost'`); only the parallelism differs (tiles, not xdist).

## Pull requests of the upstream GitHub repo

GitLab can't be called from GitHub, so GitLab polls GitHub instead:

1. **CI/CD > Schedules > New schedule**: every 5-10 minutes, variable `POLL_PRS=true`
   (the instance may enforce a minimum interval). The first poll only records the
   PRs that are already open; after that, each new or updated PR starts a pipeline.
2. The PR pipeline builds GitHub's merge ref of the PR (the PR head if it conflicts).
   The CI scripts always come from this repo, never from the PR.
3. `report-*` jobs print the result and, if tokens are set (masked CI/CD variables):
   - `GITHUB_GIST_TOKEN` (gist scope): the **full** logs go to a **public** gist
     (`"public": true`), viewable by anyone with the link, no GitHub login.
   - `GITHUB_STATUS_TOKEN` (commit statuses on the upstream repo): posts
     `SYCL CI` on the PR commit with the public gist as the **Details** link. This
     needs a token from someone with **write access** to the upstream repo (a
     pyscf maintainer) — fork-only contributors cannot mint it.
   - `GITHUB_COMMENT_TOKEN` (`public_repo` scope — any GitHub account, since the
     upstream repo is public): `report_pr.py` posts ONE PR comment per PR (a
     marker comment, updated in place on every pipeline run — never a new comment
     per run) with the result, the public log link, and per-job links
     (`sycl-build`, `sycl-test`) from the GitLab pipeline API. Use this when no
     maintainer status token is available; the result is then visible in the PR
     thread instead of as a commit status.
   Without a gist token the `Details` link falls back to the PR's public checks
   page — never to GitLab, which would ask viewers to log in. GitLab job artifacts
   remain the only copy of the logs in that case (2 weeks).

## Full public logs (CI-only mirror) — needs instance to allow Public visibility

This GitLab project is a CI-only mirror of the (already public) GitHub repo, so
IF the instance allowed it, setting the project visibility to **public** (and
`public_jobs` on) would expose no source -- only CI pipelines, job logs and the
`ci-logs/` artifacts would become anonymously browsable at the pipeline URL
(confirm the host is reachable from the public internet; artifacts still expire
after 2 weeks). With only `GITHUB_STATUS_TOKEN` set, `report_pr.py` would then
link the `SYCL CI` commit status straight to the public pipeline
page -- no gist token needed. **gitlab.jlse.anl.gov currently restricts
visibility to Private**, so this option is unavailable there unless an instance
admin lifts the restriction; the public-gist path above is the working one.
Trade-off if enabled: logs of every triggered PR build (including untrusted
authors' once they pass `PR_ALLOWED_ASSOCIATIONS`) become public and may contain
internal hostnames/paths.

Variables: `PR_REPO` (default `pyscf/gpu4pyscf`), `PR_BASE_BRANCHES` (default
`master`), `PR_MAX_TRIGGERS` (default 2 per poll), `PR_ALLOWED_ASSOCIATIONS`,
`GITLAB_TRIGGER_TOKEN` (default: the job token).

## Triggering

There is no GitHub-side workflow: GitHub cannot reach gitlab.jlse (private,
behind ANL) and fork PRs get no repository secrets, so the scheduled poller is
the single trigger path for every PR (forks and drafts included). The only
SYCL check on a PR is the `SYCL CI` commit status posted back by the pipeline.

## Minimum setup: CI logs visible on the GitHub PR

gitlab.jlse.anl.gov currently restricts project visibility to **Private** (instance
admin setting), so pipeline pages and artifacts are NOT anonymously accessible and
the project cannot be made public. The minimum setup therefore uses a PUBLIC gist
+ a PR comment — both tokens mintable by any GitHub account (the upstream repo
is public), no pyscf maintainer needed:

1. **Masked CI/CD variable `GITHUB_GIST_TOKEN`**: classic `gist` scope or
   fine-grained Gists:write. The **full** logs go to a **public** gist (GitHub
   splits reads at 1 MB, so larger files are uploaded in `.partNN` chunks) and
   anyone with the link can read them without a GitHub login.
2. **Masked CI/CD variable `GITHUB_COMMENT_TOKEN`**: fine-grained Issues:write on
   `pyscf/gpu4pyscf`, or classic `public_repo`. Commenting on a public repo needs
   no upstream write access. `report_pr.py` posts a PR comment with the result and
   the public gist link.
3. **A CI/CD schedule with `POLL_PRS=true`** (every 5-10 min) so fork PRs get
   pipelines (fork PRs receive no GitHub secrets, so the GitHub-side trigger
   workflow cannot fire for them).

Optional extra: `GITHUB_STATUS_TOKEN` (`repo`-scope / Commit-statuses:write from an
account with **write** on `pyscf/gpu4pyscf`, i.e. a maintainer) adds the
`SYCL CI` commit status on the PR head linking to the public gist.

## CUDA-style status-only reporting (no comments, no gists)

To report pass/fail exactly like the CUDA CI does — a single check on the PR, no
extra output — set **only** `GITHUB_STATUS_TOKEN` and leave `GITHUB_GIST_TOKEN` /
`GITHUB_COMMENT_TOKEN` unset. `report_pr.py` is fully conditional: with only the
status token it posts just the `SYCL CI` commit status on the PR head SHA
(`target_url` = the PR's public checks page, not the Private-only GitLab pipeline)
and prints everything else only to the GitLab job log. No gist is created, no PR
comment is posted. Caveats: commit statuses require push access on
`pyscf/gpu4pyscf` (maintainer token), and the Details link then shows the checks
page rather than the logs. Without a maintainer token, the PR comment
(`GITHUB_COMMENT_TOKEN`, `public_repo`) is the only no-maintainer reporting path.

## CI/CD variables to set on the GitLab project (project owner/maintainer)

Set these as **masked** variables at project Settings > CI/CD > Variables (values are
write-only once saved). The project owner/maintainer does this; the token *values* come
from the GitHub accounts noted below.

| Variable | Scope needed | Provided by | Verify with |
|---|---|---|---|
| `GITHUB_GIST_TOKEN` | `gist` (classic PAT) or Gists: write (fine-grained) | any GitHub account | `curl -H "Authorization: Bearer $T" https://api.github.com/gists -d '{"public":true,"files":{"t":{"content":"x"}}}'` |
| `GITHUB_STATUS_TOKEN` | commit-status write on `pyscf/gpu4pyscf` (`repo` classic, or fine-grained Commit statuses: write on that repo) | an account with **write** access to `pyscf/gpu4pyscf` — a pyscf maintainer; NOT mintable by fork-only contributors | `curl -H "Authorization: Bearer $T" https://api.github.com/repos/pyscf/gpu4pyscf -q .permissions` → `push: true` |
| `GITHUB_COMMENT_TOKEN` | `public_repo` (classic) or Issues: write (fine-grained) on the public repo | **any GitHub account** — commenting on a public repo needs no upstream write access. This is the fallback when no maintainer token is available: `report_pr.py` posts a PR comment with the result + log link | `curl -H "Authorization: Bearer $T" -X POST https://api.github.com/repos/pyscf/gpu4pyscf/issues/1/comments -d '{"body":"test"}' (then delete it) |
| `GITHUB_READ_TOKEN` (optional) | public repo read | any account | raises the poller's anonymous API rate limit |
| `GITLAB_TRIGGER_TOKEN` (optional) | project trigger token | create at project Settings > CI/CD > Pipeline trigger tokens; defaults to the job token | used by `poll_prs.py` |
| `POLL_PRS=true` | schedule variable | set on a CI/CD schedule (every 5-10 min) | poller runs, prints held/triggered PRs |

Optional: `PR_REPO` (default `pyscf/gpu4pyscf`), `PR_BASE_BRANCHES` (default
`master`), `PR_ALLOWED_ASSOCIATIONS` (default OWNER,MEMBER,COLLABORATOR),
`PR_MAX_TRIGGERS` (default 2), `PR_SKIP_DRAFTS`
(default off: draft PRs are built too, like the CUDA CI), `SYCL_TESTS`,
`SYCL_TILES`, `SYCL_TILE_OMP`, `SYCL_TILE_TIMEOUT`, `SYCL_ARCHITECTURES`,
`SYCL_MODULES`, `SYCL_MODULE_PATH`, `SYCL_CI_ENV_FILE`, `CI_ROOT`,
`SYCL_GIST_MAX_BYTES` (public gist total cap, default 20000000),
`CI_BUILD_JOBS` (build parallelism; `setup.py` hardcodes `-j 8`, CI overrides it
with `-j ${CI_BUILD_JOBS:-32}`), `CMAKE_BUILD_ARGS` / `CMAKE_CONFIGURE_ARGS`
(used verbatim when set).


## Security

PR code runs on JLSE as the account that owns the pipelines. By default only PRs
whose author is OWNER, MEMBER or COLLABORATOR run automatically; contributors and
first-time authors are listed in the poller log as "held". Add `CONTRIBUTOR` to
`PR_ALLOWED_ASSOCIATIONS` only if upstream accepts that risk.

**CI/CD variables are visible to every job of a pipeline, including PR-triggered
build/test jobs that execute untrusted PR code.** So:

- Prefer low-blast-radius tokens as project variables: `GITHUB_GIST_TOKEN` (gist
  scope) and `GITHUB_COMMENT_TOKEN` (`public_repo`) can only write gists/comments
  — a leaked one cannot touch repo code or statuses. Never put a
  write-capable token (`GITHUB_STATUS_TOKEN`, `repo` scope) in project variables
  while untrusted PR pipelines run; if you need the commit status, have a
  maintainer install a narrowly-scoped **GitHub App** (Commit statuses: write on
  `pyscf/gpu4pyscf`) instead of a personal PAT, and keep it out of PR-reachable env.
- The CI scripts always come from the trusted checkout (`ci_sycl.sh` header), never
  from the PR worktree; PR code only runs inside pytest against the published build.
- Logs go to a **public, indexed gist** (`public: true`), so `report_pr.py` scrubs
  them first: the values of every `*TOKEN*`/`*SECRET*`/`*PASSWORD*`/`*KEY*` CI
  variable, GitHub/GitLab/AWS token patterns, `Bearer` tokens and URL userinfo are
  replaced with `[redacted]` before upload. This is best-effort: keep secrets out
  of the logs in the first place, and do not echo project variables in test code.
- `ci_sycl.sh` unsets `GITHUB_GIST_TOKEN`, `GITHUB_STATUS_TOKEN`,
  `GITHUB_COMMENT_TOKEN`, `GITHUB_READ_TOKEN` and `GITLAB_TRIGGER_TOKEN` before it
  runs any PR code, so the build/test jobs cannot leak them. Only the report job
  needs them.

## Reporting behavior

**Log visibility for PR viewers:** gitlab.jlse is Private-only, so GitLab pipeline/job
links need a login and are never used as the check link. The public copy is the
**public gist** that the `SYCL CI` status's **Details** link opens: `00_SUMMARY.md`
first -- **where it failed** (job + stage + reason, written by `ci_sycl.sh`'s `fail`
into `ci-logs/<job>/00_failure.log`), device, per-tile test totals, crashes/timeouts,
every failing test with **how it failed** (raising location + `E` lines), build errors
with context, env-solve and import/sanity errors -- then **every log in full** (files
over 1 MB are split into `.partNN` chunks, because GitHub truncates gist reads at
1 MB; `99_TRUNCATED.md` appears only if the total exceeds `SYCL_GIST_MAX_BYTES`,
default 20 MB). The status description itself says e.g.
`SYCL CI failed: 3 failed tests`. GitLab job artifacts keep a second copy (2 weeks).

One GitHub check per PR head: the poller posts a `pending` `SYCL CI` status when a
pipeline starts (`poll_prs.py`), and the `report-*` jobs post the final
success/failure under the same context and `PR_SHA`, so GitHub groups them into a
single check entry (no separate build/test checks). The pending Details link points
at the PR's public checks page; the final one points at the public gist. The
`report-*` jobs must not use `needs:`: GitLab skips any job whose `needs:` contains
a skipped job (even with `optional: true`), and that also overrides
`when: on_failure` (gitlab-org/gitlab#388866). With `needs: [sycl-build,
sycl-test]`, a failed build skipped `sycl-test`, so `report-failure` never ran and
the `pending` status from the poller stayed on the PR forever. These jobs rely on
the report stage and the default artifact download instead.
 The PR comment (marker-based, updated in place) additionally lists per-job links
(`sycl-build`, `sycl-test`) and labels them as requiring a JLSE login; the
public gist is the primary link. The check name stays generic ("SYCL CI"); the
actual GPU device is printed at the top of every job log (dpctl / `sycl-ls --verbose`).

## Not tested end to end

A full PR pipeline needs the SYCL backend in the PR's base branch; upstream/master
now carries it, so PR pipelines run for real. Tested: the poller against the live
upstream API (dry run), the PR worktree checkout, and the build/test flow on a branch.
