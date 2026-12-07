#!/usr/bin/env python3
"""Publish a SYCL CI result for a PR so contributors can read it without GitLab.

usage: report_pr.py success|failure     (run at the end of a PR pipeline)

gitlab.jlse.anl.gov is Private-only, so a GitLab pipeline URL is useless to PR
viewers. This script therefore never publishes a GitLab URL as the public log
link: the 'SYCL CI' check Details link always points at GitHub (the public gist
when GITHUB_GIST_TOKEN is set, otherwise the PR's checks page). The gist is
PUBLIC and contains the FULL logs (split into <=1 MB parts, because GitHub
truncates larger gist files), with 00_SUMMARY.md first. Known secret values and
token-looking strings are scrubbed before upload.

Always prints a summary to the job log. Each output channel is independent and
only activates when its token is set, so setting ONLY GITHUB_STATUS_TOKEN gives
CUDA-style status-only reporting (one commit status on the PR head, nothing
else posted to GitHub). Optionally, with credentials set as
masked GitLab CI/CD variables:
  GITHUB_GIST_TOKEN    token with the gist scope; full logs are uploaded to a
                       PUBLIC gist owned by that account (no login needed)
  GITHUB_STATUS_TOKEN  token allowed to write commit statuses on $PR_REPO
                       (needs write access to the upstream repo -- a maintainer);
                       posts the 'SYCL CI' status on the PR commit
                       with the public gist as the details link.
  GITHUB_COMMENT_TOKEN token with public_repo scope; because $PR_REPO is a
                       PUBLIC repo, any GitHub account can mint this -- no write
                       access to the upstream repo needed. Posts ONE PR comment
                       (a marker comment updated on every pipeline run, not a new
                       comment each time) with the result, the public log link,
                       and per-job links (sycl-build, sycl-test).
"""
import glob
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

COMMENT_MARKER = "<!-- gpu4pyscf-sycl-ci-report -->"

# GitHub truncates API reads of a gist file at 1 MB, so chunk larger logs.
GIST_FILE_MAX = 1_000_000 - 4096
GIST_MAX_FILES = 300
try:
    GIST_MAX_BYTES = int(os.environ.get("SYCL_GIST_MAX_BYTES", "20000000"))
except ValueError:                    # a typo must not kill the status update
    GIST_MAX_BYTES = 20000000

# Env vars whose values must never reach a public gist (the CI scripts and the
# pytest run see every project CI/CD variable).
SECRET_ENV_RE = re.compile(
    r"(TOKEN|SECRET|PASSW|PASSWORD|PRIVATE|API.?KEY|CREDENTIAL|COOKIE)", re.I)
SECRET_PATTERNS = [
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"), "[redacted-github-token]"),
    (re.compile(r"github_pat_[A-Za-z0-9_]{20,}"), "[redacted-github-token]"),
    (re.compile(r"glpat-[A-Za-z0-9_-]{20,}"), "[redacted-gitlab-token]"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "[redacted-aws-key]"),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{20,}"), r"\1[redacted]"),
    (re.compile(r"(?<=://)[^/\s:@]+:[^/\s@]+@"), "[redacted]@"),
]



def request(method, url, payload, token, timeout=30):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data, method=method)
    req.add_header("Authorization", "Bearer " + token)
    req.add_header("Accept", "application/vnd.github+json")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def post(url, payload, token, timeout=30):
    return request("POST", url, payload, token, timeout)


def job_links():
    """Markdown links to the sycl-build/sycl-test jobs of this pipeline."""
    api = os.environ.get("CI_API_V4_URL", "")
    proj = os.environ.get("CI_PROJECT_ID", "")
    pipe = os.environ.get("CI_PIPELINE_ID", "")
    if not (api and proj and pipe):
        return ""
    token = os.environ.get("GITLAB_REPORT_TOKEN") or os.environ.get("CI_JOB_TOKEN", "")
    if not token:
        return ""
    try:
        req = urllib.request.Request(
            "%s/projects/%s/pipelines/%s/jobs?per_page=100" % (api, proj, pipe))
        req.add_header("Authorization", "Bearer " + token)
        with urllib.request.urlopen(req, timeout=30) as r:
            jobs = json.load(r)
    except Exception as e:
        print("could not list pipeline jobs: %s" % e)
        return ""
    lines = ["- [%s](%s) — %s" % (j["name"], j.get("web_url", ""), j.get("status", "?"))
             for j in jobs if j.get("name", "").startswith(("sycl-build", "sycl-test"))]
    return "\n".join(lines)


FAILED_RE = re.compile(r"^(FAILED|ERROR) \S+")
COUNTS_RE = re.compile(r"=+ (.*\b(passed|failed|error|errors|skipped)\b.*) in [0-9.]+s")


def _secret_values():
    """Exact values of secret-looking CI variables currently in the environment."""
    values = set()
    for key, value in os.environ.items():
        if len(value) >= 8 and SECRET_ENV_RE.search(key):
            values.add(value)
    return sorted(values, key=len, reverse=True)     # longest first


def scrub(text, secrets=None):
    """Redact known secret values and token-looking strings before publishing."""
    secrets = _secret_values() if secrets is None else secrets
    for value in secrets:
        text = text.replace(value, "[redacted]")
        quoted = urllib.parse.quote(value, safe="")
        if quoted != value:
            text = text.replace(quoted, "[redacted]")
    for pattern, replacement in SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def _split_content(name, content):
    """Split one log into gist files of <= GIST_FILE_MAX bytes, at line breaks."""
    if len(content) <= GIST_FILE_MAX:
        return [(name, content)]
    parts, start = [], 0
    while start < len(content):
        end = min(start + GIST_FILE_MAX, len(content))
        if end < len(content):
            newline = content.rfind("\n", start, end)
            if newline > start + GIST_FILE_MAX // 2:
                end = newline + 1
        parts.append(content[start:end])
        start = end
    stem, dot, ext = name.rpartition(".")
    if dot:
        names = ["%s.part%02d.%s" % (stem, i + 1, ext) for i in range(len(parts))]
    else:
        names = ["%s.part%02d" % (name, i + 1) for i in range(len(parts))]
    return list(zip(names, parts))


def gist_payload(files):
    """Order 00_SUMMARY.md first, chunk logs, and enforce the gist size caps."""
    out, total, truncated = {}, 0, False
    order = sorted(files, key=lambda n: (n != "00_SUMMARY.md", n))
    for name in order:
        for chunk_name, chunk in _split_content(name, files[name]["content"]):
            size = len(chunk.encode())
            reserve = 1 if not truncated else 0
            if (len(out) + reserve >= GIST_MAX_FILES or
                    total + size > GIST_MAX_BYTES):
                truncated = True
                break
            out[chunk_name] = {"content": chunk}
            total += size
        if truncated:
            break
    if truncated:
        out["99_TRUNCATED.md"] = {"content": (
            "SYCL CI logs were truncated to fit gist limits (%d MB / %d files). "
            "Ask a JLSE maintainer for the full GitLab artifacts.\n"
            % (GIST_MAX_BYTES // 1_000_000, GIST_MAX_FILES))}
    return out, total, truncated


CRASH_RE = re.compile(
    r"Segmentation fault from GPU|Fatal Python error|Aborted|core dumped|\bKilled\b|"
    r"TIMEOUT after|no exit status recorded|OUT_OF_DEVICE_MEMORY|out of memory|"
    r"UR_RESULT_ERROR|longjmp causes uninitialized stack frame")
BUILD_ERR_RE = re.compile(
    r"\berror:|CMake Error|make(\[\d+\])?: \*\*\*|ninja: build stopped|^FAILED: |"
    r"undefined reference to|fatal error|Traceback \(most recent call last\)")
ENV_ERR_RE = re.compile(
    r"\b(error|critical)\b|Could not solve|nothing provides|cannot install|conflict",
    re.I)


def _context(lines, pattern, before=2, after=3, max_lines=80):
    """Lines matching `pattern` with a little context, merged and capped."""
    keep = set()
    for i, ln in enumerate(lines):
        if pattern.search(ln):
            keep.update(range(max(0, i - before), min(len(lines), i + after + 1)))
    out, prev = [], None
    for i in sorted(keep):
        if prev is not None and i != prev + 1:
            out.append("   ...")
        out.append(lines[i].rstrip())
        prev = i
    return out[:max_lines]


def _test_errors(lines, max_tests=40, max_e=8):
    """Per failing test (FAILURES/ERRORS blocks): the raising location and E-lines."""
    res, cur, block, in_fail = [], None, [], False
    def flush():
        if cur:
            locs = [l.rstrip() for l in block if re.match(r"^\S+\.py:\d+: ", l)]
            errs = [l.rstrip() for l in block if l.startswith("E ")][:max_e]
            res.append((cur, locs[-1] if locs else "", errs))
    for ln in lines:
        if re.match(r"^=+ (FAILURES|ERRORS) =+\s*$", ln):
            in_fail = True; continue
        if in_fail and re.match(r"^=+ .* =+\s*$", ln):      # next section: summary
            flush(); cur, block = None, []; in_fail = False; continue
        m = re.match(r"^_{3,} (.+?) _{3,}\s*$", ln) if in_fail else None
        if m:
            flush(); cur, block = m.group(1), []
        elif cur:
            block.append(ln)
    flush()
    return res[:max_tests]


def collect_logs(result, repo, pr, sha):
    """Gist files: 00_SUMMARY.md first (where/how it failed), then every log.

    GitLab here is Private-only, so this public gist is the place PR viewers read
    the logs. It carries the FULL logs (chunked by gist_payload when a file is
    over 1 MB); the summary says which stage failed and why (from ci_sycl.sh's
    00_failure.log), lists crashes/timeouts, each failing test's error lines, and
    build/env errors with context. Everything is scrubbed before upload.
    """
    files, failed, counts, device = {}, [], [], ""
    stages, crashes, test_errs, build_ctx, env_ctx, py_tb = [], [], [], [], [], []
    for path in sorted(glob.glob("ci-logs/**/*.log", recursive=True)):
        with open(path, errors="replace") as f:
            lines = f.readlines()
        name = os.path.basename(path)
        job = os.path.basename(os.path.dirname(path))       # build | test
        content = "".join(lines)                            # complete log
        if name == "00_failure.log":
            st = rs = ""
            for ln in lines:
                if ln.startswith("stage:"):
                    st = ln.split(":", 1)[1].strip()
                elif ln.startswith("reason:"):
                    rs = ln.split(":", 1)[1].strip()
                    stages.append((job, st, rs))
        elif name.startswith("60_pytest"):
            failed += [ln.rstrip() for ln in lines if FAILED_RE.match(ln)]
            counts += ["%s: %s" % (name, m.group(1)) for m in
                       (COUNTS_RE.search(ln) for ln in lines[-50:]) if m]
            crashes += ["%s: %s" % (name, ln.strip()) for ln in lines if CRASH_RE.search(ln)]
            test_errs += [(name,) + t for t in _test_errors(lines)]
        else:
            if name.startswith("40_build"):
                build_ctx = _context(lines, BUILD_ERR_RE)
            elif name.startswith("05_env_create"):
                ctx = _context(lines, ENV_ERR_RE, before=1, after=2, max_lines=25)
                if ctx:
                    env_ctx = ["[%s]" % name] + ctx          # last attempt wins
            elif name.startswith(("06_env_sanity", "50_smoke")) and \
                    any("Traceback" in ln or "Error" in ln for ln in lines):
                py_tb += ["[%s]" % name] + [ln.rstrip() for ln in lines[-15:]]
            if name.startswith("10_toolchain"):
                if not device:
                    device = "".join(ln for ln in lines if "Data Center GPU" in ln or
                                     "GPU devices" in ln)[:600]
                if any("AssertionError" in ln or "no SYCL GPU device" in ln for ln in lines):
                    py_tb += ["[%s]" % name] + [ln.rstrip() for ln in lines[-15:]]
        files[path.replace("/", "__")] = {"content": content or "(empty)"}

    # multi-tile: 60_pytest.log only echoes the per-tile result lines -- count
    # (and list failures) from the tile logs; single-tile: 60_pytest.log is it
    if any(c.startswith("60_pytest_tile") for c in counts):
        counts = [c for c in counts if not c.startswith("60_pytest.log:")]
    md = ["# SYCL CI: %s" % result, "",
          "- PR: %s#%s at `%s`" % (repo, pr, (sha or "")[:10]),
          "- full logs: every file in this public gist (chunked at 1 MB; "
          "`99_TRUNCATED.md` if the total cap is hit)", ""]
    if stages:
        md += ["## Where it failed"] + ["- **%s job, %s stage**: %s" % s_ for s_ in stages] + [""]
    if device:
        md += ["## Device", "```", device.strip(), "```", ""]
    if counts:
        md += ["## Test totals", "```"] + counts + ["```", ""]
    if crashes:
        md += ["## Crashes / timeouts", "```"] + crashes[:30] + ["```", ""]
    if failed:
        md += ["## Failed tests (%d)" % len(set(failed)), "```"] + sorted(set(failed))[:200] + ["```", ""]
    if test_errs:
        md += ["## How the tests failed"]
        for fname, test, loc, errs in test_errs:
            md += ["### %s  (%s)" % (test, fname), "```"] + ([loc] if loc else []) + \
                  (errs or ["(no E-lines; see the traceback in %s)" % fname]) + ["```"]
        md += ["", "Full tracebacks: the `ci-logs__test__60_pytest*.log` files below.", ""]
    if build_ctx:
        md += ["## Build errors (with context)", "```"] + build_ctx + ["```", ""]
    if env_ctx:
        md += ["## Environment errors", "```"] + env_ctx + ["```", ""]
    if py_tb:
        md += ["## Import / sanity / device-check errors", "```"] + py_tb + ["```", ""]
    if result != "success" and not (stages or failed or crashes or build_ctx or env_ctx or py_tb):
        md += ["## No failure details recorded",
               "The job died before writing its logs (runner/scheduler problem?). "
               "Check the GitLab pipeline (JLSE login required)."]
    files["00_SUMMARY.md"] = {"content": "\n".join(md) + "\n"}

    # Public upload: never ship a token or a credential URL.
    secrets = _secret_values()
    for name in files:
        files[name]["content"] = scrub(files[name]["content"], secrets)

    first_stage = stages[0][1] if stages else ""
    return files, (len(set(failed)), counts, first_stage)


def status_description(result, summary_counts):
    """<=140 chars (GitHub limit), e.g. 'SYCL CI failed: 3 failed tests (Details: logs)'."""
    nfailed, _, stage = summary_counts
    if result == "success":
        d = "SYCL CI passed"
    elif result == "canceled":
        d = "SYCL CI canceled"
    elif nfailed:
        d = "SYCL CI failed: %d failed test%s" % (nfailed, "" if nfailed == 1 else "s")
    elif stage:
        d = "SYCL CI failed at the %s stage" % stage
    else:
        d = "SYCL CI failed"
    return (d + " (Details: logs)")[:140]


def main():
    result = sys.argv[1] if len(sys.argv) > 1 else "failure"
    repo, pr, sha = os.environ.get("PR_REPO"), os.environ.get("PR_NUMBER"), os.environ.get("PR_SHA")
    print("SYCL CI %s for %s PR #%s (%s)" % (result, repo, pr, (sha or "")[:10]))

    files, summary_counts = collect_logs(result, repo, pr, sha)
    print("log files: %s" % ", ".join(files) if files else "no log files found")

    pipeline_url = os.environ.get("CI_PIPELINE_URL", "")
    # Never publish a GitLab URL: it needs a JLSE login. The fallback is public
    # too (the PR's checks page) so the check Details never dead-ends at login.
    details = ("https://github.com/%s/pull/%s/checks" % (repo, pr)
               if repo and pr else "")
    gist_token = os.environ.get("GITHUB_GIST_TOKEN")
    gist_url = ""
    if gist_token and files:
        # Independent channel: a gist failure must not block status/comment.
        try:
            payload, nbytes, truncated = gist_payload(files)
            g = post("https://api.github.com/gists", {
                "description": "SYCL CI %s PR #%s %s (public logs)"
                               % (repo, pr, (sha or "")[:10]),
                "public": True, "files": payload}, gist_token, timeout=120)
            gist_url = g["html_url"]
            details = gist_url
            print("public logs: %s (%d files, %.1f MB%s)" % (
                gist_url, len(payload), nbytes / 1e6,
                ", truncated" if truncated else ""))
        except Exception as e:
            print("gist upload failed (status/comment still posted, "
                  "Details falls back to the PR checks page): %s" % e)
    print("JLSE pipeline (JLSE login required): %s" % (pipeline_url or "?"))

    status_token = os.environ.get("GITHUB_STATUS_TOKEN")
    print("tokens present: status=%s gist=%s comment=%s (ref %s, protected=%s)" % (
        bool(status_token), bool(gist_token), bool(os.environ.get("GITHUB_COMMENT_TOKEN")),
        os.environ.get("CI_COMMIT_REF_NAME"), os.environ.get("CI_COMMIT_REF_PROTECTED")))
    status_failed = False
    if status_token and repo and sha:
        try:
            post("https://api.github.com/repos/%s/statuses/%s" % (repo, sha), {
                "state": {"success": "success", "canceled": "error"}.get(result, "failure"),
                "context": "SYCL CI",
                "description": status_description(result, summary_counts),
                "target_url": details}, status_token)
            print("posted commit status on %s@%s -> %s" % (repo, sha[:10], details))
        except urllib.error.HTTPError as e:
            status_failed = True
            print("ERROR: commit status POST failed: HTTP %s %s -- token needs push access on %s"
                  % (e.code, e.read()[:300], repo))
    elif not status_token:
        print("GITHUB_STATUS_TOKEN not set: no status posted to GitHub "
              "(Protected variable on unprotected ref %s?)" % os.environ.get("CI_COMMIT_REF_NAME"))
        status_failed = bool(pr) and os.environ.get("SYCL_CI_REQUIRE_STATUS", "1") == "1"

    comment_token = os.environ.get("GITHUB_COMMENT_TOKEN")
    if comment_token and repo and pr:
        jobs = job_links()
        if gist_url:
            logs_line = "Logs: %s" % gist_url
        else:
            logs_line = ("Logs: not published publicly (set `GITHUB_GIST_TOKEN`); "
                         "see the `SYCL CI` check on this PR.")
        body = ("%s\n**SYCL CI: %s** — PR #%s%s\n\n%s%s%s"
                % (COMMENT_MARKER, result, pr, (" at `%s`" % sha[:10]) if sha else "",
                   logs_line,
                   ("\n\nJobs (JLSE login required):\n" + jobs) if jobs else "",
                   ("\n\nJLSE pipeline: %s" % pipeline_url) if pipeline_url else ""))
        try:
            comments = request("GET",
                "https://api.github.com/repos/%s/issues/%s/comments?per_page=100" % (repo, pr),
                None, comment_token)
            existing = next((c for c in comments
                             if c.get("body", "").startswith(COMMENT_MARKER)), None)
            if existing:
                request("PATCH",
                        "https://api.github.com/repos/%s/issues/comments/%s" % (repo, existing["id"]),
                        {"body": body}, comment_token)
                print("updated PR comment on %s#%s" % (repo, pr))
            else:
                post("https://api.github.com/repos/%s/issues/%s/comments" % (repo, pr),
                     {"body": body}, comment_token)
                print("posted PR comment on %s#%s" % (repo, pr))
        except Exception as e:
            print("PR comment failed (needs public_repo scope on public %s): %s" % (repo, e))
    elif not comment_token:
        print("GITHUB_COMMENT_TOKEN not set: no PR comment posted")

    if status_failed and result != "canceled":
        sys.exit("SYCL CI result was NOT published as a commit status (see above)")


if __name__ == "__main__":
    main()
