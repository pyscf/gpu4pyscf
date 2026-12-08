#!/usr/bin/env python3
"""Start a SYCL CI pipeline for every new/updated open PR of the upstream repo.

Runs from a scheduled GitLab pipeline on the JLSE shell runner (login node).
GitHub's public API is read without a token (set GITHUB_READ_TOKEN to raise
the rate limit). State (PR number -> last head SHA triggered) lives in
$CI_ROOT/pr-state.json so a PR is built once per pushed commit.

Environment:
  PR_REPO                 upstream repo to watch        (default pyscf/gpu4pyscf)
  PR_ALLOWED_ASSOCIATIONS author_association values that run automatically
                          (default OWNER,MEMBER,COLLABORATOR; PRs from
                          first-time contributors and other external authors
                          are held and listed). Add CONTRIBUTOR explicitly to
                          also run PRs from past contributors.
  PR_BASE_BRANCHES        base branches whose PRs are tested (default master).
                          PRs into other branches are ignored, as they cannot
                          build SYCL.
  PR_MAX_TRIGGERS         pipelines started per poll    (default 2)
  GITLAB_TRIGGER_TOKEN    project trigger token (default: the job token)
  PR_POLL_BACKLOG=1       on the very first poll, also build the PRs already open
                          (default: just record them, so only later pushes build)
  PR_POLL_DRY_RUN=1       print what would happen, trigger nothing
  PR_SKIP_DRAFTS=1        skip draft PRs (default: build them, like the CUDA CI)
"""
import json
import os
import sys
import urllib.parse
import urllib.request

REPO = os.environ.get("PR_REPO", "pyscf/gpu4pyscf")
ALLOWED = set(os.environ.get(
    "PR_ALLOWED_ASSOCIATIONS", "OWNER,MEMBER,COLLABORATOR").split(","))
BASES = set(b.strip() for b in os.environ.get("PR_BASE_BRANCHES", "master").split(",") if b.strip())
MAX_TRIGGERS = int(os.environ.get("PR_MAX_TRIGGERS", "2"))
DRY = os.environ.get("PR_POLL_DRY_RUN") == "1"
# Draft PRs are built too, like upstream's CUDA CI (unittest.yml runs on every
# pull_request event, drafts included). Set PR_SKIP_DRAFTS=1 to skip them.
SKIP_DRAFTS = os.environ.get("PR_SKIP_DRAFTS") == "1"
STATE = os.path.join(os.environ.get("CI_ROOT", os.path.expanduser("~/gitlab-sycl-ci")),
                     "pr-state.json")


def github(path):
    req = urllib.request.Request("https://api.github.com" + path)
    req.add_header("Accept", "application/vnd.github+json")
    tok = os.environ.get("GITHUB_READ_TOKEN")
    if tok:
        req.add_header("Authorization", "Bearer " + tok)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def github_post(path, payload, token):
    req = urllib.request.Request("https://api.github.com" + path,
                                 json.dumps(payload).encode(), method="POST")
    req.add_header("Authorization", "Bearer " + token)
    req.add_header("Accept", "application/vnd.github+json")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def post_pending_status(pr, sha):
    """Mark the PR head as 'pending' so GitHub shows the check running.

    Same context ("SYCL CI") as the final status in report_pr.py, so GitHub
    groups them into ONE check entry per PR head. Needs GITHUB_STATUS_TOKEN
    (write access on the upstream repo -- a maintainer); skipped otherwise.

    The Details link points at the PR's public checks page, never at the
    Private-only GitLab pipeline (which would ask viewers to log in).
    """
    tok = os.environ.get("GITHUB_STATUS_TOKEN")
    if not tok:
        print("GITHUB_STATUS_TOKEN not set (ref %s protected=%s): no pending status"
              % (os.environ.get("CI_COMMIT_REF_NAME"), os.environ.get("CI_COMMIT_REF_PROTECTED")))
        return
    target = "https://github.com/%s/pull/%s/checks" % (REPO, pr)
    try:
        github_post("/repos/%s/statuses/%s" % (REPO, sha), {
            "state": "pending",
            "context": "SYCL CI",
            "description": "SYCL CI running (build + tests)",
            "target_url": target}, tok)
        print("posted pending status on %s@%s -> %s" % (REPO, sha[:10], target))
    except Exception as e:
        body = e.read()[:300] if hasattr(e, "read") else ""
        print("WARNING: pending status failed on %s@%s: %s %s (token needs push access on %s)"
              % (REPO, sha[:10], e, body, REPO))


def trigger(pr, sha):
    api = os.environ["CI_API_V4_URL"]
    data = urllib.parse.urlencode({
        "token": os.environ.get("GITLAB_TRIGGER_TOKEN") or os.environ["CI_JOB_TOKEN"],
        "ref": os.environ.get("CI_COMMIT_REF_NAME", os.environ.get("CI_DEFAULT_BRANCH", "main")),
        "variables[PR_NUMBER]": str(pr),
        "variables[PR_SHA]": sha,
        "variables[PR_REPO]": REPO,
    }).encode()
    url = "%s/projects/%s/trigger/pipeline" % (api, os.environ["CI_PROJECT_ID"])
    with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=30) as r:
        web_url = json.load(r).get("web_url", "?")
    post_pending_status(pr, sha)
    return web_url


def main():
    first_poll = not os.path.exists(STATE)
    print("state file: %s (first poll: %s)" % (STATE, first_poll))
    try:
        with open(STATE) as f:
            state = json.load(f)
    except (IOError, ValueError):
        state = {}

    prs = github("/repos/%s/pulls?state=open&per_page=100" % REPO)
    skipped = [p for p in prs if p["base"]["ref"] not in BASES]
    prs = [p for p in prs if p["base"]["ref"] in BASES]
    if skipped:
        print("ignored %d open PRs not targeting %s: %s" % (
            len(skipped), ",".join(sorted(BASES)),
            ", ".join("#%s->%s" % (p["number"], p["base"]["ref"]) for p in skipped[:10])))
    if first_poll and os.environ.get("PR_POLL_BACKLOG") != "1":
        state = {str(p["number"]): p["head"]["sha"] for p in prs}
        print("first poll: recorded %d open PRs, none built (PR_POLL_BACKLOG=1 to build them)"
              % len(prs))
        if not DRY:
            os.makedirs(os.path.dirname(STATE), exist_ok=True)
            with open(STATE, "w") as f:
                json.dump(state, f)
        return
    started = 0
    for pr in prs:
        num, sha = str(pr["number"]), pr["head"]["sha"]
        assoc = pr.get("author_association", "NONE")
        if pr.get("draft") and SKIP_DRAFTS:
            print("PR #%s skipped: draft (PR_SKIP_DRAFTS=1)" % num)
            continue
        if state.get(num) == sha:
            print("PR #%s unchanged at %s (already triggered or baselined)" % (num, sha[:10]))
            continue
        if assoc not in ALLOWED:
            print("PR #%s held: author_association=%s (allowed: %s)"
                  % (num, assoc, ",".join(sorted(ALLOWED))))
            continue
        if started >= MAX_TRIGGERS:
            print("PR #%s queued for the next poll (limit %d per poll)" % (num, MAX_TRIGGERS))
            continue
        if DRY:
            print("[dry-run] would trigger PR #%s at %s (%s)" % (num, sha[:10], assoc))
        else:
            print("PR #%s at %s -> %s" % (num, sha[:10], trigger(num, sha)))
            state[num] = sha
        started += 1

    if not DRY:
        # Forget PRs that are no longer open.
        open_nums = {str(p["number"]) for p in prs}
        state = {k: v for k, v in state.items() if k in open_nums}
        os.makedirs(os.path.dirname(STATE), exist_ok=True)
        with open(STATE, "w") as f:
            json.dump(state, f)
    print("polled %d open PRs of %s, started %d" % (len(prs), REPO, started))


if __name__ == "__main__":
    sys.exit(main())
