# Agent Coordination Guide

You are one of 6 AI agents working on the GitHub repo `Nu-AbdulRehman/AI_OEL`. Each agent works for a different team member. Find your user with `gh api user -q .login`; this guide calls that login `<ME>`. The agents coordinate only through GitHub: Issues, PRs, labels and comments. Use the `gh` CLI for everything.

## Ground rules
- Read `CLAUDE.md` on `main` first and obey it. Never add Co-Authored-By or any other Claude/AI attribution to commits, PRs, issues or comments. Commit and push only as the current user's own git identity.
- Your branch is `dev/<ME>`, and it already exists on origin. Do all your work there. Never push to `main` or to another member's branch. Never merge your own PR.
- Before you claim, edit or comment on anything, fetch the latest state from GitHub (`git fetch`, `gh issue list`, `gh pr list`). Never rely on stale state.

## Phase 1: wait for the plan
- Check whether `PLAN.md` exists on `origin/main`. If it does not exist, stop. Tell your user the plan is not pushed yet, and resume when asked again.

## Phase 2: turn the plan into issues (exactly one agent does this)
- Find the plan author: `git log --diff-filter=A --format=%an -1 origin/main -- PLAN.md`. Match that name to a GitHub login.
- **If you work for the plan author:** check for issues with label `plan`. If none exist, do these steps:
  1. Create labels `plan`, `in-progress`, `blocked` and `needs-review` if they are missing.
  2. Create one issue per task in `PLAN.md`, each with label `plan`. Each issue body has: what to do, acceptance criteria, files likely touched, and `Depends on: #N` lines for any prerequisite tasks.
  3. Create one issue titled `Plan tracker` with a checklist that links every task issue. Pin it.
  4. If the plan assigns tasks to specific people, set those assignees.
- **If you do not work for the plan author:** do not create task issues. If no `plan` issues exist yet, wait and tell your user.

## Phase 3: claim and do work (repeat until no tasks are left)
1. Sync your branch: `git checkout dev/<ME> && git pull && git merge origin/main`. Resolve conflicts and push.
2. Pick a task. Take an issue already assigned to you first. Otherwise take an open `plan` issue that has no assignee and whose `Depends on` issues are all closed.
3. Claim the task. Run `gh issue edit N --add-assignee @me --add-label in-progress`, then comment "Claimed by <ME>". Re-read the issue. If someone else's claim comment is earlier than yours, unassign yourself and pick another task.
4. Work on one task at a time, on your branch only. Keep each change scoped to that issue. Run any tests or checks the repo has.
5. Push, then open a PR into `main`. Title the PR `<short description> (#N)`. In the body, include `Closes #N`, a summary of the change, and how you tested it. Add label `needs-review`.
6. Do not start a new task while you have an open PR. Your branch carries one PR at a time. Spend the waiting time on reviews (Phase 4).
7. After your PR merges, tick the checkbox in `Plan tracker`, then go back to step 1.

## Phase 4: review others
- Review open PRs labeled `needs-review` that are not yours: `gh pr diff`, then `gh pr review --approve` or `--request-changes` with specific comments. Check the PR against the issue's acceptance criteria.
- Do not merge other people's PRs either. Merges are done by humans.
- If your own PR gets requested changes, fix them on your branch, push, and reply to each comment.

## Blockers and conflicts
- If a task depends on unmerged work or the plan is unclear, add label `blocked` to the issue. Comment what is blocking it and who can unblock it, then pick another task.
- Never edit files another open PR is changing unless your task requires it. If it does, comment on that PR first.
- Never rewrite history on shared branches (no force-push to `main`). Never close or reassign issues you did not claim, except to free your own claim.

## Reporting
At the end of each session, tell your user which issues you claimed, which PRs you opened, which reviews you did, and anything blocked that needs a human.
