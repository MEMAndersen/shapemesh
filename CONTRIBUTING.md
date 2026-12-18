# Contributing

## Releasing

This checklist is for maintainers preparing and publishing a release. Start from
a clean `main` and do not push release commits or tags until they have been
reviewed.

### 1. Prepare

- [ ] Confirm `main` is up to date and the working tree is clean.
- [ ] Bump `__version__` in `src/shapemesh/__init__.py`. This is the only version
      literal; `pyproject.toml` reads it dynamically. `uv version` cannot get or
      set dynamic versions, so edit the file directly.
- [ ] Update `CHANGELOG.md` following Common Changelog and `AGENTS.md`: use the
      release date, merge related changes, link the relevant PRs or commits, and
      credit the author. Do not add an `Unreleased` section.
- [ ] Run the local gates: `uv lock --check`, Ruff lint and format checks,
      Pyright, and the full test suite.
- [ ] Push the preparation commits and wait for all CI jobs to pass.

### 2. Build and verify

- [ ] Build from an empty `dist/` on the final release commit:
      `uv build`
- [ ] Check the archives with Twine:
      `uvx twine check --strict dist/*.whl dist/*.tar.gz`
- [ ] Inspect both archives. Confirm the version, `py.typed`, `COPYING`,
      `COPYING.LESSER`, `README.md`, `CHANGELOG.md`, examples, and project URLs.
      Confirm that no stale API, virtual environment, cache, or build directory
      was packaged. Check the sdist file count and size are reasonable.
- [ ] Record the SHA-256 hashes of the wheel and sdist:

```powershell
Get-ChildItem dist -File |
      Where-Object { $_.Name -match '\.(whl|tar\.gz)$' } |
      Get-FileHash -Algorithm SHA256 |
      Format-List Path, Hash
```

- [ ] Install the wheel in a clean environment outside the repository and run
      the release smoke test:

```powershell
$repo = (Get-Location).Path
$check = Join-Path $env:TEMP "shapemesh-release-check"
$python = Join-Path $check ".venv\Scripts\python.exe"
$wheel = (Get-ChildItem "$repo\dist\*.whl").FullName

Remove-Item $check -Recurse -Force -ErrorAction SilentlyContinue
uv venv "$check\.venv" --python 3.12
uv pip install --python $python $wheel
& $python "$repo\scripts\release_smoke.py" --expect-version X.Y.Z
```

### 3. Tag and publish

Publishing is automated. Pushing a `vX.Y.Z` tag runs the release workflow
(`.github/workflows/release.yml`), which first runs the full CI workflow
(`.github/workflows/ci.yml`) on the tagged commit. When every lint, test, and
packaging job passes, the `publish` job uploads the wheel and sdist that the
`package` job built and verified to PyPI through trusted publishing, and the
`github-release` job creates the GitHub release with the `CHANGELOG.md` entry
as its notes and the distributions attached. If a release for the tag already
exists, for example one drafted in the GitHub UI, the job keeps its notes and
only attaches the distributions. No API token is needed.

- [ ] Merge the release PR and confirm CI is green on the merge commit.
- [ ] Create an annotated tag on that commit and push it:

```text
git tag -a vX.Y.Z -m "shapemesh X.Y.Z"
git push origin vX.Y.Z
```

- [ ] Watch the tag's Release run. The `publish` job checks that the tag matches the
      built version and waits for approval if the `pypi` environment has
      required reviewers. If a job is cancelled (for example, no macOS runner
      was free), re-run the failed jobs; publishing continues once all pass.
- [ ] Do not add commits or move the tag after it is pushed. A tag that has
      been published to PyPI cannot be reused; fix forward with a new version.
- [ ] Verify the version, files, and metadata on PyPI, and the GitHub release.

One-time setup, already done once it works: on PyPI, add a trusted publisher
for the `shapemesh` project with owner `MEMAndersen`, repository `shapemesh`,
workflow `release.yml`, and environment `pypi`; on GitHub, create the `pypi`
environment under Settings > Environments, optionally with a required
reviewer and a `v*` tag rule.

### 4. Manual fallback

Only if the workflow cannot be used: build and verify locally as in step 2, set
`UV_PUBLISH_TOKEN`, run `uv publish dist/*.whl dist/*.tar.gz`, and create the
GitHub release from the tag with the `CHANGELOG.md` entry as the release notes.

### 5. Finish

- [ ] Install `shapemesh==X.Y.Z` from PyPI in a clean environment outside the
      repository and run a smoke test.
- [ ] Confirm the tag, GitHub release, and PyPI files all refer to the same
      release commit and version.
- [ ] Remove local scratch environments and build output.
