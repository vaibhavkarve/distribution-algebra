set dotenv-load := true
files    := "distribution_algebra tests"

# List all recipes.
list:
    @just --list

# Install the project and its dependencies.
install:
    uv python pin 3.11  # Minimal supported python version.
    uv sync --all-extras

# Update all packages. Create type-stubs.
update:
    uv sync --all-extras --upgrade
    uv audit --preview-features audit-command

# Typecheck the code using pyright & mypy.
typecheck:
    uv run ty check --color never .
    uv run pyright {{ files }}
    uv run -m mypy --config-file pyproject.toml {{ files }}

# Run tests.
test flags="-v --cov=distribution_algebra":
    uv run pytest tests {{ flags }}
    uv run tox run

# Lint the files.
lint:
    uv run isort {{ files }}

# Create website docs and serve on localhost.
docs:
    just _write_md
    uv install
    uv run mkdocs serve

# Create website docs and push to github-pages. The Release workflow does
# this automatically on every release; use this for manual redeploys.
publish:
    # Run `just docs` if you need to debug this command.
    just _write_md
    uv run mkdocs gh-deploy --force

# Write the markdown files.
_write_md:
    #!/usr/bin/env bash
    for file in `ls distribution_algebra/*.py`; do
      base=$(basename -- $file .py)
      if [ "$base" = "__init__" ]; then
        continue
      fi
      #echo "## $base.py" > docs/$base".md"
      echo "::: distribution_algebra.$base" > docs/$base".md"
    done

# Every merge to main releases a new patch version automatically (see
# .github/workflows/release.yml). For a minor or major release instead, run
# this, open a PR from the new branch, and merge it: that version is
# released as is, with no extra patch bump.
bump type="minor":
    # Refuse to run with uncommitted changes.
    git diff --quiet && git diff --cached --quiet
    git fetch origin main
    git switch --detach origin/main
    uv version --bump {{ type }}
    git switch -c "release-`uv version --short`"
    git add pyproject.toml uv.lock
    git commit -m "Bump version to `uv version --short`"
    git push -u origin HEAD


_badges:
    uv run python -m make_badges
