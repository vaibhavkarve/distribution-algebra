set dotenv-load := true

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

# Typecheck the code using ty.
typecheck:
    uv run ty check .

# Run tests.
test flags="-v":
    uv run pytest tests {{ flags }}
    uv run tox run

# Lint with ruff (including docstring rules) and type-check with ty, as CI does.
# Pass `--fix` to apply ruff's safe fixes.
lint flags="":
    uv run ruff check {{ flags }} .
    uv run ty check .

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
      if [ "$base" = "__init__" ] || [ "$base" = "__main__" ]; then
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

# Redraw the logo, banner and README infographic in docs/assets/.
brand:
    uv run python scripts/make_brand_assets.py

# Redraw the plots on the "Which distribution?" docs page.
distribution-plots:
    uv run python scripts/make_distribution_plots.py
