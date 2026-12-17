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

# Run tests on the oldest and newest supported Python versions, as CI does. Each
# version gets its own throwaway environment, so the project's .venv is untouched.
test flags="-v":
    uv run --isolated --python 3.11 pytest tests {{ flags }}
    uv run --isolated --python 3.14 pytest tests {{ flags }}

# Lint the files with ruff (including docstring rules). Pass `--fix` to apply safe fixes.
lint flags="":
    uv run ruff check {{ flags }} .

# Create website docs and serve on localhost.
docs:
    just _write_md
    just _write_notebook
    uv install
    uv run mkdocs serve

# Create website docs and push to github-pages. The Release workflow does
# this automatically on every release; use this for manual redeploys.
publish:
    # Run `just docs` if you need to debug this command.
    just _write_md
    just _write_notebook
    uv run mkdocs gh-deploy --force

# Export the affordability notebook as a static WebAssembly page into the docs.
_write_notebook:
    uv run marimo export html-wasm notebooks/affordability.py -o docs/notebooks/affordability --mode run --show-code --force
    rm -f docs/notebooks/affordability/CLAUDE.md

# Load the exported notebook in headless Chromium and check that it runs. Needs network access.
notebook-check:
    just _write_notebook
    uv run python scripts/check_notebook_wasm.py

# Open the affordability notebook for editing in the browser.
notebook:
    uv run marimo edit notebooks/affordability.py

# Refresh the Census and HUD data behind the notebook. Needs CENSUS_API_KEY and HUD_API_TOKEN.
affordability-data:
    uv run python scripts/pull_affordability_data.py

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

# Redraw the figures on the "Mathematical theory" docs page.
theory-plots:
    uv run python scripts/make_theory_plots.py
