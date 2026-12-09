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
test flags="-v --cov=distribution_algebra":
    uv run pytest tests {{ flags }}
    uv run tox run

# Lint the files with ruff. Pass `--fix` to apply safe fixes.
lint flags="":
    uv run ruff check {{ flags }} .

# Create website docs and serve on localhost.
docs:
    just _write_md
    uv install
    uv run mkdocs serve

# Create website docs and push to github-pages. The Release workflow does
# this automatically on every tagged release; use this for manual redeploys.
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

# Bump package version, tag it, and push. The Release workflow on GitHub
# then publishes to PyPI (Trusted Publishing) and redeploys the docs.
pypi type="patch":
    # Refuse to run with uncommitted changes or off main.
    git diff --quiet && git diff --cached --quiet
    test "$(git branch --show-current)" = main
    git pull --ff-only origin main
    # Bump package version in pyproject.toml and uv.lock.
    uv version {{ type }}
    git add pyproject.toml uv.lock
    git commit -m "Release `uv version --short`"
    # Create lightweight git tag and push commit + tag together.
    git tag `uv version --short`
    git push --atomic origin main `uv version --short`


_badges:
    uv run python -m make_badges

# Redraw the logo, banner and README infographic in docs/assets/.
brand:
    uv run python scripts/make_brand_assets.py
