set shell := ["bash", "-euo", "pipefail", "-c"]

default:
    @just --list

setup:
    uv sync --locked

check:
    uv run --locked --offline ruff check .
    uv run --locked --offline ty check

prepare *args:
    uv run --locked --offline python -m trindet prepare {{args}}

train *args:
    uv run --locked --offline python -m trindet train {{args}}

detail *args:
    uv run --locked --offline python -m trindet train --init-from work/run/best.pt --cache work/detail1440 --run work/adapt1440 --epochs 6 --lr 0.0001 --batch 2 {{args}}

regions *args:
    uv run --locked --offline python -m trindet train --regions --init-from work/run/best.pt --run work/regions --epochs 32 --lr 0.0003 {{args}}

evaluate *args:
    uv run --locked --offline python -m trindet evaluate {{args}}

predict *args:
    uv run --locked --offline python -m trindet predict {{args}}

validate *args:
    uv run --locked --offline python -m trindet validate {{args}}

smoke *args:
    uv run --locked --offline python -m scripts.smoke {{args}}

report:
    mkdir -p dist
    typst compile report/main.typ dist/report.pdf

pack:
    python3 scripts/pack.py
