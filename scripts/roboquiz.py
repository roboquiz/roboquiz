#!/usr/bin/env python3
"""Run the RoboQuiz launcher from a source checkout."""

if __package__:
    from .roboquiz_cli import main
else:
    from roboquiz_cli import main


if __name__ == "__main__":
    raise SystemExit(main())
