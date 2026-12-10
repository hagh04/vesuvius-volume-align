import sys

from .cli import align_main, main

# `python -m valign --vol-a ...` behaves like `vesuvius-align`; `python -m valign list|bench ...` are maintenance commands
sys.exit(main() if len(sys.argv) > 1 and sys.argv[1] in ("list", "bench", "--catalog") and "--vol-a" not in sys.argv else align_main())
