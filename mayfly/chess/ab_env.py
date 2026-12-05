import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["search_match.py", os.environ.get("AB_OPTS", ""), os.environ.get("AB_GAMES", "200"),
            os.environ.get("AB_VISITS", "200")]
runpy.run_path(os.path.join(HERE, "search_match.py"), run_name="__main__")
