"""Open the project's local Trackio dashboard; no remote hosting or sharing."""

import os
from pathlib import Path

os.environ.setdefault("TRACKIO_DIR", str(Path(".local/trackio").resolve()))
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

if __name__ == "__main__":
    import trackio

    trackio.show(project="autospire", host="127.0.0.1", server_port=7860,
                 share=False, open_browser=False, block_thread=True)
