import json
from .paths import ROOT

def config():
    return json.loads((ROOT/"configs/config.yaml").read_text())
