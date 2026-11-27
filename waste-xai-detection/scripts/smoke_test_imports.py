"""Quick import smoke test (no dataset required)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.constants import CLASS_NAMES
from src.classify import build_classifier
from src.detect import WasteDetector

print("classes:", CLASS_NAMES)
model = build_classifier("mobilenet_v2", pretrained=False)
print("classifier ok:", type(model).__name__)
print("imports OK")
