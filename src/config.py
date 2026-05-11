from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"

UNSW_IOTRAFFIC_FLOWS_DIR = RAW_DIR / "unsw_iotraffic" / "flows"
UNSW_DAILY_DIR = RAW_DIR / "unsw_daily_traces"

MAIN_DATASET_CSV = PROCESSED_DIR / "unsw_iotraffic_dataset.csv"
VERIFY_DATASET_CSV = PROCESSED_DIR / "unsw_daily_dataset.csv"

WINDOW_SECONDS = 20
RANDOM_STATE = 42
TEST_SIZE = 0.2

# IMPORTANT:
# Update these after you inspect the filenames in the downloaded dataset.
CAMERA_KEYWORDS = [
    "camera",
    "cam",
    "welcome",
    "babymonitor",
    "baby_monitor",
    "security_camera",
    "monitor"
]

NON_CAMERA_KEYWORDS = [
    "echo",
    "speaker",
    "plug",
    "thermostat",
    "airquality",
    "doorbell",
    "sensor",
    "printer",
    "tv",
    "fridge",
    "switch",
    "bulb",
    "scale",
    "barbie",
    "meter",
    "frame",
    "hue",
    "weather",
    "ihome",
    "smartthings"
]
