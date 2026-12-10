"""Dataset constants and the fixed experimental protocol."""

NAMES = ["autorickshaw", "bicycle", "bus", "car", "caravan", "motorcycle", "trailer", "truck", "vehicle_fallback"]
NC = len(NAMES)
CONDITIONS = ["fog", "lowlight", "rain", "snow"]
SEEDS = (42, 7, 123)
IMGSZ = 640
EPOCHS = 70

# Confidence thresholds considered when a threshold is chosen on the validation scenes.
CONF_GRID = (0.01, 0.05, 0.1, 0.15, 0.25, 0.4)
# Raw predictions are stored at this confidence and thresholded afterwards.
RAW_CONF = 0.01

# Late-fusion (WBF) search space, chosen on validation only.
WBF_W_GRID = (0.5, 0.67, 1.0, 1.5, 2.0, 3.0)   # RGB weight, NIR weight fixed to 1
WBF_IOU_GRID = (0.4, 0.5, 0.55, 0.6, 0.7)
