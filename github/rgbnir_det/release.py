"""Where the released checkpoints and annotations are hosted.

GITHUB_REPO is the single place to set the repository after publication
(owner/name); the download script builds every URL from it.
"""

GITHUB_REPO = "SourabhHooda/Lightweight-Vehicle-Detection-from-Visible-and-Near-Infrared-Imagery-Under-Adverse-Conditions"
RELEASE_TAG = "v1.0"
LABELS_ASSET = "iddaw_vehicle_labels_v1.zip"


def asset_url(name):
    return f"https://github.com/{GITHUB_REPO}/releases/download/{RELEASE_TAG}/{name}"
