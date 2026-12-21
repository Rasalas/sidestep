"""Portable, static scene viewer. Exclude source media, logs and other scenes."""

import json
from zipfile import ZipFile

from .jobs import BASE, state

FILES = {
    "web/portable.html": "index.html",
    "web/raumspur.svg": "raumspur.svg",
    "LICENSE": "licenses/Raumspur.txt",
    "node_modules/three/LICENSE": "licenses/Three.txt",
    "node_modules/@sparkjsdev/spark/LICENSE": "licenses/Spark.txt",
    "node_modules/three/build/three.module.min.js": "vendor/three.module.min.js",
    "node_modules/three/build/three.core.min.js": "vendor/three.core.min.js",
    "node_modules/three/examples/jsm/controls/OrbitControls.js": "vendor/controls/OrbitControls.js",
    "node_modules/three/examples/jsm/postprocessing/Pass.js": "vendor/postprocessing/Pass.js",
    "node_modules/@sparkjsdev/spark/dist/spark.module.min.js": "vendor/spark.module.min.js",
}


def pack(root, archive, calibration):
    with ZipFile(archive, "w") as bundle:
        for path, name in FILES.items():
            bundle.write(BASE / path, name)
        for name in (
            "viewer.js",
            "example.js",
            "canopy.js",
            "overview.js",
            "walk.js",
            "scale.js",
        ):
            bundle.write(BASE / "web" / name, name)
        for name in ("scene.ply", "cameras.json", "points.bin"):
            bundle.write(root / name, "scene/" + name)
        bundle.writestr(
            "settings.json",
            json.dumps(
                {"title": state(root)["title"], "calibration": calibration},
                allow_nan=False,
            ),
        )
        bundle.writestr(
            "Liesmich.txt",
            """Raumspur · Statischer Viewer

Alle Dateien in einen eigenen Ordner entpacken. In diesem Ordner starten

python3 -m http.server 8750 --bind 127.0.0.1

Dann http://localhost:8750 im Browser öffnen. Ist dieser Port belegt, einen anderen freien Port verwenden.
Ein Doppelklick auf index.html reicht für die JavaScript-Module nicht aus.
Für WebXR ist ein kompatibler Browser über HTTPS oder localhost erforderlich.
Die Szene liegt unter scene/scene.ply. Der Maßstab ist im Viewer eingestellt.
Das Paket enthält die Szene mit Kamerapositionen und farbiger Punktwolke.
Wer auf den Ordner zugreifen kann, kann diese Daten herunterladen.
""",
        )


# The handheld viewer only receives the files needed to display the chosen scenes.
HANDHELD = {
    "index.html": BASE / "web/spatial.html",
    "raumspur.svg": BASE / "web/raumspur.svg",
    "spatial.css": BASE / "web/spatial.css",
    "vendor/icons/lucide.min.js": BASE / "node_modules/lucide/dist/umd/lucide.min.js",
    "licenses/Lucide.txt": BASE / "node_modules/lucide/LICENSE",
    **{
        f"{name}.js": BASE / "web" / f"{name}.js"
        for name in (
            "spatial",
            "handheld",
            "relief",
            "tiles",
            "layers",
            "photos",
            "objects",
            "canopy",
            "viewer",
            "walk",
            "scale",
            "example",
            "overview",
        )
    },
    **{
        name.replace("vendor/three.module.min.js", "vendor/three/three.module.js")
        .replace("vendor/three.core.min.js", "vendor/three/three.core.min.js")
        .replace("vendor/spark.module", "vendor/spark/spark.module")
        .replace("vendor/controls", "vendor/addons/controls")
        .replace("vendor/postprocessing", "vendor/addons/postprocessing"): BASE / path
        for path, name in FILES.items()
        if name.startswith(("vendor/", "licenses/"))
    },
}
LAYER_FILES = ("motion.mp4", "background.jpg", "surface.png", "layers.json")
VIDEO_FILES = ("info.json", "depth.bin", "clip.mp4", "cover.jpg")


def layer_files(meta):
    return (
        (*LAYER_FILES, "memory.json", "memory.png")
        if meta.get("memory")
        else LAYER_FILES
    )


def pack_video(root, archive, calibration=None):
    entry = {"id": "clip", "title": state(root)["title"], "film": True}
    with ZipFile(archive, "w") as bundle:
        for name, path in HANDHELD.items():
            bundle.write(path, name)
        for name in VIDEO_FILES:
            bundle.write(root / "spatial" / name, "scenes/clip/spatial/" + name)
        if state(root).get("layers"):
            entry["layers"] = True
            for name in layer_files(state(root)["layers"]):
                bundle.write(root / "layers" / name, "scenes/clip/layers/" + name)
        bundle.writestr("library.json", json.dumps([entry]))
        bundle.writestr(
            "Liesmich.txt",
            """Raumspur · Tiefenvideo

Das Paket enthält das vollständige stumme Video samt geschätzter Tiefenspur.
Bei Szenen mit 4D-Versuch sind die Personenebene und der Hintergrund enthalten.
Entpacken und im Ordner einen lokalen Webserver starten

python3 -m http.server 8750 --bind 127.0.0.1

Dann http://localhost:8750 in Safari oder Chrome öffnen.
""",
        )
