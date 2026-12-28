[app]
title = TileLens
project_dir = .
input_file = tilelens_main.py
exec_directory = .
project_file =
icon =

[python]
packages = Nuitka==4.1.1

[qt]
qml_files =
excluded_qml_plugins =
modules =
plugins =

[nuitka]
macos.permissions =
mode = standalone
extra_args = --quiet --macos-app-name=TileLens --macos-app-version=0.1.0 --noinclude-qt-translations --include-data-dir=../profiles=profiles --include-distribution-metadata=PySide6_Essentials --include-distribution-metadata=opencv-python-headless --include-distribution-metadata=numpy --include-distribution-metadata=mss
