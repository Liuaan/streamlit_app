from PyInstaller.utils.hooks import collect_data_files, copy_metadata

datas = collect_data_files('ultralytics')
datas += copy_metadata('ultralytics')