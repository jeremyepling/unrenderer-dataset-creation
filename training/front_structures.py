"""Datapack archive helper."""
from zipfile import ZIP_DEFLATED, ZipInfo

def member(archive, name, data):
    info = ZipInfo(name)
    info.compress_type = ZIP_DEFLATED
    archive.writestr(info, data)
