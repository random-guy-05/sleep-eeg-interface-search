"""Compare the downloaded IEEE Access release with the published snapshot."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from zipfile import BadZipFile, ZipFile

ARCHIVE = "SLEEP_EEG_CODE_AND_RESULTS.zip"
PREFIX = "sleep-eeg-interface-search/"
INDEX = "RELEASE_SHA256.json"


def digest(stream):
    result = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        result.update(block)
    return result.hexdigest()


def unique_files(pairs):
    files = dict(pairs)
    if len(files) != len(pairs) or INDEX in files:
        raise ValueError("Invalid file manifest: duplicate or self-referencing entry")
    return files


def verify_archive(path):
    """Read entries in place. Never extract or execute downloaded content."""
    with ZipFile(path) as archive:
        expected = json.loads(archive.read(PREFIX + INDEX), object_pairs_hook=unique_files)
        if not isinstance(expected, dict) or not expected:
            raise ValueError("Invalid file manifest")
        names = [item.filename for item in archive.infolist() if not item.is_dir()]
        required = {PREFIX + name for name in expected} | {PREFIX + INDEX}
        if len(names) != len(set(names)) or set(names) != required:
            raise ValueError("Archive contains missing, duplicate or unexpected files")
        for name, checksum in expected.items():
            with archive.open(PREFIX + name) as stream:
                if digest(stream) != checksum:
                    raise ValueError(f"File checksum mismatch for {name}")

    return len(expected)


def verify(directory):
    manifest = Path(__file__).with_name("ieee-access-v1.sha256")
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, name = line.split(maxsplit=1)
        with (directory / name).open("rb") as stream:
            if digest(stream) != expected:
                raise ValueError(f"Download checksum mismatch for {name}")
        print(f"Verified {name}")
    # The pinned outer digest authenticates the embedded file list as well.
    count = verify_archive(directory / ARCHIVE)
    print(f"Verified the archive manifest and {count:,} files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Folder containing both PDFs and the ZIP")
    try:
        verify(parser.parse_args().directory)
    except (KeyError, OSError, ValueError, BadZipFile) as error:
        sys.exit(f"Verification failed. {error}")
