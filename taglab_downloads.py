"""
The files of this fork of TagLab that are too large for the repository, or that it needs to be
complete, and how to fetch them. Used by install.py and update.py.

Only the standard library is used: install.py runs this before anything else is installed.
"""

import json
import os
import ssl
import tempfile
import urllib.error
import urllib.request

# (where it goes in the TagLab folder, where it comes from, what it must look like)
# The links are Dropbox links with dl=1, which gives the file itself rather than a page.
EXTRA_FILES = [
    (os.path.join('models', 'coral_identifier.pth'),
     'https://www.dropbox.com/scl/fi/mbrt8h5a7bznvegrbnl3a/coral_identifier.pth'
     '?rlkey=yas2put6ez6oawoyfskxcihjo&dl=1',
     'torch'),
    # part of the repository too: fetched only if it is missing, and never written over, since it may
    # have been edited
    (os.path.join('dictionaries', 'carribean_corals.json'),
     'https://www.dropbox.com/scl/fi/rxa63z80vhy5dru14or23/carribean_corals.json'
     '?rlkey=9ka2ojdtum96zefqmti9hzjy4&dl=1',
     'dictionary'),
]


def looksRight(path, kind):
    """
    Whether a downloaded file is what was asked for: a link that has stopped working gives a web
    page instead.
    """
    try:
        if kind == 'torch':
            # torch.save writes a zip archive
            with open(path, 'rb') as f:
                return f.read(2) == b'PK'
        if kind == 'dictionary':
            with open(path, 'r', encoding='utf-8') as f:
                return 'Labels' in json.load(f)
    except (OSError, ValueError):
        return False
    return True


def fetch(url, target, kind):
    """
    Download a file to target, through a temporary file, so that an interrupted download never
    leaves a file that looks present. Returns an error message, or None.
    """
    folder = os.path.dirname(target)
    os.makedirs(folder, exist_ok=True)
    handle, partial = tempfile.mkstemp(dir=folder, prefix='.downloading-')
    os.close(handle)
    try:
        request = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(request, timeout=60) as response, open(partial, 'wb') as out:
            size = int(response.headers.get('Content-Length') or 0)
            done, shown = 0, -1
            while True:
                block = response.read(1 << 20)
                if not block:
                    break
                out.write(block)
                done += len(block)
                if size > (20 << 20):
                    percent = int(100 * done / size)
                    if percent // 10 != shown:
                        shown = percent // 10
                        print('  %d%% of %d MB' % (percent, size >> 20), flush=True)
        if not looksRight(partial, kind):
            return 'what was downloaded is not the file (the link may have changed)'
        # a temporary file is readable by its owner only; the file is not
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(partial, 0o666 & ~umask)
        os.replace(partial, target)
        return None
    except urllib.error.URLError as e:
        if isinstance(getattr(e, 'reason', None), ssl.SSLError):
            return (str(e) + '\n  Python could not check the certificate of the site. With Python from python.org '
                    'on a Mac, run "Install Certificates.command" in its Applications folder, then try again.')
        return str(e)
    except Exception as e:
        return str(e)
    finally:
        if os.path.exists(partial):
            os.remove(partial)


def downloadExtraFiles(taglab_dir):
    """
    Fetch those of the extra files that are missing. Returns the names of those that could not be.
    """
    missing = []
    for relative, url, kind in EXTRA_FILES:
        target = os.path.join(taglab_dir, relative)
        name = os.path.basename(relative)
        if os.path.isfile(target):
            print(name + ' already exists.')
            continue
        print('Downloading ' + name + ' ...', flush=True)
        error = fetch(url, target, kind)
        if error is not None:
            print('  failed: ' + error)
            missing.append(name)
    return missing
