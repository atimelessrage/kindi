# SPDX-License-Identifier: AGPL-3.0-only
"""Build the first-use CPU shared libraries without racing another process.

The final library path is content-keyed and stays where existing caches expect it.
Every build writes its sources, objects and candidate library into a private
temporary directory under the cache; the final ``os.replace`` publishes only a
complete library. Two servers cold-starting at once therefore cannot overwrite each
other's inputs or link a half-written object.
"""
import os
import shutil
import subprocess
import tempfile


def build_shared(cache, tag, stem, names, sources, compile_flags, link_flags, libraries=()):
    """Compile ``sources`` and atomically publish ``<cache>/<stem>_<tag>.so``.

    ``compile_flags`` precede ``-c``; ``link_flags`` precede ``-o``; ``libraries``
    follow the objects (the ``-lm``/``-ldl`` tail). ``gcc`` is the compiler both
    first-use CPU libraries already require. Returns the final library path, whether
    this process or a concurrent one published it.
    """
    if len(names) != len(sources):
        raise ValueError("cpu_build: names and sources differ in length")
    os.makedirs(cache, exist_ok=True)
    final = os.path.join(cache, "%s_%s.so" % (stem, tag))
    work = tempfile.mkdtemp(prefix="%s-%s-" % (stem, tag), dir=cache)
    try:
        objects = []
        for name, source in zip(names, sources, strict=True):
            source_name = "%s_%s.c" % (os.path.splitext(name)[0], tag)
            path = os.path.join(work, source_name)
            with open(path, "w", encoding="utf-8", newline="") as handle:
                handle.write(source)
            obj = path + ".o"
            subprocess.check_call(["gcc"] + list(compile_flags) + ["-c", "-o", obj, path])
            objects.append(obj)
        candidate = os.path.join(work, "%s_%s.so" % (stem, tag))
        subprocess.check_call(["gcc", "-shared"] + list(link_flags) + ["-o", candidate]
                              + objects + list(libraries))
        try:
            os.replace(candidate, final)
        except OSError:
            # Windows refuses to replace a DLL another process has loaded. That
            # builder published a complete library first; use its file.
            if not os.path.isfile(final):
                raise
        return final
    finally:
        shutil.rmtree(work, ignore_errors=True)
