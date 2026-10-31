"""
Developer tool: generate the ``LV<version>_autogen`` parameter classes
(see ``photonpacket/io/lvjson3.py``, ``lvjson20.py``) from real LabVIEW json files.

Usage::

    python tools/lvjson_codegen.py FOLDER VERSION      # e.g. FOLDER 3.05

prints Python source for a class mirroring the json structure of the first
matching file, ready to paste into a new ``photonpacket/io/lvjson<version>.py``.
"""
import glob
import json
import sys


def read_jsons(folder, version):
    """All ``(path, data)`` of json files in ``folder`` whose ``version`` equals ``version``.

    LabVIEW writes up to two concatenated json documents per file; they are merged.
    """
    found = []
    for path in glob.glob(folder.rstrip('/\\') + '/*.json'):
        with open(path) as f:
            text = f.read()
        first, end = json.JSONDecoder().raw_decode(text)
        if isinstance(first, dict) and str(first.get('version')) == version:
            try:
                first.update(json.JSONDecoder().raw_decode(text[end:])[0])
            except ValueError:
                pass
            found.append((path, first))
    return found


def json_to_class(name, data):
    """Return ``(class_source, constructor_expression)`` for a json object."""
    tab = ' ' * 4
    if isinstance(data, dict):
        classes, assigns = [], []
        for key, value in data.items():
            sub_cls, sub_expr = json_to_class(key, value)
            classes.append(sub_cls)
            assigns.append('self.%s=%s' % (key.replace(' ', '_'), sub_expr))
        src = 'class LV%s(object):\n' % name + ''.join(classes) + \
              'def __init__(self,_data):\n' + tab + ('\n' + tab).join(assigns)
        return src.replace('\n', '\n' + tab) + '\n', "self.LV%s(_data['%s'])" % (name, name)
    return '', "_data['%s'] # %s" % (name, type(data).__name__)


if __name__ == '__main__':
    folder, version = sys.argv[1:3]
    files = read_jsons(folder, version)
    if not files:
        sys.exit('no json files of version %s in %s' % (version, folder))
    print(json_to_class('%s_autogen' % version.replace('.', ''), files[0][1])[0])
