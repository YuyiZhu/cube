"""Run the wheel's actual console entry point without importing the checkout."""
from importlib.metadata import distribution
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


def launch(extracted):
    sys.path.insert(0, str(extracted))
    dist = distribution('cube')
    if Path(dist.locate_file('')).resolve() != extracted.resolve():
        raise RuntimeError('imported Cube package metadata outside the staged wheel')
    for asset in ('cube/assets/cube.svg', 'cube/transport/walk.cu', 'cube/dos/embedding.cu'):
        if not (extracted / asset).is_file():
            raise RuntimeError(f'missing runtime asset in Cube wheel: {asset}')
    from cube import __version__
    if dist.version != __version__:
        raise RuntimeError(f'Cube runtime version {__version__} differs from wheel {dist.version}')
    from cube.models import Edge
    from wren.models import Edge as LegacyEdge
    assert LegacyEdge is Edge
    for suffix in ('', '-xyz', '-transfer', '-dos', '-kmc', '-surface-hopping'):
        scripts = dist.entry_points.select(group='console_scripts')
        assert scripts['cube' + suffix].value == scripts['wren' + suffix].value
    sys.argv = ['cube', '--help']
    entry = dist.entry_points.select(group='console_scripts', name='cube')
    return next(iter(entry)).load()()


if __name__ == '__main__':
    if sys.argv[1] == '--extracted':
        raise SystemExit(launch(Path(sys.argv[2])))
    with tempfile.TemporaryDirectory() as root:
        with zipfile.ZipFile(sys.argv[1]) as wheel:
            wheel.extractall(root)
        subprocess.run([sys.executable, '-I', '-S', str(Path(__file__).resolve()),
                        '--extracted', root], cwd=root, check=True)
