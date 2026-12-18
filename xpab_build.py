"""
Entry point for the XPAirportBuilder app (shizumaat fork): the same shape as XP3DModelBuilder's kit.msfs_pack.build,
so the app's engine can call either.

    build(src, pack, jetways='convert', on_event=None, **options) -> pack folder

src: the MSFS package folder (the one holding manifest.json), not a kit extract.
pack: the X-Plane scenery pack folder to write.
jetways: 'convert' (the package's own jetways as working X-Plane 12 jetways) or 'xplane' (X-Plane's jetways at the
         same positions).
on_event(dict): progress, as kit.msfs_pack:
    {'step': 'convert', 'stage': 'overall'|'step1'..'step4', 'i': n, 'n': total}
    {'step': 'log', 'level': 'info'|'warning'|..., 'text': ...}
    {'step': 'finish', 'stage': 'apt'|'textures'|'xp_rules'|'pow2'}: a finishing pass begins (no progress of its own)
    {'step': 'dsf', 'tile': '+33-113.dsf', 'ok': True}
    {'step': 'done', 'pack': pack}
Without on_event the events go to stdout as JSON lines. Any PipelineOptions field can be passed in **options.
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import PipelineOptions, PipelineHooks, run_pipeline  # noqa: E402

JETWAYS = ('convert', 'xplane')


def _emit(k):
    print(json.dumps(k), flush=True)


class _Events(PipelineHooks):
    def __init__(self, ev):
        self.ev = ev

    def log(self, text, level='info'):
        self.ev({'step': 'log', 'level': level, 'text': str(text)})

    def progress(self, step, value, maximum=100):
        self.ev({'step': 'convert', 'stage': step, 'i': int(value), 'n': int(maximum)})

    def stage(self, name):
        self.ev({'step': 'finish', 'stage': name})


def build(src, pack, jetways='convert', on_event=None, **options):
    if jetways not in JETWAYS:
        raise ValueError(f'jetways must be one of {JETWAYS}')
    ev = on_event or _emit
    opts = PipelineOptions(pkg_dir=str(src), out_dir=str(pack), prompt_replacements=False,
                           usable_jetways=True, xplane_jetways=(jetways == 'xplane'), **options)
    run_pipeline(opts, _Events(ev))
    for d in sorted(Path(pack).glob('Earth nav data/*/*.dsf')):         # the compiler prints, not logs: report the tiles here
        ev({'step': 'dsf', 'tile': d.name, 'ok': d.stat().st_size > 0})
    ev({'step': 'done', 'pack': str(pack)})
    return str(pack)


if __name__ == '__main__':
    import argparse
    a = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    a.add_argument('src'); a.add_argument('pack'); a.add_argument('--jetways', choices=JETWAYS, default='convert')
    x = a.parse_args()
    build(x.src, x.pack, jetways=x.jetways)
